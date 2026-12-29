"""Conversion des bornes entre points de code Python et unités UTF-16."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from unicodedata import category


class Utf16Offsets:
    def __init__(self, text: str):
        self._boundaries = [0]
        for character in text:
            codepoint = ord(character)
            if 0xD800 <= codepoint <= 0xDFFF:
                raise ValueError("Substitut Unicode isolé dans le texte")
            units = 2 if codepoint > 0xFFFF else 1
            self._boundaries.append(self._boundaries[-1] + units)

    def to_utf16(self, index: int) -> int:
        if type(index) is not int or not 0 <= index < len(self._boundaries):
            raise ValueError("Indice en points de code hors texte ou non entier")
        return self._boundaries[index]

    def to_codepoint(self, index: int) -> int:
        if type(index) is not int or not 0 <= index <= self._boundaries[-1]:
            raise ValueError("Indice UTF-16 hors texte ou non entier")
        position = bisect_left(self._boundaries, index)
        if self._boundaries[position] != index:
            raise ValueError("Indice UTF-16 au milieu d’une paire de substituts")
        return position


IGNORE = -100


@dataclass
class Window:
    input_ids: list[int]
    labels: list[int]
    start: int
    end: int


@dataclass
class DocumentWindows:
    offsets: list[tuple[int, int]]
    windows: list[Window]
    owners: list[int]
    prefix: int
    exclusions: Counter


def token_offsets(text, offsets):
    """Élaguer les espaces et rattacher les marques ignorées au caractère précédent."""
    trimmed = []
    for start, end in offsets:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        trimmed.append((start, end))
    covered = {index for start, end in trimmed for index in range(start, end)}
    normalized = []
    for start, end in trimmed:
        if start < end:
            while end < len(text) and end not in covered and category(text[end]).startswith("M"):
                end += 1
        normalized.append((start, end))
    return normalized


def window_ranges(size, capacity, overlap):
    if not 0 <= overlap < capacity:
        raise ValueError("Le recouvrement doit être inférieur à la capacité utile")
    ranges = []
    for start in range(0, size, capacity - overlap):
        end = min(start + capacity, size)
        ranges.append((start, end))
        if end == size:
            break
    return ranges


def token_owners(size, ranges):
    owners, margins = [-1] * size, [-1] * size
    for window, (start, end) in enumerate(ranges):
        for index in range(start, end):
            margin = min(index - start, end - 1 - index)
            if margin > margins[index]:
                margins[index], owners[index] = margin, window
    return owners


def _mention_tokens(text, spans, offsets, capacity):
    claims, blocked, exclusions = [], set(), Counter()
    for start, end, label in spans:
        hit = [
            index for index, (left, right) in enumerate(offsets)
            if left < right and left < end and start < right
        ]
        if hit and hit[-1] - hit[0] + 1 > capacity:
            exclusions["mention_trop_longue"] += 1
        elif any(offsets[i][0] < start or offsets[i][1] > end for i in hit):
            exclusions["frontiere_ambigue"] += 1
        else:
            covered = {point for i in hit for point in range(*offsets[i])}
            if hit and all(point in covered or text[point].isspace() for point in range(start, end)):
                claims.append((hit, label))
                continue
            exclusions["mention_non_couverte"] += 1
        blocked.update(hit)
    return claims, blocked, exclusions


def prepare_windows(tokenizer, text, spans, *, max_length, overlap, training=True):
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False,
    )
    tokens = encoded["input_ids"]
    offsets = token_offsets(text, encoded["offset_mapping"])
    special_layout = tokenizer.build_inputs_with_special_tokens([-1])
    prefix = special_layout.index(-1)
    capacity = max_length - (len(special_layout) - 1)
    ranges = window_ranges(len(tokens), capacity, overlap)

    if training:
        claims, blocked, exclusions = _mention_tokens(text, spans, offsets, capacity)
        for hit, _ in claims:
            first, last = hit[0], hit[-1]
            if not any(start <= first and last < end for start, end in ranges):
                centered = first - (capacity - (last - first + 1)) // 2
                start = max(0, min(len(tokens) - capacity, centered))
                ranges.append((start, start + capacity))
        ranges.sort()
    else:
        claims, blocked, exclusions = [], set(), Counter()

    owners = token_owners(len(tokens), ranges)
    labels = [IGNORE if start == end or i in blocked else 0 for i, (start, end) in enumerate(offsets)]
    for hit, label in claims:
        first, last = hit[0], hit[-1]
        possible = [i for i, (start, end) in enumerate(ranges) if start <= first and last < end]
        window = max(
            possible, key=lambda i: min(first - ranges[i][0], ranges[i][1] - 1 - last),
        )
        for index in hit:
            owners[index], labels[index] = window, label

    windows = []
    suffix = len(special_layout) - prefix - 1
    for i, (start, end) in enumerate(ranges):
        ids = tokenizer.build_inputs_with_special_tokens(tokens[start:end])
        targets = [labels[j] if owners[j] == i else IGNORE for j in range(start, end)]
        windows.append(Window(ids, [IGNORE] * prefix + targets + [IGNORE] * suffix, start, end))
    return DocumentWindows(offsets, windows, owners, prefix, exclusions)
