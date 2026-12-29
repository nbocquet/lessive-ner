"""Conversion des bornes entre points de code Python et unités UTF-16."""

from bisect import bisect_left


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
