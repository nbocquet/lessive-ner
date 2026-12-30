"""Mesurer les remplacements réellement appliqués au texte original."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from .corpus import ENTITY_TYPES
from .metrics import values

KINDS = tuple(sorted(ENTITY_TYPES))
COVERAGE_KEYS = ("fully", "partial", "visible", "wrong_type")


@dataclass(frozen=True)
class Protection:
    types: dict[str, Counter]
    outside_gold: Counter

    @property
    def incomplete_person(self):
        person = self.types["PERSON"]
        return person["partial"] + person["visible"]


def _span_points(span, nonblank):
    return nonblank.intersection(range(span[0], span[1]))


def score_document(text, annotations, applied):
    """Les bornes d’entrée sont des points de code inclus/exclus."""
    nonblank = {index for index, character in enumerate(text) if not character.isspace()}
    gold = Counter((item["start"], item["end"], item["type"]) for item in annotations)
    predictions = Counter(applied)
    exact = gold & predictions

    masks = defaultdict(set)
    for span in predictions:
        masks[span[2]].update(_span_points(span, nonblank))
    all_masked = set().union(*masks.values())
    scored_masked = set().union(*(masks[kind] for kind in KINDS))
    differently_typed = {
        kind: set().union(*(points for label, points in masks.items() if label != kind))
        for kind in KINDS
    }

    types = {kind: Counter() for kind in KINDS}
    for counts, label in ((gold, "gold"), (predictions, "predicted"), (exact, "exact")):
        for (_, _, kind), count in counts.items():
            if kind in types:
                types[kind][label] += count
    annotated = set()
    for span, count in gold.items():
        points = _span_points(span, nonblank)
        annotated.update(points)
        hit = points & all_masked
        status = "fully" if points <= all_masked else ("partial" if hit else "visible")
        types[span[2]][status] += count
        if points & differently_typed[span[2]]:
            types[span[2]]["wrong_type"] += count
    return Protection(
        types,
        Counter(
            eligible=len(nonblank - annotated),
            scored_types=len(scored_masked - annotated),
            all_types=len(all_masked - annotated),
        ),
    )


class Aggregate:
    def __init__(self):
        self.documents = 0
        self.residual_person_documents = 0
        self.counts = {kind: Counter() for kind in (*KINDS, "ALL")}
        self.outside_gold = Counter()

    def add(self, score):
        self.documents += 1
        self.residual_person_documents += bool(score.incomplete_person)
        for kind, counts in score.types.items():
            self.counts[kind].update(counts)
            self.counts["ALL"].update(counts)
        self.outside_gold.update(score.outside_gold)

    def report(self):
        return {
            "documents": self.documents,
            "residual_person_documents": self.residual_person_documents,
            "types": {
                kind: {
                    "exact": values(counts["exact"], counts["predicted"], counts["gold"]),
                    "coverage": {key: counts[key] for key in COVERAGE_KEYS},
                }
                for kind, counts in self.counts.items()
            },
            "outside_gold_chars": {
                key: self.outside_gold[key] for key in ("eligible", "scored_types", "all_types")
            } | {
                "scored_types_rate": (
                    self.outside_gold["scored_types"] / self.outside_gold["eligible"]
                    if self.outside_gold["eligible"] else None
                ),
            },
        }


def summarize(documents, scores):
    total = Aggregate()
    language, domain, language_domain = (defaultdict(Aggregate) for _ in range(3))
    for document, score in zip(documents, scores, strict=True):
        lang, field = document["lang"], document["domain"]
        for aggregate in (total, language[lang], domain[field], language_domain[f"{lang}/{field}"]):
            aggregate.add(score)
    return {
        "all": total.report(),
        "by_language": {key: value.report() for key, value in sorted(language.items())},
        "by_domain": {key: value.report() for key, value in sorted(domain.items())},
        "by_language_domain": {key: value.report() for key, value in sorted(language_domain.items())},
    }


def _interval(measures):
    if not measures:
        return None
    ordered = sorted(measures)

    def percentile(q):
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return [percentile(0.025), percentile(0.975)]


def paired_bootstrap(documents, before, after, *, seed=42, draws=2000):
    """Rééchantillonner les mêmes groupes pour les deux modes, dans chaque langue."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Nombre de tirages invalide")
    grouped = {lang: defaultdict(Counter) for lang in ("fr", "en")}
    for row, left, right in zip(documents, before, after, strict=True):
        support = left.types["PERSON"]["gold"]
        if support != right.types["PERSON"]["gold"]:
            raise ValueError("Les deux mesures doivent avoir le même support PERSON")
        tally = grouped[row["lang"]][row["group"]]
        tally.update(support=support, before=left.incomplete_person, after=right.incomplete_person)

    result = {}
    for lang, groups in grouped.items():
        vectors = [groups[key] for key in sorted(groups)]
        total = sum(vectors, Counter())
        support, initial, final = (total[key] for key in ("support", "before", "after"))
        rng = random.Random(seed)
        absolute_trials, relative_trials = [], []
        if support:
            for _ in range(draws):
                sample = rng.choices(vectors, k=len(vectors))
                sample_support = sum(group["support"] for group in sample)
                sample_before = sum(group["before"] for group in sample)
                sample_after = sum(group["after"] for group in sample)
                if sample_support:
                    absolute_trials.append((sample_before - sample_after) / sample_support)
                if sample_before:
                    relative_trials.append((sample_before - sample_after) / sample_before)
        result[lang] = {
            "groups": len(vectors), "person_mentions": support,
            "incomplete_before": initial, "incomplete_after": final,
            "absolute_gain": (initial - final) / support if support else None,
            "absolute_ci95": _interval(absolute_trials),
            "relative_gain": (initial - final) / initial if initial else None,
            "relative_ci95": _interval(relative_trials) if initial else None,
            "absolute_draws_used": len(absolute_trials), "relative_draws_used": len(relative_trials),
            "small_sample": support < 30 or len(vectors) < 10,
        }
    return result
