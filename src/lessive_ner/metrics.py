"""Mesures exactes sur les sorties NER locales."""

from collections import Counter, defaultdict

from scripts.pilot import TAGS

LABEL_BY_TYPE = {"LOCATION": TAGS.index("I-LOC"), "PERSON": TAGS.index("I-PER"),
                 "ORGANIZATION": TAGS.index("I-ORG")}
TYPE_BY_LABEL = {label: kind for kind, label in LABEL_BY_TYPE.items()}
MISC = TAGS.index("I-MISC")


def decode_mentions(text, offsets, labels):
    mentions = []
    current = None
    for (start, end), label in zip(offsets, labels, strict=True):
        if start == end:
            continue
        kind = TYPE_BY_LABEL.get(label)
        if kind is None:
            current = None
            continue
        if current and current[2] == kind and (
            start <= current[1] or text[current[1]:start].isspace()
        ):
            current = (current[0], max(end, current[1]), kind)
            mentions[-1] = current
        else:
            current = (start, end, kind)
            mentions.append(current)
    return mentions


def values(exact, predicted, expected):
    return {
        "tp": exact, "fp": predicted - exact, "fn": expected - exact,
        "precision": exact / predicted if predicted else None,
        "recall": exact / expected if expected else None,
        "f1": 2 * exact / (predicted + expected) if predicted + expected else None,
    }


class Metrics:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.residual_documents = Counter()
        self.confusions = Counter()

    def update(self, row, offsets, labels):
        text = row["text"]
        expected = Counter((e["start"], e["end"], e["type"]) for e in row["entities"])
        inferred = Counter(decode_mentions(text, offsets, labels))
        exact = expected & inferred
        lang, domain = row["lang"], row["domain"]
        for label, measures in (("expected", expected), ("predicted", inferred), ("exact", exact)):
            for (_, _, kind), count in measures.items():
                for group in ("all", f"lang|{lang}", f"domain|{lang}|{domain}"):
                    self.counts[f"{group}|{kind}"][label] += count
                    self.counts[f"{group}|ALL"][label] += count

        covered = {
            index for start, end, kind in inferred if kind == "PERSON" for index in range(start, end)
        }
        if any(
            index not in covered and not text[index].isspace()
            for start, end, kind in expected if kind == "PERSON"
            for index in range(start, end)
        ):
            self.residual_documents[lang] += 1
        for (start, end), label in zip(offsets, labels, strict=True):
            if start < end and label == MISC:
                self.confusions["predicted_misc"] += 1
                if not any(start < right and left < end for left, right, _ in expected):
                    self.confusions["gold_o_predicted_misc"] += 1

    def report(self):
        return {
            "exact": {
                key: values(counts["exact"], counts["predicted"], counts["expected"])
                for key, counts in sorted(self.counts.items())
            },
            "residual_person_documents": {lang: self.residual_documents[lang] for lang in ("fr", "en")},
            "confusions": {key: self.confusions[key] for key in ("predicted_misc", "gold_o_predicted_misc")},
        }


def selection_score(report, baseline, gates):
    exact, reference = report["exact"], baseline["exact"]
    fr = exact["lang|fr|PERSON"]
    fr_ref = reference["lang|fr|PERSON"]
    en = exact["lang|en|PERSON"]
    en_ref = reference["lang|en|PERSON"]
    precision_min = max(gates["precision_fr_min"], (fr_ref["precision"] or 0) - gates["precision_fr_drop"])
    eligible = (
        fr["precision"] is not None
        and fr["precision"] >= precision_min
        and en["recall"] >= en_ref["recall"] - gates["recall_en_drop"]
        and report["residual_person_documents"]["en"] <= baseline["residual_person_documents"]["en"]
    )
    return [fr["recall"], exact["all|ALL"]["f1"]] if eligible else None
