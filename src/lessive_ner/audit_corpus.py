"""Contrôler la séparation des partitions sans afficher le texte des documents."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.pilot import annotate, samples

from .alignment import Utf16Offsets
from .corpus import validate_manifest

REPO = Path(__file__).resolve().parents[2]


def rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def normalized(text):
    return unicodedata.normalize("NFC", text).casefold()


def words(text):
    return tuple(re.findall(r"\w+", normalized(text)))


def spans_in_codepoints(row, utf16):
    offsets = Utf16Offsets(row["text"]) if utf16 else None
    for entity in row["entities"]:
        start, end = entity["start"], entity["end"]
        if offsets:
            start, end = offsets.to_codepoint(start), offsets.to_codepoint(end)
        yield start, end, entity["type"]


def project(documents, *, utf16=False):
    """Réduire les documents aux représentations nécessaires à l’audit."""
    texts, shapes, identities, locations = set(), set(), set(), set()
    ids, families, groups = set(), set(), set()
    for row in documents:
        text = row["text"]
        start_of_text = 0
        parts = []
        for start, end, kind in sorted(spans_in_codepoints(row, utf16)):
            parts.extend((text[start_of_text:start], " __" + kind + "__ "))
            start_of_text = end
            if kind in {"PERSON", "ORGANIZATION", "LOCATION"}:
                folded = "".join(
                    char for char in unicodedata.normalize("NFKD", text[start:end])
                    if not unicodedata.combining(char)
                )
                tokens = words(folded)
                if kind == "PERSON":
                    tokens = tuple(sorted(tokens))
                if kind == "LOCATION":
                    locations.add(tokens)
                else:
                    identities.add((kind, tokens))
        parts.append(text[start_of_text:])
        texts.add(words(text))
        shapes.add(words("".join(parts)))
        ids.add(row["id"])
        families.add(row.get("family", row["id"]))
        groups.add(row.get("group", row["id"]))
    return {
        "textes": texts, "gabarits": shapes, "identites": identities, "lieux": locations,
        "identifiants": ids, "familles": families, "groupes": groups,
    }


def fivegrams(tokens):
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def near_matches(left, right):
    """Compter les paires de gabarits dont le Jaccard des suites de cinq mots dépasse 0,8."""
    invert = defaultdict(list)
    sizes = []
    for index, template in enumerate(right):
        shingles = fivegrams(template)
        sizes.append(len(shingles))
        for shingle in shingles:
            invert[shingle].append(index)

    pairs = 0
    for template in left:
        shingles = fivegrams(template)
        candidates = Counter(index for shingle in shingles for index in invert.get(shingle, ()))
        for index, shared in candidates.items():
            total = len(shingles) + sizes[index] - shared
            if 5 * shared > 4 * total:
                pairs += 1
    return pairs


def compare(left, right):
    result = {
        key: len(left[key] & right[key])
        for key in ("textes", "gabarits", "identites", "lieux", "identifiants", "familles", "groupes")
    }
    result["jaccardSuperieurA0,8"] = near_matches(left["gabarits"], right["gabarits"])
    return result


def verified_file(path, digest, label):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Empreinte invalide pour {label}")
    return path


def pilot_documents():
    types = {1: "LOCATION", 2: "PERSON", 3: "MISC", 4: "ORGANIZATION"}
    for index, parts in enumerate(samples()):
        text, spans = annotate(parts)
        yield {
            "id": f"pilote-{index:02d}", "text": text,
            "entities": [{"start": start, "end": end, "type": types[tag]} for start, end, tag in spans],
        }


def audit(corpus, holdout, lessive):
    counts = validate_manifest(corpus / "manifest.json")
    if counts.keys() != {"train", "validation"}:
        raise ValueError("Le manifeste doit déclarer train et validation")
    batches = json.loads((corpus / "manifest.json").read_text())["batches"]
    documents = defaultdict(list)
    for batch in batches:
        documents[batch["partition"]].extend(rows(corpus / batch["path"]))
    current = {partition: project(records) for partition, records in documents.items()}
    duplicates = {
        name: {key: counts[name] - len(projection[key]) for key in ("textes", "gabarits")}
        for name, projection in current.items()
    }

    frozen = json.loads((REPO / "docs/test-independant-v1.json").read_text())
    holdout_path = verified_file(holdout / "documents.jsonl", frozen["sha256"]["documents.jsonl"], "le test gelé")
    critical = frozen["scenariosCritiques"]
    critical_path = verified_file(REPO / critical["path"], critical["sha256"], "les cas critiques")
    reference = json.loads((REPO / "docs/reference.json").read_text())["provenance"]
    lessive_rows = []
    for lang in ("fr", "en"):
        path = verified_file(
            lessive / "corpus" / f"ner-{lang}.jsonl", reference["sha256"][f"corpus{lang.title()}"],
            "le corpus de régression Lessive",
        )
        lessive_rows.extend(rows(path))
    known = {
        "test-independant": project(rows(holdout_path)),
        "cas-critiques": project(rows(critical_path)),
        "guide": project(rows(REPO / "tests/fixtures/annotations/guide.jsonl")),
        "pilote": project(pilot_documents()),
        "lessive-v0.3.0": project(lessive_rows, utf16=True),
    }
    comparisons = {"train/validation": compare(current["train"], current["validation"])}
    for partition, projection in current.items():
        for name, other in known.items():
            comparisons[f"{partition}/{name}"] = compare(projection, other)
    return {
        "doublonsInternes": duplicates,
        "comparaisons": comparisons,
        "succes": all(not any(checks.values()) for checks in (*duplicates.values(), *comparisons.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    parser.add_argument("--lessive", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.corpus, args.holdout, args.lessive)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["succes"] else 1)


if __name__ == "__main__":
    main()
