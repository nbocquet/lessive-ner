"""Comparer la couverture après masquage dans un checkout local de Lessive."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from .alignment import Utf16Offsets
from .checkpoint import atomic_json
from .corpus import validate_document
from .export import ROOT, sha256
from .protection import paired_bootstrap, score_document, summarize

DRAW_COUNT = 2000
SEED = 42
MODES = ("rules", "reference.model", "reference.combined", "candidate.model", "candidate.combined")
MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx")
COMPARISONS = (
    ("rules", "reference.model"), ("rules", "reference.combined"), ("reference.model", "reference.combined"),
    ("rules", "candidate.model"), ("rules", "candidate.combined"), ("candidate.model", "candidate.combined"),
    ("reference.model", "candidate.model"), ("reference.combined", "candidate.combined"),
)


def read_jsonl(path):
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    rows = []
    for index, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(f"JSONL invalide à la ligne {index}") from None
    return rows, hashlib.sha256(raw).hexdigest()


def load_external(path):
    rows, digest = read_jsonl(path)
    return rows, {"kind": "external", "sha256": digest}


def load_known(lessive, reference):
    rows, fingerprints = [], {}
    for lang in ("fr", "en"):
        samples, digest = read_jsonl(lessive / "corpus" / f"ner-{lang}.jsonl")
        if digest != reference["sha256"][f"corpus{lang.title()}"]:
            raise ValueError("Empreinte du corpus de régression Lessive incorrecte")
        fingerprints[lang] = digest
        for row in samples:
            text = row["text"]
            offsets = Utf16Offsets(text)
            name = row["id"]
            entities = [
                {
                    "start": offsets.to_codepoint(item["start"]),
                    "end": offsets.to_codepoint(item["end"]),
                    "type": item["type"],
                }
                for item in row["entities"]
            ]
            rows.append({
                "id": name, "lang": lang, "domain": "lessive-regression", "family": name,
                "group": name, "source": "synthetic", "text": text, "entities": entities,
            })
    return rows, {"kind": "lessive-regression", "sha256_by_language": fingerprints}


def check_documents(documents):
    if not documents:
        raise ValueError("Le corpus est vide")
    seen = set()
    for number, row in enumerate(documents, 1):
        try:
            validate_document(row)
        except ValueError as error:
            raise ValueError(f"Document {number} : {error}") from None
        if row["id"] in seen:
            raise ValueError(f"Document {number} : identifiant répété")
        seen.add(row["id"])


def verify_lessive(directory, reference):
    git = ["git", "-C", str(directory)]
    revision = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True)
    if revision.returncode or revision.stdout.strip() != reference["lessiveCommit"]:
        raise ValueError(f"Le checkout Lessive doit être au commit {reference['lessiveCommit']}")
    status = subprocess.run(
        git + ["diff", "--quiet", "HEAD", "--", "src", "packs", "package.json", "package-lock.json"],
        capture_output=True,
    )
    if status.returncode:
        raise ValueError("Le moteur, les packs ou les dépendances Lessive diffèrent du checkout épinglé")


def bundle_signature(directory):
    if not all((directory / name).is_file() for name in MODEL_FILES):
        raise ValueError("Bundle q8 local incomplet")
    files = list(MODEL_FILES)
    optional = "special_tokens_map.json"
    if (directory / optional).is_file():
        files.append(optional)
    return {name: sha256(directory / name) for name in files}


def run_adapter(directory, reference, candidate, documents):
    input_rows = [{key: row[key] for key in ("lang", "text")} for row in documents]
    result = subprocess.run(
        ["node", str(ROOT / "scripts/coverage_adapter.mjs"), str(directory), str(reference), str(candidate)],
        input=json.dumps(input_rows, ensure_ascii=False), capture_output=True, text=True, encoding="utf-8",
    )
    if result.returncode:
        diagnostic = next((
            line for line in result.stderr.splitlines() if line.startswith("Échec du harnais Lessive pendant ")
        ), None)
        raise ValueError(diagnostic or "Échec de l’adaptateur Node Lessive")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        raise ValueError("Rapport d’intervalles Node illisible") from None


def analyze_modes(documents, modes):
    if modes.keys() != set(MODES):
        raise ValueError("Modes manquants dans le rapport Node")
    scores = {mode: [] for mode in MODES}
    for number, (row, *predictions) in enumerate(zip(
        documents, *(modes[mode] for mode in MODES), strict=True,
    ), 1):
        offsets = Utf16Offsets(row["text"])
        for mode, spans in zip(MODES, predictions, strict=True):
            try:
                applied = []
                for item in spans:
                    start = offsets.to_codepoint(item["start"])
                    end = offsets.to_codepoint(item["end"])
                    if start >= end or not isinstance(item["type"], str):
                        raise ValueError()
                    applied.append((start, end, item["type"]))
            except (TypeError, KeyError, ValueError):
                raise ValueError(f"Intervalle appliqué invalide, mode {mode}, document {number}") from None
            scores[mode].append(score_document(row["text"], row["entities"], applied))
    return {
        "modes": {mode: summarize(documents, scores[mode]) for mode in MODES},
        "paired_bootstrap": {
            f"{before}->{after}": paired_bootstrap(
                documents, scores[before], scores[after], seed=SEED, draws=DRAW_COUNT,
            )
            for before, after in COMPARISONS
        },
    }


def evaluate(args):
    reference_info = json.loads((ROOT / "docs/reference.json").read_text(encoding="utf-8"))["provenance"]
    verify_lessive(args.lessive, reference_info)
    documents, corpus_info = (
        load_known(args.lessive, reference_info) if args.known_regression else load_external(args.corpus)
    )
    check_documents(documents)
    bundles = {"reference": args.reference, "candidate": args.candidate}
    hashes = {name: bundle_signature(path) for name, path in bundles.items()}
    result = run_adapter(args.lessive, args.reference, args.candidate, documents)
    if result["engine"] != reference_info["lessiveTag"].removeprefix("v"):
        raise ValueError("Version du moteur Lessive inattendue")
    if hashes != {name: bundle_signature(path) for name, path in bundles.items()}:
        raise ValueError("Un bundle a changé pendant l’évaluation")
    return {
        "corpus": {**corpus_info, "documents": len(documents)},
        "lessive": {"commit": reference_info["lessiveCommit"], "version": result["engine"], "node": result["node"]},
        "models_sha256": hashes,
        "policy": {"operation": "mask", "packs": "all", "positions": "unicode_codepoints", "draws": DRAW_COUNT, "seed": SEED},
    } | analyze_modes(documents, result["modes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", type=Path, help="Fichier JSONL normalisé en points de code")
    source.add_argument("--known-regression", action="store_true", help="Corpus publié de Lessive 0.3.0")
    parser.add_argument("--lessive", type=Path, required=True, help="Checkout Lessive v0.3.0 avec ses dépendances")
    parser.add_argument("--reference", type=Path, required=True, help="Dossier q8 du témoin")
    parser.add_argument("--candidate", type=Path, required=True, help="Dossier q8 du candidat")
    parser.add_argument("--out", type=Path, required=True, help="Nouveau rapport JSON agrégé")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Le rapport de sortie existe déjà")
    try:
        report = evaluate(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.out, report)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{report['corpus']['documents']} documents évalués dans cinq modes")


if __name__ == "__main__":
    main()
