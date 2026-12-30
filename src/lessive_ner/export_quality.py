"""Comparer le FP32 et le q8 sur validation et sur les cas critiques gelés."""

import argparse
import json
from pathlib import Path

from .alignment import prepare_windows
from .export import MODEL_ID, ROOT, TRAINED_MODEL_ID, make_session, sha256
from .metrics import Metrics, decode_mentions
from .train import batches_of, read_partitions


def predictions(np, session, tokenizer, corpus):
    prepared = [
        prepare_windows(tokenizer, row["text"], (), max_length=256, overlap=48, training=False)
        for row in corpus
    ]
    labels = [[0] * len(document.offsets) for document in prepared]
    jobs = [
        (doc, i, window) for doc, document in enumerate(prepared)
        for i, window in enumerate(document.windows)
    ]
    names = {item.name for item in session.get_inputs()}
    for batch in batches_of(jobs, 8):
        width = max(len(job[2].input_ids) for job in batch)
        ids = np.full((len(batch), width), tokenizer.pad_token_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for index, (_, _, window) in enumerate(batch):
            size = len(window.input_ids)
            ids[index, :size] = window.input_ids
            mask[index, :size] = 1
        inputs = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            inputs["token_type_ids"] = np.zeros_like(ids)
        logits, = session.run(["logits"], inputs)
        if not np.isfinite(logits).all():
            raise ValueError("Logits non finis pendant l’évaluation ONNX")
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        predicted = np.where(weights.max(axis=-1) / weights.sum(axis=-1) >= 0.5, logits.argmax(axis=-1), 0)
        for (doc, i, window), result in zip(batch, predicted.tolist(), strict=True):
            for token in range(window.start, window.end):
                if prepared[doc].owners[token] == i:
                    labels[doc][token] = result[prepared[doc].prefix + token - window.start]
    return [(doc.offsets, chosen) for doc, chosen in zip(prepared, labels, strict=True)]


def covered_people(corpus, results):
    covered = set()
    for row, (offsets, labels) in zip(corpus, results, strict=True):
        text = row["text"]
        spans = decode_mentions(text, offsets, labels)
        touched = {index for start, end, _ in spans for index in range(start, end)}
        for mention in row["entities"]:
            if mention["type"] == "PERSON" and all(
                index in touched or text[index].isspace() for index in range(mention["start"], mention["end"])
            ):
                covered.add((row["id"], mention["start"], mention["end"]))
    return covered


def verify_quality(directory, manifest):
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    report = json.loads((directory / "export.json").read_text(encoding="utf-8"))
    if report["model_id"] not in (MODEL_ID, TRAINED_MODEL_ID):
        raise ValueError("Identifiant du modèle exporté inconnu")
    bundle = directory / "models" / report["model_id"]
    models = {"fp32": directory / "fp32/model.onnx", "q8": bundle / "onnx/model_quantized.onnx"}
    for kind, file in models.items():
        if sha256(file) != report[kind]["sha256"]:
            raise ValueError("Empreinte de graphe différente du rapport d’export")
    tokenizer = AutoTokenizer.from_pretrained(bundle, use_fast=True, local_files_only=True)
    corpus, hashes = read_partitions(manifest)
    validation = corpus["validation"]
    freeze = json.loads((ROOT / "docs/test-independant-v1.json").read_text(encoding="utf-8"))
    critical = ROOT / freeze["scenariosCritiques"]["path"]
    if sha256(critical) != freeze["scenariosCritiques"]["sha256"]:
        raise ValueError("Empreinte des cas critiques différente du verrou")
    cases = [json.loads(line) for line in critical.read_text(encoding="utf-8").splitlines()]
    metrics, coverage = {}, {}
    for kind, file in models.items():
        session = make_session(ort, file)
        accumulator = Metrics()
        for row, (offsets, labels) in zip(validation, predictions(np, session, tokenizer, validation), strict=True):
            accumulator.update(row, offsets, labels)
        metrics[kind] = accumulator.report()
        coverage[kind] = covered_people(cases, predictions(np, session, tokenizer, cases))
        del session
    recall = {kind: result["exact"]["lang|fr|PERSON"]["recall"] for kind, result in metrics.items()}
    difference = recall["fp32"] - recall["q8"]
    newly_uncovered = len(coverage["fp32"] - coverage["q8"])
    return {
        "validation_documents": len(validation), "validation_manifest": hashes["manifest_sha256"],
        "critical_sha256": freeze["scenariosCritiques"]["sha256"], "validation": metrics,
        "recall_fr_person_drop": difference, "critical_documents": len(cases),
        "critical_person_covered": {kind: len(mentions) for kind, mentions in coverage.items()},
        "critical_person_newly_uncovered": newly_uncovered,
        "passes_conversion": difference <= 0.01 and newly_uncovered == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report = verify_quality(args.export, args.manifest)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passes_conversion"] else 1)


if __name__ == "__main__":
    main()
