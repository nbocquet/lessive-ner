"""Exporter un CamemBERT Lessive-NER en ONNX FP32 et q8."""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path

from scripts.pilot import BASE, TAGS

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "nbocquet/lessive-ner-e1"
TRAINED_MODEL_ID = "nbocquet/lessive-ner"
OPSET = 18
FP32_TOLERANCE = 1e-4
BUDGET = 125_000_000
MIB = 1024 * 1024
LIMITS = {
    "config.json": MIB,
    "tokenizer.json": 32 * MIB,
    "tokenizer_config.json": MIB,
    "special_tokens_map.json": MIB,
    "onnx/model_quantized.onnx": 512 * MIB,
}
QUANTIZED_OPS = ["MatMul", "Gather"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_classes(config):
    if config.get("id2label") != {str(index): tag for index, tag in enumerate(TAGS)}:
        raise ValueError("Ordre id2label incompatible avec Lessive-NER")
    if config.get("label2id") != {tag: index for index, tag in enumerate(TAGS)}:
        raise ValueError("Table label2id incompatible avec Lessive-NER")


def inspect_bundle(bundle):
    actual = {file.relative_to(bundle).as_posix() for file in bundle.rglob("*") if file.is_file()}
    if actual != LIMITS.keys() or any(file.is_symlink() for file in bundle.rglob("*")):
        raise ValueError("Le dossier importable doit contenir exactement les cinq fichiers attendus")
    sizes = {name: (bundle / name).stat().st_size for name in LIMITS}
    if any(not 0 < size <= LIMITS[name] for name, size in sizes.items()):
        raise ValueError("Un fichier du bundle est vide ou dépasse sa limite")
    if sizes["onnx/model_quantized.onnx"] < 1024 or sum(sizes.values()) > BUDGET:
        raise ValueError("Graphe incomplet ou budget de 125 Mo dépassé")
    validate_classes(json.loads((bundle / "config.json").read_text(encoding="utf-8")))
    return {
        "bytes": sum(sizes.values()),
        "files": {name: {"bytes": size, "sha256": sha256(bundle / name)} for name, size in sizes.items()},
    }


def graph_report(onnx, path):
    model = onnx.load_model(path, load_external_data=False)
    if any(onnx.external_data_helper.uses_external_data(tensor) for tensor in model.graph.initializer):
        raise ValueError("Poids externes interdits dans un bundle Lessive")
    onnx.checker.check_model(model)
    if len(model.graph.output) != 1 or model.graph.output[0].name != "logits":
        raise ValueError("Sortie ONNX logits attendue")
    dimensions = model.graph.output[0].type.tensor_type.shape.dim
    if len(dimensions) != 3 or dimensions[-1].dim_value != len(TAGS):
        raise ValueError("Forme des logits ONNX incompatible")
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "operators": sorted({node.op_type for node in model.graph.node}),
        "opsets": {entry.domain or "ai.onnx": entry.version for entry in model.opset_import},
    }


def make_session(ort, path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def fp32_parity(np, torch, model, tokenizer, session):
    seed = tokenizer(
        "📥 Maëlys Rivelor passe au centre.\r\nThe next message is for Rory Brindlewick.",
        add_special_tokens=False,
    )["input_ids"]
    names = {item.name for item in session.get_inputs()}
    reports = []
    for batch, width in ((1, 5), (2, 31), (1, 128), (2, 256), (1, 512)):
        ids, mask = [], []
        specials = tokenizer.num_special_tokens_to_add(pair=False)
        for row in range(batch):
            active = (width if row == 0 else width // 2) - specials
            tokens = (seed * (active // len(seed) + 1))[:active]
            sequence = tokenizer.build_inputs_with_special_tokens(tokens)
            ids.append(sequence + [tokenizer.pad_token_id] * (width - len(sequence)))
            mask.append([1] * len(sequence) + [0] * (width - len(sequence)))
        inputs = {"input_ids": np.asarray(ids, dtype=np.int64), "attention_mask": np.asarray(mask, dtype=np.int64)}
        if "token_type_ids" in names:
            inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"])
        if names != inputs.keys():
            raise ValueError("Entrées ONNX inattendues")
        with torch.inference_mode():
            expected = model(**{name: torch.from_numpy(value) for name, value in inputs.items()}).logits.numpy()
        actual, = session.run(["logits"], inputs)
        if expected.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError("Logits ONNX non finis ou forme inattendue")
        active = inputs["attention_mask"].astype(bool)
        error = float(np.abs(expected - actual).max())
        classes = int(np.count_nonzero(expected.argmax(-1)[active] != actual.argmax(-1)[active]))
        reports.append({"batch": batch, "tokens": width, "max_abs_error": error, "class_differences": classes})
        if error > FP32_TOLERANCE or classes:
            raise ValueError(f"Parité FP32 hors tolérance pour le lot {batch} × {width}")
    return reports


def best_checkpoint(run, revision):
    contract_path = run / "run.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    index = json.loads((run / "checkpoints.json").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if contract["model"] != BASE or contract["labels"] != TAGS or contract["profile"]["revision"] != revision:
        raise ValueError("La provenance du checkpoint ne correspond pas au modèle source")
    name = index["best"]
    step = metrics["best_step"]
    if type(step) is not int or step < 1 or not name or Path(name).name != name or not name.startswith(f"step-{step:06d}-"):
        raise ValueError("Aucun meilleur checkpoint cohérent dans cet essai")
    checkpoint = run / ".checkpoints" / name
    if not checkpoint.is_dir() or checkpoint.is_symlink() or not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Le meilleur checkpoint doit contenir des poids Safetensors locaux")
    return checkpoint, {
        "sha256": sha256(checkpoint / "model.safetensors"),
        "run_sha256": sha256(contract_path),
        "step": step,
        "seed": contract["profile"]["seed"],
    }


def run_export(out, *, run=None):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.exporters.onnx import main_export
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    revision = json.loads((ROOT / "configs/m5.json").read_text(encoding="utf-8"))["revision"]
    source_weights = Path(hf_hub_download(BASE, "model.safetensors", revision=revision, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revision, use_fast=True, local_files_only=True)
    checkpoint = None
    if run is None:
        model_path, model_id, model_options = BASE, MODEL_ID, {"revision": revision}
    else:
        model_path, checkpoint = best_checkpoint(run, revision)
        model_id, model_options = TRAINED_MODEL_ID, {}
    torch.set_num_threads(4)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "export"
        fp32 = stage / "fp32"
        main_export(
            str(model_path), fp32, task="token-classification",
            opset=OPSET, device="cpu", dtype="fp32", atol=FP32_TOLERANCE,
            local_files_only=True, trust_remote_code=False, **model_options,
        )
        graph = fp32 / "model.onnx"
        fp32_info = graph_report(onnx, graph)
        validate_classes(json.loads((fp32 / "config.json").read_text(encoding="utf-8")))
        model = AutoModelForTokenClassification.from_pretrained(
            model_path, use_safetensors=True, local_files_only=True, trust_remote_code=False, **model_options,
        ).float().eval()
        parity = fp32_parity(np, torch, model, tokenizer, make_session(ort, graph))
        del model
        print("Parité PyTorch / ONNX FP32 vérifiée", flush=True)

        bundle = stage / "models" / model_id
        (bundle / "onnx").mkdir(parents=True)
        for name in LIMITS.keys() - {"onnx/model_quantized.onnx"}:
            shutil.copyfile(fp32 / name, bundle / name)
        q8 = bundle / "onnx/model_quantized.onnx"
        quantize_dynamic(graph, q8, per_channel=True, weight_type=QuantType.QInt8, op_types_to_quantize=QUANTIZED_OPS)
        q8_info = graph_report(onnx, q8)
        bundles = inspect_bundle(bundle)

        bundle_tokenizer = AutoTokenizer.from_pretrained(bundle, use_fast=True, local_files_only=True)
        if tokenizer.get_vocab() != bundle_tokenizer.get_vocab() or tokenizer.all_special_ids != bundle_tokenizer.all_special_ids:
            raise ValueError("Le tokenizer importable change les identifiants de tokens")
        tokenizer_cases = ["À Oslo, Zoë rejoint l’équipe.", "📥\r\nDossier envoyé à Nae\u0308l Tervillon.", "No changes."]
        for text in tokenizer_cases:
            if tokenizer(text, return_offsets_mapping=True) != bundle_tokenizer(text, return_offsets_mapping=True):
                raise ValueError("Le tokenizer importable change une segmentation")
        make_session(ort, q8)
        report = {
            "source": BASE, "revision": revision, "source_safetensors_sha256": sha256(source_weights),
            "model_id": model_id, "fp32": fp32_info, "q8": q8_info, "fp32_parity": parity,
            "quantization": {"ops": QUANTIZED_OPS, "weights": "QInt8", "per_channel": True},
            "bundle": bundles, "tokenizer_vocab_ids": len(tokenizer.get_vocab()),
            "versions": {
                package: importlib.metadata.version(package)
                for package in ("torch", "transformers", "optimum-onnx", "onnx", "onnxruntime")
            },
        }
        if checkpoint is not None:
            if best_checkpoint(run, revision) != (model_path, checkpoint):
                raise ValueError("Le meilleur checkpoint a changé pendant l’export")
            report["checkpoint"] = checkpoint
        (stage / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        write_attribution(stage, report)
        stage.rename(out)
    print(f"Bundle q8 vérifié · {bundles['bytes']} octets", flush=True)


def write_attribution(directory, report):
    shutil.copyfile(ROOT / "NOTICE", directory / "NOTICE")
    shutil.copyfile(ROOT / "LICENSE", directory / "LICENSE")
    checkpoint = report.get("checkpoint")
    variant = "Candidat Lessive-NER" if checkpoint else "Témoin E1 de Lessive-NER"
    training = (
        f"Entraînement Lessive-NER, graine {checkpoint['seed']}, mise à jour {checkpoint['step']}."
        if checkpoint else "Export sans entraînement supplémentaire."
    )
    (directory / "MODELE.md").write_text(
        f"# {variant}\n\n"
        f"Modèle source {report['source']} à la révision `{report['revision']}`. {training} "
        "Usage local pour évaluation. Les classes exploitées par Lessive couvrent "
        "les personnes, les organisations et les lieux. Une relecture du résultat reste nécessaire.\n\n"
        f"Importer le dossier `models/{report['model_id']}/`. Le graphe FP32 et le rapport "
        "des empreintes sont à côté du dossier importable. Les attributions figurent dans `NOTICE`.\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Nouveau dossier, de préférence sous runs/")
    parser.add_argument("--run", type=Path, help="Essai Lessive-NER dont exporter le meilleur checkpoint")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Le dossier de sortie existe déjà")
    try:
        run_export(args.out, run=args.run)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
