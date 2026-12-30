import json
import tempfile
import unittest
from pathlib import Path

from scripts.pilot import BASE, TAGS
from src.lessive_ner.export import LIMITS, best_checkpoint, inspect_bundle, sha256, validate_classes


class ExportChecks(unittest.TestCase):
    def config(self):
        return {
            "id2label": {str(index): tag for index, tag in enumerate(TAGS)},
            "label2id": {tag: index for index, tag in enumerate(TAGS)},
        }

    def test_exact_label_tables(self):
        config = self.config()
        validate_classes(config)
        config["id2label"]["3"], config["id2label"]["4"] = config["id2label"]["4"], config["id2label"]["3"]
        with self.assertRaisesRegex(ValueError, "id2label"):
            validate_classes(config)
        config = self.config()
        del config["label2id"]["I-MISC"]
        with self.assertRaisesRegex(ValueError, "label2id"):
            validate_classes(config)

    def test_bundle_layout_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "onnx").mkdir()
            (bundle / "config.json").write_text(json.dumps(self.config()))
            (bundle / "onnx/model_quantized.onnx").write_bytes(b"synthetic" * 150)
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                (bundle / name).write_text("{}")
            report = inspect_bundle(bundle)
            self.assertEqual(report["files"].keys(), LIMITS.keys())
            self.assertEqual(report["bytes"], sum(file["bytes"] for file in report["files"].values()))
            self.assertTrue(all(len(item["sha256"]) == 64 for item in report["files"].values()))
            extra = bundle / "onnx/model.onnx"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "cinq fichiers"):
                inspect_bundle(bundle)
            extra.unlink()
            file = bundle / "special_tokens_map.json"
            with file.open("wb") as stream:
                stream.truncate(LIMITS[file.name] + 1)
            with self.assertRaisesRegex(ValueError, "dépasse"):
                inspect_bundle(bundle)

    def test_best_checkpoint_requires_matching_revision_and_step(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            slot = "step-000063-fixture"
            checkpoint = run / ".checkpoints" / slot
            checkpoint.mkdir(parents=True)
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"synthetic")
            contract = {"model": BASE, "labels": TAGS, "profile": {"revision": "a" * 40, "seed": 42}}
            (run / "run.json").write_text(json.dumps(contract))
            (run / "metrics.json").write_text(json.dumps({"best_step": 63}))
            (run / "checkpoints.json").write_text(json.dumps({"best": slot}))
            path, provenance = best_checkpoint(run, "a" * 40)
            self.assertEqual(path, checkpoint)
            self.assertEqual(provenance["seed"], 42)
            self.assertEqual(provenance["step"], 63)
            self.assertEqual(provenance["sha256"], sha256(weights))
            with self.assertRaisesRegex(ValueError, "provenance"):
                best_checkpoint(run, "b" * 40)
            (run / "metrics.json").write_text(json.dumps({"best_step": 64}))
            with self.assertRaisesRegex(ValueError, "checkpoint cohérent"):
                best_checkpoint(run, "a" * 40)
