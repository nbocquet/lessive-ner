import json
import tempfile
import unittest
from pathlib import Path

from scripts.pilot import TAGS
from src.lessive_ner.export import LIMITS, inspect_bundle, validate_classes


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
