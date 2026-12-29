import json
import os
import unittest
from pathlib import Path

from scripts.pilot import TAGS


PILOT_DIR = os.environ.get("LESSIVE_NER_PILOT_DIR")


@unittest.skipUnless(PILOT_DIR, "Essai local requis (LESSIVE_NER_PILOT_DIR)")
class OfflinePilotChecks(unittest.TestCase):
    def test_source_tokenizer_and_saved_model(self):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        directory = Path(PILOT_DIR)
        stats = json.loads((directory / "pilot.json").read_text())
        local = dict(local_files_only=True, trust_remote_code=False)
        source_tokenizer = AutoTokenizer.from_pretrained(
            stats["base"], revision=stats["revision"], use_fast=True, **local
        )
        tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, **local)
        self.assertTrue(source_tokenizer.is_fast and tokenizer.is_fast)

        text = "📩 Zoé rejoint Novalpe à Onex."
        inputs = tokenizer(text, return_tensors="pt")
        self.assertEqual(inputs.input_ids.tolist(), [source_tokenizer(text).input_ids])

        model = AutoModelForTokenClassification.from_pretrained(
            directory, use_safetensors=True, **local
        ).to(stats["device"]).eval()
        self.assertEqual(model.config.id2label, dict(enumerate(TAGS)))
        with torch.inference_mode():
            logits = model(**inputs.to(stats["device"])).logits
        self.assertEqual(tuple(logits.shape), (*inputs.input_ids.shape, len(TAGS)))
        self.assertTrue(torch.isfinite(logits).all().item())
