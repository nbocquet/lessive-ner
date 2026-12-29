import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.lessive_ner.alignment import Utf16Offsets
from src.lessive_ner.audit_corpus import compare, near_matches, project, rows
from src.lessive_ner.generate_corpus import SEED, render, write_corpus


class GenerationChecks(unittest.TestCase):
    def test_batch_sizes_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            a, b = path / "a", path / "b"
            self.assertEqual(write_corpus(a, SEED), {"train": 2000, "validation": 300})
            write_corpus(b, SEED)
            for name in ("manifest.json", "train.jsonl", "validation.jsonl", "diversite.json"):
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            with self.assertRaises(FileExistsError):
                write_corpus(a, SEED)

            train, validation = (rows(a / f"{name}.jsonl") for name in ("train", "validation"))
            self.assertEqual(Counter(row["lang"] for row in train), {"fr": 1400, "en": 600})
            self.assertEqual(Counter(row["lang"] for row in validation), {"fr": 210, "en": 90})
            self.assertEqual(Counter(row["domain"] for row in train), {
                "mail": 700, "hr-school": 500, "admin-insurance": 400, "it": 200, "minutes": 200,
            })
            self.assertEqual(sum(not row["entities"] for row in train), 400)
            self.assertEqual(sum(not row["entities"] for row in validation), 60)
            self.assertTrue(all(count == 0 for count in compare(project(train), project(validation)).values()))
            report = json.loads((a / "diversite.json").read_text())
            self.assertEqual(report["seed"], SEED)

    def test_render_annotates_repeats_and_preserves_original_text(self):
        name = "Zoe\u0308 Kervin"
        text, entities, families = render("📥\r\n{person}\u00a0{product} / {person}", {
            "person": name, "product": "Mira Gauge",
        }, {"person": "diacritiques"})
        self.assertEqual(entities, [
            {"start": 3, "end": 14, "type": "PERSON"},
            {"start": 28, "end": 39, "type": "PERSON"},
        ])
        self.assertEqual(families, {"diacritiques": 2})
        utf16 = Utf16Offsets(text)
        self.assertEqual(utf16.to_utf16(entities[0]["start"]), 4)
        for entity in entities:
            self.assertEqual(text[entity["start"]:entity["end"]], name)


class SeparationChecks(unittest.TestCase):
    def test_aliases_and_redacted_duplicates(self):
        a = {"id": "a", "text": "Lina Árc arrivera avant midi.", "entities": [
            {"start": 0, "end": 8, "type": "PERSON"},
        ]}
        b = {"id": "b", "text": "ARC Lina arrivera avant midi.", "entities": [
            {"start": 0, "end": 8, "type": "PERSON"},
        ]}
        result = compare(project([a]), project([b]))
        self.assertEqual((result["textes"], result["gabarits"], result["identites"]), (0, 1, 1))

    def test_jaccard_threshold_is_strict(self):
        tokens = tuple(str(i) for i in range(10))
        self.assertEqual(near_matches([tokens[:9]], [tokens[:8]]), 0)
        self.assertEqual(near_matches([tokens], [tokens[:9]]), 1)
