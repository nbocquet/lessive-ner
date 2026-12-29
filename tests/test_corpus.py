import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.lessive_ner.alignment import Utf16Offsets
from src.lessive_ner.corpus import validate_document, validate_manifest


FIXTURES = Path(__file__).parent / "fixtures" / "annotations"
CRITICAL_NAMES = FIXTURES.parent / "critical-names"


def document(identifier="d-01", text="Ada part."):
    return {
        "id": identifier, "lang": "fr", "domain": "mail", "family": "exemple",
        "group": "fil", "source": "synthetic", "text": text, "entities": [],
    }


class Utf16Checks(unittest.TestCase):
    def test_round_trip_preserves_original_boundaries(self):
        text = "📩\r\nMme\u00a0Zoe\u0308 d’Aural. 𝄞"
        offsets = Utf16Offsets(text)
        self.assertEqual(offsets.to_utf16(1), 2)
        for index in range(len(text) + 1):
            with self.subTest(index=index):
                encoded = len(text[:index].encode("utf-16-le")) // 2
                self.assertEqual(offsets.to_utf16(index), encoded)
                self.assertEqual(offsets.to_codepoint(encoded), index)

    def test_invalid_boundaries(self):
        offsets = Utf16Offsets("x📩y")
        for index in (-1, 4, True, 1.0):
            with self.subTest(codepoint=index), self.assertRaises(ValueError):
                offsets.to_utf16(index)
        for index in (-1, 2, 5, True, 1.0):
            with self.subTest(utf16=index), self.assertRaises(ValueError):
                offsets.to_codepoint(index)
        with self.assertRaisesRegex(ValueError, "Substitut"):
            Utf16Offsets("\ud800")
        self.assertEqual(Utf16Offsets("").to_codepoint(0), 0)


class CorpusChecks(unittest.TestCase):
    def test_critical_name_regressions(self):
        self.assertEqual(validate_manifest(CRITICAL_NAMES / "manifest.json"), {"regression": 40})
        lines = (CRITICAL_NAMES / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        people = Counter(row["family"] for row in rows if any(
            entity["type"] == "PERSON" for entity in row["entities"]
        ))
        self.assertEqual(people, {
            "diacritiques": 6, "particules": 6, "traits-union": 5,
            "prenoms-rares": 5, "minuscules": 5, "nom-prenom": 5,
        })
        self.assertEqual(Counter(row["family"] for row in rows if row["family"] not in people), {
            "organisation-prenom": 4, "produit-prenom": 4,
        })

    def test_annotation_guide(self):
        self.assertEqual(validate_manifest(FIXTURES / "manifest.json"), {"guide": 50})
        lines = (FIXTURES / "guide.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        self.assertEqual(Counter(row["lang"] for row in rows), {"fr": 35, "en": 15})
        for row in rows:
            offsets = Utf16Offsets(row["text"])
            for entity in row["entities"]:
                for boundary in (entity["start"], entity["end"]):
                    with self.subTest(id=row["id"], boundary=boundary):
                        self.assertEqual(offsets.to_codepoint(offsets.to_utf16(boundary)), boundary)

    def test_document_schema_and_unicode(self):
        for field in document():
            with self.subTest(missing=field), self.assertRaises(ValueError):
                row = document()
                del row[field]
                validate_document(row)
        for field, value in (("source", "external"), ("lang", "de"), ("id", " x "),
                             ("text", "\udfff"), ("entities", None)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_document(dict(document(), **{field: value}))
        validate_document(document(text="\r\n Aucun nom.\u00a0"))

    def test_annotation_boundaries_and_types(self):
        def span(start, end, kind="PERSON"):
            return {"start": start, "end": end, "type": kind}

        for intervals in ([span(0, 0)], [span(-1, 3)], [span(0, 99)], [span(False, 3)],
                          [span(0, 4)], [span(3, 5)], [span(0, 3, "MISC")],
                          [span(0, 3), span(1, 3)]):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                validate_document(dict(document(text="Ada\u00a0part."), entities=intervals))
        validate_document(dict(document(text="AdaZoé"), entities=[span(3, 6), span(0, 3)]))

    def test_manifest_provenance_and_partition_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            batch = {"path": "first.jsonl", "partition": "train", "provenance": "Inventé"}
            second = dict(batch, path="second.jsonl", partition="validation")
            first_document = document()
            second_document = document(identifier="d-02")
            (root / "first.jsonl").write_text(json.dumps(first_document) + "\n", encoding="utf-8")
            (root / "second.jsonl").write_text(json.dumps(second_document) + "\n", encoding="utf-8")
            for batches, error in (([dict(batch, provenance=" ")], "provenance"),
                                    ([batch, batch], "Identifiant répété"),
                                    ([batch, second], "Texte identique entre partitions")):
                with self.subTest(error=error):
                    manifest.write_text(json.dumps({"batches": batches}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        validate_manifest(manifest)
            second["partition"] = "train"
            manifest.write_text(json.dumps({"batches": [batch, second]}), encoding="utf-8")
            self.assertEqual(validate_manifest(manifest), {"train": 2})

    def test_cli_errors_do_not_echo_document_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"batches": [
                {"path": "bad.jsonl", "partition": "guide", "provenance": "Inventé"},
            ]}), encoding="utf-8")
            invalid = [
                (b'{"text":"marqueur-fictif",', "JSON invalide"),
                (b'{"text":"marqueur-fictif", "text":"autre"}', "Clé JSON répétée"),
                (b'{"text":"marqueur-fictif\xff"}', "Encodage UTF-8 invalide"),
            ]
            for raw, error in invalid:
                with self.subTest(error=error):
                    (root / "bad.jsonl").write_bytes(raw + b"\n")
                    result = subprocess.run(
                        [sys.executable, "-m", "src.lessive_ner.corpus", str(manifest)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(f"Lot 1, ligne 1 : {error}", result.stderr)
                    self.assertNotIn("marqueur-fictif", result.stdout + result.stderr)
