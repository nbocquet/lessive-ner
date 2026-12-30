import json
import unittest

from src.lessive_ner.coverage import MODES, analyze_modes, check_documents
from src.lessive_ner.protection import paired_bootstrap, score_document, summarize


def document(text, surfaces, lang="fr", group="fil"):
    entities = []
    for value, kind in surfaces:
        start = text.index(value)
        entities.append({"start": start, "end": start + len(value), "type": kind})
    return {
        "id": f"{lang}-{group}", "lang": lang, "domain": "mail", "family": group,
        "group": group, "source": "synthetic", "text": text, "entities": entities,
    }


def interval(text, value, kind):
    start = text.index(value)
    return start, start + len(value), kind


class CoverageChecks(unittest.TestCase):
    def test_complete_partial_visible_and_wrong_type_are_distinct(self):
        text = "📨 Ana Lorne, Béa Nor. Cia Vallon."
        row = document(text, [(name, "PERSON") for name in ("Ana Lorne", "Béa Nor", "Cia Vallon")])
        applied = [
            interval(text, "Ana", "PERSON"), interval(text, "Lorne", "ORGANIZATION"),
            interval(text, "Béa", "PERSON"),
        ]
        score = score_document(text, row["entities"], applied)
        report = summarize([row], [score])
        self.assertEqual(report["all"]["types"]["PERSON"]["coverage"], {
            "fully": 1, "partial": 1, "visible": 1, "wrong_type": 1,
        })
        self.assertEqual(report["all"]["types"]["PERSON"]["exact"]["tp"], 0)
        self.assertEqual(report["all"]["residual_person_documents"], 1)
        self.assertEqual(report["by_domain"]["mail"], report["by_language_domain"]["fr/mail"])

    def test_overmask_counts_unique_nonwhite_characters_by_scope(self):
        text = "Ada Lorn 77 lux"
        row = document(text, [("Ada Lorn", "PERSON")])
        score = score_document(text, row["entities"], [
            interval(text, "Ada Lorn 77", "PERSON"),
            interval(text, "77 lux", "PHONE"),
        ])
        result = summarize([row], [score])["all"]
        self.assertEqual(result["outside_gold_chars"], {
            "eligible": 5, "scored_types": 2, "all_types": 5, "scored_types_rate": 0.4,
        })
        self.assertEqual(result["types"]["PERSON"]["coverage"]["fully"], 1)
        self.assertEqual(result["types"]["PERSON"]["exact"]["tp"], 0)
        self.assertIsNone(result["types"]["LOCATION"]["exact"]["recall"])

    def test_adapter_offsets_are_converted_without_echoing_text(self):
        row = document("📩 Zoé Lorn", [("Zoé Lorn", "PERSON")])
        applied = [{"start": 3, "end": 11, "type": "PERSON"}]
        modes = {mode: [applied] for mode in MODES}
        report = analyze_modes([row], modes)
        self.assertEqual(report["modes"]["rules"]["all"]["types"]["PERSON"]["exact"]["tp"], 1)
        self.assertNotIn(row["text"], json.dumps(report, ensure_ascii=False))
        invalid = dict(modes, rules=[[{"start": 1, "end": 11, "type": "PERSON"}]])
        with self.assertRaisesRegex(ValueError, "Intervalle appliqué invalide"):
            analyze_modes([row], invalid)

    def test_duplicate_document_identifiers_fail(self):
        a = document("Premier texte.", [])
        b = document("Deuxième texte.", [])
        with self.assertRaisesRegex(ValueError, "Document 2 : identifiant répété"):
            check_documents([a, b])


class BootstrapChecks(unittest.TestCase):
    def test_pairing_uses_whole_groups_and_fixed_seed(self):
        rows = [document("Ada Lorn", [("Ada Lorn", "PERSON")], group=group) for group in ("a", "a", "b")]
        hit = score_document(rows[0]["text"], rows[0]["entities"], [(0, 8, "PERSON")])
        miss = score_document(rows[0]["text"], rows[0]["entities"], [])
        before, after = [miss, miss, hit], [hit, hit, miss]
        result = paired_bootstrap(rows, before, after, seed=7)
        self.assertEqual(result, paired_bootstrap(rows, before, after, seed=7))
        self.assertEqual(result["fr"]["groups"], 2)
        self.assertEqual(result["fr"]["absolute_gain"], 1 / 3)
        self.assertEqual(result["fr"]["absolute_ci95"], [-1, 1])
        self.assertEqual(result["fr"]["absolute_draws_used"], 2000)
        self.assertIsNone(result["en"]["absolute_gain"])

    def test_reference_without_uncovered_people_has_no_relative_gain(self):
        row = document("Ada Lorn", [("Ada Lorn", "PERSON")])
        hit = score_document(row["text"], row["entities"], [(0, 8, "PERSON")])
        result = paired_bootstrap([row], [hit], [hit], draws=10)["fr"]
        self.assertEqual(result["absolute_ci95"], [0, 0])
        self.assertIsNone(result["relative_gain"])
        self.assertIsNone(result["relative_ci95"])
        self.assertEqual(result["relative_draws_used"], 0)
        self.assertTrue(result["small_sample"])
