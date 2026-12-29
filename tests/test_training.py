import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.lessive_ner.alignment import IGNORE, prepare_windows, token_offsets
from src.lessive_ner.checkpoint import Checkpoints
from src.lessive_ner.metrics import MISC, Metrics, decode_mentions, selection_score
from src.lessive_ner.train import Profile, is_validation_step, read_partitions, update_batches


class SmallTokenizer:
    def __init__(self, offsets):
        self.offsets = offsets

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping, truncation, verbose):
        if add_special_tokens or not return_offsets_mapping or truncation:
            raise AssertionError("Tokens spéciaux ou troncature prématurés")
        return {"input_ids": list(range(10, 10 + len(self.offsets))), "offset_mapping": self.offsets}

    def build_inputs_with_special_tokens(self, tokens):
        return [5, *tokens, 6]


class WindowChecks(unittest.TestCase):
    def test_one_window_owns_each_token_and_whole_mention(self):
        text = "abcdefghijklmn"
        offsets = [(i, i + 1) for i in range(len(text))]
        result = prepare_windows(SmallTokenizer(offsets), text, [(4, 9, 2)], max_length=8, overlap=1)
        self.assertIn((4, 10), [(window.start, window.end) for window in result.windows])
        self.assertEqual(len(set(result.owners[4:9])), 1)
        ownership = [0] * len(text)
        for window in result.windows:
            self.assertLessEqual(len(window.input_ids), 8)
            self.assertEqual((window.labels[0], window.labels[-1]), (IGNORE, IGNORE))
            for index, label in enumerate(window.labels[1:-1], window.start):
                if label != IGNORE:
                    ownership[index] += 1
                    self.assertEqual(label, 2 if 4 <= index < 9 else 0)
        self.assertEqual(ownership, [1] * len(text))

    def test_ambiguous_and_oversize_mentions_are_masked(self):
        tokenizer = SmallTokenizer([(0, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)])
        result = prepare_windows(tokenizer, "abcdefghi", [(1, 3, 2), (3, 8, 1)], max_length=6, overlap=1)
        self.assertEqual(result.exclusions, {"frontiere_ambigue": 1, "mention_trop_longue": 1})
        labels = [label for window in result.windows for label in window.labels if label != IGNORE]
        self.assertEqual(labels, [0])

    def test_combining_mark_and_gold_free_validation(self):
        text = "📥 A\u0308ri  Z."
        offsets = [(0, 1), (1, 3), (4, 6), (6, 9), (9, 10)]
        self.assertEqual(token_offsets(text, offsets), [(0, 1), (2, 4), (4, 6), (8, 9), (9, 10)])
        annotated = prepare_windows(SmallTokenizer(offsets), text, [(2, 6, 2)], max_length=5, overlap=1)
        self.assertEqual(annotated.exclusions, {})
        plain = prepare_windows(SmallTokenizer(offsets), text, [(1, 10, 1)], max_length=5, overlap=1, training=False)
        without_gold = prepare_windows(SmallTokenizer(offsets), text, (), max_length=5, overlap=1, training=False)
        self.assertEqual(plain, without_gold)


class ValidationChecks(unittest.TestCase):
    def test_metrics_and_selection(self):
        text = "Ada Lorn"
        spans = [(0, 3), (4, 8)]
        self.assertEqual(decode_mentions(text, spans, [2, 2]), [(0, 8, "PERSON")])
        exact, partial = Metrics(), Metrics()
        for lang in ("fr", "en"):
            row = {
                "text": text, "lang": lang, "domain": "mail",
                "entities": [{"start": 0, "end": 8, "type": "PERSON"}],
            }
            exact.update(row, spans, [2, 2])
            partial.update(row, spans, [2, MISC])
        baseline = exact.report()
        below = partial.report()
        gates = {"precision_fr_min": 0.97, "precision_fr_drop": 0.01, "recall_en_drop": 0.02}
        self.assertEqual(selection_score(baseline, baseline, gates), [1.0, 1.0])
        self.assertIsNone(selection_score(below, baseline, gates))
        self.assertEqual(below["residual_person_documents"], {"fr": 1, "en": 1})
        self.assertEqual(below["confusions"]["predicted_misc"], 2)

    def test_last_accumulation_group_is_short_and_reproducible(self):
        profile = SimpleNamespace(seed=42, batch_size=2, accumulation=2)
        groups = update_batches(list(range(9)), profile, 0)
        self.assertEqual([len(group) for group in groups], [2, 2, 1])
        self.assertEqual(groups, update_batches(list(range(9)), profile, 0))
        self.assertNotEqual(groups, update_batches(list(range(9)), profile, 1))
        self.assertEqual(sorted(i for group in groups for batch in group for i in batch), list(range(9)))
        self.assertEqual([step for step in (1, 2, 3) if is_validation_step(step, 3)], [2, 3])


class RestartChecks(unittest.TestCase):
    def test_checkpoint_retains_best_and_last_after_failed_save(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            checkpoints = Checkpoints(out)
            checkpoints.save(1, lambda path: (path / "state").write_text("1"), best=True)
            checkpoints.save(2, lambda path: (path / "state").write_text("2"), best=False)

            def fail(path):
                (path / "incomplete").touch()
                raise OSError("interruption simulée")

            with self.assertRaises(OSError):
                checkpoints.save(3, fail, best=True)
            checkpoints = Checkpoints(out)
            self.assertEqual((out / "best" / "state").read_text(), "1")
            self.assertEqual((checkpoints.latest / "state").read_text(), "2")
            checkpoints.save(3, lambda path: (path / "state").write_text("3"), best=True)
            self.assertEqual((out / "best" / "state").read_text(), "3")
            self.assertEqual(len(list((out / ".checkpoints").iterdir())), 1)

    def test_only_train_and_validation_manifest_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"batches": [{"partition": "test-independant", "path": "ne-pas-lire"}]}))
            with self.assertRaisesRegex(ValueError, "uniquement train et validation"):
                read_partitions(manifest)
        profile = Profile.load(Path("configs/m5.json"))
        self.assertEqual((profile.max_length, profile.overlap), (256, 48))
