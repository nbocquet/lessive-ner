import unittest
from scripts.pilot import annotate, align, samples
from scripts.compare import scores


class Checks(unittest.TestCase):
    def test_examples(self):
        rows = [annotate(s) for s in samples()]
        self.assertEqual(len(set(x for x, _ in rows)), 38)
        self.assertEqual(sum(not s for _, s in rows), 6)

    def test_unicode(self):
        text, spans = annotate([("📩 ", 0), ("Zoé", 2)])
        self.assertEqual(spans, [(2, 5, 2)])
        self.assertEqual(len(text[:2].encode("utf-16-le")) // 2, 3)
        self.assertEqual(align(text, spans, [(0,0),(0,1),(1,3),(3,5),(0,0)]),
                         [-100,0,2,2,-100])

    def test_crossing(self):
        with self.assertRaises(ValueError):
            align("Zoé.", [(0,3,2)], [(0,4)])

    def test_truncated(self):
        with self.assertRaises(ValueError):
            align("Zoé", [(0,3,2)], [(0,2)])

    def test_metric(self):
        self.assertEqual(scores(dict(tp=8, fp=0, fn=2)), (10,1,.8,2,0))
