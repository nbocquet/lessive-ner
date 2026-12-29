"""Comparer deux rapports bruts Lessive (aucun texte affiché)."""
import json
import sys
from pathlib import Path


def scores(row):
    t, f, n = (row[k] for k in ("tp", "fp", "fn"))
    if t + n == 0:
        raise ValueError("Support nul")
    return t + n, t / max(t + f, 1), t / (t + n), n, f


def compare(a, b):
    print("lang type          support   P ref→test    R ref→test   FN     FP")
    for lang in ("fr", "en"):
        for tag in ("PERSON", "ORGANIZATION", "LOCATION", "ALL"):
            key = f"combined|{lang}|{tag}|exact"
            s, p, r, n, f = scores(a[key])
            ss, pp, rr, nn, ff = scores(b[key])
            if s != ss:
                raise ValueError(f"Corpus différents pour {key}")
            print(f"{lang}   {tag:<13} {s:3}   {p:5.1%}→{pp:5.1%}   "
                  f"{r:5.1%}→{rr:5.1%}   {n}→{nn}   {f}→{ff}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("python scripts/compare.py reference.json candidat.json")
    compare(*(json.loads(Path(p).read_text())["counts"] for p in sys.argv[1:]))
