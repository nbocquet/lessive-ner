"""Vérifier les fichiers stockés dans les arbres Git soumis à la CI."""

import argparse
import os
import subprocess
from pathlib import PurePosixPath


MAX_BYTES = 5 * 1024 * 1024
LOCAL_DIRECTORIES = {"data", "models", "runs"}
WEIGHT_SUFFIXES = {
    ".bin", ".ckpt", ".gguf", ".h5", ".keras", ".onnx", ".onnx_data",
    ".pt", ".pth", ".safetensors", ".tflite",
}


def git(*args):
    return subprocess.check_output(["git", *args])


def trees_to_check(base):
    if base and base.strip("0") and subprocess.run(
        ["git", "cat-file", "-e", f"{base}^{{commit}}"], stderr=subprocess.DEVNULL
    ).returncode == 0:
        revision = f"{base}..HEAD"
    else:
        revision = "HEAD"
    trees = git("log", "--format=%T", revision).decode("ascii").splitlines()
    head = git("rev-parse", "HEAD^{tree}").decode("ascii").strip()
    return dict.fromkeys([head, *trees])


def violations(tree):
    for entry in git("ls-tree", "-rlz", tree).split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        _, kind, _, size = metadata.split()
        path = PurePosixPath(os.fsdecode(raw_path))
        if path.parts[0] in LOCAL_DIRECTORIES:
            yield path, "dossier réservé aux fichiers locaux"
        elif path.suffix.lower() in WEIGHT_SUFFIXES:
            yield path, "format de poids de modèle"
        elif kind == b"blob" and int(size) > MAX_BYTES:
            yield path, f"{int(size)} octets, limite de {MAX_BYTES} octets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", help="Empreinte du commit de base")
    args = parser.parse_args()
    errors = set()
    for tree in trees_to_check(args.base):
        errors.update(violations(tree))
    for path, reason in sorted(errors):
        print(f"Fichier refusé {ascii(str(path))} ({reason})")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
