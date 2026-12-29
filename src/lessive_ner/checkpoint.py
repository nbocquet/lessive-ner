"""Publication atomique des checkpoints locaux de la boucle d’entraînement."""

import json
import os
import shutil
import tempfile
from pathlib import Path


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class Checkpoints:
    def __init__(self, out):
        self.out = out
        self.storage = out / ".checkpoints"
        self.storage.mkdir(exist_ok=True)
        self.index_path = out / "checkpoints.json"
        if self.index_path.exists():
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        else:
            self.index = {"last": None, "best": None}
        self._refresh()

    @property
    def latest(self):
        return self.storage / self.index["last"] if self.index["last"] else None

    def _refresh(self):
        kept = set(self.index.values())
        for label, slot in self.index.items():
            alias = self.out / label
            if slot is not None:
                if Path(slot).name != slot or not slot.startswith("step-") or not (self.storage / slot).is_dir():
                    raise ValueError("Index des checkpoints invalide")
                destination = Path(".checkpoints") / slot
                temporary = alias.with_name(f".{label}-link")
                temporary.unlink(missing_ok=True)
                temporary.symlink_to(destination, target_is_directory=True)
                temporary.replace(alias)
            elif alias.is_symlink():
                alias.unlink()
        for path in self.storage.glob("step-*"):
            if path.name not in kept and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)

    def save(self, step, save_files, *, best):
        slot = Path(tempfile.mkdtemp(prefix=f"step-{step:06d}-", dir=self.storage))
        try:
            save_files(slot)
            index = {"last": slot.name, "best": slot.name if best else self.index["best"]}
            atomic_json(self.index_path, index)
        except Exception:
            shutil.rmtree(slot)
            raise
        self.index = index
        self._refresh()
