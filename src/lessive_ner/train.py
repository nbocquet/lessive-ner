"""Affiner CamemBERT sur les partitions locales train et validation."""

import argparse
import fcntl
import hashlib
import json
import math
import platform
import random
import re
import resource
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.pilot import BASE, TAGS

from .alignment import IGNORE, prepare_windows
from .checkpoint import Checkpoints, atomic_json
from .corpus import validate_manifest
from .metrics import LABEL_BY_TYPE, Metrics, selection_score

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Profile:
    revision: str
    device: str
    seed: int
    max_length: int
    overlap: int
    batch_size: int
    accumulation: int
    learning_rate: float
    warmup_fraction: float
    weight_decay: float
    max_grad_norm: float
    epochs: int
    patience: int
    threshold: float
    gates: dict

    @classmethod
    def load(cls, path):
        profile = cls(**json.loads(path.read_text(encoding="utf-8")))
        if not isinstance(profile.revision, str) or not re.fullmatch(r"[a-f0-9]{40}", profile.revision):
            raise ValueError("Le profil doit épingler une révision complète du modèle source")
        if profile.device not in ("mps", "cpu"):
            raise ValueError("Périphérique invalide")
        positive = (profile.max_length, profile.batch_size, profile.accumulation, profile.epochs, profile.patience)
        if any(type(number) is not int or number < 1 for number in positive):
            raise ValueError("Les tailles, époques et patience doivent être des entiers positifs")
        if type(profile.seed) is not int or not 0 <= profile.seed < 2**32:
            raise ValueError("Graine hors limites")
        if type(profile.overlap) is not int or not 0 <= profile.overlap < profile.max_length:
            raise ValueError("Recouvrement invalide")
        if not (math.isfinite(profile.learning_rate) and profile.learning_rate > 0
                and math.isfinite(profile.max_grad_norm) and profile.max_grad_norm > 0
                and math.isfinite(profile.weight_decay) and profile.weight_decay >= 0):
            raise ValueError("Paramètres d’optimisation invalides")
        if not isinstance(profile.gates, dict) or profile.gates.keys() != {
            "precision_fr_min", "precision_fr_drop", "recall_en_drop",
        }:
            raise ValueError("Seuils de sélection manquants")
        ratios = (profile.warmup_fraction, profile.threshold, *profile.gates.values())
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in ratios):
            raise ValueError("Seuils et fraction de chauffe hors limites")
        return profile


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_partitions(path):
    raw = path.read_bytes()
    batches = json.loads(raw)["batches"]
    if {batch["partition"] for batch in batches} != {"train", "validation"}:
        raise ValueError("Le manifeste doit contenir uniquement train et validation")
    frozen = json.loads((ROOT / "docs/test-independant-v1.json").read_text())
    protected = {frozen["sha256"]["documents.jsonl"], frozen["scenariosCritiques"]["sha256"]}
    protected.add(digest((ROOT / "tests/fixtures/annotations/guide.jsonl").read_bytes()))
    reference = json.loads((ROOT / "docs/reference.json").read_text())["provenance"]["sha256"]
    protected.update(reference[key] for key in ("corpusFr", "corpusEn"))
    data = {"train": [], "validation": []}
    fingerprints = []
    for batch in batches:
        relative = Path(batch["path"])
        if relative.is_absolute():
            raise ValueError("Chemin de lot absolu")
        payload = (path.parent / relative).read_bytes()
        sha256 = digest(payload)
        if sha256 in protected:
            raise ValueError("Un corpus réservé aux régressions ou au test ne peut pas être utilisé")
        fingerprints.append({"partition": batch["partition"], "path": str(relative), "sha256": sha256})
        data[batch["partition"]].extend(json.loads(line) for line in payload.decode("utf-8").split("\n") if line)
    validate_manifest(path)
    if path.read_bytes() != raw or any(
        digest((path.parent / entry["path"]).read_bytes()) != entry["sha256"] for entry in fingerprints
    ):
        raise ValueError("Le manifeste ou un lot a changé pendant sa lecture")
    if not data["train"]:
        raise ValueError("La partition d’apprentissage est vide")
    support = {
        row["lang"] for row in data["validation"] if any(e["type"] == "PERSON" for e in row["entities"])
    }
    if support != {"fr", "en"}:
        raise ValueError("La validation doit annoter des personnes en français et en anglais")
    for field in ("family", "group"):
        a = {row[field] for row in data["train"]}
        b = {row[field] for row in data["validation"]}
        if a & b:
            raise ValueError("Famille ou groupe réutilisé entre les partitions")
    return data, {"manifest_sha256": digest(raw), "batches": fingerprints}


def initialize_seed(torch, np, profile):
    random.seed(profile.seed)
    np.random.seed(profile.seed)
    torch.manual_seed(profile.seed)
    if profile.device == "mps":
        torch.mps.manual_seed(profile.seed)


def capture_rng(torch, np, device):
    engine, words, index, gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (engine, words.tolist(), index, gauss, cached),
        "torch": torch.get_rng_state(),
        "mps": torch.mps.get_rng_state() if device == "mps" else None,
    }


def restore_rng(torch, np, device, state):
    random.setstate(state["python"])
    engine, words, index, gauss, cached = state["numpy"]
    np.random.set_state((engine, np.array(words, dtype=np.uint32), index, gauss, cached))
    torch.set_rng_state(state["torch"])
    if device == "mps":
        torch.mps.set_rng_state(state["mps"])


def batches_of(sequence, size):
    for start in range(0, len(sequence), size):
        yield sequence[start:start + size]


def update_batches(windows, profile, epoch):
    order = list(range(len(windows)))
    random.Random(profile.seed + epoch).shuffle(order)
    microbatches = list(batches_of(order, profile.batch_size))
    return list(batches_of(microbatches, profile.accumulation))


def is_validation_step(step_in_epoch, updates_per_epoch):
    return step_in_epoch in (math.ceil(updates_per_epoch / 2), updates_per_epoch)


def prepare_data(tokenizer, partitions, profile):
    specials = tokenizer.num_special_tokens_to_add(pair=False)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer rapide avec padding requis")
    if profile.max_length > tokenizer.model_max_length or profile.overlap >= profile.max_length - specials:
        raise ValueError("Longueur ou recouvrement incompatible avec le tokenizer")
    train, validation = [], []
    exclusions = {}
    for row in partitions["train"]:
        spans = [
            (entity["start"], entity["end"], LABEL_BY_TYPE[entity["type"]]) for entity in row["entities"]
        ]
        prepared = prepare_windows(
            tokenizer, row["text"], spans, max_length=profile.max_length, overlap=profile.overlap,
        )
        for reason, count in prepared.exclusions.items():
            exclusions[reason] = exclusions.get(reason, 0) + count
        active = [window for window in prepared.windows if any(label != IGNORE for label in window.labels)]
        if not active:
            exclusions["document_sans_supervision"] = exclusions.get("document_sans_supervision", 0) + 1
        train.extend(active)
    for row in partitions["validation"]:
        prepared = prepare_windows(
            tokenizer, row["text"], (), max_length=profile.max_length, overlap=profile.overlap, training=False,
        )
        validation.append((row, prepared))
    if not train:
        raise ValueError("Aucune fenêtre d’apprentissage supervisée")
    return train, validation, exclusions


def padded(torch, windows, pad, device, *, training):
    width = max(len(window.input_ids) for window in windows)
    ids, mask, labels = [], [], []
    for window in windows:
        size = len(window.input_ids)
        ids.append(window.input_ids + [pad] * (width - size))
        mask.append([1] * size + [0] * (width - size))
        if training:
            labels.append(window.labels + [IGNORE] * (width - size))
    result = {"input_ids": ids, "attention_mask": mask}
    if training:
        result["labels"] = labels
    return {name: torch.tensor(value, dtype=torch.long).to(device) for name, value in result.items()}


def evaluate(torch, model, validation, pad, profile):
    model.eval()
    labels = [[0] * len(windows.offsets) for _, windows in validation]
    jobs = [
        (doc, i, window) for doc, (_, prepared) in enumerate(validation)
        for i, window in enumerate(prepared.windows)
    ]
    with torch.inference_mode():
        for batch in batches_of(jobs, profile.batch_size):
            inputs = padded(torch, [job[2] for job in batch], pad, profile.device, training=False)
            probabilities, choices = model(**inputs).logits.softmax(dim=-1).max(dim=-1)
            passed = torch.where(probabilities >= profile.threshold, choices, 0).cpu().tolist()
            for (doc, i, window), predicted in zip(batch, passed, strict=True):
                prepared = validation[doc][1]
                for index in range(window.start, window.end):
                    if prepared.owners[index] == i:
                        labels[doc][index] = predicted[prepared.prefix + index - window.start]
    metrics = Metrics()
    for (row, prepared), predictions in zip(validation, labels, strict=True):
        metrics.update(row, prepared.offsets, predictions)
    return metrics.report()


def optimizer_update(torch, model, optimizer, scheduler, windows, group, pad, profile):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for indices in group:
        inputs = padded(torch, [windows[i] for i in indices], pad, profile.device, training=True)
        loss = model(**inputs).loss
        if not torch.isfinite(loss).item():
            raise ValueError("Perte non finie")
        mean_loss = loss / len(group)
        mean_loss.backward()
        total += mean_loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), profile.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return total


def rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def checkpoint_state(torch, np, state, model, tokenizer, optimizer, scheduler, checkpoints, profile, *, best):
    state["rng"] = capture_rng(torch, np, profile.device)
    state["max_rss_bytes"] = max(state["max_rss_bytes"], rss_bytes())

    def write(slot):
        model.save_pretrained(slot, safe_serialization=True)
        tokenizer.save_pretrained(slot)
        torch.save(
            {"training": state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
            slot / "training.pt",
        )

    checkpoints.save(state["step"], write, best=best)
    count = len(state["timed_updates_seconds"])
    benchmark = sum(state["timed_updates_seconds"]) / count if count else None
    atomic_json(checkpoints.out / "metrics.json", {
        key: value for key, value in state.items() if key != "rng"
    } | {"mean_timed_update_seconds": benchmark})


def apply_validation(torch, model, validation, tokenizer, state, profile):
    report = evaluate(torch, model, validation, tokenizer.pad_token_id, profile)
    score = selection_score(report, state["baseline"], profile.gates)
    best = score is not None and (state["best_score"] is None or score > state["best_score"])
    if best:
        state["best_score"] = score
        state["best_step"] = state["step"]
        state["without_gain"] = 0
    else:
        state["without_gain"] += 1
    state["validations"].append({"step": state["step"], "eligible": score is not None, "metrics": report})
    print(f"Validation {state['step']} · admissible {score is not None}", flush=True)
    return best


def train_locked(args, profile, data, hashes, stop):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    if profile.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS indisponible")
    code = [*sorted(Path(__file__).parent.glob("*.py")), ROOT / "scripts/pilot.py"]
    contract = {
        "profile": asdict(profile), "data": hashes, "model": BASE, "labels": TAGS,
        "code_sha256": {path.name: digest(path.read_bytes()) for path in code},
        "versions": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "numpy": np.__version__, "platform": platform.platform(),
        },
    }
    lock = args.out / "run.json"
    if args.resume:
        if not lock.is_file() or contract != json.loads(lock.read_text(encoding="utf-8")):
            raise ValueError("Reprise refusée : les données, le profil, le code ou l’environnement diffèrent")
    else:
        atomic_json(lock, contract)

    checkpoints = Checkpoints(args.out)
    latest = checkpoints.latest
    source = latest if latest else BASE
    load_options = {"local_files_only": bool(latest), "trust_remote_code": False}
    if latest is None:
        load_options["revision"] = profile.revision

    initialize_seed(torch, np, profile)
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **load_options)
    model = AutoModelForTokenClassification.from_pretrained(source, use_safetensors=True, **load_options)
    if model.config.id2label != dict(enumerate(TAGS)):
        raise ValueError("Ordre des cinq classes incompatible")
    if latest is None and model.config._commit_hash != profile.revision:
        raise ValueError("Révision du modèle source inattendue")
    model.float().to(profile.device)

    windows, validation, exclusions = prepare_data(tokenizer, data, profile)
    updates_per_epoch = len(update_batches(windows, profile, 0))
    total_updates = updates_per_epoch * profile.epochs
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=profile.learning_rate, weight_decay=profile.weight_decay, foreach=False,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(total_updates * profile.warmup_fraction),
        num_training_steps=total_updates,
    )
    if latest:
        saved = torch.load(latest / "training.pt", map_location="cpu", weights_only=True)
        state = saved["training"]
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        restore_rng(torch, np, profile.device, state["rng"])
    else:
        baseline = evaluate(torch, model, validation, tokenizer.pad_token_id, profile)
        state = {
            "step": 0, "best_step": None, "best_score": None, "without_gain": 0,
            "baseline": baseline, "exclusions": exclusions, "windows": len(windows),
            "updates_per_epoch": updates_per_epoch, "planned_updates": total_updates,
            "updates": [], "validations": [], "timed_updates_seconds": [],
            "max_rss_bytes": 0, "max_mps_driver_bytes": 0,
        }
        print(f"Témoin évalué · {len(windows)} fenêtres · {total_updates} mises à jour prévues", flush=True)

    def save(*, best=False):
        checkpoint_state(torch, np, state, model, tokenizer, optimizer, scheduler, checkpoints, profile, best=best)

    def paused():
        return stop.is_set() or (args.stop_after is not None and state["step"] >= args.stop_after)

    current_epoch = None
    last_saved_step = state["step"] if latest else None
    while state["step"] < total_updates and state["without_gain"] < profile.patience:
        if paused():
            if state["step"] != last_saved_step:
                save()
            print(f"Pause à la mise à jour {state['step']}", flush=True)
            return
        epoch, step_in_epoch = divmod(state["step"], updates_per_epoch)
        if epoch != current_epoch:
            order = update_batches(windows, profile, epoch)
            current_epoch = epoch
        group = order[step_in_epoch]
        state["step"] += 1
        benchmark = 11 <= state["step"] <= 60
        if benchmark and profile.device == "mps":
            torch.mps.synchronize()
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        loss = optimizer_update(torch, model, optimizer, scheduler, windows, group, tokenizer.pad_token_id, profile)
        if benchmark:
            if profile.device == "mps":
                torch.mps.synchronize()
            state["timed_updates_seconds"].append(time.monotonic() - started)
        if profile.device == "mps":
            state["max_mps_driver_bytes"] = max(state["max_mps_driver_bytes"], torch.mps.driver_allocated_memory())
        state["updates"].append({"step": state["step"], "loss": loss, "lr": lr, "microbatches": len(group)})
        print(f"Mise à jour {state['step']}/{total_updates} · perte {loss:.5f}", flush=True)
        validation_due = is_validation_step(step_in_epoch + 1, updates_per_epoch)
        best = apply_validation(torch, model, validation, tokenizer, state, profile) if validation_due else False
        if validation_due or paused():
            save(best=best)
            last_saved_step = state["step"]
    print(f"Entraînement terminé · mise à jour {state['step']} · meilleur {state['best_step']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=ROOT / "configs/m5.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Pauser après ce numéro de mise à jour")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after doit être positif")
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        profile = Profile.load(args.profile)
        data, hashes = read_partitions(args.manifest)
        if not args.resume:
            args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / ".training.lock").open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train_locked(args, profile, data, hashes, stop)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
