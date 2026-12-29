"""Essai de plomberie sur des phrases inventées. Ne pas publier ces poids."""
import argparse
import json
import random
import time
from pathlib import Path

TAGS = ["O", "I-LOC", "I-PER", "I-MISC", "I-ORG"]
BASE = "Jean-Baptiste/camembert-ner"


def samples():
    people = ["Éloïse Farin", "Meier-Luz", "noé velan", "Ali Nouri"]
    orgs = ["Novalpe", "Institut de Valbrise", "Boréal SARL", "École des Aulnes"]
    places = ["Carouge", "Lausanne", "Annemasse", "Onex"]
    for i, person in enumerate(people):
        for j, org in enumerate(orgs):
            loc = places[(i + j) % 4]
            yield [("📩 Merci à ", 0), (person, 2), (" de joindre ", 0),
                   (org, 4), (" à ", 0), (loc, 1), (".", 0)]
            yield [(org, 4), ("\r\nContact : ", 0), (person, 2),
                   ("\nSite de ", 0), (loc, 1)]
    for s in ["Bonjour Madame,", "Merci pour votre retour.", "IT support",
              "Ingénieure systèmes", "Réunion en salle B.", "AVS : à compléter."]:
        yield [(s, 0)]


def annotate(parts):
    text, spans = "", []
    for value, label in parts:
        if label:
            spans.append((len(text), len(text) + len(value), label))
        text += value
    return text, spans


def align(text, spans, offsets):
    result, covered = [], set()
    for a, b in offsets:
        while a < b and text[a].isspace():
            a += 1
        if a == b:
            result.append(-100)
            continue
        hits = [(x, y, t) for x, y, t in spans if x < b and a < y]
        if hits:
            x, y, t = hits[0]
            if len(hits) > 1 or a < x or b > y:
                raise ValueError("Frontière de token ambiguë")
            covered.update(range(a, b))
            result.append(t)
        else:
            result.append(0)
    if any(i not in covered for x, y, _ in spans for i in range(x, y)
           if not text[i].isspace()):
        raise ValueError("Annotation non couverte")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--out", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--revision", default="main")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    rows = [annotate(s) for s in samples()]
    if args.check_data:
        for text, spans in rows:
            align(text, spans, [(i, i+1) for i in range(len(text))])
        print(len(rows), "exemples fictifs vérifiés au niveau caractère")
        return
    if args.steps < 1 or not 1 <= args.batch <= len(rows):
        parser.error("Nombre de pas ou taille de lot invalide")
    if args.out.exists():
        parser.error("Destination existante, choisir un autre --out")
    import torch
    import transformers
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS indisponible. Vérifier PyTorch ou essayer --device cpu.")
    random.seed(42)
    torch.manual_seed(42)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE, revision=args.revision, use_safetensors=True, trust_remote_code=False)
    revision = model.config._commit_hash or args.revision
    tok = AutoTokenizer.from_pretrained(BASE, revision=revision, use_fast=True,
                                        trust_remote_code=False)
    if not tok.is_fast or model.config.id2label != dict(enumerate(TAGS)):
        raise ValueError("Tokenizer ou ordre des classes incompatible")
    model.to(args.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=False)
    losses = []
    start = time.monotonic()
    for step in range(args.steps):
        batch = random.sample(rows, args.batch)
        enc = tok([x for x, _ in batch], padding=True, return_offsets_mapping=True,
                  return_tensors="pt", truncation=False)
        offsets = enc.pop("offset_mapping").tolist()
        if enc["input_ids"].shape[1] > 128:
            raise ValueError("Séquence trop longue pour le pilote")
        labels = [align(x, s, o) for (x, s), o in zip(batch, offsets)]
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = model(**enc.to(args.device)).loss
        if not torch.isfinite(loss).item():
            raise ValueError("Perte non finie")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        print(step + 1, round(losses[-1], 5), flush=True)
    if args.device == "mps":
        torch.mps.synchronize()
    stats = dict(base=BASE, revision=revision, seed=42, batch=args.batch,
                 torch=torch.__version__, transformers=transformers.__version__,
                 device=args.device, loss=losses, seconds=time.monotonic()-start)
    args.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    (args.out / "pilot.json").write_text(json.dumps(stats, indent=2))
    print("Essai terminé", args.out)


if __name__ == "__main__":
    main()
