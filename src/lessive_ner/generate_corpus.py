"""Générer les partitions synthétiques d’apprentissage et de validation."""

import argparse
import hashlib
import itertools
import json
import random
import re
import tempfile
from collections import Counter
from pathlib import Path

from .corpus import validate_document, validate_manifest
from .scenarios import TRAIN, TRAIN_DETAILS, VALIDATION, VALIDATION_DETAILS

SEED = 42005
DOMAINS = ("mail", "hr-school", "admin-insurance", "it", "minutes")
QUOTAS = {
    "train": {"fr": (490, 350, 280, 140, 140), "en": (210, 150, 120, 60, 60)},
    "validation": {"fr": (74, 52, 42, 21, 21), "en": (31, 23, 18, 9, 9)},
}
STEMS = {
    "train": "Arvess Calprom Drapal Evorc Fauvern Gavrelm Hircad Isprev Javorth Kavelpr Lumant Ongrev Praldom Quarthel Tervasc Umveld Vargond Zepvrel".split(),
    "validation": "Bremarl Cintrev Drosnal Ermanth Flavret Goulven Hespard Jarnel Lorvain Morseld Nespraz Orsent Pluvorn Stirvald Thamrel Vrecourt Ydravel Zelmora".split(),
}
DIACRITIC_STEMS = {
    "train": "Bäsk Cörv Dähl Efrün Fänt Glüv Hölm Jämp Käss Lüv Mörs Nüss Örv Präl Tämm Wülf".split(),
    "validation": "Åsk Brün Dörm Flöck Gäns Hürn Kähr Lörg Märr Nöhv Pürl Rünt Stöl Väm Wörz Zöck".split(),
}
GIVEN = {
    "fr": "Abel Adèle Aliénor Amédée Clémence Colas Colin Cyrielle Enora Estève Eulalie Flavie Gervaise Gildas Hermine Ilona Lysandre Malo Mélusine Nathanaël Ophélie Rémi Rosine Tilio Tiphaine Victorine Zéphyr".split(),
    "en": "Ainsley Alton Beatrix Blythe Callum Cerys Clifton Darla Elodie Emmett Finbar Harlan Hazel Imani Isla Kenna Lachlan Leonie Marlo Merle Orla Quinn Ridley Soren Sybil Talia Willa".split(),
}
RARE = {
    "fr": "Ambrelle Bérival Cévrine Dorélyne Edrial Florivane Galianne Hélodric Inével Jovaline Loréval Marnélie Néoliane Ornival Roudélis Sylirène Tavarine Ulnévia Vioral Ysévane".split(),
    "en": "Adrelle Berwan Cerwynna Dovelyn Elaric Feravyn Glenara Halwin Iverelle Jarlen Kieravon Linvera Mavricke Nylora Orwena Pryven Rivanel Sorvane Tyrellis Vaylen".split(),
}
NAME_STYLES = ("courant", "courant", "diacritiques", "courant", "particules",
               "composes", "diacritiques", "prenoms-rares", "minuscules", "nom-prenom")
PARTICLES = ("de", "de la", "du", "van", "van den", "von")
MIDDLES = "a al ar e el er i il ir o ol or u ul ur".split()
ENDINGS = "ac and ard as at atre az ean eau el ent er es et ic id ien il in is it ol on ot ou our".split()
RIVERS = {
    "train": {"fr": "Rif d’Obrèze", "en": "Fawnseam"},
    "validation": {"fr": "Ru de Clèvegrise", "en": "Marlfeather"},
}
FIELD = re.compile(r"\{([a-z]+)\}")
TYPE_BY_FIELD = {
    "person": "PERSON", "other": "PERSON", "org": "ORGANIZATION",
    "place": "LOCATION", "river": "LOCATION",
}
PROVENANCE = "Scénarios et lexiques inventés pour le ticket 05, attribués aux partitions avant génération."


def compound(index, stems):
    remainder, end = divmod(index, len(ENDINGS))
    stem, middle = divmod(remainder, len(MIDDLES))
    return stems[stem % len(stems)] + MIDDLES[middle] + ENDINGS[end]


def person_name(partition, lang, index, style):
    normal = GIVEN[lang]
    given = RARE[lang] if style == "prenoms-rares" else normal
    first = given[index % len(given)]
    stems = DIACRITIC_STEMS[partition] if style == "diacritiques" else STEMS[partition]
    last = compound(index, stems)
    if style == "particules":
        last = f"{PARTICLES[index % len(PARTICLES)]} {last}"
    if style == "composes":
        if index % 2:
            first += "-" + normal[(index + 7) % len(normal)]
        else:
            last += "-" + compound(index + 211, stems)
    if style == "nom-prenom":
        return f"{last.upper()} {first}"
    name = f"{first} {last}"
    return name.lower() if style == "minuscules" else name


def values_for_row(partition, lang, serial):
    location = compound(serial + 913, STEMS[partition])
    org_name = compound(serial + 1747, STEMS[partition])
    given = GIVEN[lang][serial % len(GIVEN[lang])]
    if serial % 3 == 0:
        org_name = given + " " + org_name
    style = NAME_STYLES[serial % len(NAME_STYLES)]
    other_style = NAME_STYLES[(serial + 3) % len(NAME_STYLES)]
    location = f"Cluse-{location}" if lang == "fr" else f"{location} Cross"
    org = f"Atelier {org_name}" if lang == "fr" else f"{org_name} Cooperative"
    river = RIVERS[partition][lang]
    values = {
        "person": person_name(partition, lang, 2 * serial, style),
        "other": person_name(partition, lang, 2 * serial + 1, other_style),
        "org": org,
        "place": location,
        "river": river,
        "room": river,
        "product": f"{given} {compound(serial + 3321, STEMS[partition])}",
    }
    return values, {"person": style, "other": other_style}


def render(template, values, styles):
    """Calculer les bornes pendant l’insertion. Chaque occurrence reçoit sa mention."""
    text, entities, previous = "", [], 0
    families = Counter()
    for match in FIELD.finditer(template):
        field = match[1]
        text += template[previous:match.start()]
        value = values[field]
        if field in TYPE_BY_FIELD:
            entities.append({"start": len(text), "end": len(text) + len(value), "type": TYPE_BY_FIELD[field]})
        if field in styles:
            families[styles[field]] += 1
        text += value
        previous = match.end()
    return text + template[previous:], entities, families


def build_partition(partition, rng):
    templates, endings = (TRAIN, TRAIN_DETAILS) if partition == "train" else (VALIDATION, VALIDATION_DETAILS)
    rows, families_by_language = [], {}
    for lang, quotas in QUOTAS[partition].items():
        families_by_language[lang] = Counter()
        total = 0
        for domain, size in zip(DOMAINS, quotas, strict=True):
            positive, negative, details = templates[lang][domain]
            details = ("", *details)
            negatives = (total + size) // 5 - total // 5
            total += size
            selections = []
            for label, base, count in (("positif", positive, size - negatives), ("negatif", negative, negatives)):
                candidates = list(itertools.product(range(len(base)), range(len(details)), endings[lang]))
                for pattern, detail, ending in rng.sample(candidates, count):
                    family = f"{partition}-{lang}-{domain}-{label}-{pattern + 1}"
                    group = f"{family}-{detail + 1}"
                    parts = [base[pattern], details[detail]]
                    if ending:
                        parts.append(ending)
                    if rng.randrange(3) == 0:
                        parts[0], parts[1] = parts[1], parts[0]
                    selections.append((family, group, " ".join(part for part in parts if part)))
            rng.shuffle(selections)
            for family, group, template in selections:
                serial = len(rows)
                values, styles = values_for_row(partition, lang, serial)
                text, entities, families = render(template, values, styles)
                row = {
                    "id": f"{partition}-{lang}-{serial + 1:04d}", "lang": lang, "domain": domain,
                    "family": family, "group": group, "source": "synthetic",
                    "text": text, "entities": entities,
                }
                validate_document(row)
                rows.append(row)
                families_by_language[lang].update(families)
    rng.shuffle(rows)
    return rows, families_by_language


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_batches(out, builds, seed):
    manifest = {"batches": []}
    report = {"seed": seed, "partitions": {}, "sha256": {}}
    for partition, (rows, families) in builds.items():
        name = f"{partition}.jsonl"
        with (out / name).open("w", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["batches"].append({"path": name, "partition": partition, "provenance": PROVENANCE})
        report["partitions"][partition] = {
            "documents": len(rows),
            "langues": dict(Counter(row["lang"] for row in rows)),
            "domaines": dict(Counter(row["domain"] for row in rows)),
            "negatifs": sum(not row["entities"] for row in rows),
            "famillesScenarios": len({row["family"] for row in rows}),
            "groupes": len({row["group"] for row in rows}),
            "mentionsParType": dict(Counter(entity["type"] for row in rows for entity in row["entities"])),
            "famillesPersonneParLangue": {lang: dict(stats) for lang, stats in families.items()},
            "longueurEnPointsDeCode": {
                "minimum": min(len(row["text"]) for row in rows),
                "maximum": max(len(row["text"]) for row in rows),
            },
        }
    write_json(out / "manifest.json", manifest)
    validate_manifest(out / "manifest.json")
    for name in ("train.jsonl", "validation.jsonl", "manifest.json"):
        report["sha256"][name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    write_json(out / "diversite.json", report)
    return {partition: data["documents"] for partition, data in report["partitions"].items()}


def write_corpus(out, seed):
    if out.exists():
        raise FileExistsError(out)
    rng = random.Random(seed)
    builds = {partition: build_partition(partition, rng) for partition in QUOTAS}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "corpus"
        staged.mkdir()
        counts = _write_batches(staged, builds, seed)
        staged.rename(out)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Nouveau dossier de sortie")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Le dossier de sortie existe déjà")
    counts = write_corpus(args.out, args.seed)
    print(f"{counts['train']} extraits d’apprentissage et {counts['validation']} de validation générés")


if __name__ == "__main__":
    main()
