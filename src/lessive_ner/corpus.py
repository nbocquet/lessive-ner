"""Validation des lots JSONL d’annotations synthétiques."""

import argparse
import json
from collections import Counter
from pathlib import Path


ENTITY_TYPES = {"PERSON", "ORGANIZATION", "LOCATION"}
LANGUAGES = {"fr", "en"}
SOURCES = {"synthetic"}
DOCUMENT_FIELDS = {"id", "lang", "domain", "family", "group", "source", "text", "entities"}
BATCH_FIELDS = {"path", "partition", "provenance"}


def _object_with_unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Clé JSON répétée")
        result[key] = value
    return result


def _load_json(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_object_with_unique_keys)
    except UnicodeDecodeError:
        raise ValueError("Encodage UTF-8 invalide") from None
    except json.JSONDecodeError:
        raise ValueError("JSON invalide") from None


def _require_fields(value, fields, label):
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError(f"Champs invalides pour {label}")


def _require_string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Champ {field} vide ou non textuel")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"Substitut Unicode isolé dans le champ {field}") from None


def validate_document(document):
    _require_fields(document, DOCUMENT_FIELDS, "le document")
    for field in sorted(DOCUMENT_FIELDS - {"entities"}):
        _require_string(document[field], field)
    if document["id"] != document["id"].strip():
        raise ValueError("Espaces de bord dans l’identifiant")
    if document["lang"] not in LANGUAGES:
        raise ValueError("Langue inconnue")
    if document["source"] not in SOURCES:
        raise ValueError("Source inconnue")
    if not isinstance(document["entities"], list):
        raise ValueError("Le champ entities doit être un tableau")

    text = document["text"]
    intervals = []
    for entity in document["entities"]:
        _require_fields(entity, {"start", "end", "type"}, "la mention")
        kind = entity["type"]
        if not isinstance(kind, str) or kind not in ENTITY_TYPES:
            raise ValueError("Type de mention inconnu")
        start, end = entity["start"], entity["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("Bornes de mention vides, hors texte ou non entières")
        if text[start].isspace() or text[end - 1].isspace():
            raise ValueError("Espace de bord dans une mention")
        intervals.append((start, end))

    previous_end = 0
    for start, end in sorted(intervals):
        if start < previous_end:
            raise ValueError("Chevauchement de mentions")
        previous_end = end


def _batch_rows(path):
    try:
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    document = _load_json(line)
                    validate_document(document)
                except ValueError as error:
                    raise ValueError(f"ligne {number} : {error}") from None
                yield number, document
    except OSError:
        raise ValueError("Fichier JSONL illisible") from None


def validate_manifest(path: Path) -> dict[str, int]:
    """Valider le manifeste et les lignes de tous ses lots, sans réécriture."""
    try:
        manifest = _load_json(path.read_bytes())
    except OSError:
        raise ValueError("Manifeste illisible") from None
    _require_fields(manifest, {"batches"}, "le manifeste")
    batches = manifest["batches"]
    if not isinstance(batches, list) or not batches:
        raise ValueError("Le manifeste doit déclarer au moins un lot")

    identifiers = set()
    partitions_by_text = {}
    counts = Counter()
    for number, batch in enumerate(batches, 1):
        try:
            _require_fields(batch, BATCH_FIELDS, "le lot")
            for field in sorted(BATCH_FIELDS):
                _require_string(batch[field], field)
            relative_path = Path(batch["path"])
            if relative_path.is_absolute() or "\0" in batch["path"]:
                raise ValueError("Le chemin du lot doit être relatif au manifeste")
            partition = batch["partition"]
            counts.setdefault(partition, 0)
            for line, document in _batch_rows(path.parent / relative_path):
                identifier = document["id"]
                if identifier in identifiers:
                    raise ValueError(f"ligne {line} : Identifiant répété")
                identifiers.add(identifier)
                text_partition = partitions_by_text.setdefault(document["text"], partition)
                if text_partition != partition:
                    raise ValueError(f"ligne {line} : Texte identique entre partitions")
                counts[partition] += 1
        except ValueError as error:
            raise ValueError(f"Lot {number}, {error}") from None
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Manifeste JSON des lots à vérifier")
    args = parser.parse_args()
    try:
        counts = validate_manifest(args.manifest)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(f"{sum(counts.values())} documents validés dans {len(counts)} partitions")


if __name__ == "__main__":
    main()
