# Boucle d’entraînement locale

Le [profil M5](../configs/m5.json) épingle la révision source de CamemBERT et conserve les cinq classes IO. Il entraîne en FP32 sur MPS avec deux exemples par micro-lot, huit micro-lots par mise à jour et un maximum de trois époques. Une copie du profil avec `device` réglé sur `cpu` utilise le même protocole. Les entrées requises sont le [manifeste d’apprentissage et de validation](corpus-synthetique.md) et les poids source en cache pour un démarrage hors ligne.

```bash
source .venv/bin/activate
export HF_HOME="$PWD/runs/hf-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m src.lessive_ner.train \
  --manifest data/corpus-synthetique-v1/manifest.json \
  --out runs/essai-m5
```

## Fenêtres et validation

Le tokenizer parcourt toujours le document entier. Les fenêtres incluent les tokens spéciaux dans leur limite de 256 tokens et se recouvrent sur 48 tokens du texte. Chaque token supervisé n’est compté que dans une fenêtre. Une mention est confiée entière à la fenêtre qui l’entoure le mieux. Une fenêtre centrée est ajoutée si la mention tient dans la limite mais traverse les deux fenêtres prévues. Les mentions trop longues, les frontières ambiguës et les annotations que le tokenizer ne couvre pas sont comptées et leurs tokens sont masqués dans la perte. Les marques combinantes que le tokenizer ignore sont rattachées au caractère précédent sans modifier le texte original. Les tokens spéciaux, le padding et les doublons de recouvrement portent `-100`.

La perte de chaque micro-lot est divisée par le nombre réel de micro-lots de la mise à jour. La validation intervient à la demi-époque et en fin d’époque. Elle fusionne les prédictions des fenêtres par contexte maximal, sans utiliser les annotations pour choisir une fenêtre. Elle mesure les mentions exactes par langue, domaine et type et rapporte les confusions entre O et MISC. Le contrôle des documents avec des PERSON résiduelles s’appuie ici sur la couverture des détections du modèle seul. La mesure des remplacements dans Lessive relève du ticket #8.

Le témoin utilisé pour sélectionner un checkpoint est le modèle source FP32 avant apprentissage, évalué sur les mêmes documents de validation. Le profil impose une précision exacte PERSON française d’au moins 97 % et une baisse d’au plus un point par rapport à ce témoin. En anglais, il tolère au plus deux points de recul de rappel PERSON et aucune hausse des documents avec une mention PERSON incomplètement couverte. Parmi les checkpoints admissibles, le rappel exact PERSON français prime, puis le F1 exact global. Deux validations sans gain arrêtent l’essai. Si aucun checkpoint ne franchit les seuils, seul `last` est disponible.

## Pause et reprise

`SIGINT`, `SIGTERM` et `--stop-after N` enregistrent une pause à la frontière d’une mise à jour. La reprise utilise le même profil, le même manifeste et le même dossier avec `--resume`. Le verrou vérifie les empreintes des fichiers, le code et l’environnement avant de charger le checkpoint. `best` et `last` pointent vers des checkpoints publiés atomiquement, avec les poids Safetensors, le tokenizer, les états AdamW et scheduler et les RNG Python, NumPy et PyTorch CPU/MPS. En cas d’arrêt brutal, la reprise part du dernier checkpoint publié. `run.json` contient le verrou de l’essai et `metrics.json` contient les résultats agrégés et les pertes, sans texte.

```bash
python -m src.lessive_ner.train \
  --manifest data/corpus-synthetique-v1/manifest.json \
  --out runs/essai-m5 --resume
```

La recette MPS sur un sous-lot fictif a exécuté dix mises à jour continues, puis a reproduit la séquence après un `SIGTERM` et une reprise à la mise à jour 2. Les métriques de validation, le meilleur checkpoint sélectionné à la mise à jour 5, le scheduler et les états aléatoires concordent. Les écarts absolus maximaux sont de 3,6 × 10⁻⁷ sur les pertes, 3,9 × 10⁻⁷ sur les poids de `best` et `last` et 2,0 × 10⁻⁷ sur l’état AdamW. La recette couvre aussi un groupe d’accumulation plus court et le refus d’un manifeste modifié. Elle utilise des seuils assouplis pour exercer la sélection de `best` sur ce petit lot. Un essai CPU a évalué le témoin et sauvegardé son checkpoint après une mise à jour.

## Mesure sur le lot complet

Sur Apple M5, le profil versionné a produit 2 000 fenêtres supervisées sans exclusion. La mesure a duré 31,66 s jusqu’à la pause à la mise à jour 64, avec l’évaluation du témoin et une validation à la mise à jour 63. Après dix mises à jour de chauffe, les 50 suivantes ont pris 0,374 s chacune en moyenne, avec synchronisation MPS. Les 311 mises à jour restantes du plan maximal représentent environ 116 s à ce rythme, hors validation et sauvegarde. L’empreinte mémoire MPS relevée a atteint 2,27 Go côté pilote Metal.

À la mise à jour 63, le checkpoint a franchi les seuils de validation. Le modèle seul a retrouvé exactement 221/225 personnes françaises avec une fausse alerte, et 92/96 personnes anglaises avec neuf fausses alertes. Ces chiffres concernent la validation synthétique. Le test indépendant reste gelé pour l’essai final et la recette navigateur relève de l’intégration.
