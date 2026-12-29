# Apprentissage et validation v1

Les deux partitions sont disponibles localement sous `data/corpus-synthetique-v1/`. Le [rapport de diversité](corpus-synthetique-v1.json) conserve les effectifs par domaine et famille de noms, la graine `42005`, les empreintes des fichiers locaux et le résultat des contrôles. Les textes et les annotations générés restent hors de Git.

| Partition | Documents | FR | EN | Sans entité | PERSON | ORGANIZATION | LOCATION |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apprentissage | 2 000 | 1 400 | 600 | 400 | 2 140 | 699 | 463 |
| Validation | 300 | 210 | 90 | 60 | 321 | 89 | 60 |

La répartition par domaine est de 35 % pour les courriels et signatures, 25 % pour les RH et l’école, 20 % pour l’administration et l’assurance, 10 % pour les tickets IT et 10 % pour les comptes rendus, dans les deux partitions. Le lot d’apprentissage comprend 60 familles de scénarios et 343 groupes, la validation 58 familles et 179 groupes. Les variantes partagent leur famille et conservent le même groupe quand elles reprennent le même contexte de base.

Les gabarits, les identités complètes et les organisations sont fictifs. Chaque partition dispose de gabarits et de bases de noms distincts avant la génération. Les prénoms courants ont été sélectionnés à la main. Aucun lexique externe n’a été importé. Les négatifs couvrent notamment les comptes techniques, les titres génériques, les produits contenant un prénom et les salles portant le nom d’un cours d’eau. Les annotations sont produites dans les gabarits lors de l’insertion. La double annotation indépendante a été effectuée sur le test gelé au ticket #4.

## Séparation des lots

L’audit compare l’apprentissage et la validation entre eux, puis chacun avec le test gelé, les cas critiques, le guide, le pilote et le corpus de régression de Lessive 0.3.0. Il vérifie les empreintes des documents du test gelé, des cas critiques et des deux corpus Lessive avant de les comparer. Les 11 comparaisons ne relèvent aucun texte normalisé, gabarit, identifiant, famille, groupe, lieu, identité ou organisation partagé. Aucun Jaccard des suites de cinq mots n’a dépassé 0,8. Les contrôles internes ne relèvent aucun texte normalisé ou gabarit identique dans un lot. Le générateur utilise uniquement ses scénarios et lexiques versionnés. L’audit produit des comptes sans exposer les textes.

## Contrôle des bornes

Le tokenizer rapide de la révision `ef35fe7767c1dad71f5c853838cdd80d0b3441ed` a couvert toutes les annotations des 2 300 extraits. Les maximums observés sont 89 tokens en apprentissage et 81 en validation, sans troncature. Le tokenizer ignore certains diacritiques combinants dans ses bornes. Les noms de ces deux lots sont donc générés avec des accents précomposés. Les tests de conversion et les cas critiques conservent des accents décomposés sur texte original. Les deux lots conservent des retours CRLF et la validation comporte aussi des espaces insécables.

## Reproduction locale

Utiliser un nouveau dossier de sortie et une copie de Lessive 0.3.0 avec ses corpus de régression. L’audit n’écrit pas dans Lessive et ne lance aucun modèle sur le test indépendant.

```bash
python -m src.lessive_ner.generate_corpus --out data/rejeu-corpus-v1 --seed 42005
python -m src.lessive_ner.corpus data/rejeu-corpus-v1/manifest.json
python -m src.lessive_ner.audit_corpus \
  --corpus data/rejeu-corpus-v1 \
  --holdout data/test-independant-v1 \
  --lessive /chemin/lessive-0.3.0 > data/rejeu-corpus-v1/separation.json
```

Le rejeu avec la même graine a reproduit les deux corpus, le manifeste et le rapport de diversité octet pour octet. Le fichier `manifest.json` du lot local référence `train.jsonl` et `validation.jsonl` pour le ticket #6.
