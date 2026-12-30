# Mesurer le masquage dans Lessive

Le harnais évalue un JSONL externe au format Lessive-NER en appelant le moteur de Lessive 0.3.0 et ses packs depuis un checkout séparé. Il propose aussi un mode qui lit les corpus de régression de cette version après vérification de leurs empreintes. Le moteur, les packs et le dépôt Lessive ne sont pas modifiés.

## Rejeu local

Installer les dépendances dans une copie de Lessive au tag `v0.3.0`. Lancer la commande depuis la racine de Lessive-NER avec Python 3.12 et Node 26. Les deux chemins de modèle désignent des bundles q8 locaux. Le rapport est un nouveau fichier JSON agrégé.

```bash
python -m src.lessive_ner.coverage \
  --corpus tests/fixtures/critical-names/cases.jsonl \
  --lessive /chemin/lessive-0.3.0 \
  --reference /chemin/models/Xenova/camembert-ner \
  --candidate runs/export-e1/models/nbocquet/lessive-ner-e1 \
  --out runs/couverture-critique.json
```

Remplacer `--corpus ...` par `--known-regression` pour rejouer les 361 cas publiés. Pour le test indépendant, passer son chemin à `--corpus` après le gel du candidat. Les textes sources, textes masqués, pseudonymes et détections individuelles ne figurent pas dans le rapport.

## Définitions

Les cinq modes sont les règles seules, le modèle de référence seul, sa combinaison avec les règles, le modèle candidat seul et sa combinaison avec les règles. Les modes avec règles activent les mêmes règles que le témoin de régression. Le mode modèle seul garde les traitements communs du moteur, dont la résolution de conflits et le regroupement des détections.

Le harnais appelle l’opérateur de masquage de Lessive sur toutes les catégories et lit les intervalles réellement modifiés. Il reconvertit les unités UTF-16 en points de code. Une mention est entièrement couverte quand tous ses caractères non blancs sont masqués. Elle est partielle si certains restent visibles et entièrement visible si aucun n’est masqué. Une mention touchée par une autre catégorie est comptée séparément, même quand sa couverture est complète. Un document est résiduel s’il contient au moins une mention PERSON incomplète.

Le rapport agrège couverture et exactitude par langue, domaine et type. L’exactitude apparie les remplacements PERSON, ORGANIZATION et LOCATION aux annotations sur les deux bornes et le type. Le surmasquage compte les caractères non blancs hors de l’union des annotations, une seule fois par caractère. Le compteur `scored_types` concerne les trois types annotés. `all_types` inclut les autres remplacements, comme les courriels masqués par les packs sur un corpus qui n’annote que les noms, lieux et organisations. Ce second compteur décrit l’étendue des remplacements hors annotation.

Le bootstrap apparie les deux modes sur les mêmes groupes, à l’intérieur de chaque langue. Il utilise 2 000 tirages et la graine 42. Un gain positif indique une baisse du taux de mentions PERSON incomplètes. Le rapport donne le gain absolu, la réduction relative et les intervalles percentiles à 95 %. Il signale les supports inférieurs à 30 mentions PERSON ou à dix groupes. Le rapport expose les tirages valides lorsqu’un dénominateur peut être nul. Une réduction relative sans oubli initial est indéfinie.

## Bilan E0 et E1

Les 361 cas publiés et les 40 cas critiques ont été rejoués sur Node 26.15.1 et Lessive au commit `c6e5490947aca6fd0268500e456b4c3ac98f1eef`. Les effectifs exacts des règles seules et des deux moteurs combinés concordent avec les rapports de référence et d’export. Un second rejeu des 361 cas a reproduit le rapport octet pour octet.

| Mode sur les 361 cas | PERSON incomplètes FR | Documents résiduels FR | PERSON incomplètes EN | Documents résiduels EN | Caractères hors annotation, types évalués |
|---|---:|---:|---:|---:|---:|
| Règles seules | 45 | 38 | 42 | 37 | 3 |
| E0 modèle seul | 19 | 16 | 26 | 23 | 121 |
| E0 combiné | 15 | 13 | 16 | 14 | 88 |
| E1 modèle seul | 21 | 18 | 31 | 27 | 119 |
| E1 combiné | 16 | 14 | 20 | 17 | 84 |

Sur la régression publiée, le gain absolu E1 combiné par rapport à E0 est de −0,76 point en français avec un intervalle à 95 % de [−2,61 ; 0] points. En anglais, il est de −3,01 points avec un intervalle de [−6,85 ; 0] points. Sur les cas critiques, chaque combinaison couvre 27 des 32 mentions PERSON, avec quatre mentions visibles en français et une mention partielle en anglais. Le [bilan E2 / E3](experiences-e2-e3.md) rapporte le passage ultérieur du test indépendant pour E2.
