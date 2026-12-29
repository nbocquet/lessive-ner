# Gel du test indépendant v1

Le lot fictif est conservé localement sous `data/test-independant-v1/`. Le [verrou du lot](test-independant-v1.json) contient les empreintes des documents, des familles PERSON, du manifeste, de l’audit et des relectures. Il épingle aussi le moteur Lessive, le modèle Xenova q8 et les 40 [cas critiques](noms-critiques.md), qui restent dans le lot de régression.

## Composition et indépendance

| Langue | Documents | Sans PERSON | Sans entité | Mentions PERSON | Organisations | Lieux |
|---|---:|---:|---:|---:|---:|---:|
| Français | 200 | 40 | 33 | 320 | 23 | 16 |
| Anglais | 100 | 20 | 17 | 160 | 13 | 14 |
| Total | 300 | 60 | 50 | 480 | 36 | 30 |

Les 60 documents sans PERSON comprennent 10 organisations et 12 produits nommés contenant un prénom. Chacune des six familles critiques a 40 mentions PERSON françaises et 15 anglaises. Les autres mentions relèvent de la catégorie courante. Une seule famille principale est affectée à chaque mention dans `familles-personne.jsonl`. Les 300 documents couvrent huit domaines et 164 groupes. Les variantes d’un scénario restent ensemble dans un groupe.

Les textes ont été assemblés à partir de scénarios rédigés pour ce lot et d’identités fictives distinctes. Les bornes de chaque mention ont été vérifiées sur le texte original et en aller-retour UTF-16. L’audit a comparé les textes et les gabarits obtenus en remplaçant les mentions par leur type, entre documents du lot puis avec les 489 documents déjà connus du pilote, du guide, des cas critiques et de la régression Lessive 0.3.0. Il n’a relevé aucun doublon de texte ou de gabarit, aucune identité ou organisation commune et aucune paire dépassant 0,8 de Jaccard sur des suites de cinq mots. Le ticket #5 doit effectuer le contrôle de séparation avec ses propres partitions lorsqu’elles existeront.

## Double annotation

Un tirage stratifié par langue et par présence de PERSON a sélectionné 30 documents avec la graine 42030, dont 20 FR et 10 EN et six sans PERSON. Deux agents séparés ont annoté les mêmes textes à l’aveugle, avec les mêmes conventions. Chacun a relevé 56 mentions, toutes communes selon le type et les bornes. Le F1 exact avant arbitrage est de 1,00 sur cet échantillon. Les annotations initiales concordent aussi sur les 30 documents. Aucune correction n’a été nécessaire.

## Décision d’évaluation

Appliquer sur ce lot les seuils et les règles de décision figés au [§ 6](../SPECIFICATIONS.md#6-évaluation-et-décision-de-mise-en-service). Après le gel du candidat, évaluer le témoin et le candidat sur les mêmes documents avec le tag et le modèle consignés dans le verrou. Les seuils de la régression connue s’appliquent séparément au corpus publié de Lessive. Les fichiers d’annotations et de relecture restent hors de Git et hors des partitions d’apprentissage et de validation. Le gel du lot s’est effectué sans faire tourner le témoin ni un candidat sur les 300 documents.

Avant l’évaluation, vérifier le lot depuis la racine du dépôt. Le fichier `empreintes.sha256` reprend les entrées `sha256` du verrou Git.

```bash
python -m src.lessive_ner.corpus data/test-independant-v1/manifest.json
(cd data/test-independant-v1 && shasum -a 256 -c empreintes.sha256)
```
