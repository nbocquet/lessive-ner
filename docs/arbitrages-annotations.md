# Arbitrages du guide d’annotation

Le [lot](../tests/fixtures/annotations/guide.jsonl) contient 50 documents entièrement fictifs, dont 35 en français et 15 en anglais. Il couvre 65 mentions exactes (30 personnes, 20 organisations, 15 lieux) et 13 documents sans entité. Ce lot sert aux tests du guide. Les partitions d’apprentissage, de validation et de test indépendant sont constituées séparément.

| Documents | Lecture envisagée | Arbitrage retenu |
|---|---|---|
| `guide-01`, `guide-10`, `guide-36`, `guide-49` | Inclure la civilité ou le titre dans le nom | Commencer au premier caractère du nom. Garder les traits d’union, les particules et les apostrophes internes. |
| `guide-02`, `guide-21`, `guide-41` | Traiter un ordre nom-prénom comme deux mentions dans tous les cas | Deux champs explicitement séparés donnent deux mentions. Un nom et un prénom contigus qui désignent une seule personne forment une mention, quel que soit leur ordre. |
| `guide-03`, `guide-12`, `guide-38` | Annoter deux entités lorsque l’organisation contient un nom de lieu | Annoter l’organisation entière. Un lieu cité hors de son nom conserve sa propre mention. |
| `guide-04`, `guide-05`, `guide-39`, `guide-40` | Traiter toute occurrence d’un nom géographique comme un lieu | Le fleuve est un lieu. Une salle portant le même nom reste un libellé de salle. Inclure le descriptif uniquement lorsqu’il fait partie du nom propre. |
| `guide-06`, `guide-20`, `guide-47` | Annoter une civilité seule, un intitulé de poste ou une équipe générique | Réserver les mentions aux référents nommés. |
| `guide-07`, `guide-08`, `guide-37`, `guide-43` | Assimiler tout nom de compte à une personne | La reprise par un pronom ou le rôle de propriétaire permet de reconnaître une personne explicitement désignée par son prénom, même en minuscules. Un compte technique sans titulaire attesté reste sans annotation. |
| `guide-09`, `guide-10`, `guide-32`, `guide-49` | Normaliser l’accent ou les retours à la ligne avant de calculer les bornes | Garder le texte d’origine, y compris les diacritiques combinants, espaces insécables et CRLF. Un emoji compte pour un point de code, mais peut occuper deux unités UTF-16. |
| `guide-13` | Traiter un nom de produit à l’apparence de prénom comme PERSON | Le contexte de déploiement désigne une version de logiciel. Le produit reste sans annotation. |
| `guide-14`, `guide-48` | Annoter seulement le nom développé ou fusionner les deux formes | Annoter le nom développé et le sigle explicite comme deux mentions. Exclure les parenthèses. |
| `guide-15`, `guide-48` | Annoter seulement la première occurrence d’une entité | Annoter chaque occurrence. Garder des bornes distinctes pour le nom complet et sa reprise. |
| `guide-17`, `guide-19`, `guide-44` | Annoter un lien de parenté, une valeur vide ou un intitulé de champ | Annoter les valeurs nommées présentes et ignorer la relation, les champs génériques et les champs vides. |

Les arbitrages ont été appliqués aux 50 documents et les bornes annotées font l’objet d’un test aller-retour Unicode. Le tableau consigne les lectures concurrentes examinées pendant cette revue. La double annotation indépendante et le calcul du F1 inter-annotateurs restent à faire lors de la constitution des lots évalués. Aucun score d’accord n’a été mesuré sur cette revue.
