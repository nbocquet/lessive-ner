# Noms critiques sur Lessive 0.3.0

Le [lot de régression](../tests/fixtures/critical-names/cases.jsonl) contient les deux cas fictifs du ticket #13, trente autres cas PERSON et huit contre-exemples avec prénom dans un nom d’organisation ou de produit. Son SHA-256 est `1a536f2c95e1c66da1d37170f7eae752150aabc4eb1215f889ae8cbd25269f85`. Réserver les phrases, identités et variantes de ce lot à la régression connue. La rédaction du test indépendant et de l’apprentissage utilise de nouveaux scénarios et de nouveaux noms.

## Rejeu et constats

Mesures sur CPU avec Lessive `v0.3.0` (`c6e5490947aca6fd0268500e456b4c3ac98f1eef`), Node 26.15.1 et le témoin Xenova q8 du [rapport de référence](reference.json). Deux exécutions ont produit les mêmes résultats. Depuis Lessive-NER, indiquer le chemin d’une copie du tag avec ses dépendances et celui du dossier qui contient le modèle local.

```bash
python -m src.lessive_ner.corpus tests/fixtures/critical-names/manifest.json
node scripts/replay_critical_names.mjs /chemin/lessive-0.3.0 /chemin/models
```

Le script renvoie les identifiants, les familles et les résultats des trois modes. Une mention exacte correspond à une seule détection PERSON de mêmes bornes. Une mention couverte a des bornes différentes, mais tous ses caractères non blancs sont couverts par des détections PERSON. Une mention partielle garde des caractères hors des détections PERSON. Une mention absente ne recoupe aucune détection PERSON. La mesure porte sur les détections PERSON. L’évaluation des remplacements effectifs, tous types confondus, relève du ticket #8.

| Famille | Mentions | Règles seules | Modèle seul | Combinaison |
|---|---:|---|---|---|
| Noms alémaniques et diacritiques | 6 | 6 exactes | 6 absentes | 1 exacte, 1 partielle, 4 absentes |
| Particules | 6 | 4 exactes, 2 partielles | 6 exactes | 6 exactes |
| Traits d’union | 5 | 5 exactes | 5 exactes | 5 exactes |
| Prénoms rares | 5 | 5 absentes | 5 exactes | 5 exactes |
| Noms en minuscules | 5 | 5 absentes | 4 exactes, 1 couverte | 5 exactes |
| Ordre nom-prénom | 5 | 4 exactes, 1 couverte | 4 exactes, 1 couverte | 5 exactes |

Le cas `crit-01` est exact avec les règles seules et absent en tant que PERSON avec le modèle seul et la combinaison. Le cas `crit-02` est partiel avec les règles seules et exact avec le modèle seul et la combinaison. Dans Lessive 0.3.0, les règles de secours fondées sur les majuscules s’exécutent quand le NER ne répond pas. Une réponse NER sans détection de personne peut donc écarter ce secours. Sur ces sondes, les noms avec diacritiques constituent la priorité, tandis que les autres familles documentent des faiblesses d’un mode isolé ou servent à vérifier les régressions. Les effectifs décrivent ce lot ciblé et ne permettent pas d’estimer un rappel par famille en production.

| Contre-exemple | Documents | Fausses alertes PERSON, règles | Fausses alertes PERSON, modèle | Fausses alertes PERSON, combinaison |
|---|---:|---:|---:|---:|
| Organisations avec prénom | 4 | 3 | 1 | 1 |
| Produits avec prénom | 4 | 3 | 0 | 0 |

## Scénarios indépendants pour l’apprentissage

Ces exemples de rédaction alimentent le ticket #5. Les valeurs en gras désignent les mentions. Les contextes et les identités sont distincts du lot critique. Varier les domaines et les structures plutôt que remplacer uniquement le nom dans une phrase gelée.

| Famille | Scénario A | Scénario B |
|---|---|---|
| Noms alémaniques et diacritiques | Un inventaire attribue un casier en fin de semaine. « Casier 14 libéré avant l’arrivée de **Uma Fährnick**. » | Un relevé de trajet indique qui a pris un véhicule. « Au retour, **Drina Hölfik** a remis le véhicule au dépôt sans incident. » |
| Particules | Un bordereau indique le nom de la personne qui a déposé un objet. « Parapluie pliant déposé par **Dorian de la Sernelle**, remise à confirmer. » | Un échange de planning propose une relève. « If the evening shift runs over, hand the radio to **Sera van Loenhout**. » |
| Traits d’union | Un registre d’inventaire remercie l’équipe de contrôle. « Le comptage a pu reprendre après le passage d’**Oriane-Fleur Borelix**. » | Une demande de transport distingue le matériel du passager. « Pour **Aubin Forêt-Vessac**, prévoir un siège près de la rampe. » |
| Prénoms rares | Une note d’accès concerne un espace de répétition. « Le badge visiteurs de **Péronne Quelmier** expire avant la fin de la répétition. » | Une fiche d’atelier précise qui emporte une pièce. « **Ivrien Salvec** picked up the spare hinge during the break. » |
| Noms en minuscules | Une instruction rapide traite d’un crochet de vestiaire. « laisser le crochet de **marina feuverne** libre pendant la fermeture. » | Une consigne interne règle la réception d’un objet. « if the spare key arrives, hold it for **milo ashfielden**. » |
| Ordre nom-prénom | Une feuille d’émargement indique l’ordre utilisé. « La colonne nom-prénom affiche **CAVRIL Jeanne** en tête de liste. » | Une consigne précise qui apparaît dans la liste de ramassage. « On the pickup sheet, **THISTLEMORE Kai** is listed surname first. » |

Inclure aussi des phrases où un contexte explicite désigne une organisation ou un produit qui porte un prénom. Par exemple, annoter **Collectif Iris des Pépinières** comme organisation dans « Le Collectif Iris des Pépinières publie ses horaires d’accueil ». Dans « Sélectionner Léo Minuteur dans les extensions du navigateur », le nom du produit reste sans mention PERSON.

## Effectifs proposés pour le test indépendant

Pour le ticket #4, viser au moins 30 mentions PERSON françaises par famille principale, soit 180 mentions sur l’objectif d’au moins 300. Attribuer une famille principale à chaque mention pour compter les supports, même lorsque plusieurs propriétés se combinent. Viser aussi 10 mentions anglaises par famille lorsque le contexte peut être formulé naturellement en anglais. Conserver des documents de contrôle sans PERSON, avec au moins 10 organisations nommées et 10 produits nommés contenant un prénom, répartis entre les langues. Ces contrôles s’inscrivent dans les négatifs PERSON et le sous-ensemble sans entité reste suivi séparément.

Rapporter pour chaque famille et langue les effectifs, le rappel exact et les mentions partiellement ou entièrement absentes. Une erreur change le rappel de 3,3 points sur 30 mentions et de 10 points sur 10. Les résultats anglais par famille restent exploratoires à ce niveau de support. Le ticket #4 fixe les nombres et les seuils avant l’évaluation.
