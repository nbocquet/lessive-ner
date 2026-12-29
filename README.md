# Lessive-NER

Projet de spécialisation de CamemBERT pour [Lessive](https://github.com/nbocquet/lessive). Cible initiale française, usages romands et français, contrôle de non-régression anglais. Entraînement sur Mac, inférence locale sur navigateur et CLI.

Le pilote MPS de dix pas a été rejoué hors ligne avec un environnement verrouillé. Les poids restent locaux. Le générateur de production, la boucle complète de validation et l’export q8 restent à construire. Les commandes et mesures du pilote figurent dans [le cahier des charges](SPECIFICATIONS.md#3-premier-essai-sur-le-mac).

Depuis la racine du dépôt décompressé, sans installation de paquets :

```bash
/opt/homebrew/bin/python3.12 -m unittest discover -s tests -v
/opt/homebrew/bin/python3.12 scripts/pilot.py --check-data
```

Le [cahier des charges](SPECIFICATIONS.md) décrit les tickets au § 8. Les entrées du projet sont inventées. Ne jamais joindre de correspondance réelle dans une issue.

Avant de rendre le dépôt public, choisir la licence du code, ajouter LICENSE et NOTICE, contrôler les droits du modèle et des données. Aucune licence n’est imposée par ce squelette.
