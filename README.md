# Lessive-NER

Projet de spécialisation de CamemBERT pour [Lessive](https://github.com/nbocquet/lessive). Cible initiale française, usages romands et français, contrôle de non-régression anglais. Entraînement sur Mac, inférence locale sur navigateur et CLI.

**État initial** — spécifications, résultats du modèle de référence, comparateur et essai de fine-tuning. Aucun poids entraîné fourni. Le générateur de production, la boucle complète de validation et l’export q8 restent à construire. Les commandes du pilote sont dans [le cahier des charges](SPECIFICATIONS.md#3-premier-essai-sur-le-mac).

Depuis la racine du dépôt décompressé, sans installation de paquets :

```bash
/opt/homebrew/bin/python3.12 -m unittest discover -s tests -v
/opt/homebrew/bin/python3.12 scripts/pilot.py --check-data
```

Lire [SPECIFICATIONS.md](SPECIFICATIONS.md) puis ouvrir les tickets du § 8 dans l’ordre. Le premier jalon est un essai MPS reproductible. Les entrées sont inventées et les poids restent locaux. Ne jamais joindre de correspondance réelle dans une issue.

Avant de rendre le dépôt public, choisir la licence du code, ajouter LICENSE et NOTICE, contrôler les droits du modèle et des données. Aucune licence n’est imposée par ce squelette.
