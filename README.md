# Lessive-NER

Projet de spécialisation de CamemBERT pour [Lessive](https://github.com/nbocquet/lessive). Cible initiale française, usages romands et français, contrôle de non-régression anglais. Entraînement sur Mac, inférence locale sur navigateur et CLI.

Le pilote MPS de dix pas a été rejoué hors ligne avec un environnement verrouillé. Le générateur fournit les lots d’apprentissage et de validation. La [boucle d’entraînement](docs/entrainement.md) sélectionne les checkpoints sur validation et permet une reprise locale. Le [témoin E1](docs/export-e1.md) documente l’export ONNX FP32 et q8. Les poids restent locaux.

Depuis la racine du dépôt décompressé, sans installation de paquets :

```bash
/opt/homebrew/bin/python3.12 -m unittest discover -s tests -v
/opt/homebrew/bin/python3.12 scripts/pilot.py --check-data
```

Le [guide d’annotation](docs/arbitrages-annotations.md) s’appuie sur 50 documents fictifs. Pour vérifier ce lot ou un autre manifeste depuis la racine du dépôt, utiliser `python -m src.lessive_ner.corpus tests/fixtures/annotations/manifest.json`.

La [documentation du corpus synthétique](docs/corpus-synthetique.md) décrit la génération et les contrôles des 2 000 extraits d’apprentissage et 300 de validation.

Le [cahier des charges](SPECIFICATIONS.md) décrit les tickets au § 8. Les entrées du projet sont inventées. Ne jamais joindre de correspondance réelle dans une issue.

## Licence

Le code et les données inventées du dépôt sont sous [licence MIT](LICENSE), comme CamemBERT et le modèle de départ. Les poids issus du projet sont prévus sous la même licence. Les modèles d’origine et les réserves sur leurs données figurent dans [NOTICE](NOTICE).
