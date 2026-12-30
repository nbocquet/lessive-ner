# Export du témoin E1

E1 reprend `Jean-Baptiste/camembert-ner` à la révision `ef35fe7767c1dad71f5c853838cdd80d0b3441ed` avant tout entraînement Lessive-NER. L’export utilise Optimum ONNX sur CPU avec l’opset 18. La quantification dynamique ONNX Runtime cible `MatMul` et `Gather` en QInt8, avec l’option par canal activée. Le graphe q8 comprend les embeddings quantifiés. [Export Optimum](https://huggingface.co/docs/optimum-onnx/onnx/usage_guides/export_a_model) · [Quantification ONNX Runtime](https://onnxruntime.ai/docs/performance/quantization.html)

## Construire et vérifier le bundle

Utiliser Python 3.12 arm64 et l’environnement d’export séparé. Le cache Hugging Face doit déjà contenir la révision source du pilote. Le dossier de sortie doit être nouveau.

```bash
/opt/homebrew/bin/python3.12 -m venv runs/.venv-export-e1
runs/.venv-export-e1/bin/python -m pip install -r requirements-export.lock.txt
runs/.venv-export-e1/bin/python -m pip check
export HF_HOME="$PWD/runs/hf-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
runs/.venv-export-e1/bin/python -m src.lessive_ner.export --out runs/export-e1
runs/.venv-export-e1/bin/python -m src.lessive_ner.export_quality \
  --export runs/export-e1 --manifest data/corpus-synthetique-v1/manifest.json \
  > runs/export-e1/qualite.json
```

Importer le dossier `runs/export-e1/models/nbocquet/lessive-ner-e1/` dans Lessive. Il contient exactement les quatre fichiers JSON et `onnx/model_quantized.onnx`. Les empreintes, les versions, les attributions et le graphe FP32 figurent à côté du dossier importable. Le bundle totalise **113 647 461 octets**. Les deux graphes passent le contrôleur ONNX et les poids sont incorporés dans chaque fichier. Les deux tables de classes et les identifiants du vocabulaire et des tokens spéciaux concordent avec la source.

## Parité et écart E0/E1

Sur cinq formes d’entrée entre 5 et 512 tokens, avec des lots de un et deux et du padding, le plus grand écart absolu PyTorch / ONNX FP32 est **1,89 × 10⁻⁵**, pour une tolérance de 10⁻⁴. Les classes argmax coïncident sur tous les tokens actifs.

Sur les 300 documents de validation, le rappel PERSON français passe de 205/225 en FP32 à 204/225 en q8, soit un recul de 0,44 point. Sur les 40 cas critiques, le moteur Lessive conserve la couverture de 27 mentions PERSON sur 32 après résolution des conflits, tous types confondus. Aucune mention couverte avec E1 FP32 ne devient incomplète avec E1 q8. La comparaison repose sur les détections finales du moteur, tandis que le ticket #8 mesurera les intervalles réellement remplacés.

Sur les 361 cas de régression de Lessive 0.3.0, les deux témoins ont été rejoués dans le même moteur Node 26.15.1 sur CPU. Le tableau montre les comptes exacts combinant règles et modèle.

| Mesure | E0 Xenova q8 | E1 q8 |
|---|---:|---:|
| PERSON FR | 116/132 | 115/132 |
| Fausses alertes PERSON FR | 1 | 2 |
| ORGANIZATION FR | 26/32 | 27/32 |
| LOCATION FR | 38/40 | 37/40 |
| PERSON EN | 111/133 | 109/133 |
| Toutes mentions EN | 165/200 | 163/200 |

Ce témoin d’export sert à isoler l’effet de la conversion lors des essais du modèle entraîné. Le modèle distribué par Lessive reste Xenova q8.

## Recette du navigateur

La recette utilise une copie de Lessive au tag `v0.3.0`, une compilation web locale et des profils temporaires. Playwright 1.66.1 lance Chrome et WebKit. Le script importe chaque dossier depuis les réglages, vérifie le chargement du worker WASM et compare les bornes, types et sources des détections avec Node. Il vérifie aussi le rechargement hors ligne après mise en cache. Les profils et les mesures agrégées restent locaux. [Sélection de dossier avec Playwright](https://playwright.dev/docs/input#upload-files)

```bash
node scripts/check_export_browser.mjs /chemin/lessive-0.3.0 /chemin/dist \
  /chemin/node_modules/playwright /chemin/models/Xenova/camembert-ner \
  runs/export-e1/models/nbocquet/lessive-ner-e1 chrome,webkit \
  > runs/export-e1/navigateurs.json
```

Les mesures à chaud comprennent cinq préchauffages puis 30 répétitions par taille, à 250, 1 000 et 10 000 unités UTF-16. En navigateur, la durée démarre à l’envoi au worker et s’arrête à son résultat. La mesure à froid inclut le premier chargement du modèle après l’import. `LESSIVE_EXPORT_SMOKE=1` exécute les vérifications avec les mêmes cas en omettant les séries de chronométrage.

Les mesures suivantes sont en millisecondes. Chaque case présente la médiane puis le p95.

| Moteur | Taille UTF-16 | E0 médiane / p95 | E1 médiane / p95 | Ratio p95 E1/E0 |
|---|---:|---:|---:|---:|
| Node CPU, alterné | 250 | 11,7 / 15,6 | 11,5 / 13,7 | 0,88 |
| Node CPU, alterné | 1 000 | 36,3 / 49,5 | 34,3 / 45,3 | 0,91 |
| Node CPU, alterné | 10 000 | 352,3 / 375,1 | 352,7 / 381,4 | 1,02 |
| Chrome WASM | 250 | 178,7 / 180,0 | 188,8 / 191,8 | 1,07 |
| Chrome WASM | 1 000 | 624,1 / 655,0 | 638,8 / 669,1 | 1,02 |
| Chrome WASM | 10 000 | 6 769,3 / 6 908,7 | 8 069,6 / 9 768,7 | 1,41 |
| WebKit WASM | 250 | 222,5 / 229,0 | 193,0 / 223,0 | 0,97 |
| WebKit WASM | 1 000 | 751,0 / 829,0 | 655,0 / 688,0 | 0,83 |
| WebKit WASM | 10 000 | 7 334,0 / 9 871,0 | 6 748,0 / 6 883,0 | 0,70 |

Le premier résultat à froid a pris 665 ms pour E0 et 642 ms pour E1 dans Chrome 159.0.8154.113, et 674 ms puis 642 ms dans WebKit 27.2. Les deux bundles se rechargent hors ligne dans les deux navigateurs. Le fichier WASM chargé vient de la compilation locale de Lessive. Aucune requête externe de l’application n’a été observée.

Les mesures du tableau pour Node reprennent un rejeu effectué après l’arrêt des navigateurs, avec les mêmes textes et les réglages par défaut de Lessive. Les deux modèles sont chargés en mémoire et l’ordre de passage est alterné à chaque répétition. Les séries Chrome E1 et WebKit E0 se recoupent partiellement dans le temps. Le p95 Chrome relevé sur 10 000 unités dépasse le seuil de diffusion de 1,25 dans ces conditions. La latence navigateur reste à confirmer dans des séries isolées avant diffusion. E1 conserve son rôle de témoin technique.

Les détections ont les mêmes bornes, types et sources que Node sur cinq des six cas dans chaque navigateur et pour chaque témoin. Le même cas diverge dans les deux navigateurs. Dans le relevé détaillé WebKit, E0 présente une détection manquante et une supplémentaire par rapport à Node sur ce cas. E1 présente une détection manquante.

Safari natif reste à vérifier. Son WebDriver refuse la session tant que l’automatisation distante est désactivée. Les vérifications WebKit ont été réalisées dans le moteur fourni par Playwright.
