# Expériences E2 et E3

E2 adapte toutes les couches du CamemBERT source `Jean-Baptiste/camembert-ner@ef35fe7767c1dad71f5c853838cdd80d0b3441ed` sur 2 000 exemples synthétiques. Le profil `configs/m5.json` fixe le taux d’apprentissage à 1e-5, les fenêtres à 256 tokens avec un recouvrement de 48, les micro-lots à 2 et l’accumulation à 8. Il prévoit 375 mises à jour au plus, avec un arrêt après deux validations sans progrès. E3 devait reprendre le même profil à 5e-6 en cas d’instabilité, d’absence de checkpoint admissible ou de recul du rappel exact PERSON en anglais par rapport au modèle source sur les 300 documents de validation.

Le choix du réglage à la graine 42 privilégie le rappel exact PERSON en français puis le F1 global du modèle entraîné. Le même réglage est ensuite rejoué aux graines 43 et 44. Appliquer aux modèles seuls les seuils de sélection du profil M5, en FP32 pendant l’entraînement puis en q8 après export. Vérifier aussi les contrôles de conversion. Départager les exports admissibles sur la même validation avec les packs et le moteur de Lessive 0.3.0, par rappel exact PERSON français, F1 global puis graine la plus petite.

Le protocole local préliminaire répétait les seuils de précision et d’anglais sur la combinaison Lessive en validation. Cette règle a été corrigée après le premier rejeu de validation, avant le gel et tout accès au test indépendant ou à la régression connue. La correction suit les périmètres des sections 5 et 6 des spécifications. Les règles de classement et les seuils du test indépendant restent ceux du projet.

Les graphes FP32 et q8 sont exportés avec l’environnement verrouillé de l’[expérience E1](export-e1.md), depuis le meilleur checkpoint local en Safetensors.

```bash
python -m src.lessive_ner.export --run runs/e2-s42 --out runs/export-e2-s42
python -m src.lessive_ner.export_quality --export runs/export-e2-s42 \
  --manifest data/corpus-synthetique-v1/manifest.json
```

## Entraînement Metal

Les trois essais mesurés ont tourné en série sur le même Apple M5 à 10 cœurs et 24 Gio, avec le code `7785864ad2dbcaffe1d09cf3f60a37e3b9b9a23b8af6fb131256c3d2c3929bce`. Les contrôles au départ, à l’arrivée et toutes les 30 secondes ont relevé le secteur, l’économie d’énergie désactivée et aucune alerte thermique ou de performance. La batterie se chargeait. macOS n’a pas fourni de limite de fréquence chiffrée. La charge système à une minute est un indicateur de l’activité du poste. Elle a atteint 3,90 pendant la dernière répétition.

| Graine | Mises à jour | Meilleur checkpoint | Moyenne sur 50 mises à jour (s) | Durée totale (s) | Batterie | Charge à 1 min |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 250 | 125 | 0,3717 | 104,7 | 65–67 % | 1,35–2,05 |
| 43 | 375 | 375 | 0,3772 | 161,2 | 67–69 % | 1,48–1,94 |
| 44 | 375 | 250 | 0,3859 | 165,9 | 69–71 % | 1,70–3,90 |

Le chronométrage par mise à jour utilise une synchronisation MPS et couvre les mises à jour 11 à 60. La moyenne la plus haute est 3,8 % au-dessus de la plus basse. La durée totale inclut les validations et sauvegardes. Un démarrage arrêté à 21 mises à jour pour corriger le suivi des conditions est exclu des mesures.

## Validation du modèle entraîné en FP32

| Graine | Précision PERSON FR | Rappel PERSON FR | Rappel PERSON EN | F1 exact global |
|---|---:|---:|---:|---:|
| 42 | 100,00 % | 99,56 % | 100,00 % | 98,63 % |
| 43 | 99,55 % | 99,11 % | 98,96 % | 98,31 % |
| 44 | 100,00 % | 99,56 % | 98,96 % | 98,31 % |
| Moyenne | 99,85 % | 99,41 % | 99,31 % | 98,42 % |
| Étendue | 99,55–100,00 % | 99,11–99,56 % | 98,96–100,00 % | 98,31–98,63 % |

E2 a produit des checkpoints admissibles avec des pertes finies. À la graine 42, le meilleur checkpoint a retrouvé exactement 96/96 personnes en anglais contre 74/96 pour le modèle source. Les conditions prévues pour lancer E3 n’ont pas été rencontrées.

## Conversion, validation dans Lessive et gel

Les trois exports CPU passent la parité PyTorch / ONNX FP32 sur cinq formes d’entrée. L’écart maximal des logits est de 3,51 × 10⁻⁵, sans changement de classe active. Chaque bundle q8 pèse 113 646 123 octets. Les trois modèles seuls q8 franchissent les seuils du profil M5. La conversion perd au plus 0,45 point de rappel PERSON en français. Aucune des 32 mentions PERSON des 40 cas critiques ne redevient incomplète entre FP32 et q8, dans l’évaluation ONNX ou dans Lessive après résolution des conflits.

| Modèle avec packs dans Lessive 0.3.0 | Précision PERSON FR | Rappel PERSON FR | Rappel PERSON EN | Documents résiduels EN | F1 exact global |
|---|---:|---:|---:|---:|---:|
| E0 | 67,08 % | 72,44 % | 59,38 % | 32 | 71,40 % |
| E2 · 42 | 82,73 % | 80,89 % | 80,21 % | 19 | 86,54 % |
| E2 · 43 | 82,65 % | 80,44 % | 80,21 % | 19 | 86,61 % |
| E2 · 44 | 82,35 % | 80,89 % | 80,21 % | 19 | 86,45 % |

Les graines 42 et 44 retrouvent exactement 182/225 personnes françaises dans le moteur. Le F1 global départage en faveur de la graine 42. Le gel du 30 décembre 2026 à 07:49:08 UTC fixe le checkpoint à la mise à jour 125 et enregistre les empreintes des cinq fichiers importables. Le SHA-256 du graphe q8 sélectionné est `20bbbd8abd6f9144b1a7d48b4d0e24471eed850ea3c0e217c57e501d98bdea78`.

## Régression publiée

Le moteur épinglé à Lessive 0.3.0 (`c6e5490947aca6fd0268500e456b4c3ac98f1eef`) a évalué le bundle gelé sur les 361 documents de régression. Les empreintes des corpus, du témoin E0 et du candidat ont été vérifiées.

| Mesure combinée | E0 | E2 · 42 | Seuil |
|---|---:|---:|---:|
| FR · PERSON exactes | 116/132 | 121/132 | ≥ 121/132 |
| FR · fausses alertes PERSON | 1 | 0 | ≤ 3 |
| FR · ORGANIZATION exactes | 26/32 | 27/32 | ≥ 26/32 |
| FR · LOCATION exactes | 38/40 | 38/40 | ≥ 38/40 |
| EN · PERSON exactes | 111/133 | 120/133 | ≥ 110/133 |
| EN · mentions exactes | 165/200 | 174/200 | ≥ 163/200 |
| EN · fausses alertes tous types évalués | 20 | 16 | ≤ 22 |

Tous les seuils de régression sont franchis. Les mentions PERSON incomplètes passent de 15 à 10 en français et de 16 à 10 en anglais. Le surmasquage passe de 88 à 68 caractères pour les trois types évalués et de 283 à 263 tous remplacements confondus.

## Test indépendant et décision

Le bundle gelé a été évalué une seule fois sur les 300 documents indépendants après vérification de leur empreinte. Les métriques mesurent les remplacements réellement appliqués par Lessive avec les packs activés.

| Mesure combinée | E0 | E2 · 42 | Seuil |
|---|---:|---:|---|
| FR · PERSON incomplètement couvertes | 67/320 | 41/320 | Réduction relative ≥ 20 % |
| FR · précision exacte PERSON | 251/269 (93,31 %) | 279/290 (96,21 %) | ≥ 97 % et recul ≤ 1 point |
| FR · documents avec un nom résiduel | 57 | 36 | Suivi |
| EN · rappel exact PERSON | 113/160 (70,63 %) | 139/160 (86,88 %) | Recul ≤ 2 points |
| EN · documents avec un nom résiduel | 34 | 18 | Aucune augmentation |

La réduction relative des mentions PERSON françaises incomplètes atteint 38,81 %, avec un intervalle bootstrap apparié à 95 % de [28,36 %, 50,77 %]. Le gain absolu est de 8,13 points, avec un intervalle à 95 % de [5,18, 11,56] points. Le bootstrap repose sur 2 000 tirages et 104 groupes français. En français, les mentions partiellement couvertes passent de 12 à 5 et les visibles de 55 à 36. En anglais, les partielles restent à 3 et les visibles passent de 34 à 16.

Le surmasquage total passe de 46 à 36 caractères hors annotation sur 21 134. Il monte de 8 à 14 caractères en français et baisse de 38 à 22 en anglais. Ces comptes incluent tous les remplacements.

**Conserver E0 dans Lessive.** E2 améliore la couverture française et les mesures anglaises. Sa précision exacte en français reste à 0,79 point sous le plancher convenu. Le candidat reste local. La latence p95, la compatibilité navigateur du candidat et l’absence de requête externe dans ces environnements n’ont pas été mesurées. Aucun poids ni corpus n’est publié.
