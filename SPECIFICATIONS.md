# Lessive-NER · Cahier des charges et plan d’exécution

Version de travail 0.1 · 29 décembre 2026 · dépôt envisagé `nbocquet/lessive-ner`

**Décision proposée** — poursuivre l’entraînement de `Jean-Baptiste/camembert-ner` sur des documents professionnels fictifs. Conserver le tokenizer, les cinq sorties et les trois catégories exploitées par Lessive. Comparer les résultats dans l’application complète avant de changer le modèle fourni. Première priorité, réduire les noms de personnes laissés en clair.

## 1. Périmètre et responsabilités

| Utilisateur | Besoin | Preuve attendue |
|---|---|---|
| Mainteneur | Refaire un entraînement sur son Mac | Révision source, paramètres, environnement, empreinte du corpus et courbes enregistrés |
| Annotateur | Corriger une mention ambiguë | Document fictif, identifiant stable, bornes vérifiées et arbitrage documenté |
| Intégrateur | Essayer un candidat sans changer Lessive | Dossier local q8, test Node puis import dans le navigateur |
| Utilisateur | Réduire les oublis sans perdre la lisibilité | Moins de mentions incomplètes, faux positifs maîtrisés, relecture maintenue |

Le dépôt Python produit des poids et des mesures. Lessive conserve la segmentation, la localisation des mots, les filtres de contexte, les packs, la résolution des conflits, les pseudonymes et la réidentification. Aucun service d’inférence, API, collecte de corrections utilisateur ou changement de CSP. Les identifiants structurés, téléphones, AVS, NIR et IBAN restent du ressort des règles. Les rôles, diagnostics et relations de parenté ne sont pas couverts. La pseudonymisation ne garantit pas l’anonymat.

**Pourquoi commencer ainsi** — dans `src/ner/postprocess.ts`, les catégories inconnues et MISC sont ignorées. Ajouter LOGIN ou ETABLISSEMENT exigerait un travail distinct d’intégration. Une école nommée est traitée comme organisation. Un site géographique est un lieu. Le modèle Xenova q8 existant sert de témoin et reste disponible pour le retour arrière.

## 2. Point de départ mesuré sur le Mac

Le témoin actuel est Xenova q8 évalué sur CPU avec Lessive `v0.3.0` (`c6e5490947aca6fd0268500e456b4c3ac98f1eef`), Node 26.15.1, Transformers.js 4.3.2 et ONNX Runtime Node 1.30.0. Le corpus publié compte 184 phrases françaises et 177 anglaises, toutes synthétiques. Le tableau utilise les **bornes exactes et le bon type** après combinaison des packs et du modèle. Les comptes détaillés et les empreintes des corpus publiés figurent dans [le témoin actuel](docs/reference.json).

| Langue et type | Trouvées / attendues | Oublis | Fausses alertes | Précision | Rappel |
|---|---:|---:|---:|---:|---:|
| FR personnes | 116 / 132 | 16 | 1 | 99,1 % | 87,9 % |
| FR organisations | 26 / 32 | 6 | 6 | 81,2 % | 81,2 % |
| FR lieux | 38 / 40 | 2 | 7 | 84,4 % | 95,0 % |
| FR total | 180 / 204 | 24 | 14 | 92,8 % | 88,2 % |
| EN personnes | 111 / 133 | 22 | 3 | 97,4 % | 83,5 % |
| EN total | 165 / 200 | 35 | 20 | 89,2 % | 82,5 % |

Pour les personnes en français, le NER seul retrouve exactement 105 mentions et les règles seules 87. Un écart de bornes peut produire simultanément une fausse alerte et un oubli. La mesure de couverture après masquage est définie au § 6. Sur ce corpus court, l’analyse complète a pris environ 4 ms par phrase sur CPU.

**Rejeu sur les 313 cas historiques.** Le ticket 01 a reproduit les 48 triplets VP, FP et FN sur Lessive `e0306e85e69c8436129baec306cde50c608ebe59`. Les [comptes initiaux](docs/reference-initial.json) restent archivés. Le ticket 11 a rejoué ces 313 cas à l’identique sur `v0.3.0`, puis évalué le corpus publié, qui ajoute 24 cas par langue sans changer les lignes historiques. Sur le lot historique, le moteur combiné conserve 109/125 personnes exactes en français et 104/126 en anglais. En français, il retrouve une organisation de plus et produit deux fausses alertes de lieu de moins. Le fichier ONNX a la même empreinte sur les deux mesures.

Empreintes SHA-256 du lot historique et du fichier ONNX commun.

```text
fr     b5276f5354b74e7791c1bcfcdc961f073c2e62439577ef6cb76fa3bb088e8d7e
en     847e98a2b2f36942d08b489a5fd4f9453cde50b5ed25ae285b8ed7d48b9a63ad
ONNX   43507a27e7e5500b5e197c8c7de803bc94bcc29ce156fcbb19bda18ed322960d
```

## 3. Premier essai sur le Mac

Configuration constatée sur la machine cible — Apple M5, 10 cœurs CPU, 24 Go unifiés, macOS 27.3 arm64, environ 155 Gio disponibles. Python 3.12.16 Homebrew coexiste avec Python système 3.9.6. Utiliser le chemin explicite ci-dessous. Prévoir par prudence 15 Gio pour l’environnement, les poids, deux sauvegardes et les exports. Vérifier la place avant une série d’essais.

Depuis le dossier décompressé, exécuter les commandes par bloc. La création du venv isole les dépendances. Les paquets et le premier téléchargement des poids nécessitent Internet. Aucun compte GitHub ou envoi du corpus n’est requis.

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mps.lock.txt
python -m pip check
python -c 'import torch,platform; print(platform.machine(),torch.__version__,torch.backends.mps.is_available())'
python -m unittest discover -s tests -v
python scripts/pilot.py --check-data
```

Sur la machine cible, Python indique arm64 et MPS est disponible. La suite standard vérifie cinq tests et réserve le test d’intégration au checkpoint local. Le contrôle des données vérifie 38 exemples. Si MPS est indisponible, vérifier l’interpréteur et la distribution PyTorch. Un essai avec `--device cpu --steps 2 --out runs/cpu` permet d’isoler le problème.

```bash
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/runs/hf-cache"
python scripts/pilot.py --revision ef35fe7767c1dad71f5c853838cdd80d0b3441ed --steps 10 --batch 2 --out runs/mps01
python -m pip freeze > runs/mps01/environment.txt
python -c 'import json; d=json.load(open("runs/mps01/pilot.json")); print(d["revision"], d["seconds"], d["loss"])'
```

Le pilote télécharge la source Safetensors, contrôle les classes, annote tous les sous-mots utiles, exécute AdamW en pleine précision et sauvegarde modèle, tokenizer et mesures. Vérifier que la perte reste finie, que les poids sont rechargeables et que le fichier de mesures indique mps. Une perte fluctuante sur dix pas ne permet aucune conclusion de qualité. Pour rejouer avec le cache :

```bash
REV=$(python -c 'import json; print(json.load(open("runs/mps01/pilot.json"))["revision"])')
HF_HUB_OFFLINE=1 python scripts/pilot.py --revision "$REV" --out runs/mps02
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LESSIVE_NER_PILOT_DIR=runs/mps02 \
  python -m unittest discover -s tests -v
```

Ne pas écraser un dossier existant. Si la mémoire devient critique, réduire le lot à 1, fermer les tâches lourdes et suivre la pression mémoire et le swap dans Moniteur d’activité. Ne pas désactiver les protections mémoire MPS. Si une opération n’est pas prise en charge, identifier l’opérateur et comparer au CPU avant de tester un repli explicite. Aucun gain GPU n’est présumé.

**Bilan du ticket 02.** Le [verrou MPS](requirements-mps.lock.txt) a été réinstallé dans un venv neuf sur macOS 27.3 arm64 avec Python 3.12.16, PyTorch 2.16.0 et Transformers 4.57.6. `pip check` a réussi. Le premier chargement du tokenizer a révélé une dépendance à `protobuf` pour convertir le modèle SentencePiece. Le test d’intégration recharge désormais le tokenizer source depuis le cache et le checkpoint depuis le dossier local, vérifie les cinq classes dans leur ordre d’origine et contrôle que l’inférence MPS produit des logits finis sur une entrée fictive.

Les deux essais MPS de dix pas, lot de deux et graine 42, ont pris 2,57 s et 1,25 s pour les mises à jour. Toutes les pertes sont finies et l’écart maximal entre répétitions est de 4,17 × 10⁻⁷. Pendant la répétition, quatorze relevés de `memory_pressure -Q` indiquaient 50 à 60 % de mémoire libre selon macOS et aucun swap utilisé. Le test d’intégration a réussi sur les deux checkpoints avec le mode hors ligne activé. Les poids, le cache et les mesures détaillées sont conservés sous `runs/`. L’export q8 et la recette navigateur restent à exécuter au ticket 07.

## 4. Données et guide d’annotation

### Format normalisé

Un document par ligne JSONL UTF-8. Les indices du corpus Python comptent les points de code, début inclus, fin exclue. Conserver strictement le texte, les retours à la ligne et les accents. L’exemple ci-dessous est inventé.

```json
{"id":"fr-m001","lang":"fr","domain":"mail","family":"relance-01","group":"fil-0001","source":"synthetic","text":"📩 Zoé rejoint Novalpe à Onex.","entities":[{"start":2,"end":5,"type":"PERSON"},{"start":14,"end":21,"type":"ORGANIZATION"},{"start":24,"end":28,"type":"LOCATION"}]}
```

Le validateur rejette les identifiants répétés, catégories inconnues, intervalles vides, espaces de bord, chevauchements, indices hors texte et doublons entre partitions. Exiger une valeur source contrôlée et une provenance par lot. Un texte sans entité porte un tableau vide. Export Lessive en unités UTF-16 avec `len(text[:i].encode("utf-16-le")) // 2` pour chaque borne. Zoé passe de [2,5) à [3,6). Tester aussi CRLF, apostrophes, espaces insécables et accents décomposés. Préserver les caractères d’origine même si le tokenizer normalise.

Le [manifeste](tests/fixtures/annotations/manifest.json) associe chaque lot à un `path` JSONL relatif au manifeste, une `partition` et une `provenance`. Le champ `source` de chaque ligne vaut `synthetic`. Le validateur compare les textes exacts entre partitions et contrôle les identifiants sur l’ensemble des lots déclarés. La commande `python -m src.lessive_ner.corpus <manifest.json>` affiche les effectifs ou la position et la nature d’une erreur, sans inclure le texte d’un document. `Utf16Offsets` convertit les bornes dans les deux sens et rejette un indice UTF-16 qui coupe une paire de substituts.

| Texte fictif | Annotation retenue |
|---|---|
| Mme Anne-Lise de Vaux | PERSON sur Anne-Lise de Vaux, titre exclu |
| MARTIN, Luc | Deux mentions PERSON distinctes si la virgule sépare les champs, sans inférer de lien |
| École du Val Bleu à Onex | ORGANIZATION sur le nom entier et LOCATION sur Onex |
| Le Rhône traverse Genève | Deux lieux |
| Réunion en salle Rhône, bâtiment B | Aucun lieu selon la convention V1 |
| Bonjour Madame, merci au service RH | Aucune personne ni organisation nommée |
| Le compte de sami a été restauré | PERSON si le contexte désigne une personne, arbitrer si seul le login est attesté |

Un référent explicite prime sur la casse. Ne pas imbriquer de lieu dans un nom d’organisation. Annoter chaque répétition. Traiter les acronymes institutionnels identifiables comme organisations et les simples libellés de champs comme négatifs. Faire relire en double 10 % du lot et tous les désaccords. Calculer le F1 exact entre annotateurs avant arbitrage, réviser les règles si inférieur à 0,95. Ce seuil est une cible de travail.

Les [arbitrages sur 50 documents fictifs](docs/arbitrages-annotations.md) explicitent ces décisions. Ce lot sert à vérifier le guide et reste hors des partitions d’entraînement, de validation et de test indépendant.

Le [rejeu des noms critiques](docs/noms-critiques.md) documente six familles et deux types de contre-exemples. Il distingue le lot de régression des scénarios indépendants proposés pour l’apprentissage. Le [gel du test indépendant](docs/test-independant.md) fixe le lot local, ses effectifs par famille et les empreintes à vérifier avant évaluation.

### Construction et indépendance

1. Écrire des scénarios fictifs à champs typés. Calculer les bornes pendant l’insertion. Un LLM peut proposer des gabarits sans données privées. Contrôler les entités implicites oubliées, la diversité et les droits des lexiques.
2. Préparer un premier lot de 2 000 extraits d’apprentissage et 300 de validation, puis un test indépendant de 300 documents rédigés ou vérifiés à la main. Viser 70 % FR et 30 % EN en apprentissage, 200 FR et 100 EN en test. Inclure environ 20 % de négatifs et au moins 300 mentions PERSON françaises au test. Étendre le test si nécessaire.
3. Répartir l’apprentissage entre courriels et signatures (35 %), RH et école (25 %), administration et assurance (20 %), tickets IT (10 %) et comptes rendus (10 %). Varier langue, orthographe, ordre des noms, abréviations, fautes et longueur. Insérer des couples ambigus comme une salle et un fleuve de même nom.
4. Affecter d’abord les familles, fils, identités fictives et organisations à une partition unique. Garder les variantes d’un scénario ensemble. Contrôler les doublons après remplacement des valeurs par leurs types, puis les quasi-doublons par similarité des suites de cinq mots. Examiner les paires au-dessus de 0,8 de Jaccard. Geler les manifestes et leurs empreintes.
5. Conserver les 361 phrases de Lessive `v0.3.0` et les exemples de Lessive comme régression externe connue. Ne jamais en dériver des variantes d’apprentissage. Les 38 phrases du pilote restent hors validation et test. Ne consulter le test indépendant qu’après gel du candidat. Si le test sert à orienter une correction, renouveler la partie exposée avant la décision suivante.

Les partitions v1 sont produites par le [générateur synthétique](docs/corpus-synthetique.md). Le manifeste local et le rapport versionné identifient les fichiers et leurs empreintes à vérifier avant entraînement.

## 5. Architecture et protocole d’entraînement

Le squelette contient `scripts/pilot.py`, `scripts/compare.py`, les tests, le workflow et la mesure initiale. Architecture cible à développer par tickets :

```text
configs/             paramètres versionnés, profils pilot / m5 / export
src/lessive_ner/
  corpus.py          génération, contrôle JSONL, séparation, manifestes
  alignment.py       offsets, fenêtres, conversions UTF-16
  train.py           MPS / CPU, reprise, sélection du checkpoint
  metrics.py         mentions, couverture complète, analyse par domaine
  export.py          conversion FP32, quantification q8, contrôle du bundle
  release.py         manifeste, licences, fiche modèle et empreintes
tests/               tests unités, contrats, intégration et régressions
data/                données locales ignorées par Git
runs/<id>/           paramètres, environnement, courbes, checkpoints, métriques
models/nbocquet/lessive-ner/   candidat local, ignoré par Git
```

**Contrat des classes** — 0 O, 1 I-LOC, 2 I-PER, 3 I-MISC, 4 I-ORG. Conserver la tête existante. MISC reste disponible pour la compatibilité, sans annotation métier dédiée. Surveiller les confusions MISC/O. Ne pas initialiser une nouvelle tête au premier essai. Pour les sous-mots, appliquer la classe de la mention à chaque fragment, ignorer padding et tokens spéciaux avec -100. Écarter et compter les frontières réellement ambiguës. Interdire toute troncature silencieuse. Sur les textes longs, utiliser des fenêtres avec recouvrement de 48 tokens, confier chaque mention entière à une seule fenêtre pour la perte et masquer les doublons. Signaler les mentions plus longues que la fenêtre.

| Paramètre | Premier entraînement métier proposé |
|---|---|
| Source | Révision figée du modèle original, jamais les poids du pilote |
| Calcul | MPS, FP32, graine 42, pas de suivi externe |
| Longueur | 256 tokens avec padding dynamique |
| Lot | 2 exemples, accumulation sur 8 micro-lots, lot effectif 16 |
| Optimisation | AdamW, LR 1e-5, décroissance linéaire, chauffe 6 %, weight decay 0,01, norme max 1 |
| Durée | 3 époques maximum, validation chaque demi-époque, arrêt après deux évaluations sans gain |
| Sélection | Meilleur rappel exact PERSON FR respectant les seuils de précision et d’anglais sur validation, départage au F1 global |
| Sauvegarde | Meilleur et dernier seulement, état de l’optimiseur, du scheduler et des générateurs aléatoires inclus |

Pour 2 000 fenêtres, compter 125 mises à jour par époque et 375 au maximum. Diviser la perte par le nombre réel de micro-lots du groupe, y compris le dernier. Mesurer après 10 mises à jour de chauffe le temps de 50 mises à jour complètes, avec synchronisation MPS. Estimer la durée par temps moyen multiplié par les mises à jour restantes, puis ajouter validation et sauvegardes. Le pilote court n’a pas les mêmes longueurs ni la même accumulation.

Le [profil M5](configs/m5.json) et la [recette d’entraînement et de reprise](docs/entrainement.md) décrivent l’implémentation du ticket 06. La validation de la boucle porte sur le modèle seul et réserve l’évaluation de la protection dans Lessive aux tickets d’intégration.

**Plan d’expériences** — E0 Xenova q8 actuel. E1 modèle source réexporté sans apprentissage pour isoler l’effet de la conversion. E2 fine-tuning complet avec les paramètres ci-dessus. E3 même corpus avec LR 5e-6 si oubli de l’anglais ou instabilité. Si les noms peu fréquents restent faibles, enrichir les scénarios plutôt que répéter les mêmes phrases. Rejouer le meilleur réglage avec trois graines (42, 43, 44), rapporter moyenne et étendue sur validation. Choisir la graine avant le test final. Ne passer à 10 000 exemples que si les erreurs résiduelles le justifient. Le [bilan E2 / E3](docs/experiences-e2-e3.md) consigne les essais et la décision.

À chaque essai conserver les versions du code et du modèle, l’empreinte des données, les paramètres, pertes, temps, consommation mémoire et métriques agrégées. Aucun texte dans les logs. En cas d’interruption, restaurer à la frontière d’une mise à jour et vérifier la cohérence du manifeste. Si les empreintes divergent, créer un nouvel essai.

## 6. Évaluation et décision de mise en service

Comparer sur les mêmes documents les règles seules, le modèle seul et la combinaison. Mesurer par langue, domaine et type. Faire un appariement un-à-un exact sur type et bornes. Rappel = VP / (VP + FN), précision = VP / (VP + FP), F1 = moyenne harmonique. Afficher les effectifs et signaler les dénominateurs nuls. Le recouvrement reste un diagnostic secondaire.

**Mesure de protection** — sur le texte original, réunir les intervalles réellement remplacés après résolution des conflits, toutes catégories activées. Pour chaque mention attendue, vérifier que tous ses caractères non blancs sont couverts. Compter séparément les mentions partiellement masquées, entièrement visibles, mal classées et les documents ayant au moins un reste de nom. Si « Anne-Lise Dupont » devient « PERSONNE_001 Dupont », la mention échoue même si elle est détectée par recouvrement. Contrôler aussi les caractères masqués en excès pour éviter qu’un masquage trop large soit récompensé.

Le [harnais de couverture](docs/couverture.md) applique le masquage du moteur Lessive et compare ses intervalles sur un JSONL externe ou sur la régression publiée. Il rapporte la couverture, le surmasquage et le bootstrap apparié sans enregistrer le texte.

### Seuils figés avant les essais

| Contrôle | Critère de passage |
|---|---|
| Régression connue FR, combinaison q8 | Au moins 121/132 personnes exactes, au plus 3 fausses alertes PERSON, au moins 26/32 organisations et 38/40 lieux exacts |
| Régression connue EN | Au moins 110/133 personnes, au moins 163/200 mentions exactes, au plus 22 fausses alertes totales |
| Test indépendant FR | Réduire les mentions PERSON incomplètement couvertes d’au moins 20 % relativement au témoin, précision exacte PERSON ≥ 97 % et recul ≤ 1 point |
| Test indépendant EN | Recul de rappel exact PERSON ≤ 2 points, sans hausse du nombre de documents avec un nom résiduel |
| Conversion | Perte de rappel exact PERSON FR ≤ 1 point de FP32 à q8 sur validation, aucune nouvelle fuite sur les cas critiques gelés |
| Usage local | Candidat ≤ 125 Mo décimaux au total, latence p95 à chaud ≤ 1,25 fois le témoin sur chaque environnement cible, aucune requête externe |

Les seuils du corpus connu reprennent les marges en nombre de mentions par rapport au témoin `v0.3.0`. En français, demander cinq personnes exactes de plus, tolérer deux fausses alertes PERSON supplémentaires et maintenir le nombre d’organisations et de lieux exacts. En anglais, tolérer une personne exacte et deux mentions exactes de moins, ainsi que deux fausses alertes totales supplémentaires.

Appliquer les seuils avant arrondi. Pour le gain français, le dénominateur est le nombre de mentions PERSON incomplètement couvertes par le témoin. S’il vaut zéro, exiger zéro mention incomplètement couverte et compléter le lot difficile avant de conclure à un gain. Pour la conversion, une mention entièrement couverte en FP32 sur les 40 cas critiques doit rester couverte en q8. Le [verrou](docs/test-independant-v1.json) conserve l’empreinte de ces cas et celle du test indépendant.

Estimer l’incertitude du gain de couverture par bootstrap apparié sur les groupes de documents dans chaque langue, avec 2 000 tirages et un intervalle à 95 %. Signaler les petits effectifs. Si l’intervalle du gain français inclut zéro, conserver le candidat en expérimentation locale et étendre la validation indépendante.

## 7. Export, intégration et retour arrière

Le [témoin E1](docs/export-e1.md) utilise un environnement d’export séparé, verrouillé dans `requirements-export.lock.txt`. Pour exporter le meilleur checkpoint Safetensors d’un entraînement local, utiliser le même environnement.

```bash
python -m src.lessive_ner.export --run runs/e2 --out runs/export-e2
```

Vérifier le graphe avec ONNX, tester des longueurs variables, comparer logits et classes PyTorch/ONNX FP32 sur les mêmes entrées. Viser un écart absolu maximum de 1e-4 en FP32 et inspecter les divergences de classes. Puis quantifier dynamiquement avec ONNX Runtime, tester MatMul et la quantification des embeddings si nécessaire pour la taille. Contrôler les opérateurs sur WASM. Vérifier qu’aucun poids externe n’est requis. Mesurer la qualité après conversion. Si le bundle dépasse le budget ou échoue sous WASM, conserver le modèle précédent.

Le dossier importable contient uniquement les cinq fichiers suivants. Plafonds observés dans `src/web/model-limits.ts` de Lessive.

| Fichier | Limite |
|---|---:|
| config.json | 1 Mio |
| tokenizer.json | 32 Mio |
| tokenizer_config.json | 1 Mio |
| special_tokens_map.json | 1 Mio |
| onnx/model_quantized.onnx | 512 Mio |

Plafond cumulé 550 Mio. Conserver les fichiers du tokenizer compatible, vérifier les IDs de tokens et les deux tables de classes. Stocker manifeste SHA-256, attribution, licences, fiche modèle, rapports et limites à côté du dossier importable. Ne pas y mélanger le modèle FP32. Tester le chemin de chargement réel, car les fichiers produits peuvent varier selon les versions de Transformers.

### Comparaison locale après création du candidat

Depuis la racine de Lessive-NER, utiliser le venv Python, Node 26 et une copie de Lessive au tag `v0.3.0` avec ses dépendances et le modèle de référence installés. Utiliser cette même version et les mêmes corpus pour chaque candidat.

```bash
ROOT="$PWD"
LESSIVE="$ROOT/runs/lessive-v0.3.0"
mkdir -p "$ROOT/runs/comparison"
(
  set -e
  cd "$LESSIVE"
  test "$(git rev-parse HEAD)" = c6e5490947aca6fd0268500e456b4c3ac98f1eef
  shasum -a 256 corpus/ner-fr.jsonl corpus/ner-en.jsonl models/Xenova/camembert-ner/onnx/model_quantized.onnx
  node scripts/eval/evaluate.ts --models models --model Xenova/camembert-ner --json "$ROOT/runs/comparison/ref.json"
  node scripts/eval/evaluate.ts --models "$ROOT/models" --model nbocquet/lessive-ner --json "$ROOT/runs/comparison/candidate.json"
) && python scripts/compare.py runs/comparison/ref.json runs/comparison/candidate.json
```

Le comparateur contrôle les effectifs, pas les empreintes. Vérifier celles-ci avant d’interpréter une différence. Ne pas publier les rapports bruts contenant des exemples. Le script Lessive lit ses deux corpus internes. Pour le jeu indépendant, prévoir un harnais séparé qui appelle le même moteur et les mêmes packs sur un corpus externe, sans remplacer les fichiers du dépôt.

### Recette navigateur

Dans Lessive, charger le dossier par Réglages, puis analyser les mêmes textes fictifs avec les deux modèles successivement. Vérifier les bornes, le regroupement des sous-mots, les titres et les noms répétés. Tester aux limites de segments de 1 000 unités UTF-16 avec recouvrement 100, seuil 0,5. Inclure un fil de courriels, une ligne dense et une signature CRLF. Comparer les résultats Node CPU et navigateur WASM. Vérifier Chrome et Safari, puis le rechargement hors ligne après mise en cache. Mesurer le démarrage à froid séparément, faire cinq préchauffages puis 30 répétitions par taille (250, 1 000 et 10 000 caractères) et publier médiane et p95.

Aucune modification de Lessive nécessaire pour essayer le dossier local. Une éventuelle adoption par défaut passe par une PR distincte dans Lessive, avec manifeste, empreintes, licence, tests de téléchargement, cache et retour au modèle précédent. Pour revenir en arrière en local, recharger le dossier Xenova initial. Pour une version distribuée, restaurer le manifeste et les fichiers précédents, reconstruire et vérifier le cache sur un profil déjà installé.

## 8. Tickets prêts pour GitHub

Estimations en jours de travail pour une personne, hors calcul et attente de relecture. Prévoir environ 12 à 21 jours pour une première version évaluée, à réviser après le pilote. Chaque ligne peut devenir une issue. Le numéro désigne un ordre de travail local.

| Ticket | Dépend de | Travail et condition de clôture | Charge |
|---|---|---|---:|
| 01 · Reproduire le témoin | — | Rejouer les 313 cas, conserver les comptes et empreintes. Rejeu vérifié au § 2. | 0,5 j |
| 02 · Valider MPS | — | Pilote 10 pas, rechargement hors ligne, environnement verrouillé, durée et pression mémoire relevées. | 0,5–1 j |
| 03 · Formaliser les annotations | 01 | Validateur, conversion UTF-16 aller-retour, guide arbitré sur 50 documents, tests de bornes. | 1–2 j |
| 04 · Geler le test indépendant | 03 | 300 documents contrôlés, seuils et scénarios critiques figés, double lecture de 10 %. | 2–4 j |
| 05 · Construire apprentissage et validation | 03, 04 | 2 000 + 300 extraits, manifeste de provenance, contrôle des recoupements et rapport de diversité. | 2–3 j |
| 06 · Développer la boucle métier | 02, 03 | Fenêtrage, accumulation, métriques de validation, sélection et reprise vérifiée après interruption. | 1,5–3 j |
| 07 · Exporter le témoin E1 | 02 | ONNX FP32 puis q8, test Node et import WASM, écart E0/E1 documenté. | 1–2 j |
| 08 · Mesurer la couverture finale | 01, 03 | Harnais de test externe, intervalles complets et partiels, documents résiduels, test de surmasquage et bootstrap. | 1,5–2 j |
| 09 · Comparer E2 et E3 | 05, 06, 07, 08 | Choix sur validation, répétitions, gel du candidat et décision sur test indépendant. | 1–2 j |
| 10 · Préparer la diffusion | 09 | Recette CLI et navigateur, contrôles de confidentialité, fiche modèle, licences, SHA-256 et procédure de retour vérifiée. | 1–1,5 j |

Ordre conseillé pour la première semaine — 01 et 02 le premier jour, 03 ensuite, puis 07 pour déceler tôt les incompatibilités navigateur. Commencer 04 avant la génération massive. La décision de remplacer le modèle fourni appartient au mainteneur de Lessive.

### Contrat de contribution et de publication

La CI fournie exécute seulement les tests Python sans dépendances ML, le contrôle du pilote et un essai du comparateur. Ajouter progressivement des tests du schéma, des partitions, des métriques et du bundle miniature. Aucun entraînement sur les pull requests. Exécuter les essais longs sur le Mac avec un identifiant unique. Ne jamais exposer de secrets aux contributions externes.

Avant toute diffusion, contrôler l’origine des poids, les attributions MIT du modèle source, les droits sur les lexiques et les réserves sur WikiNER consignées dans [NOTICE](NOTICE). Le code et les données inventées sont sous licence MIT ; les poids sont prévus sous la même licence. Préparer une fiche couvrant langues, périmètre, données, limites, versions, résultats par groupe, cas de fuite connus et date. Publier manuellement les poids hors du Git source, seulement après décision explicite. Aucun dépôt distant n’est nécessaire pour ces travaux.

### Premier mandat à donner à Codex

> Lis AGENTS.md et SPECIFICATIONS.md. Traite le ticket 02 dans ce dépôt. Vérifie le venv Python 3.12 arm64, installe les dépendances isolées, exécute les tests et le pilote MPS. Vérifie la réouverture du modèle local et une inférence hors ligne. Enregistre les versions qui fonctionnent et un bilan sans texte ni chemins personnels. Si un test échoue, documente la cause et ajoute une régression. Ne modifie pas Lessive et ne publie rien.

## 9. Références techniques

- [Lessive au commit inspecté](https://github.com/nbocquet/lessive/tree/e0306e85e69c8436129baec306cde50c608ebe59) — voir docs/evaluation-ner.md, docs/deploiement.md, src/ner/postprocess.ts, src/ner/options.ts, src/web/model-limits.ts et scripts/eval/evaluate.ts.
- [Modèle source Jean-Baptiste](https://huggingface.co/Jean-Baptiste/camembert-ner) et [conversion Xenova](https://huggingface.co/Xenova/camembert-ner).
- [Apple, calcul PyTorch sur Metal](https://developer.apple.com/metal/pytorch/) et [PyTorch, backend MPS](https://docs.pytorch.org/docs/stable/notes/mps.html).
- [Hugging Face, classification de tokens](https://huggingface.co/docs/transformers/tasks/token_classification). Le choix de superviser tous les sous-mots est spécifique à ce projet.
- [Optimum ONNX, export](https://huggingface.co/docs/optimum-onnx/onnx/usage_guides/export_a_model) et [ONNX Runtime, quantification](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
