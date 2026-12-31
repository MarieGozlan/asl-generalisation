# Résultats

Un dossier par version du projet. Le rapport s'appuie sur les deux dossiers V3 ; V1 et V2 gardent l'historique et
servent à l'étude préliminaire des hyperparamètres (deux exécutions de chaque réglage).

| Dossier | Contenu | Dans le rapport |
|---|---|---|
| [`v3_generalisation/`](v3_generalisation/) | entraînement sur ASL Alphabet seul, 3 graines, décembre 2026 : tableaux de synthèse, robustesse sur ASL-HG, nouvelles personnes, combinaisons image + points clés | sections 4.1 à 4.3 |
| [`fusion_v3/`](fusion_v3/) | entraînement multi-domaines (Colab, GPU T4, 1 graine) : ConvNeXt-Tiny, DINOv2, points clés enrichis, hybride, robustesse, diagnostic de la personne P3 | section 4.4 |
| [`etude_mlp/`](etude_mlp/) | hyperparamètres du modèle à points clés : 28 configurations, 3 graines, décembre 2026 | section 4.2 |
| [`fusion_v2/`](fusion_v2/) | première version multi-domaines, nouvelles personnes sur ASL-HG (modèle image), Grad-CAM, précision et latence | hyperparamètres (seconde exécution), LOSO du modèle image |
| [`v1/`](v1/) | premier lancement complet, 29/11/2026 (Colab, un run par configuration) : [`v1/README.md`](v1/README.md) | hyperparamètres (première exécution) |

## `v3_generalisation/`

Produit par `python scripts/synthese_v3.py` à partir des runs de [`scripts/runs_v3_local.sh`](../scripts/runs_v3_local.sh).
Accuracy et F1 macro en %, calculés sur **toutes** les images de test (en mode points clés, une image sans main
détectée compte comme une erreur).

- `synthese.csv` : une ligne par configuration et par jeu de test, moyenne et écart-type sur les graines
  (`n_graines` indique combien) ;
- `par_graine.csv` : le détail run par run ;
- `robustesse_asl_hg.csv` : accuracy sur 480 images d'ASL-HG dégradées (8 dégradations, niveau 3), pour quatre
  modèles image (sans augmentation, augmentation forte, label smoothing, les deux) ;
- `loso_asl_hg.csv` : accuracy sur chaque personne d'ASL-HG, laissée de côté à tour de rôle ;
- `combinaisons.csv` : modèle image seul, points clés seuls, règle « repli » (points clés si la main est
  détectée, image sinon) et règle « moyenne » (moyenne des probabilités si la main est détectée, image sinon) ;
- `synthese.png` : figure récapitulative.

Jeux de test :
- **Test par blocs** : images d'ASL Alphabet jamais vues à l'entraînement (blocs de fin de séquence), même
  personne et même décor ;
- **ASL Alphabet Test**, **ASL-HG**, **Sign MNIST** : bases entières jamais vues (Sign MNIST : cas limite,
  28 × 28 en niveaux de gris).

## `etude_mlp/`

Produit par [`scripts/etude_mlp.py`](../scripts/etude_mlp.py) : un seul réglage change à la fois, 3 graines, mêmes
données et mêmes jeux de test que `v3_generalisation/`.

- [`README.md`](etude_mlp/README.md) : les tableaux complets ;
- `etude_mlp.csv` : moyenne, écart-type et valeur p de l'écart à la référence (test de Dunnett), par configuration ;
- `confirmation.csv` : la même chose sur 10 nouvelles graines, pour les réglages qui se détachent ;
- `par_graine.csv` : les scores de chaque entraînement ;
- `correlations.csv` : corrélation de rang entre la validation et chaque jeu de test ;
- `courbes_reference.csv` : accuracy de la référence à chaque époque, sans arrêt anticipé.

## `fusion_v3/`

Les tableaux sont produits par `python -m asl.summarize` à partir des runs de
[`scripts/runs_v3_fusion.sh`](../scripts/runs_v3_fusion.sh) et de ceux de l'étude préliminaire.

- `protocoles.csv` : une ligne par expérience et par jeu de test, avec tous les réglages, l'accuracy, le F1 macro, le
  taux de détection, le nombre d'images et les latences ;
- `robustesse.csv` : accuracy sous 8 dégradations, niveaux 1, 3 et 5 ; `robustesse_niveaux.png` la résume selon le
  niveau, avec la part des photos où MediaPipe trouve la main ;
- `tous_les_resultats.csv` : les deux réunis ;
- `pareto_simplifie.png` : accuracy sur Roboflow selon la latence des modèles principaux ;
- `diagnostic_P3_vs_P9.png` : images de la personne P3 d'ASL-HG, la plus difficile, comparées à celles de P9.

**Hybride contre ConvNeXt-Tiny seul**, sur les images évaluées par les deux modèles (calculé à partir des prédictions
image par image) :

| Jeu de test | Images communes | ConvNeXt-Tiny | Hybride | Photos gagnées / perdues | McNemar |
|---|---|---|---|---|---|
| Roboflow | 520 | 75,8 % | 80,2 % | 32 / 9 | p = 0,0004 |
| ASL-HG | 11 786 | 81,2 % | 82,1 % | non enregistré | |
| Sign MNIST | 2 492 | 55,6 % | 55,6 % | 1 / 0 | p = 1 |

**Label smoothing des modèles multi-domaines** : dans les tableaux de `fusion_v2/` et `fusion_v3/`, la colonne
`label_smoothing` indique 0 pour les réseaux entraînés en deux phases, mais la valeur appliquée était 0,05. Le code la
fixait sans l'enregistrer ; c'est corrigé depuis le commit `81bdd7c`. Dans l'étude principale (`v3_generalisation/`),
l'essai en deux phases a bien un label smoothing de 0.

Les poids des modèles (`model.pt`) et les prédictions image par image ne sont pas versionnés.

**Pourquoi les chiffres de V1 et V3 diffèrent pour une même configuration** : V1 n'avait qu'un run par
configuration, et le code a été corrigé depuis (doublons d'ASL Alphabet Test retirés, schéma
d'apprentissage, F1 calculé sur toutes les images). Exemple : le label smoothing donnait 73,5 % sur ASL
Alphabet Test en V1 (un run), 66,2 % en V3 (3 graines).
