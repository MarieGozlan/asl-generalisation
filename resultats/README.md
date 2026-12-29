# Résultats

Un dossier par version du projet. Les deux branches V3 ont été développées en parallèle à partir du même code (commit `e4686fd`) :
**`v3_generalisation/`** (ce dépôt, branche `exp/marie/ASL`) étudie le passage d'ASL Alphabet à d'autres bases ;
**`fusion_v3/`** (Grégoire) poursuit le benchmark multi-domaines. V1 et V2 gardent l'historique.

| Dossier | Version | Contenu |
|---|---|---|
| [`v3_generalisation/`](v3_generalisation/) | V3 « généralisation », branche `exp/marie/ASL`, décembre 2026 (3 graines, runs en local) | tableaux de synthèse, robustesse sur ASL-HG, combinaisons image + points clés, figure |
| [`fusion_v3/`](fusion_v3/) | V3 « fusion » (Grégoire, Colab GPU T4, 1 graine) | DINOv2, ConvNeXt-Tiny, points clés 92D, hybride ConvNeXt + points clés, robustesse, diagnostic du signeur P3 ; tableau 6 et figure 3 du rapport |
| [`fusion_v2/`](fusion_v2/) | V2 (Grégoire) | benchmark « fusion » multi-domaines avec données synthétiques, LOSO sur ASL-HG, Grad-CAM, Pareto précision / latence |
| [`v1/`](v1/) | V1, 29/11/2026 (Colab, un run par configuration) | premiers résultats : protocoles, robustesse, figures ([`v1/README.md`](v1/README.md)) |

## Contenu de `v3_generalisation/`

Produit par `python scripts/synthese_v3.py` à partir des runs de [`scripts/runs_v3_local.sh`](../scripts/runs_v3_local.sh).
Accuracy et F1 macro en %, calculés sur **toutes** les images de test (en mode points clés, une image sans main
détectée compte comme une erreur).

- `synthese.csv` : une ligne par configuration et par jeu de test, moyenne et écart-type sur les graines
  (`n_graines` indique combien) ;
- `par_graine.csv` : le détail run par run ;
- `robustesse_asl_hg.csv` : accuracy sur 480 images d'ASL-HG dégradées (8 dégradations, niveau 3), sans et
  avec augmentation forte ;
- `combinaisons.csv` : modèle image seul, points clés seuls, règle « repli » (points clés si la main est
  détectée, image sinon) et règle « moyenne » (moyenne des probabilités si la main est détectée, image sinon) ;
- `synthese.png` : figure récapitulative.

Jeux de test :
- **Test par blocs** : images d'ASL Alphabet jamais vues à l'entraînement (blocs de fin de séquence), même
  personne et même décor ;
- **ASL Alphabet Test**, **ASL-HG**, **Sign MNIST** : bases entières jamais vues (Sign MNIST : cas limite,
  28 × 28 en niveaux de gris).

Les poids des modèles (`model.pt`) et les prédictions image par image ne sont pas versionnés.

**Pourquoi les chiffres de V1 et V3 diffèrent pour une même configuration** : V1 n'avait qu'un run par
configuration, et le code a été corrigé depuis (doublons d'ASL Alphabet Test retirés, schéma
d'apprentissage, F1 calculé sur toutes les images). Exemple : le label smoothing donnait 73,5 % sur ASL
Alphabet Test en V1 (un run), 66,2 % en V3 (3 graines).
