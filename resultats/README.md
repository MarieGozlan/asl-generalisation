# Résultats — premier lancement complet (29/11/2026)

Expériences lancées sur Google Colab (GPU T4) avec `notebooks/projet_asl_colab.ipynb`, dont toutes les sorties
sont enregistrées dans le notebook. Bases utilisées : **ASL Alphabet** (entraînement), **ASL Alphabet Test** et
**Sign Language MNIST** (évaluation). Massey, IEEE et ASL-HG ne sont pas encore ajoutées : pas encore de
découpage par personne.

Accuracy sur 24 lettres (hasard : environ 4 %). En mode points clés, une image où MediaPipe ne détecte pas la
main compte comme une erreur.

- `e1_*` : ASL Alphabet complet (72 000 images), 5 epochs max ;
- `e3_*`, `e4_*` : 1 000 images par lettre d'ASL Alphabet, au plus 500 par lettre pour l'évaluation ;
- `e2a_depuis_sign_mnist` : entraînement sur Sign MNIST, test sur ASL Alphabet.

## Même base et autres bases

| Expérience | Entrée | Modèle | Augm. | Découpage | Même base (test) | ASL Alphabet Test | Sign MNIST |
|---|---|---|---|---|---|---|---|
| e1_mobilenet_v3_large_block | image | mobilenet_v3_large | none | block | 71,9 % | 46,2 % | 16,7 % |
| e1_mobilenet_v3_large_random | image | mobilenet_v3_large | none | random | 99,99 % | 53,3 % | 13,8 % |
| e1_resnet18_block | image | resnet18 | none | block | 79,5 % | 48,1 % | 9,8 % |
| e1_resnet18_random | image | resnet18 | none | random | 99,99 % | 69,3 % | 13,6 % |
| e2a_depuis_sign_mnist | image | resnet18 | none | block | 99,99 % | 12,5 % | — |
| e3_crop | crop | resnet18 | none | block | 86,9 % (main détectée 35,7 %) | 69,6 % (main détectée 96,2 %) | 13,7 % (main détectée 4,2 %) |
| e3_image | image | resnet18 | none | block | 78,0 % | 58,2 % | 11,6 % |
| e3_keypoints | keypoints | MLP | none | block | 32,6 % (main détectée 35,7 %) | 85,8 % (main détectée 96,2 %) | 0,8 % (main détectée 4,2 %) |
| e4_aug_light | image | resnet18 | light | block | 59,9 % | 57,6 % | 5,8 % |
| e4_aug_strong | image | resnet18 | strong | block | 95,1 % | 57,2 % | 39,5 % |
| e4_crop_strong | crop | resnet18 | strong | block | 90,2 % (main détectée 35,7 %) | 64,3 % (main détectée 96,2 %) | 48,3 % (main détectée 4,2 %) |
| e4_dropout_0.5 | image | resnet18 | none | block | 68,9 % | 59,7 % | 14,0 % |
| e4_epochs_10 | image | resnet18 | none | block | 80,6 % | 56,1 % | 16,6 % |
| e4_freeze | image | resnet18 | none | block | 37,6 % | 19,4 % | 8,0 % |
| e4_kp_aug | keypoints | MLP | light | block | 31,9 % (main détectée 35,7 %) | 86,0 % (main détectée 96,2 %) | 0,9 % (main détectée 4,2 %) |
| e4_label_smooth | image | resnet18 | none | block | 88,7 % | 73,5 % | 13,0 % |
| e4_lr_3e-3 | image | resnet18 | none | block | 84,2 % | 45,8 % | 12,1 % |
| e4_lr_3e-4 | image | resnet18 | none | block | 76,8 % | 58,8 % | 19,7 % |
| e4_mobilenet_strong | image | mobilenet_v3_large | strong | block | 89,6 % | 49,2 % | 36,8 % |

Tableau complet : [`tableau_protocoles.csv`](tableau_protocoles.csv).

## Robustesse aux dégradations

Accuracy moyenne sur les niveaux testés, pour chaque dégradation : [`tableau_robustesse.csv`](tableau_robustesse.csv).
Courbes par expérience : `figures/robustesse_*.png` ; comparaison : [`figures/robustesse_comparaison.png`](figures/robustesse_comparaison.png).

## Figures

- [`figures/degradations.png`](figures/degradations.png) : les 8 dégradations aux niveaux 1, 3 et 5 ;
- [`figures/protocoles.png`](figures/protocoles.png) : toutes les expériences, même base et autres bases ;
- `figures/matrice_inter_bases_*.png` : entraîné sur × testé sur ;
- `figures/e1_resnet18_block__*` : courbes d'apprentissage, matrices de confusion, rappel par lettre et images
  mal classées pour ResNet-18 (découpage par blocs).

Les poids des modèles et les prédictions image par image restent dans le Google Drive (`projet_asl/runs`).
