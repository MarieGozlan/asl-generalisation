# Reconnaissance de l'alphabet ASL : généralisation entre bases

Projet du cours de Deep Learning (H. Le Borgne, CentraleSupélec, 2026-2027).
Grégoire Pascual, Jules Mortreux, Marie Gozlan.

**Question étudiée** : un modèle qui reconnaît les 24 lettres statiques de l'alphabet de la langue des signes
américaine (ASL) sur une base garde-t-il ses performances sur d'autres personnes et d'autres conditions de
prise de vue ? Quelles approches améliorent cette généralisation ?

- **Rapport** : [`rapport/rapport_cvpr.pdf`](rapport/rapport_cvpr.pdf) (source LaTeX au format CVPR dans le même dossier).
- **Protocole complet** (bases, découpages, réglages, dégradations, ce qui a servi à choisir quoi) :
  [`docs/protocole.md`](docs/protocole.md).
- **Résultats chiffrés** : [`resultats/`](resultats/), présentés dans [`resultats/README.md`](resultats/README.md).

---

## Résultats principaux

### Entraînement sur une seule base (3 graines)

Entraînement sur **ASL Alphabet** (1 000 images par lettre, une seule personne, un seul décor), découpage par
blocs. Test sur une partie non vue d'ASL Alphabet et sur **des bases jamais vues** à l'entraînement.
Accuracy en %, moyenne ± écart-type sur 3 graines (hasard : environ 4 %).

| Configuration | Test par blocs (ASL Alphabet) | ASL Alphabet Test | ASL-HG | Sign MNIST (cas limite) |
|---|---|---|---|---|
| Image, sans augmentation (référence) | 74,3 ± 2,4 | 49,9 ± 2,7 | 49,5 ± 1,1 | 14,3 ± 0,7 |
| Image, augmentation forte | **96,3 ± 0,8** | 50,7 ± 2,5 | 56,8 ± 2,1 | **41,5 ± 2,8** |
| Image, label smoothing 0,1 | 87,9 ± 1,7 | 66,2 ± 3,6 | 59,5 ± 0,5 | 16,6 ± 5,7 |
| Image, augmentation forte + label smoothing | 95,9 ± 0,7 | 55,1 ± 2,1 | 57,4 ± 1,2 | 37,7 ± 5,6 |
| Image, augmentation forte + deux phases | 93,8 ± 0,9 | 58,9 ± 1,9 | 51,4 ± 2,5 | 40,6 ± 3,1 |
| Image recadrée sur la main | 74,6 ± 4,4 | 58,3 ± 5,7 | 50,9 ± 1,5 | 11,2 ± 6,1 |
| Image recadrée, augmentation forte | 94,5 ± 0,4 | 64,8 ± 1,9 | 57,7 ± 3,6 | 35,4 ± 2,1 |
| Points clés MediaPipe (cascade) + MLP | 69,7 ± 0,2 | **88,6 ± 1,4** | 69,3 ± 1,4 | 16,2 ± 0,1 |
| Points clés (cascade) + MLP, augmentés | 69,6 ± 0,5 | **88,6 ± 0,7** | **71,1 ± 1,7** | 15,0 ± 0,2 |

**Combinaison image + points clés** (moyenne des probabilités des deux modèles quand la main est détectée, modèle
image seul sinon ; règle fixée à l'avance ; 3 graines moyennées de chaque côté) :

| Combinaison | Test par blocs | ASL Alphabet Test | ASL-HG | Sign MNIST |
|---|---|---|---|---|
| Image (augmentation forte) + points clés | 98,0 | 86,9 | 69,9 | 43,9 |
| Image recadrée (augmentation forte) + points clés | 95,5 | 88,8 | 69,6 | 38,0 |

**Nouvelles personnes** (LOSO sur ASL-HG : entraînement sur 8 personnes, validation sur 1, test sur la dernière,
à tour de rôle ; moyenne ± écart-type sur les 10 personnes) :

| Modèle | Accuracy |
|---|---|
| Image, ResNet-18, augmentation forte | 80,5 ± 17,4 |
| Points clés (cascade) + MLP | 93,9 ± 3,6 |
| Points clés (cascade) + MLP, augmentés | **96,2 ± 4,1** |

![Synthèse](resultats/v3_generalisation/synthese.png)

### Entraînement multi-domaines (une graine)

Entraînement sur 55 % de photos réelles (ASL Alphabet) et 45 % d'images de synthèse, test sur trois jeux absents
de l'entraînement (accuracy en %) :

| Modèle | Roboflow (vraies photos) | ASL-HG | Sign MNIST |
|---|---|---|---|
| EfficientNet-B0, photos réelles seulement | 50,4 | 62,8 | 43,8 |
| EfficientNet-B0 | 59,2 | 73,1 | 50,6 |
| DINOv2 ViT-S/14 | 72,3 | 78,1 | **58,2** |
| ConvNeXt-Tiny | 75,8 | 81,2 | 55,3 |
| Points clés enrichis (92 nombres) + MLP | 64,2 | 79,3 | 1,3 |
| **Hybride ConvNeXt-Tiny + points clés enrichis** | **80,2** | **82,1** | 55,6 |

Sur Roboflow, l'hybride gagne 32 photos et en perd 9 par rapport à ConvNeXt-Tiny seul (test exact de McNemar,
p = 0,0004). Sur ASL-HG et Sign MNIST, les modèles n'ont pas tous été évalués sur les mêmes images (détails dans la
légende du tableau du rapport) ; sur les images communes, l'hybride gagne 0,9 point sur ASL-HG (ConvNeXt-Tiny : 81,2 %)
et rien sur Sign MNIST (55,6 % tous les deux).

### Ce qu'on en retient

1. **Le score mesuré sur la base d'entraînement trompe.** Le même ResNet-18 atteint 99,99 % avec un découpage
   aléatoire, 74 % avec un découpage par blocs qui écarte les quasi-doublons, et 50 % sur deux bases de vraies photos.
2. **L'augmentation forte** (lumière, couleurs, flou, niveaux de gris) améliore nettement le modèle image : +7 points
   sur ASL-HG, +27 sur Sign MNIST. Elle le rend aussi plus robuste (ASL-HG en basse résolution : 25 % → 56 %).
3. **Le label smoothing** aide autant sur les vraies photos (+16 points sur ASL Alphabet Test, +10 sur ASL-HG), mais
   les gains des deux techniques ne s'additionnent pas. Mixup et CutMix n'aident pas.
4. **Les points clés généralisent le mieux**, à condition de détecter la main. Notre **cascade de détection**
   (MediaPipe relancé sur des versions corrigées de l'image) fait passer la détection de 80 % à 96 % sur ASL Alphabet
   et de 5 % à 62 % sur Sign MNIST.
5. **Les hyperparamètres pèsent bien moins que la représentation.** Pour le modèle à points clés, 25 réglages sur 27
   restent à moins de 1 point de la référence en validation, et le meilleur gagne moins de 4 points sur ASL Alphabet
   Test, contre 39 en passant de l'image aux points clés. Les gains vus avec 3 graines se réduisent nettement sur
   10 nouvelles graines ([tableaux](resultats/etude_mlp/README.md)).
6. **Diversifier les données** apporte au moins autant que la meilleure régularisation : les images de synthèse
   ajoutent 9 à 10 points à EfficientNet-B0 sur les vraies photos.
7. **Image et points clés se complètent** : le modèle image prend le relais quand la main n'est pas détectée.

---

## Bases de données

Les données ne sont jamais dans le dépôt : elles se téléchargent et se préparent avec `python -m asl.bases`.
Toutes les bases sont ramenées aux **24 lettres statiques** (J et Z, qui demandent un mouvement, sont exclues).

| Base | Rôle | Contenu |
|---|---|---|
| [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | entraînement | 87 000 images 200×200, une personne, un décor ; 1 000 par lettre utilisées |
| [ASL Alphabet Test](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test) | test | 720 photos (30 par lettre), décors variés ; doublons MD5 retirés |
| [ASL-HG](https://data.mendeley.com/datasets/j4y5w2c8w9) (CC BY 4.0) | test, nouvelles personnes | 10 personnes (P1 à P10), fond clair |
| [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) | test (cas limite) | 7 172 images 28×28 en niveaux de gris |
| [Synthetic ASL Alphabet](https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet) | entraînement multi-domaines | rendus 3D variés |
| [ASL Letters](https://public.roboflow.com/object-detection/american-sign-language-letters) (Roboflow) | validation et test multi-domaines | vraies photos variées, recadrées sur la main annotée |

Le code sait aussi préparer Massey et IEEE Static Hand Gesture (`python -m asl.bases list`), non utilisées ici.

---

## Reproduire

Environnement : Python 3.10 ou plus récent, PyTorch ≥ 2.2 (CUDA, MPS sur Mac, ou CPU).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

**1. Données.** Kaggle demande des identifiants (`kaggle.json`) ; ASL-HG et ASL Letters (export au format COCO) se
téléchargent à la main.

```bash
for b in asl_alphabet asl_alphabet_test sign_mnist synthetic_asl_train synthetic_asl_test; do
  python -m asl.bases download $b
done
python -m asl.bases prepare asl_hg --raw <dossier décompressé>
python -m asl.bases prepare asl_letters_valid --raw <dossier décompressé>
python -m asl.bases prepare asl_letters_test --raw <dossier décompressé>
```

**2. Points clés**, avec la cascade (mis en cache dans `data/keypoints/`).

```bash
for b in asl_alphabet asl_alphabet_test sign_mnist asl_hg; do
  python -m asl.keypoints extract $b --max-per-class 1000 --detector cascade
done
```

**3. Entraînements.** Un modèle déjà entraîné est sauté : chaque script peut être relancé après une coupure.

```bash
bash scripts/runs_v3_local.sh         # une seule base d'entraînement (25 à 40 min par modèle image sur Mac)
bash scripts/runs_v3_fusion.sh        # multi-domaines (GPU conseillé)
python scripts/etude_mlp.py --jobs 4  # hyperparamètres du modèle à points clés (sans GPU ni images)
```

**4. Tableaux, figures et rapport.**

```bash
python scripts/synthese_v3.py --runs data/runs_local --out resultats/v3_generalisation
python -m asl.summarize --runs runs
python scripts/figure_bases.py --out rapport/figures/bases.jpg
python scripts/figure_robustesse.py
cd rapport && tectonic rapport_cvpr.tex   # ou Overleaf
```

Une expérience seule :

```bash
python -m asl.run --name essai --train asl_alphabet --max-per-class 1000 --input image --augment strong \
    --epochs 8 --eval asl_alphabet_test asl_hg sign_mnist --eval-max-per-class 500 --seed 0
python -m asl.run --help        # toutes les options
```

Chaque run produit un dossier avec `results.json` (toutes les métriques), `config.json`, `log.txt`, `history.csv`,
`figures/`, `predictions/` (probabilités image par image) et `model.pt` (non versionné).

Sur **Google Colab**, le notebook [`notebooks/projet_asl_colab.ipynb`](notebooks/projet_asl_colab.ipynb) installe le
projet et lance les mêmes expériences. Test de bout en bout sur de fausses bases, sans GPU ni téléchargement :
`bash tests/smoke_test.sh`.

---

## Organisation du code

```
src/asl/
  letters.py      les 24 classes communes
  bases.py        téléchargement et mise au format commun des bases, doublons (MD5, dHash), manifeste multi-domaines
  data.py         lecture, découpages (aléatoire, blocs, par personne), augmentations, jeux PyTorch
  corruptions.py  8 dégradations × 5 niveaux pour tester la robustesse
  keypoints.py    MediaPipe : 21 points de la main, cascade de détection, descripteurs enrichis, cache
  models.py       ResNet-18, MobileNetV3, EfficientNet-B0, ConvNeXt-Tiny, DINOv2, CNN simple, MLP sur points clés
  engine.py       boucle d'entraînement (Mixup / CutMix, deux phases, évolution du taux) et prédiction
  run.py          une expérience : entraînement + toutes les évaluations
  evaluate.py     évaluer un modèle déjà entraîné (nouvelle base, dégradations)
  combine.py      combinaison image + points clés (poids fixé ou choisi sur la validation, test de McNemar)
  ensemble.py     ensemble de modèles (moyenne des probabilités de plusieurs graines)
  metrics.py      accuracy, F1 macro, confusions, style des figures
  summarize.py    tableaux et figures de synthèse
  analysis.py     analyse des erreurs, Grad-CAM
scripts/
  runs_v3_local.sh      expériences à une seule base d'entraînement
  runs_v3_fusion.sh     expériences multi-domaines
  etude_mlp.py          étude des hyperparamètres du modèle à points clés
  synthese_v3.py        tableaux et figure de resultats/v3_generalisation/
  figure_bases.py       première figure du rapport
  figure_robustesse.py  robustesse des modèles multi-domaines selon le niveau de dégradation
  demo_webcam.py        démonstration en temps réel (en local)
notebooks/projet_asl_colab.ipynb   les expériences sur Colab
tests/                             fausses bases et test de bout en bout
```

---

## Historique

- **V1** (Marie, 29/11/2026) : code commun (données, découpages, fine-tuning, robustesse, points clés) et premiers
  résultats sur Colab, un run par configuration : [`resultats/v1/`](resultats/v1/).
- **V2** (Grégoire) : entraînement multi-domaines (manifeste dédoublonné, images de synthèse, EfficientNet-B0, CNN
  simple, Grad-CAM) et LOSO sur ASL-HG : [`resultats/fusion_v2/`](resultats/fusion_v2/).
- **V3**, en deux parties menées en parallèle puis réunies :
  - **généralisation depuis une seule base** (Marie) : corrections (doublons MD5, OneCycleLR, F1 sur toutes les
    images), cascade de détection, combinaison image + points clés, régularisation, 3 graines :
    [`resultats/v3_generalisation/`](resultats/v3_generalisation/) ;
  - **multi-domaines** (Grégoire) : DINOv2, ConvNeXt-Tiny, points clés enrichis (angles et distances), hybride,
    démonstration par webcam : [`resultats/fusion_v3/`](resultats/fusion_v3/).

## Limites

- Dans la première partie, la base d'entraînement ne montre qu'une personne et un décor : c'est volontaire (on mesure
  la généralisation), mais les conclusions dépendent de ce choix.
- Changer de base change plusieurs choses à la fois (personnes, fond, résolution) : une chute ne s'attribue pas à une
  seule cause.
- Mixup, CutMix, l'augmentation légère et toute la partie multi-domaines n'ont qu'une graine : une différence de
  moins de 3 points n'y est pas significative.
- La combinaison et l'hybride dépendent d'un détecteur externe, MediaPipe.
