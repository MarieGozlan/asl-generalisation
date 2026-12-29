# Reconnaissance de l'alphabet ASL : généralisation entre bases

Projet du cours de Deep Learning (H. Le Borgne, CentraleSupélec, 2026-2027).
Grégoire Pascual, Jules Mortreux, Marie Gozlan.

**Question étudiée** : un modèle qui reconnaît les 24 lettres statiques de l'alphabet de la langue des signes
américaine (ASL) sur une base garde-t-il ses performances sur d'autres personnes et d'autres conditions de
prise de vue ? Quelles approches améliorent cette robustesse ?

Le protocole complet et les points à commenter sont dans [`docs/protocole.md`](docs/protocole.md).
Les résultats sont rangés dans [`resultats/`](resultats/) (voir [`resultats/README.md`](resultats/README.md)).
Le rapport final (LaTeX, format CVPR du cours) est dans [`rapport/`](rapport/) : le PDF
[`rapport_cvpr.pdf`](rapport/rapport_cvpr.pdf), sa source `rapport_cvpr.tex`, `references.bib` et les figures
(compilation : `cd rapport && tectonic rapport_cvpr.tex`, ou Overleaf).

---

## Résultats principaux (V3 « généralisation », 3 graines)

Entraînement sur **ASL Alphabet** (1 000 images par lettre, une seule personne, un seul décor), découpage par
blocs. Test sur une partie non vue d'ASL Alphabet et sur **des bases jamais vues** à l'entraînement.
Accuracy en %, moyenne ± écart-type sur 3 graines (hasard : environ 4 %).

| Configuration | Test par blocs (ASL Alphabet) | ASL Alphabet Test | ASL-HG | Sign MNIST (cas limite) |
|---|---|---|---|---|
| Image entière, sans augmentation (référence) | 74,3 ± 2,4 | 49,9 ± 2,7 | 49,5 ± 1,1 | 14,3 ± 0,7 |
| Image entière, **augmentation forte** | **96,3 ± 0,8** | 50,7 ± 2,5 | 56,8 ± 2,1 | **41,5 ± 2,8** |
| Image recadrée sur la main | 74,6 ± 4,4 | 58,3 ± 5,7 | 50,9 ± 1,5 | 11,2 ± 6,1 |
| Image recadrée + augmentation forte | 94,5 ± 0,4 | 64,8 ± 1,9 | 57,7 ± 3,6 | 35,4 ± 2,1 |
| Label smoothing 0,1 | 87,9 ± 1,7 | 66,2 ± 3,6 | 59,5 ± 0,5 | 16,6 ± 5,7 |
| **Points clés MediaPipe (cascade) + MLP** | 69,7 ± 0,2 | **88,6 ± 1,4** | **69,3 ± 1,4** | 16,2 ± 0,1 |

Combinaison image + points clés (moyenne des probabilités des deux modèles quand la main est détectée, modèle
image seul sinon ; règle fixée à l'avance) :

| Combinaison | Test par blocs | ASL Alphabet Test | ASL-HG | Sign MNIST |
|---|---|---|---|---|
| Image (augmentation forte) + points clés | 98,0 | 86,9 | 69,9 | 43,9 |
| Image recadrée (augmentation forte) + points clés | 95,5 | 88,8 | 69,6 | 38,0 |

**Nouvelles personnes** (LOSO sur ASL-HG : entraînement sur 8 personnes, validation sur 1, test sur la dernière,
à tour de rôle ; moyenne ± écart-type sur les 10 personnes) :

| Modèle | Accuracy |
|---|---|
| Image ResNet-18, augmentation forte (V2, Grégoire) | 80,5 ± 17,4 |
| Points clés (cascade) + MLP | 93,9 ± 3,6 |
| Points clés (cascade) + MLP, augmentés | **96,2 ± 4,1** |

![Synthèse](resultats/v3_generalisation/synthese.png)

**Ce qu'on en retient**

1. **Le modèle image apprend le décor.** Sans augmentation, il atteint 90 % en validation sur ASL Alphabet mais
   tombe autour de 50 % sur les autres bases.
2. **L'augmentation forte (lumière, couleurs, flou, niveaux de gris)** améliore nettement le modèle image : +7 points sur ASL-HG, +27 sur Sign MNIST. L'augmentation légère (recadrage et rotation
   seuls) n'apporte presque rien : c'est la partie « photométrique » qui compte. Elle rend aussi le modèle
   bien plus robuste aux dégradations (sur ASL-HG en basse résolution : 25 % → 56 %, voir
   [`resultats/v3_generalisation/robustesse_asl_hg.csv`](resultats/v3_generalisation/robustesse_asl_hg.csv)).
3. **Recadrer sur la main** aide sur les photos prises dehors (ASL Alphabet Test) : on retire le décor.
4. **Les points clés généralisent le mieux** sur les vraies nouvelles bases, à condition de détecter la main.
   Notre **cascade de détection** (MediaPipe relancé sur des versions corrigées de l'image : gamma, seuil plus
   bas, marge) fait passer la détection de 80 % à 96 % sur ASL Alphabet et de 5 % à 62 % sur Sign MNIST.
5. **Le label smoothing (0,1) aide aussi beaucoup** : 66,2 % sur ASL Alphabet Test et 59,5 % sur ASL-HG (meilleur
   modèle image seul sur ASL-HG). Un contrôle à 8 époques sans label smoothing montre que ce n'est pas l'effet
   d'un entraînement plus long : le modèle, moins sûr de lui sur ASL Alphabet, généralise mieux.
6. **Mixup et CutMix n'aident pas** (une graine chacun, voir [`resultats/v3_generalisation/synthese.csv`](resultats/v3_generalisation/synthese.csv)) :
   CutMix colle des morceaux d'autres images et peut cacher la forme de la main.
7. **Sign MNIST** (28 × 28 pixels, niveaux de gris, main qui remplit l'image) est un cas limite, très éloigné
   des autres bases : on le garde comme test de stress, pas comme résultat principal.

Les techniques testées avec **une seule graine** (augmentation légère, Mixup, CutMix, deux phases, référence à
8 époques) sont des pistes : une différence de moins de 3 points n'y est pas significative (l'écart-type entre
graines va jusqu'à 2 à 6 points).

---

## Bases de données

Les données ne sont jamais dans le dépôt : elles se téléchargent et se préparent avec `python -m asl.bases`.
Toutes les bases sont ramenées aux **24 lettres statiques** (J et Z, qui demandent un mouvement, sont exclues).

| Base | Rôle | Contenu |
|---|---|---|
| [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | entraînement | 87 000 images 200×200, une personne, un décor ; 1 000 par lettre utilisées |
| [ASL Alphabet Test](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test) | test | 720 photos (30 par lettre), décors variés en extérieur ; doublons MD5 retirés |
| ASL-HG (Mendeley Data, CC BY 4.0) | test | 10 personnes (P1 à P10), fond clair ; 500 images par lettre utilisées |
| [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) | test (cas limite) | 7 172 images 28×28 en niveaux de gris |

Les bases synthétiques (rendus 3D Lexset) ne servent plus de test : les tests portent uniquement sur de vraies
photos. Le code sait aussi préparer Massey, IEEE Static Hand Gesture et un corpus agrégé
(`python -m asl.bases list`), non utilisés dans la V3.

---

## Méthodes

- **Modèle image** : ResNet-18 pré-entraîné sur ImageNet, fine-tuning complet (AdamW, lr 10⁻³, schéma
  *one-cycle*, arrêt anticipé sur la validation). Entrée : image entière (`--input image`) ou recadrée sur la
  main (`--input crop`).
- **Points clés** : MediaPipe Hand Landmarker donne 21 points de la main ; un perceptron multicouche classe
  leurs coordonnées normalisées (`--input keypoints`). Détection par **cascade** (`--detector cascade`,
  [`src/asl/keypoints.py`](src/asl/keypoints.py)) : si la main n'est pas trouvée, on réessaie sur l'image
  éclaircie (gamma), avec un seuil de confiance plus bas, puis avec une marge autour de l'image. L'ordre des
  étapes a été choisi sur des données de sélection, jamais sur les bases de test. Deux jeux de
  caractéristiques (`--kp-features`) : `base` (63 coordonnées, partie mono-base du rapport, par défaut) ou
  `enrichi` (92 : symétrie main gauche → droite et 29 descripteurs géométriques, partie multi-domaines).
- **Généralisation** (techniques du cours) : augmentation de données légère / forte (`--augment`),
  label smoothing, Mixup / CutMix (`--mix`), fine-tuning en deux phases (`--two-phase-finetune`),
  ensembles de modèles ([`src/asl/ensemble.py`](src/asl/ensemble.py)).
- **Combinaison image + points clés** ([`src/asl/combine.py`](src/asl/combine.py)) : à partir des
  probabilités enregistrées par chaque modèle, sans réentraîner.
- **Robustesse** : 8 dégradations artificielles (flou, flou de bougé, sombre, bruit, recadrage, occultation,
  basse résolution, JPEG), appliquées aux images de test.
- **Évaluation** : accuracy et F1 macro sur **toutes** les images (en mode points clés, une image sans main
  détectée compte comme une erreur) ; 3 graines pour les comparaisons principales.

---

## Reproduire

Environnement : Python 3.12, PyTorch ≥ 2.2 (CUDA, MPS sur Mac, ou CPU).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

# 1. Données (Kaggle : identifiants kaggle.json requis ; ASL-HG : télécharger l'archive à la main)
python -m asl.bases download asl_alphabet
python -m asl.bases download asl_alphabet_test
python -m asl.bases download sign_mnist
python -m asl.bases prepare asl_hg --raw <dossier décompressé>

# 2. Points clés avec la cascade (mis en cache dans data/keypoints/)
for b in asl_alphabet asl_alphabet_test sign_mnist asl_hg; do
  python -m asl.keypoints extract $b --max-per-class 1000 --detector cascade
done

# 3. Tous les runs V3 (environ 12 h sur un Mac M-series ; un run terminé est sauté si on relance)
zsh scripts/runs_v3_local.sh

# 4. Tableaux et figure de synthèse
python scripts/synthese_v3.py --runs data/runs_local --out resultats/v3_generalisation
```

Une expérience seule :

```bash
python -m asl.run --name essai --train asl_alphabet --max-per-class 1000 --input image --augment strong \
    --epochs 8 --eval asl_alphabet_test asl_hg sign_mnist --eval-max-per-class 500 --seed 0
python -m asl.run --help        # toutes les options
```

Chaque run produit `data/runs_local/<nom>/` : `results.json` (toutes les métriques), `config.json`, `log.txt`,
`history.csv`, `figures/`, `predictions/` (probabilités image par image) et `model.pt` (non versionné).

Sur **Google Colab**, le notebook [`notebooks/projet_asl_colab.ipynb`](notebooks/projet_asl_colab.ipynb)
installe le projet et lance les mêmes expériences (section « Relance V3 avec plusieurs graines »).

---

## Organisation du code

```
src/asl/
  letters.py      les 24 classes communes
  bases.py        téléchargement et mise au format commun des bases (dédoublonnage MD5)
  data.py         lecture, découpages (aléatoire, blocs, par personne), augmentations, jeux PyTorch
  corruptions.py  8 dégradations × 5 niveaux pour tester la robustesse
  keypoints.py    MediaPipe : 21 points de la main, cascade de détection, cache
  models.py       ResNet-18, MobileNetV3, EfficientNet-B0, DINOv2, CNN simple, et MLP sur points clés
  engine.py       boucle d'entraînement (Mixup / CutMix, deux phases) et prédiction
  run.py          une expérience : entraînement + toutes les évaluations
  evaluate.py     évaluer un modèle déjà entraîné (nouvelle base, dégradations)
  combine.py      combinaison image + points clés
  ensemble.py     ensemble de modèles (moyenne des probabilités de plusieurs graines)
  metrics.py      accuracy, F1 macro, confusions
  summarize.py    tableaux et figures de synthèse (notebook)
  analysis.py     analyse des erreurs
scripts/
  runs_v3_local.sh   tous les runs V3
  synthese_v3.py     tableaux et figure de resultats/v3_generalisation/
  demo_webcam.py     démonstration en temps réel (en local)
notebooks/projet_asl_colab.ipynb   les expériences sur Colab
tests/                             fausses bases et test de bout en bout (bash tests/smoke_test.sh)
```

---

## Historique des versions

- **V1** (Marie, 29/11/2026) : code commun (données, découpages, fine-tuning, robustesse, points clés) et
  premiers résultats sur Colab, un run par configuration : [`resultats/README.md`](resultats/README.md).
- **V2** (Grégoire) : benchmark « fusion » multi-domaines (manifeste dédoublonné, données synthétiques,
  EfficientNet-B0, CNN simple, Grad-CAM) et LOSO sur ASL-HG : [`resultats/fusion_v2/`](resultats/fusion_v2/).
- **V3** : base de code commune de Grégoire (commit `e4686fd` : pré-traitement des synthétiques, DINOv2, F1 sur
  24 classes), puis deux branches menées en parallèle :
  - **V3 « généralisation »** (Marie, branche `exp/marie/ASL`, ce README) : corrections (doublons MD5,
    OneCycleLR, F1 sur toutes les images), cascade de détection MediaPipe, combinaison image + points clés,
    augmentation, Mixup / CutMix, ensembles, 3 graines, tests sur de vraies photos uniquement :
    [`resultats/v3_generalisation/`](resultats/v3_generalisation/) ;
  - **V3 « fusion »** (Grégoire, branche `exp/gregoire/ASL`) : DINOv2, ConvNeXt-Tiny, points clés 92D
    (angles et distances), hybride ConvNeXt + points clés, démo webcam lissée
    ([`scripts/demo_webcam.py`](scripts/demo_webcam.py)) : [`resultats/fusion_v3/`](resultats/fusion_v3/).

  Les deux branches sont réunies : la cascade de détection et les points clés 92D coexistent dans
  [`src/asl/keypoints.py`](src/asl/keypoints.py) (`--detector` et `--kp-features`). Les modèles déjà entraînés
  se rechargent avec leurs propres réglages (63 ou 92 entrées, lus dans le checkpoint).

## Limites

- Une seule base d'entraînement, avec une seule personne et un seul décor : c'est volontaire (on mesure la
  généralisation), mais les conclusions dépendent de ce choix.
- Changer de base change plusieurs choses à la fois (personnes, fond, résolution) : une chute ne s'attribue
  pas à une seule cause.
- Plusieurs techniques n'ont qu'une graine ; la règle de combinaison et l'ordre de la cascade ont été fixés
  sans regarder les bases de test, mais le choix final du modèle reste à justifier sur la validation.
