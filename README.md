# Reconnaissance de l'alphabet ASL : généralisation entre bases

Projet du cours de Deep Learning (H. Le Borgne, CentraleSupélec, 2026-2027).
Grégoire Pascual, Jules Mortreux, Marie Gozlan.

**Question étudiée** : un modèle qui reconnaît les 24 lettres statiques de l'alphabet de la langue des signes
américaine sur une base garde-t-il ses performances sur d'autres personnes et d'autres conditions de prise de
vue ? Quelles approches améliorent cette robustesse ?

Le protocole complet, étape par étape, et les points à commenter dans le rapport sont dans
[`docs/protocole.md`](docs/protocole.md).

## Démarrer

**Sur Colab (GPU gratuit, recommandé)** : ouvrir `notebooks/projet_asl_colab.ipynb`, choisir un GPU T4,
exécuter la section 0 puis les sections voulues. Les résultats vont dans votre Google Drive.

**En local / sur le DCE** :

```bash
pip install -r requirements.txt
export PYTHONPATH=src

python -m asl.bases list                       # les bases connues
python -m asl.bases download asl_alphabet      # bases Kaggle : téléchargement + préparation
python -m asl.bases prepare massey --raw <dossier décompressé>   # bases téléchargées à la main

python -m asl.run --name essai --train asl_alphabet --max-per-class 200 --epochs 1   # essai rapide
python -m asl.run --help                       # toutes les options
```

Mettre le projet sur GitHub : [`docs/guide_github.md`](docs/guide_github.md).

## Organisation du code

```
src/asl/
  letters.py      les 24 classes communes
  bases.py        téléchargement et mise au format commun des 6 bases
  data.py         lecture, découpages (aléatoire, blocs, par personne), jeux de données PyTorch
  corruptions.py  8 dégradations x 5 niveaux pour tester la robustesse
  keypoints.py    MediaPipe : 21 points de la main et boîte englobante, avec cache
  models.py       ResNet-18, MobileNetV3 (fine-tuning) et MLP sur points clés
  engine.py       boucle d'entraînement et prédiction
  run.py          une expérience : entraînement + toutes les évaluations
  evaluate.py     évaluer un modèle déjà entraîné sur une nouvelle base
  summarize.py    tableaux et figures de synthèse
  analysis.py     analyse des erreurs
scripts/demo_webcam.py          démonstration en temps réel (en local)
notebooks/projet_asl_colab.ipynb   toutes les expériences
tests/                           fausses bases et test de bout en bout (bash tests/smoke_test.sh)
```

## Une expérience en une commande

```bash
python -m asl.run --name r18_block --train asl_alphabet --split block --input image --arch resnet18 \
    --eval massey ieee_static sign_mnist --corruptions all --severities 1 3 5
```

- `--train` / `--split` : base(s) d'entraînement et découpage (`random`, `block`, `subject`, `--loso`) ;
- `--input` : `image`, `crop` (recadrée sur la main) ou `keypoints` (points MediaPipe) ;
- `--eval` : bases jamais vues, évaluées en entier ;
- `--corruptions` / `--severities` : test de robustesse sur le test dégradé.

Produit `runs/r18_block/` : `results.json` (toutes les métriques), `log.txt`, `history.csv`,
`figures/` (courbes, matrices de confusion), `predictions/` (une ligne par image), `model.pt`.

## Avancement

- [x] Code : données, découpages, fine-tuning, robustesse, inter-bases, par personne, recadrage, points clés,
      augmentation, synthèse, analyse des erreurs, démo webcam
- [x] Testé de bout en bout sur de fausses données
- [ ] Vérifier la préparation des bases téléchargées à la main (Massey, IEEE, ASL-HG) sur les vrais fichiers
- [ ] Lancer les sections 1 à 5 sur Colab
- [ ] Notre propre base de test (photos de nos mains)
- [ ] Rapport
