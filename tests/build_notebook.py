"""Génère notebooks/projet_asl_colab.ipynb (à relancer si on modifie ce fichier)."""

import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Projet Deep Learning — Reconnaissance de l'alphabet ASL et généralisation entre bases

Grégoire Pascual, Jules Mortreux, Marie Gozlan — CentraleSupélec 2026-2027

Ce notebook lance **toutes les expériences** du projet sur le GPU de Colab. Le code est dans le dépôt
(`src/asl/`) ; le notebook ne fait qu'appeler des commandes.

| Section | Étape du projet | Durée indicative (GPU T4) |
|---|---|---|
| 0 | Installation et données (à relancer à chaque session) | 5-15 min |
| 1 | Baseline : ResNet-18 vs MobileNetV3, découpage aléatoire vs par blocs, robustesse aux dégradations | ~1 h |
| 2 | Généralisation : d'une base à l'autre, une base mise de côté, une personne mise de côté | ~1 h |
| 3 | Approches : image entière, image recadrée sur la main, points clés MediaPipe | ~1 h 30 (dont détection) |
| 4 | Augmentation de données, régularisation, hyperparamètres | ~1 h 30 |
| 5 | Synthèse : tableaux, figures et analyse des erreurs pour le rapport | quelques min |

**Avant de commencer** : *Exécution > Modifier le type d'exécution > GPU T4*.

Les résultats sont écrits dans votre Google Drive (`MyDrive/projet_asl/runs`) : rien n'est perdu si Colab se
déconnecte, et une expérience déjà terminée n'est pas relancée. Chaque section peut être lancée seule, après la section 0.
""")

md("## 0. Installation et données")
code("""
from google.colab import drive
drive.mount("/content/drive")

import os, sys, subprocess, shlex
DRIVE = "/content/drive/MyDrive/projet_asl"
REPO_URL = "https://github.com/MarieGozlan/asl-generalisation.git"
CODE = "/content/asl-generalisation"
os.makedirs(DRIVE, exist_ok=True)

if not os.path.exists(CODE):
    if REPO_URL:
        subprocess.run(["git", "clone", "-q", REPO_URL, CODE], check=True)
    else:
        subprocess.run(["unzip", "-q", "-o", f"{DRIVE}/asl-generalisation.zip", "-d", "/content/"], check=True)
elif REPO_URL:
    subprocess.run(["git", "-C", CODE, "pull", "-q"])
os.chdir(CODE)
!pip install -q -r requirements.txt

os.environ["PYTHONPATH"] = f"{CODE}/src"
os.environ["ASL_DATA"] = "/content/data"                 # images : disque local de Colab (rapide)
os.environ["ASL_KEYPOINTS"] = f"{DRIVE}/keypoints"       # points clés : Drive (longs à recalculer)
sys.path.insert(0, f"{CODE}/src")
RUNS = f"{DRIVE}/runs"
!nvidia-smi -L


def run(name, args, module="asl.run"):
    \"\"\"Lance une expérience, sauf si elle est déjà terminée (résultats présents dans le Drive).\"\"\"
    out = f"{RUNS}/{name}"
    if os.path.exists(f"{out}/results.json") or os.path.exists(f"{out}/loso_summary.json"):
        print(f"[{name}] déjà fait, on passe.")
        return
    cmd = f"python -m {module} --name {name} --out-dir {RUNS} {args}"
    print("$", cmd, flush=True)
    p = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    if p.wait():
        print(f"!!! {name} a échoué (code {p.returncode})")
""")

md("""
### Bases publiques

- **Kaggle** (téléchargement automatique) : ASL Alphabet, ASL Alphabet Test, Sign Language MNIST.
  Si Kaggle demande une identification, exécutez `import kagglehub; kagglehub.login()` et saisissez
  votre nom d'utilisateur et votre clé API (kaggle.com > Settings > API).
- **À télécharger à la main**, puis à déposer dans `MyDrive/projet_asl/raw/` :
  - `massey.zip` — Massey University, *2D Static Hand Gesture Colour Image Dataset for ASL* (Barczak et al., 2011),
    page de référence : https://mro.massey.ac.nz/handle/10179/4514
  - `ieee_static.zip` — *Static Hand Gesture ASL Dataset* (Pinto et al., 2019), https://ieee-dataport.org/open-access/static-hand-gesture-asl
    (compte IEEE gratuit)
  - `asl_hg.zip` — *ASL-HG* (Mendeley Data), https://data.mendeley.com/datasets/j4y5w2c8w9 (fichier `ASL_Raw_Images.zip`)

  Une base absente est simplement ignorée : on peut commencer sans elles et les ajouter plus tard.

Les formats des bases téléchargées à la main n'ont pas pu être vérifiés sur les vrais fichiers. Lisez le rapport
affiché (nombre d'images, lettres, **personnes**) : si une base donne 0 image ou une seule personne « inconnu »
alors qu'elle en contient plusieurs, utilisez la cellule `inspect` juste après et adaptez l'expression régulière.
""")
code("""
for b in ["asl_alphabet", "asl_alphabet_test", "sign_mnist"]:
    if not os.path.exists(f"/content/data/std/{b}"):
        !python -m asl.bases download {b}

MANUAL = {"massey": "massey.zip", "ieee_static": "ieee_static.zip", "asl_hg": "asl_hg.zip"}
for b, z in MANUAL.items():
    src = f"{DRIVE}/raw/{z}"
    if os.path.exists(f"/content/data/std/{b}"):
        continue
    if os.path.exists(src):
        !mkdir -p /content/data/raw/{b} && unzip -q -o "{src}" -d /content/data/raw/{b}
        # archives emboîtées (zip dans le zip)
        !find /content/data/raw/{b} -name "*.zip" -exec unzip -q -o {{}} -d /content/data/raw/{b} \\;
        !python -m asl.bases prepare {b}
    else:
        print(f"{b} : {src} absent, base ignorée pour l'instant.")

from asl.bases import available
BASES = available()
print("\\nBases prêtes :", BASES)
!python -m asl.bases report
""")
code("""
# Si une base manuelle est mal reconnue : regarder des noms de fichiers, puis préparer avec vos propres règles.
# !python -m asl.bases inspect --raw /content/data/raw/massey
# !python -m asl.bases prepare massey --raw /content/data/raw/massey --label-regex "hand\\d+_(?P<letter>[a-z])_" --person-regex "(?P<person>hand\\d+)"
""")
code("""
# Aperçu : quelques images de chaque base, et la même lettre dans toutes les bases.
import matplotlib.pyplot as plt
from PIL import Image
from asl.data import load_base
fig, axes = plt.subplots(len(BASES), 6, figsize=(12, 2.2 * len(BASES)))
for r, b in enumerate(BASES):
    s = load_base(b)
    for c, i in enumerate(range(0, len(s), max(1, len(s) // 6))[:6]):
        axes[r, c].imshow(Image.open(s[i].path).convert("RGB")); axes[r, c].axis("off")
        axes[r, c].set_title(f"{b}\\n{s[i].path.parent.name}", fontsize=7)
plt.tight_layout(); plt.show()
""")

md("""
## 1. Baseline et robustesse

Fine-tuning de **ResNet-18** et **MobileNetV3-Large** pré-entraînés sur ImageNet, sur ASL Alphabet, avec deux
découpages : **aléatoire** et **par blocs** (limite les quasi-doublons entre train et test si les photos sont
prises en rafale). Chaque modèle est évalué :
- sur le test d'ASL Alphabet (référence) ;
- sur ce test **dégradé** : flou, flou de bougé, sombre, bruit, recadrage, occultation, basse résolution, JPEG,
  aux niveaux 1, 3 et 5 ;
- sur **toutes les autres bases**, jamais vues (ça prépare déjà l'étape 2).

À regarder : l'écart entre aléatoire et blocs ; ResNet vs MobileNet ; quelles dégradations font le plus mal ;
la chute sur les autres bases.
""")
code("""
others = lambda train: " ".join(b for b in BASES if b not in train)
for arch in ["resnet18", "mobilenet_v3_large"]:
    for sp in ["random", "block"]:
        run(f"e1_{arch}_{sp}",
            f"--train asl_alphabet --split {sp} --arch {arch} --eval {others(['asl_alphabet'])} "
            f"--corruptions all --severities 1 3 5")
""")
code("""
# Figure des dégradations pour le rapport
from asl.data import load_base
!python -m asl.analysis degradations --image "{load_base('asl_alphabet')[0].path}" --out {RUNS}/_synthese/degradations.png
from IPython.display import Image as Img, display
display(Img(f"{RUNS}/_synthese/degradations.png", width=600))
""")

md("""
## 2. Généralisation

**2a. D'une base à l'autre** : on entraîne sur chaque base et on teste sur toutes les autres
(matrice « entraîné sur × testé sur »).

**2b. Une base mise de côté** : on entraîne sur toutes les bases sauf une, et on teste sur celle-ci.
Plus de diversité à l'entraînement aide-t-il à généraliser ? (on limite à 1 000 images par lettre et par base
pour que la plus grande base n'écrase pas les autres).

**2c. Une personne mise de côté** (*leave-one-subject-out*) : dans les bases où l'on sait qui a fait chaque
photo, chaque personne passe une fois en test ; on donne la moyenne et l'écart-type.

Les trois niveaux de difficulté à comparer dans le rapport :
même base découpage aléatoire > même base nouvelles personnes > autre base.
""")
code("""
TRAINABLE = [b for b in ["asl_alphabet", "sign_mnist", "massey", "ieee_static", "asl_hg"] if b in BASES]

# 2a : chaque base -> les autres (asl_alphabet est déjà fait en section 1)
for b in TRAINABLE:
    if b != "asl_alphabet":
        run(f"e2a_depuis_{b}", f"--train {b} --split block --eval {others([b])} --max-per-class 1500")
""")
code("""
# 2b : toutes les bases sauf une
for held in TRAINABLE:
    train = [b for b in TRAINABLE if b != held]
    if len(train) >= 2:
        run(f"e2b_sans_{held}", f"--train {' '.join(train)} --split block --eval {others(train)} --max-per-class 1000")
""")
code("""
# 2c : une personne en test à tour de rôle (bases avec des personnes identifiées)
from asl.data import load_base, persons_of
for b in TRAINABLE:
    persons = persons_of(load_base(b))
    if len(persons) >= 3 and persons != ["inconnu"]:
        run(f"e2c_loso_{b}", f"--train {b} --split subject --loso")
    else:
        print(f"{b} : personnes non identifiées ({persons[:5]}), pas de découpage par personne.")
""")

md("""
## 3. Approches : image entière, image recadrée, points clés

On détecte d'abord la main avec **MediaPipe** dans toutes les bases (21 points + boîte englobante). C'est
l'étape la plus longue ; le résultat est gardé dans le Drive. Puis trois modèles, entraînés sur **les mêmes
images** (1 000 par lettre d'ASL Alphabet) et évalués sur **les mêmes images** (500 par lettre au plus pour les
autres bases) :
- `image` : ResNet-18 sur l'image entière ;
- `crop` : ResNet-18 sur l'image recadrée autour de la main ;
- `keypoints` : petit réseau (MLP) sur les 63 coordonnées normalisées des points.

En mode points clés, une image où la main n'est pas détectée compte comme une erreur : on regarde à la fois
l'accuracy et le **taux de détection**. Sign Language MNIST (28 x 28 pixels) risque d'avoir un taux de
détection très faible : c'est un résultat à commenter.
""")
code("""
KP_CAP = {"asl_alphabet": 1000}
for b in BASES:
    cap = KP_CAP.get(b, 500)
    !python -m asl.keypoints extract {b} --max-per-class {cap}
!python -m asl.keypoints stats {" ".join(BASES)}
""")
code("""
common = (f"--train asl_alphabet --max-per-class 1000 --eval {others(['asl_alphabet'])} --eval-max-per-class 500 "
          f"--corruptions all --severities 2 4 --corruption-max-images 300")
for inp in ["image", "crop", "keypoints"]:
    run(f"e3_{inp}", f"--input {inp} {common}")
""")

md("""
## 4. Augmentation de données, régularisation, hyperparamètres

Même cadre que la section 3 (ResNet-18 sur image, 1 000 images par lettre d'ASL Alphabet), en ne changeant
**qu'un réglage à la fois** par rapport à `e3_image` (la référence) :
- augmentation : `light` (recadrage, rotation) et `strong` (+ couleurs, flou, niveaux de gris, effacement) ;
- *transfer learning* (seule la dernière couche est entraînée) vs *fine-tuning* complet ;
- dropout, *label smoothing*, taux d'apprentissage, nombre d'epochs.

Puis la meilleure combinaison, entraînée sur plusieurs bases.
""")
code("""
base4 = (f"--train asl_alphabet --max-per-class 1000 --eval {others(['asl_alphabet'])} --eval-max-per-class 500 "
         f"--corruptions all --severities 3 --corruption-max-images 300")
EXPS = {
    "e4_aug_light":      "--augment light",
    "e4_aug_strong":     "--augment strong",
    "e4_freeze":         "--freeze --lr 3e-3",
    "e4_dropout_0.5":    "--dropout 0.5",
    "e4_label_smooth":   "--label-smoothing 0.1",
    "e4_lr_3e-4":        "--lr 3e-4",
    "e4_lr_3e-3":        "--lr 3e-3",
    "e4_epochs_10":      "--epochs 10 --patience 4",
    "e4_mobilenet_strong": "--arch mobilenet_v3_large --augment strong",
    "e4_kp_aug":         "--input keypoints --augment light",
    "e4_crop_strong":    "--input crop --augment strong",
}
for name, extra in EXPS.items():
    run(name, f"{base4} {extra}")
""")
code("""
# Meilleure combinaison sur plusieurs bases (à adapter selon les résultats ci-dessus)
for held in TRAINABLE:
    train = [b for b in TRAINABLE if b != held]
    if len(train) >= 2:
        run(f"e4_multi_strong_sans_{held}",
            f"--train {' '.join(train)} --split block --augment strong --epochs 8 --patience 3 "
            f"--eval {others(train)} --max-per-class 1000")
""")

md("""
## 5. Synthèse et analyse des erreurs

Tableaux (`runs/_synthese/*.csv`) et figures pour le rapport, puis analyse des erreurs.
""")
code("""
!python -m asl.summarize --runs {RUNS}
""")
code("""
import glob
from IPython.display import Image as Img, display
for f in sorted(glob.glob(f"{RUNS}/_synthese/*.png")):
    print(os.path.basename(f)); display(Img(f, width=750))
""")
code("""
# Analyse des erreurs : adaptez les noms d'expérience et de jeux (voir runs/<exp>/predictions/)
EXP = f"{RUNS}/e1_resnet18_block"
autres = [b for b in BASES if b != "asl_alphabet"]
for b in autres:
    !python -m asl.analysis erreurs --run {EXP} --set "{b}/toute_la_base"
    !python -m asl.analysis chute --run {EXP} --de "asl_alphabet/test" --vers "{b}/toute_la_base"
if autres:
    !python -m asl.analysis comparer --runs {RUNS}/e3_image {RUNS}/e3_crop {RUNS}/e3_keypoints --set "{autres[0]}/toute_la_base"
for f in sorted(glob.glob(f"{EXP}/figures/erreurs__*.png") + glob.glob(f"{EXP}/figures/chute__*.png")):
    print(os.path.basename(f)); display(Img(f, width=750))
""")
code("""
# Courbes d'apprentissage et matrices de confusion d'une expérience
for f in sorted(glob.glob(f"{EXP}/figures/courbes.png") + glob.glob(f"{EXP}/figures/confusion__*.png")):
    print(os.path.basename(f)); display(Img(f, width=550))
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parents[1] / "notebooks" / "projet_asl_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"Notebook : {out}")
