"""Préparation des bases publiques dans un format commun.

Chaque base a sa propre organisation (un dossier par lettre, lettre dans le nom
de fichier, fichier CSV de pixels...). On les ramène toutes au même format :

    data/std/<base>/<LETTRE>/<personne>__<nom_d_origine>.<ext>

- <LETTRE> : une des 24 lettres statiques (J et Z exclues, comme les classes
  space/del/nothing ou les chiffres) ;
- <personne> : identifiant de la personne qui fait le signe quand la base le
  fournit, sinon "inconnu". Il sert au découpage par personne.

Les images ne sont pas copiées : on crée des liens symboliques vers les
fichiers téléchargés (sauf Sign Language MNIST, dont les pixels sont dans un CSV
et qu'on écrit en PNG).

Utilisation :
    python -m asl.bases download asl_alphabet          # bases Kaggle
    python -m asl.bases prepare asl_alphabet --raw <dossier téléchargé>
    python -m asl.bases inspect --raw <dossier>        # voir des noms de fichiers
    python -m asl.bases report                          # résumé des bases prêtes
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .letters import LETTER_TO_IDX, STATIC_LETTERS, normalize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ASL_DATA", PROJECT_ROOT / "data"))
RAW_ROOT = DATA_ROOT / "raw"
STD_ROOT = DATA_ROOT / "std"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------------------
# Description des bases.
#   kaggle      : identifiant Kaggle (téléchargement automatique), sinon None
#   source      : où télécharger à la main
#   label_from  : "folder" (dossier = lettre) ou "filename" (regex label_regex)
#   person_regex: regex avec un groupe (?P<person>...) appliquée au nom de fichier
#   include     : sous-chaîne qui doit figurer dans le chemin (optionnel)
#   exclude     : sous-chaînes qui excluent un chemin (optionnel)
# Les formats des bases téléchargées à la main n'ont pas tous pu être vérifiés :
# lancez `inspect` puis `prepare`, et lisez le rapport (lettres, personnes).
# ---------------------------------------------------------------------------
BASES = {
    "asl_alphabet": dict(
        kaggle="grassknoted/asl-alphabet",
        source="https://www.kaggle.com/datasets/grassknoted/asl-alphabet",
        label_from="folder", include="asl_alphabet_train", person_regex=None,
        note="87 000 images 200x200 ; nombre de personnes non documenté.",
    ),
    "asl_alphabet_test": dict(
        kaggle="danrasband/asl-alphabet-test",
        source="https://www.kaggle.com/datasets/danrasband/asl-alphabet-test",
        label_from="folder", person_regex=None,
        note="870 images (30 par classe), créée pour tester des modèles entraînés sur ASL Alphabet.",
    ),
    "sign_mnist": dict(
        kaggle="datamunge/sign-language-mnist",
        source="https://www.kaggle.com/datasets/datamunge/sign-language-mnist",
        label_from="csv", person_regex=None,
        note="34 627 images 28x28 en niveaux de gris, générées à partir de 1 704 photos.",
    ),
    "massey": dict(
        kaggle=None,
        source="Massey University, 2D Static Hand Gesture Colour Image Dataset for ASL (Barczak et al., 2011)",
        label_from="filename",
        # noms attendus du type hand1_a_bot_seg_1_cropped.png (à vérifier avec `inspect`)
        label_regex=r"hand\d+_(?P<letter>[a-zA-Z0-9])_",
        person_regex=r"(?P<person>hand\d+)",
        note="2 425 images, 5 personnes.",
    ),
    "ieee_static": dict(
        kaggle=None,
        source="https://ieee-dataport.org/open-access/static-hand-gesture-asl (compte IEEE gratuit)",
        label_from="filename",
        # noms attendus du type a_1-19.png : lettre, personne, numéro (à vérifier avec `inspect`)
        label_regex=r"^(?P<letter>[a-zA-Z])_",
        person_regex=r"^[a-zA-Z]_(?P<person>\d+)",
        exclude=["Original videos", "original videos"],
        note="Alphabet statique, 8 personnes (Pinto et al., 2019).",
    ),
    "asl_hg": dict(
        kaggle=None,
        source="https://data.mendeley.com/datasets/j4y5w2c8w9 (fichier ASL_Raw_Images.zip)",
        label_from="folder", person_regex=None,
        exclude=["MediaPipe", "mediapipe", "Processed", "processed"],
        note="36 000 images (A-Z, 0-9), environ 10 personnes ; identifiant de personne à vérifier.",
    ),
}


# ---------------------------------------------------------------------------
# Téléchargement (bases Kaggle publiques)
# ---------------------------------------------------------------------------
def download(name: str) -> Path:
    cfg = BASES[name]
    if not cfg["kaggle"]:
        raise SystemExit(f"{name} se télécharge à la main : {cfg['source']}\n"
                         f"Décompressez-la dans {RAW_ROOT / name} puis lancez `prepare`.")
    import kagglehub
    path = Path(kagglehub.dataset_download(cfg["kaggle"]))
    print(f"{name} téléchargée dans {path}")
    return path


# ---------------------------------------------------------------------------
# Standardisation
# ---------------------------------------------------------------------------
def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")


def _letter_from_folders(rel: Path):
    for part in reversed(rel.parts[:-1]):
        letter = normalize(part)
        if letter is not None:
            return letter
        if part.strip().upper() in {"J", "Z"} or part.strip().lower() in {"space", "del", "nothing"}:
            return None
    return None


def _person(cfg, rel: Path) -> str:
    rx = cfg.get("person_regex")
    if rx:
        m = re.search(rx, rel.name) or re.search(rx, str(rel))
        if m:
            return _safe(m.group("person"))
    return "inconnu"


def prepare_files(name: str, raw: Path, out: Path, cfg: dict) -> Counter:
    counts = Counter()
    raw = Path(raw)
    for f in sorted(raw.rglob("*")):
        if f.suffix.lower() not in IMG_EXT or not f.is_file():
            continue
        rel = f.relative_to(raw)
        s = str(rel)
        if cfg.get("include") and cfg["include"] not in s:
            continue
        if any(x in s for x in cfg.get("exclude", [])):
            continue
        if cfg["label_from"] == "folder":
            letter = _letter_from_folders(rel)
        else:
            m = re.search(cfg["label_regex"], f.name)
            letter = m.group("letter").upper() if m else None
            letter = letter if letter in LETTER_TO_IDX else None
        if letter is None:
            counts["_ignorées"] += 1
            continue
        person = _person(cfg, rel)
        dst = out / letter / f"{person}__{_safe(str(rel.with_suffix('')))}{f.suffix.lower()}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(f.resolve(), dst)
        counts[letter] += 1
    return counts


def prepare_sign_mnist(raw: Path, out: Path) -> Counter:
    """Les CSV contiennent une ligne par image : label (0-25, A=0) puis 784 pixels."""
    import numpy as np
    from PIL import Image

    counts = Counter()
    csvs = sorted(p for p in Path(raw).rglob("sign_mnist_*.csv"))
    seen = set()
    for path in csvs:
        if path.name in seen:  # l'archive contient les CSV en double
            continue
        seen.add(path.name)
        split_name = "train" if "train" in path.name else "test"
        with open(path) as fh:
            reader = csv.reader(fh)
            next(reader)
            for i, row in enumerate(reader):
                letter = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[int(row[0])]
                if letter not in LETTER_TO_IDX:
                    continue
                px = np.asarray(row[1:], dtype=np.uint8).reshape(28, 28)
                dst = out / letter / f"inconnu__{split_name}-{i:05d}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    Image.fromarray(px, mode="L").save(dst)
                counts[letter] += 1
    return counts


def prepare(name: str, raw: Path | None = None, out_root: Path = STD_ROOT, cfg: dict | None = None) -> Path:
    cfg = cfg or BASES[name]
    raw = Path(raw) if raw else RAW_ROOT / name
    if not raw.exists():
        raise SystemExit(f"Dossier introuvable : {raw}")
    out = Path(out_root) / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts = prepare_sign_mnist(raw, out) if cfg["label_from"] == "csv" else prepare_files(name, raw, out, cfg)
    ignored = counts.pop("_ignorées", 0)
    report(name, out_root)
    if ignored:
        print(f"  ({ignored} images ignorées : J, Z, chiffres, space/del/nothing ou nom non reconnu)")
    if not counts:
        print("  AUCUNE image retenue : vérifiez le format avec `python -m asl.bases inspect --raw ...`")
    return out


def prepare_custom(name: str, raw: Path, person_regex: str | None = None, label_regex: str | None = None) -> Path:
    """Pour une base supplémentaire (par exemple vos propres photos, rangées par lettre)."""
    cfg = dict(label_from="filename" if label_regex else "folder",
               label_regex=label_regex, person_regex=person_regex)
    return prepare(name, raw, cfg=cfg)


# ---------------------------------------------------------------------------
# Rapports
# ---------------------------------------------------------------------------
def report(name: str, std_root: Path = STD_ROOT) -> dict:
    base = Path(std_root) / name
    per_letter, persons = Counter(), defaultdict(int)
    for d in sorted(base.iterdir()) if base.exists() else []:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            per_letter[d.name] += 1
            persons[f.name.split("__", 1)[0]] += 1
    missing = [l for l in STATIC_LETTERS if per_letter[l] == 0]
    total = sum(per_letter.values())
    print(f"[{name}] {total} images, {len(per_letter)} lettres, "
          f"min/max par lettre {min(per_letter.values(), default=0)}/{max(per_letter.values(), default=0)}")
    print(f"  personnes : {dict(sorted(persons.items()))}")
    if missing:
        print(f"  lettres absentes : {missing}")
    return dict(total=total, per_letter=dict(per_letter), persons=dict(persons), missing=missing)


def inspect(raw: Path, n: int = 25):
    files = [f for f in Path(raw).rglob("*") if f.suffix.lower() in IMG_EXT]
    print(f"{len(files)} images sous {raw}. Exemples de chemins :")
    step = max(1, len(files) // n)
    for f in files[::step][:n]:
        print("  ", f.relative_to(raw))


def available(std_root: Path = STD_ROOT) -> list[str]:
    return sorted(d.name for d in Path(std_root).iterdir() if d.is_dir()) if Path(std_root).exists() else []


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("name", choices=list(BASES))
    p = sub.add_parser("prepare"); p.add_argument("name"); p.add_argument("--raw", type=Path)
    p.add_argument("--person-regex"); p.add_argument("--label-regex")
    i = sub.add_parser("inspect"); i.add_argument("--raw", type=Path, required=True)
    sub.add_parser("report")
    sub.add_parser("list")
    args = a.parse_args(argv)

    if args.cmd == "download":
        path = download(args.name)
        prepare(args.name, path)
    elif args.cmd == "prepare":
        if args.name in BASES and not (args.person_regex or args.label_regex):
            prepare(args.name, args.raw)
        else:
            prepare_custom(args.name, args.raw, args.person_regex, args.label_regex)
    elif args.cmd == "inspect":
        inspect(args.raw)
    elif args.cmd == "report":
        for name in available():
            report(name)
    elif args.cmd == "list":
        for k, v in BASES.items():
            print(f"{k:18s} {'Kaggle' if v['kaggle'] else 'à la main':10s} {v['note']}")


if __name__ == "__main__":
    main()
