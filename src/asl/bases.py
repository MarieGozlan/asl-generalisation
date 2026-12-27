"""Préparation des bases publiques dans un format commun.

Chaque base a sa propre organisation (un dossier par lettre, lettre dans le nom
de fichier, fichier CSV de pixels, annotations COCO...). On les ramène toutes au
même format :

    data/std/<base>/<LETTRE>/<personne>__<nom_d_origine>.<ext>

- <LETTRE> : une des 24 lettres statiques (J et Z exclues, comme les classes
  space/del/nothing ou les chiffres) ;
- <personne> : identifiant de la personne qui fait le signe quand la base le
  fournit, sinon "inconnu". Il sert au découpage par personne.

Les images ne sont pas copiées : on crée des liens symboliques vers les
fichiers téléchargés (sauf Sign Language MNIST, écrit en PNG, et les bases COCO
recadrées en JPG avec marge).

Utilisation :
    python -m asl.bases download asl_alphabet          # bases Kaggle
    python -m asl.bases prepare asl_alphabet --raw <dossier téléchargé>
    python -m asl.bases inspect --raw <dossier>        # voir des noms de fichiers
    python -m asl.bases report                         # résumé des bases prêtes
    python -m asl.bases audit-md5                      # audit doublons & fuites MD5
    python -m asl.bases manifest                       # génère dataset_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
#   label_from  : "folder", "filename" (regex label_regex), "csv" ou "coco"
#   person_regex: regex avec un groupe (?P<person>...) appliquée au nom de fichier
#   include     : sous-chaîne qui doit figurer dans le chemin (optionnel)
#   exclude     : sous-chaînes qui excluent un chemin (insensible à la casse)
#   default_split / is_synthetic : métadonnées pour dataset_manifest.csv
# ---------------------------------------------------------------------------
BASES = {
    "asl_alphabet": dict(
        kaggle="grassknoted/asl-alphabet",
        source="https://www.kaggle.com/datasets/grassknoted/asl-alphabet",
        label_from="folder", include="asl_alphabet_train", person_regex=None,
        default_split="train", is_synthetic=False,
        note="87 000 images 200x200 ; nombre de personnes non documenté.",
    ),
    "asl_alphabet_test": dict(
        kaggle="danrasband/asl-alphabet-test",
        source="https://www.kaggle.com/datasets/danrasband/asl-alphabet-test",
        label_from="folder", person_regex=None,
        default_split="audit", is_synthetic=False,
        note="870+ images, à auditer en MD5 contre ASL Alphabet et Agrégé.",
    ),
    "asl_agrege": dict(
        kaggle=None,
        source="ASL Alphabet Agrégé (dossier local via --raw ; exclut *_rotate_*).",
        label_from="folder", person_regex=None,
        exclude=["_rotate_"],
        default_split="train", is_synthetic=False,
        note="Corpus ASL agrégé nettoyé des images pré-tournées (*_rotate_*).",
    ),
    "synthetic_asl_train": dict(
        kaggle="lexset/synthetic-asl-alphabet",
        source="https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet",
        label_from="folder", include="Train_Alphabet", person_regex=None,
        default_split="train", is_synthetic=True,
        note="Lexset Synthetic ASL (Train_Alphabet, rendu 3D varié 512x512).",
    ),
    "synthetic_asl_test": dict(
        kaggle="lexset/synthetic-asl-alphabet",
        source="https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet",
        label_from="folder", include="Test_Alphabet", person_regex=None,
        default_split="val", is_synthetic=True,
        note="Lexset Synthetic ASL (Test_Alphabet, utilisé en validation 50/50).",
    ),
    "asl_letters_valid": dict(
        kaggle=None,
        source="Roboflow ASL Letters au format COCO (dossier local via --raw).",
        label_from="coco", coco_splits=["valid"], crop_margin=0.15, person_regex=None,
        default_split="val", is_synthetic=False,
        note="Vraies photos Roboflow COCO (split valid), recadrées bbox +15 %.",
    ),
    "asl_letters_test": dict(
        kaggle=None,
        source="Roboflow ASL Letters au format COCO (dossier local via --raw).",
        label_from="coco", coco_splits=["train", "test"], crop_margin=0.15, person_regex=None,
        default_split="test_real", is_synthetic=False,
        note="Vraies photos Roboflow COCO (splits train+test, ~576 img), recadrées bbox +15 %.",
    ),
    "sign_mnist": dict(
        kaggle="datamunge/sign-language-mnist",
        source="https://www.kaggle.com/datasets/datamunge/sign-language-mnist",
        label_from="csv", person_regex=None,
        default_split="test_mnist", is_synthetic=False,
        note="34 627 images 28x28 en niveaux de gris, générées à partir de 1 704 photos.",
    ),
    "massey": dict(
        kaggle=None,
        source="Massey University, 2D Static Hand Gesture Colour Image Dataset for ASL (Barczak et al., 2011)",
        label_from="filename",
        label_regex=r"hand\d+_(?P<letter>[a-zA-Z0-9])_",
        person_regex=r"(?P<person>hand\d+)",
        default_split="test_loso", is_synthetic=False,
        note="2 425 images, 5 personnes.",
    ),
    "ieee_static": dict(
        kaggle=None,
        source="https://ieee-dataport.org/open-access/static-hand-gesture-asl (compte IEEE gratuit)",
        label_from="filename",
        label_regex=r"^(?P<letter>[a-zA-Z])_",
        person_regex=r"^[a-zA-Z]_(?P<person>\d+)",
        exclude=["Original videos"],
        default_split="test_loso", is_synthetic=False,
        note="Alphabet statique, 8 personnes (Pinto et al., 2019).",
    ),
    "asl_hg": dict(
        kaggle=None,
        source="https://data.mendeley.com/datasets/j4y5w2c8w9 (fichier ASL_Raw_Images.zip)",
        label_from="folder", person_regex=r"(?P<person>P\d+)_",
        exclude=["MediaPipe", "Processed"],
        default_split="test_loso", is_synthetic=False,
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
        if part.strip().upper() in {"J", "Z"} or part.strip().lower() in {"space", "del", "nothing", "blank"}:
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
    excludes = [x.lower() for x in cfg.get("exclude", [])]
    for f in sorted(raw.rglob("*")):
        if f.suffix.lower() not in IMG_EXT or not f.is_file():
            continue
        rel = f.relative_to(raw)
        s = str(rel)
        if cfg.get("include") and cfg["include"] not in s:
            continue
        s_low = s.lower()
        if any(x in s_low for x in excludes):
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


def prepare_coco(raw: Path, out: Path, cfg: dict) -> Counter:
    """Recadre les mains annotées au format Roboflow COCO avec une marge (+15 % par défaut)."""
    from PIL import Image

    counts = Counter()
    raw = Path(raw)
    margin = float(cfg.get("crop_margin", 0.15))
    allowed_splits = {s.lower() for s in cfg.get("coco_splits", [])}

    for ann_path in sorted(raw.rglob("*annotations*.json")):
        split_dir = ann_path.parent
        split_name = split_dir.name.lower()
        if allowed_splits and split_name not in allowed_splits:
            continue
        with open(ann_path, encoding="utf-8") as fh:
            coco = json.load(fh)

        cat_to_letter = {}
        for cat in coco.get("categories", []):
            letter = normalize(str(cat.get("name", "")))
            if letter is not None:
                cat_to_letter[cat["id"]] = letter

        img_by_id = {img["id"]: img for img in coco.get("images", [])}
        for ann in coco.get("annotations", []):
            letter = cat_to_letter.get(ann.get("category_id"))
            if letter is None:
                counts["_ignorées"] += 1
                continue
            img_info = img_by_id.get(ann.get("image_id"))
            if not img_info:
                counts["_ignorées"] += 1
                continue
            img_path = split_dir / img_info["file_name"]
            if not img_path.is_file():
                counts["_ignorées"] += 1
                continue

            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                counts["_ignorées"] += 1
                continue

            with Image.open(img_path) as im:
                im = im.convert("RGB")
                W, H = im.size
                mx, my = w * margin, h * margin
                x1 = max(0, int(round(x - mx)))
                y1 = max(0, int(round(y - my)))
                x2 = min(W, int(round(x + w + mx)))
                y2 = min(H, int(round(y + h + my)))
                if x2 <= x1 or y2 <= y1:
                    counts["_ignorées"] += 1
                    continue
                crop = im.crop((x1, y1, x2, y2))
                stem = _safe(Path(img_info["file_name"]).stem)
                dst = out / letter / f"inconnu__{split_name}-{stem}-ann{ann['id']}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    crop.save(dst, quality=95)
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
    if cfg["label_from"] == "csv":
        counts = prepare_sign_mnist(raw, out)
    elif cfg["label_from"] == "coco":
        counts = prepare_coco(raw, out, cfg)
    else:
        counts = prepare_files(name, raw, out, cfg)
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
# Audit MD5 & Manifeste unifié (déduplication inter-bases + pondération 55/45)
# ---------------------------------------------------------------------------
def file_md5(path: Path, chunk_size: int = 1 << 16) -> str:
    h = hashlib.md5()
    with open(path.resolve(), "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _iter_std_images(name: str, std_root: Path = STD_ROOT):
    base = Path(std_root) / name
    if not base.exists():
        return
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name not in LETTER_TO_IDX:
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            person_id = f.name.split("__", 1)[0] if "__" in f.name else "inconnu"
            yield f, d.name, person_id


def audit_md5(names: list[str] | None = None, std_root: Path = STD_ROOT) -> dict:
    """Calcule les hashs MD5 par base et signale les doublons internes et fuites inter-bases."""
    names = names or available(std_root)
    hashes_by_base: dict[str, set[str]] = {}
    internal_dups: dict[str, int] = {}

    for name in names:
        seen: set[str] = set()
        dups = 0
        for f, _, _ in _iter_std_images(name, std_root):
            md5 = file_md5(f)
            if md5 in seen:
                dups += 1
            else:
                seen.add(md5)
        hashes_by_base[name] = seen
        internal_dups[name] = dups
        print(f"[MD5] {name:20s} : {len(seen):6d} uniques, {dups:5d} doublons internes")

    overlaps: dict[tuple[str, str], int] = {}
    for i, b1 in enumerate(names):
        for b2 in names[i + 1 :]:
            common = len(hashes_by_base[b1] & hashes_by_base[b2])
            if common > 0:
                overlaps[(b1, b2)] = common
                print(f"  [ALERTE FUITE] {b1} <-> {b2} : {common} images identiques (MD5)")
    if not overlaps:
        print("  Aucune fuite MD5 détectée entre les bases auditées.")
    return dict(unique_counts={k: len(v) for k, v in hashes_by_base.items()},
                internal_dups=internal_dups, overlaps=overlaps)


def build_manifest(
    out_csv: Path | None = None,
    names: list[str] | None = None,
    std_root: Path = STD_ROOT,
    real_ratio: float = 0.55,
) -> Path:
    """Construit dataset_manifest.csv sans doublons MD5 et avec pondération réel/synthétique."""
    out_csv = Path(out_csv) if out_csv else DATA_ROOT / "dataset_manifest.csv"
    names = names or available(std_root)

    # Priorité : val/test d'abord (zéro fuite dans le train), puis train, puis audit.
    priority = {"test_real": 0, "test_loso": 1, "test_mnist": 2, "val": 3, "train": 4, "audit": 5}
    ordered = sorted(names, key=lambda n: priority.get(BASES.get(n, {}).get("default_split", "train"), 4))

    eval_md5s: set[str] = set()
    train_md5s: set[str] = set()
    rows: list[dict] = []
    dropped = Counter()

    for name in ordered:
        cfg = BASES.get(name, {})
        split = cfg.get("default_split", "train")
        is_synth = bool(cfg.get("is_synthetic", False))
        local_seen: set[str] = set()

        for f, label, person_id in _iter_std_images(name, std_root):
            md5 = file_md5(f)
            if split in {"test_real", "test_loso", "test_mnist", "val"}:
                if md5 in local_seen:
                    dropped[f"{name}:dup_interne"] += 1
                    continue
                local_seen.add(md5)
                eval_md5s.add(md5)
            elif split == "train":
                if md5 in eval_md5s:
                    dropped[f"{name}:fuite_eval"] += 1
                    continue
                if md5 in train_md5s:
                    dropped[f"{name}:dup_train"] += 1
                    continue
                train_md5s.add(md5)
            else:  # audit (ex. asl_alphabet_test)
                if md5 in local_seen:
                    dropped[f'{name}:dup_interne'] += 1
                    continue
                local_seen.add(md5)
                if md5 in train_md5s:
                    dropped[f"{name}:fuite_train"] += 1
                    continue

            rows.append(dict(
                path=str(f.absolute()),
                label=label,
                domain=name,
                person_id=person_id,
                md5=md5,
                split=split,
                is_synthetic=is_synth,
                sample_weight=1.0,
            ))

    # Pondération 55 % réel / 45 % synthétique sur le split train
    train_real = [r for r in rows if r["split"] == "train" and not r["is_synthetic"]]
    train_synth = [r for r in rows if r["split"] == "train" and r["is_synthetic"]]
    n_train = len(train_real) + len(train_synth)
    if train_real and train_synth:
        w_real = real_ratio * n_train / len(train_real)
        w_synth = (1.0 - real_ratio) * n_train / len(train_synth)
        for r in train_real:
            r["sample_weight"] = round(w_real, 6)
        for r in train_synth:
            r["sample_weight"] = round(w_synth, 6)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "label", "domain", "person_id", "md5", "split", "sample_weight"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    split_counts = Counter(r["split"] for r in rows)
    print(f"Manifeste écrit : {out_csv} ({len(rows)} images uniques)")
    print(f"  par split : {dict(sorted(split_counts.items()))}")
    if train_real and train_synth:
        print(f"  pondération train : {len(train_real)} réel ({real_ratio:.0%}) / "
              f"{len(train_synth)} synthétique ({1 - real_ratio:.0%})")
    if dropped:
        print(f"  images écartées (doublons/fuites MD5) : {dict(dropped)}")
    return out_csv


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
    m = sub.add_parser("audit-md5"); m.add_argument("--bases", nargs="*")
    mf = sub.add_parser("manifest")
    mf.add_argument("--out", type=Path)
    mf.add_argument("--bases", nargs="*")
    mf.add_argument("--real-ratio", type=float, default=0.55)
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
            print(f"{k:20s} {'Kaggle' if v['kaggle'] else 'à la main':10s} {v['note']}")
    elif args.cmd == "audit-md5":
        audit_md5(args.bases)
    elif args.cmd == "manifest":
        build_manifest(args.out, args.bases, real_ratio=args.real_ratio)


if __name__ == "__main__":
    main()
