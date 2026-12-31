"""Lecture des bases standardisées, manifeste CSV, découpages et jeux de données PyTorch.

Découpages disponibles pour une base (70 % train / 15 % validation / 15 % test,
lettre par lettre) :

- "random"  : tirage aléatoire, comme dans la plupart des notebooks Kaggle ;
- "block"   : images triées par numéro et découpées en blocs contigus, avec une
              marge écartée entre les blocs. Limite les quasi-doublons entre
              train et test quand les photos sont prises en rafale ;
- "subject" : par personne. Les personnes du test (et de la validation) n'ont
              aucune image en entraînement. Nécessite une base où la personne
              est connue.

Trois façons de présenter une image au modèle (« input ») :
- "image"     : l'image entière ;
- "crop"      : l'image recadrée autour de la main détectée par MediaPipe ;
- "keypoints" : les 21 points de la main (63 nombres), sans l'image.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .bases import IMG_EXT, STD_ROOT
from .letters import LETTER_TO_IDX, normalize

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    person: str
    base: str
    weight: float = 1.0

    @property
    def key(self) -> str:
        """Identifiant stable d'une image : <base>/<lettre>/<fichier>."""
        return f"{self.base}/{self.path.parent.name}/{self.path.name}"


def _file_number(p: Path) -> int:
    nums = re.findall(r"\d+", p.stem.split("__", 1)[-1])
    return int(nums[-1]) if nums else -1


def _files_by_letter(name: str, std_root: Path, keypoints_only: bool) -> dict[str, list[Path]]:
    """{lettre: images} d'une base standardisée, lues dans son dossier ou, à défaut, dans le cache des points clés."""
    root = Path(std_root) / name
    if root.exists():
        dirs = {normalize(d.name): d for d in sorted(root.iterdir()) if d.is_dir()}
        return {letter: [f for f in d.iterdir() if f.suffix.lower() in IMG_EXT]
                for letter, d in dirs.items() if letter is not None}
    if keypoints_only:
        from .keypoints import cache_path
        if cache_path(name).exists():
            files = defaultdict(list)
            for key in np.load(cache_path(name), allow_pickle=False)["keys"]:  # <base>/<lettre>/<fichier>
                _, letter, filename = str(key).split("/", 2)
                files[letter].append(root / letter / filename)
            return dict(sorted(files.items()))
    raise FileNotFoundError(f"Base {name!r} introuvable dans {std_root}. Préparez-la avec `python -m asl.bases`.")


def load_base(name: str, std_root: Path = STD_ROOT, max_per_class: int | None = None,
              keypoints_only: bool = False) -> list[Sample]:
    """Toutes les images d'une base standardisée (data/std/<name>/<LETTRE>/...).

    keypoints_only=True (modèle à points clés) : si les images ne sont pas sur cette machine, la liste vient du
    cache data/keypoints/, qui contient aussi les images sans main détectée.
    """
    samples = []
    for letter, files in _files_by_letter(name, std_root, keypoints_only).items():
        files.sort(key=lambda f: (f.name.split("__", 1)[0], _file_number(f), f.name))
        if max_per_class and len(files) > max_per_class:
            step = len(files) / max_per_class
            files = [files[int(i * step)] for i in range(max_per_class)]
        for f in files:
            samples.append(Sample(f, LETTER_TO_IDX[letter], f.name.split("__", 1)[0], name))
    if not samples:
        raise FileNotFoundError(f"Aucune image dans {Path(std_root) / name}")
    return samples


def load_manifest(
    manifest_csv: Path,
    splits: set[str] | list[str] | None = None,
    domains: set[str] | list[str] | None = None,
    max_per_class: int | None = None,
) -> list[Sample]:
    """Charge des Sample depuis dataset_manifest.csv en préservant domain, person_id et sample_weight."""
    manifest_csv = Path(manifest_csv)
    if not manifest_csv.exists():
        raise FileNotFoundError(
            f"Manifeste introuvable : {manifest_csv}. Générez-le avec `python -m asl.bases manifest`."
        )
    allowed_splits = set(splits) if splits is not None else None
    allowed_domains = set(domains) if domains is not None else None

    by_label: dict[int, list[Sample]] = defaultdict(list)
    with open(manifest_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if allowed_splits is not None and row["split"] not in allowed_splits:
                continue
            if allowed_domains is not None and row["domain"] not in allowed_domains:
                continue
            letter = normalize(row["label"])
            if letter is None:
                continue
            s = Sample(
                path=Path(row["path"]),
                label=LETTER_TO_IDX[letter],
                person=row.get("person_id", "inconnu") or "inconnu",
                base=row["domain"],
                weight=float(row.get("sample_weight", 1.0) or 1.0),
            )
            by_label[s.label].append(s)

    samples: list[Sample] = []
    for label in sorted(by_label):
        items = by_label[label]
        if max_per_class and len(items) > max_per_class:
            step = len(items) / max_per_class
            items = [items[int(i * step)] for i in range(max_per_class)]
        samples.extend(items)
    if not samples:
        raise FileNotFoundError(f"Aucune image retenue dans {manifest_csv} (splits={splits}, domains={domains})")
    return samples


def make_weighted_sampler(samples: list[Sample], num_samples: int | None = None) -> WeightedRandomSampler | None:
    """Crée un WeightedRandomSampler si les poids des exemples ne sont pas tous égaux."""
    weights = [float(s.weight) for s in samples]
    if not weights or (max(weights) - min(weights)) < 1e-6:
        return None
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples or len(weights),
        replacement=True,
    )


def persons_of(samples: list[Sample]) -> list[str]:
    return sorted({s.person for s in samples})


def split(samples: list[Sample], mode: str = "block", fractions=(0.70, 0.15, 0.15), gap: float = 0.02,
          seed: int = 0, test_persons: list[str] | None = None, val_persons: list[str] | None = None):
    """Renvoie (train, val, test)."""
    assert abs(sum(fractions) - 1) < 1e-6
    rng = random.Random(seed)

    if mode == "subject":
        persons = persons_of(samples)
        if len(persons) < 3 or persons == ["inconnu"]:
            raise ValueError("Découpage par personne impossible : il faut au moins 3 personnes identifiées "
                             f"(personnes trouvées : {persons}).")
        if not test_persons:
            shuffled = persons[:]
            rng.shuffle(shuffled)
            n_test = max(1, round(fractions[2] * len(persons)))
            n_val = max(1, round(fractions[1] * len(persons)))
            test_persons = shuffled[:n_test]
            val_persons = val_persons or shuffled[n_test:n_test + n_val]
        elif not val_persons:
            rest = [p for p in persons if p not in test_persons]
            rng.shuffle(rest)
            val_persons = rest[:max(1, round(fractions[1] * len(persons)))]
        overlap = set(test_persons) & set(val_persons)
        if overlap:
            raise ValueError(f"Personnes à la fois en validation et en test : {overlap}")
        tr = [s for s in samples if s.person not in test_persons and s.person not in val_persons]
        va = [s for s in samples if s.person in val_persons]
        te = [s for s in samples if s.person in test_persons]
        return tr, va, te

    by_label = defaultdict(list)
    for s in samples:
        by_label[s.label].append(s)
    out = ([], [], [])
    for label, items in sorted(by_label.items()):
        n = len(items)
        if mode == "random":
            items = items[:]
            rng.shuffle(items)
            n_tr, n_va = int(fractions[0] * n), int(fractions[1] * n)
            parts = (items[:n_tr], items[n_tr:n_tr + n_va], items[n_tr + n_va:])
        elif mode == "block":
            g = int(gap * n)
            usable = n - 2 * g
            n_tr, n_va = int(fractions[0] * usable), int(fractions[1] * usable)
            a, b = n_tr, n_tr + g + n_va
            parts = (items[:a], items[a + g:b], items[b + g:])
        else:
            raise ValueError(f"découpage inconnu : {mode}")
        for bucket, part in zip(out, parts):
            bucket.extend(part)
    return out


def describe(samples: list[Sample]) -> str:
    if not samples:
        return "0 image"
    c = Counter(s.label for s in samples)
    p = len({s.person for s in samples})
    return (f"{len(samples)} images, {len(c)} lettres, min/max par lettre {min(c.values())}/{max(c.values())}, "
            f"{p} personne(s)")


# ---------------------------------------------------------------------------
# Transformations (toutes picklables pour num_workers > 0 sous Windows et Colab)
# ---------------------------------------------------------------------------
class PadToSquare:
    """Ajoute des bandes symétriques pour rendre une image carrée sans déformation."""

    def __init__(self, fill: tuple[int, int, int] = (0, 0, 0)):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        diff = abs(w - h)
        pad_left = diff // 2 if w < h else 0
        pad_right = diff - pad_left if w < h else 0
        pad_top = diff // 2 if h < w else 0
        pad_bottom = diff - pad_top if h < w else 0
        return ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill)


def build_transforms(
    img_size: int = 224,
    augment: str = "none",
    pad_to_square: bool = True,
    hflip: bool = False,
):
    """Renvoie (transform_train, transform_eval).

    augment :
    - "none"   : (PadToSquare +) redimensionnement + normalisation ;
    - "light"  : recadrage aléatoire, petite rotation ;
    - "strong" : en plus, couleurs, flou, niveaux de gris, effacement aléatoire.
    hflip : active RandomHorizontalFlip(p=0.5) en entraînement (ablation main gauche/droite).
    """
    pre = [PadToSquare()] if pad_to_square else []
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    evalt = T.Compose(pre + [T.Resize((img_size, img_size))] + norm)

    flip = [T.RandomHorizontalFlip(p=0.5)] if hflip else []
    if augment == "none":
        return (T.Compose(pre + flip + [T.Resize((img_size, img_size))] + norm) if flip else evalt), evalt

    geo = pre + flip + [T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.8, 1.25)), T.RandomRotation(15)]
    if augment == "light":
        return T.Compose(geo + norm), evalt
    if augment == "strong":
        photo = [T.ColorJitter(0.5, 0.5, 0.4, 0.05),
                 T.RandomGrayscale(0.15),
                 T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.3)]
        return T.Compose(geo + photo + norm + [T.RandomErasing(p=0.3, scale=(0.02, 0.15))]), evalt
    raise ValueError(f"augmentation inconnue : {augment}")


def _square_box(box, w, h, margin=0.25):
    """Boîte carrée autour de la main (coordonnées normalisées -> pixels), avec une marge."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
    side = max((x1 - x0) * w, (y1 - y0) * h) * (1 + 2 * margin)
    side = max(side, 16)
    return (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))


def stable_seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class ImageDataset(Dataset):
    """Images (entières ou recadrées sur la main), avec une dégradation optionnelle."""

    def __init__(self, samples, transform, boxes=None, corruption=None, corruption_tag=""):
        self.samples = samples
        self.transform = transform
        self.boxes = boxes
        self.corruption = corruption
        self.tag = corruption_tag

    def __len__(self):
        return len(self.samples)

    def load(self, i) -> Image.Image:
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        if self.corruption is not None:
            img = self.corruption(img, np.random.default_rng(stable_seed(s.key, self.tag)))
        if self.boxes is not None:
            box = self.boxes.get(s.key)
            if box is not None:
                img = img.crop(_square_box(box, *img.size))
        return img

    def __getitem__(self, i):
        return self.transform(self.load(i)), self.samples[i].label


class KeypointDataset(Dataset):
    """Les 63 coordonnées normalisées de la main. Les images sans main détectée sont exclues."""

    def __init__(self, samples, features: dict, augment: bool = False):
        kept = [s for s in samples if s.key in features]
        self.items = [(features[s.key], s.label) for s in kept]
        self.keys = [s.key for s in kept]
        # Lettres vraies des images sans main détectée (comptées comme erreurs à l'évaluation).
        self.missing_labels = [s.label for s in samples if s.key not in features]
        self.n_missing = len(self.missing_labels)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        x = torch.as_tensor(x, dtype=torch.float32)
        if self.augment:
            from .keypoints import augment_features
            x = augment_features(x)
        return x, y
