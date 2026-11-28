"""Lecture des bases standardisées, découpages et jeux de données PyTorch.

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

import hashlib
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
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

    @property
    def key(self) -> str:
        """Identifiant stable d'une image : <base>/<lettre>/<fichier>."""
        return f"{self.base}/{self.path.parent.name}/{self.path.name}"


def _file_number(p: Path) -> int:
    nums = re.findall(r"\d+", p.stem.split("__", 1)[-1])
    return int(nums[-1]) if nums else -1


def load_base(name: str, std_root: Path = STD_ROOT, max_per_class: int | None = None) -> list[Sample]:
    """Toutes les images d'une base standardisée (data/std/<name>/<LETTRE>/...).

    `max_per_class` garde un sous-ensemble régulier (une image sur k, dans l'ordre),
    identique d'un appel à l'autre : utile pour des essais rapides, et pour que
    les points clés pré-calculés correspondent exactement aux mêmes images.
    """
    root = Path(std_root) / name
    if not root.exists():
        raise FileNotFoundError(f"Base {name!r} introuvable dans {std_root}. Préparez-la avec `python -m asl.bases`.")
    samples = []
    for d in sorted(root.iterdir()):
        letter = normalize(d.name) if d.is_dir() else None
        if letter is None:
            continue
        files = [f for f in d.iterdir() if f.suffix.lower() in IMG_EXT]
        files.sort(key=lambda f: (f.name.split("__", 1)[0], _file_number(f), f.name))
        if max_per_class and len(files) > max_per_class:
            step = len(files) / max_per_class
            files = [files[int(i * step)] for i in range(max_per_class)]
        for f in files:
            samples.append(Sample(f, LETTER_TO_IDX[letter], f.name.split("__", 1)[0], name))
    if not samples:
        raise FileNotFoundError(f"Aucune image dans {root}")
    return samples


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
# Transformations
# ---------------------------------------------------------------------------
def build_transforms(img_size: int = 224, augment: str = "none"):
    """Renvoie (transform_train, transform_eval).

    augment :
      - "none"   : redimensionnement + normalisation ;
      - "light"  : recadrage aléatoire, petite rotation ;
      - "strong" : en plus, couleurs, flou, niveaux de gris, effacement aléatoire.
    Jamais de retournement horizontal : il transformerait une main droite en main gauche.
    """
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    evalt = T.Compose([T.Resize((img_size, img_size))] + norm)
    if augment == "none":
        return evalt, evalt
    geo = [T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomRotation(15)]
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
    """Images (entières ou recadrées sur la main), avec une dégradation optionnelle.

    corruption : fonction (image PIL, rng) -> image PIL, appliquée avant le
                 recadrage, comme une vraie photo dégradée.
    boxes      : {clé d'image: (x0, y0, x1, y1) normalisés} pour le mode "crop".
                 Sans boîte (main non détectée), on garde l'image entière.
    """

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
        self.n_missing = len(samples) - len(self.items)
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
