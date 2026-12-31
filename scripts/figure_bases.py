"""Planche d'exemples : les mêmes lettres dans chaque base (figure du rapport).

    PYTHONPATH=src python scripts/figure_bases.py --out rapport/figures/bases.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BASES = [
    ("asl_alphabet", "ASL Alphabet\n(entraînement)"),
    ("asl_alphabet_test", "ASL Alphabet Test"),
    ("asl_hg", "ASL-HG\n(10 personnes)"),
    ("sign_mnist", "Sign MNIST\n(28 × 28)"),
]
LETTRES = ["A", "B", "L", "V", "Y"]


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--std-root", type=Path, default=Path("data/std"))
    a.add_argument("--out", type=Path, default=Path("rapport/figures/bases.jpg"))
    a.add_argument("--index", type=int, default=0, help="rang de l'image choisie dans chaque dossier")
    args = a.parse_args(argv)
    fig, axes = plt.subplots(len(BASES), len(LETTRES), figsize=(7.5, 6.4))
    for i, (base, nom) in enumerate(BASES):
        for j, lettre in enumerate(LETTRES):
            ax = axes[i, j]
            fichiers = sorted((args.std_root / base / lettre).glob("*"))
            if fichiers:
                img = Image.open(fichiers[min(args.index, len(fichiers) - 1)]).convert("RGB")
                ax.imshow(img.resize((160, 160)))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(lettre, fontsize=11)
            if j == 0:
                ax.set_ylabel(nom, fontsize=9)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, pil_kwargs={"quality": 90} if args.out.suffix == ".jpg" else None)
    print(f"Écrit : {args.out}")


if __name__ == "__main__":
    main()
