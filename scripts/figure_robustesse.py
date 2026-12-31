"""Robustesse sur Roboflow selon l'intensité de la dégradation.

    PYTHONPATH=src python scripts/figure_robustesse.py

Lit resultats/fusion_v3/robustesse.csv : accuracy de chaque modèle multi-domaines sous 8 dégradations,
aux niveaux 1, 3 et 5, et part des photos où MediaPipe trouve la main.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from asl.metrics import COULEURS, GRIS, style_rapport

MODELES = [("v3_hybride_convnext_kp", "Hybride", "o"),
           ("v3_convnext_tiny", "ConvNeXt-Tiny", "s"),
           ("v3_dinov2_vits14_2p", "DINOv2", "^")]
BASE = "asl_letters_test"


def moyennes(fichier: Path):
    """{(modèle, colonne): {niveau: moyenne en % sur les dégradations}} ; niveau 0 = photos d'origine."""
    valeurs = defaultdict(lambda: defaultdict(list))
    for ligne in csv.DictReader(open(fichier, encoding="utf-8")):
        if ligne["base"] != BASE:
            continue
        for colonne in ("accuracy", "detection_main"):
            if ligne[colonne]:
                valeurs[ligne["experience"], colonne][int(ligne["severity"])].append(100 * float(ligne[colonne]))
    return {k: {n: float(np.mean(v)) for n, v in sorted(par_niveau.items())} for k, par_niveau in valeurs.items()}


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--csv", type=Path, default=Path("resultats/fusion_v3/robustesse.csv"))
    a.add_argument("--out", type=Path, default=Path("resultats/fusion_v3/robustesse_niveaux.png"))
    args = a.parse_args(argv)
    m = moyennes(args.csv)

    style_rapport()
    fig, (g, d) = plt.subplots(1, 2, figsize=(3.28, 1.6), width_ratios=(1.75, 1), layout="constrained")
    for (exp, nom, marque), couleur in zip(MODELES, COULEURS):
        serie = m[exp, "accuracy"]
        g.plot(list(serie), list(serie.values()), marker=marque, color=couleur, label=nom,
               markeredgecolor="white", markeredgewidth=0.6)
        print(f"{nom:14s}", "  ".join(f"niveau {n} : {v:.1f}" for n, v in serie.items()))
    g.set_title("Lettres reconnues (%)", loc="left")
    g.set_ylim(50, 85)
    g.legend(loc="lower left", handlelength=1.8, borderaxespad=0.2, labelspacing=0.3)

    serie = m["v3_hybride_convnext_kp", "detection_main"]
    d.plot(list(serie), list(serie.values()), marker="o", color=GRIS, markeredgecolor="white", markeredgewidth=0.6)
    for n, v in serie.items():
        d.annotate(f"{v:.0f}", (n, v), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=GRIS)
    d.set_title("Main trouvée (%)", loc="left")
    d.set_ylim(0, 100)
    print("Main trouvée  ", "  ".join(f"niveau {n} : {v:.1f}" for n, v in serie.items()))
    for ax in (g, d):
        ax.set_xticks([0, 1, 3, 5])
        ax.set_xlim(-0.3, 5.6)
        ax.set_xlabel("niveau de dégradation")
        ax.grid(axis="x", visible=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"Écrit : {args.out}")


if __name__ == "__main__":
    main()
