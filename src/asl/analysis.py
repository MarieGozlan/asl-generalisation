"""Analyse des erreurs (étape 5), à partir des fichiers runs/<exp>/predictions/*.csv.

    # galerie d'images mal classées
    python -m asl.analysis erreurs --run runs/r18_cross --set "massey/toute_la_base"

    # quelles lettres s'effondrent quand on change de base ?
    python -m asl.analysis chute --run runs/r18_cross --de "asl_alphabet/test" --vers "massey/toute_la_base"

    # comparer deux expériences lettre par lettre sur le même jeu (ex. image vs points clés)
    python -m asl.analysis comparer --runs runs/r18_cross runs/kp_cross --set "massey/toute_la_base"

    # montrer les dégradations sur une image (figure pour le rapport)
    python -m asl.analysis degradations --image data/std/asl_alphabet/A/<fichier>
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .bases import STD_ROOT
from .letters import STATIC_LETTERS


def read_predictions(run: Path, set_name: str):
    path = Path(run) / "predictions" / f"{set_name.replace('/', '__')}.csv"
    if not path.exists():
        available = sorted(p.stem.replace("__", "/") for p in (Path(run) / "predictions").glob("*.csv"))
        raise SystemExit(f"Pas de prédictions pour {set_name!r}. Disponibles : {available}")
    with open(path) as f:
        return list(csv.DictReader(f))


def recall_per_letter(rows):
    tot, ok = defaultdict(int), defaultdict(int)
    for r in rows:
        tot[r["vraie"]] += 1
        ok[r["vraie"]] += int(r["correct"])
    return {l: ok[l] / tot[l] for l in STATIC_LETTERS if tot[l]}


def gallery_errors(run, set_name, out=None, n=24, seed=0, std_root=STD_ROOT):
    rows = [r for r in read_predictions(run, set_name) if r["correct"] == "0"]
    if not rows:
        print("Aucune erreur sur ce jeu.")
        return None
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    cols = 6
    fig, axes = plt.subplots(int(np.ceil(len(rows) / cols)), cols, figsize=(2.2 * cols, 2.5 * np.ceil(len(rows) / cols)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, r in zip(np.ravel(axes), rows):
        ax.imshow(Image.open(Path(std_root) / r["image"]).convert("RGB"))
        ax.set_title(f"vraie {r['vraie']} → {r['predite']}\n({float(r['confiance']):.0%})", fontsize=8,
                     color="firebrick")
    fig.suptitle(f"Erreurs — {Path(run).name} — {set_name}", fontsize=10)
    fig.tight_layout()
    out = Path(out or Path(run) / "figures" / f"erreurs__{set_name.replace('/', '__')}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Galerie : {out}")
    return out


def letter_drop(run, set_from, set_to, out=None):
    a = recall_per_letter(read_predictions(run, set_from))
    b = recall_per_letter(read_predictions(run, set_to))
    letters = [l for l in STATIC_LETTERS if l in a and l in b]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(letters))
    ax.bar(x - 0.2, [a[l] for l in letters], 0.4, label=set_from)
    ax.bar(x + 0.2, [b[l] for l in letters], 0.4, label=set_to)
    ax.set_xticks(x, letters); ax.set_ylim(0, 1.02); ax.set_ylabel("rappel (part de la lettre bien reconnue)")
    ax.legend(fontsize=8); ax.set_title(f"Rappel par lettre — {Path(run).name}", fontsize=10)
    fig.tight_layout()
    out = Path(out or Path(run) / "figures" / f"chute__{set_to.replace('/', '__')}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    drops = sorted(((a[l] - b[l], l) for l in letters), reverse=True)
    print("Lettres qui perdent le plus :", ", ".join(f"{l} ({d:+.2f})" for d, l in drops[:6]))
    print(f"Figure : {out}")
    return drops


def compare_runs(runs, set_name, out=None):
    recalls = {Path(r).name: recall_per_letter(read_predictions(r, set_name)) for r in runs}
    letters = [l for l in STATIC_LETTERS if all(l in rc for rc in recalls.values())]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(recalls)
    for i, (name, rc) in enumerate(recalls.items()):
        ax.bar(np.arange(len(letters)) - 0.4 + w / 2 + i * w, [rc[l] for l in letters], w, label=name)
    ax.set_xticks(range(len(letters)), letters); ax.set_ylim(0, 1.02); ax.set_ylabel("rappel")
    ax.legend(fontsize=8); ax.set_title(f"Comparaison par lettre — {set_name}", fontsize=10)
    fig.tight_layout()
    out = Path(out or Path(runs[0]).parent / "_synthese" / f"comparaison__{set_name.replace('/', '__')}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"Figure : {out}")
    return recalls


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("erreurs"); e.add_argument("--run", type=Path, required=True); e.add_argument("--set", required=True)
    e.add_argument("-n", type=int, default=24)
    c = sub.add_parser("chute"); c.add_argument("--run", type=Path, required=True)
    c.add_argument("--de", required=True); c.add_argument("--vers", required=True)
    k = sub.add_parser("comparer"); k.add_argument("--runs", nargs="+", required=True); k.add_argument("--set", required=True)
    d = sub.add_parser("degradations"); d.add_argument("--image", type=Path, required=True)
    d.add_argument("--out", type=Path, default=Path("runs/_synthese/degradations.png"))
    args = a.parse_args(argv)
    if args.cmd == "erreurs":
        gallery_errors(args.run, args.set, n=args.n)
    elif args.cmd == "chute":
        letter_drop(args.run, args.de, args.vers)
    elif args.cmd == "comparer":
        compare_runs(args.runs, args.set)
    else:
        from .corruptions import gallery
        args.out.parent.mkdir(parents=True, exist_ok=True)
        gallery(Image.open(args.image).convert("RGB"), args.out)
        print(f"Figure : {args.out}")


if __name__ == "__main__":
    main()
