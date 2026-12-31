"""Ensemble de modèles : moyenne des probabilités de plusieurs runs (cours 5, p. 14 à 20).

Chaque run enregistre, pour chaque jeu évalué, les probabilités des 24 lettres
(runs/<exp>/predictions/<jeu>.npz). Ce module les moyenne entre plusieurs runs
(typiquement la même configuration avec des graines différentes), sans GPU ni
rechargement des modèles.

Pour ne pas attribuer à une technique un gain qui vient de l'ensemble (cours 5,
p. 18), le tableau donne côte à côte : l'ensemble, la moyenne ± écart-type (n - 1) des
modèles seuls, et le meilleur modèle seul.

    python -m asl.ensemble --runs runs/e4_aug_strong_s0 runs/e4_aug_strong_s1 runs/e4_aug_strong_s2 \\
        --out runs/_ensembles/e4_aug_strong
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import compute_metrics


def _load(run: Path, set_file: str):
    d = np.load(run / "predictions" / set_file, allow_pickle=False)
    return d["keys"], d["y"], d["prob"].astype(np.float32), d["missing_labels"]


def _evals_by_set(run: Path) -> dict:
    """Métadonnées (base, protocole, dégradation…) de chaque jeu, lues dans results.json."""
    path = run / "results.json"
    if not path.exists():
        return {}
    return {e["set"].replace("/", "__"): e for e in json.loads(path.read_text(encoding="utf-8")).get("evals", [])}


def ensemble(runs: list[Path], out: Path | None = None) -> list[dict]:
    runs = [Path(r) for r in runs]
    if len(runs) < 2:
        raise SystemExit("Il faut au moins 2 runs pour un ensemble.")
    sets = set.intersection(*[{p.name for p in (r / "predictions").glob("*.npz")} for r in runs])
    if not sets:
        raise SystemExit("Aucun jeu commun avec probabilités (.npz) : relancez les runs avec le code actuel.")
    meta = _evals_by_set(runs[0])
    rows = []
    for set_file in sorted(sets):
        keys0, y0, _, miss0 = _load(runs[0], set_file)
        probs, singles = [], []
        for r in runs:
            keys, y, prob, miss = _load(r, set_file)
            # Les runs doivent avoir évalué exactement les mêmes images, dans le même ordre.
            if not (np.array_equal(keys, keys0) and np.array_equal(y, y0) and np.array_equal(miss, miss0)):
                raise SystemExit(f"{set_file} : {r.name} n'a pas évalué les mêmes images que {runs[0].name}.")
            probs.append(prob)
            singles.append(compute_metrics(y, prob.argmax(1), miss))
        m = compute_metrics(y0, np.mean(probs, axis=0).argmax(1), miss0)
        acc_s = np.array([s["accuracy_all"] for s in singles])
        f1_s = np.array([s["f1_macro"] for s in singles])
        e = meta.get(set_file.removesuffix(".npz"), {})
        rows.append(dict(
            set=set_file.removesuffix(".npz").replace("__", "/"),
            protocol=e.get("protocol"), corruption=e.get("corruption"), severity=e.get("severity"),
            n_modeles=len(runs), n=m["n"] + m["n_missing"],
            accuracy_ensemble=round(m["accuracy_all"], 4), f1_ensemble=round(m["f1_macro"], 4),
            accuracy_seuls_moyenne=round(float(acc_s.mean()), 4), accuracy_seuls_ecart_type=round(float(acc_s.std(ddof=1)), 4),
            accuracy_meilleur_seul=round(float(acc_s.max()), 4),
            f1_seuls_moyenne=round(float(f1_s.mean()), 4), f1_seuls_ecart_type=round(float(f1_s.std(ddof=1)), 4),
        ))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "ensemble.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "ensemble.json").write_text(json.dumps(dict(runs=[str(r) for r in runs], sets=rows),
                                                      indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--runs", nargs="+", type=Path, required=True)
    a.add_argument("--out", type=Path, default=None, help="dossier où écrire ensemble.csv et ensemble.json")
    a.add_argument("--toutes", action="store_true", help="afficher aussi les jeux dégradés")
    args = a.parse_args(argv)
    rows = ensemble(args.runs, args.out)
    print(f"{'jeu':45s} {'ensemble':>9s} {'seuls (moy ± é-t)':>19s} {'meilleur seul':>14s}")
    for r in rows:
        if r["corruption"] and not args.toutes:
            continue
        print(f"{r['set']:45s} {r['accuracy_ensemble']:9.4f} "
              f"{r['accuracy_seuls_moyenne']:10.4f} ± {r['accuracy_seuls_ecart_type']:.4f} {r['accuracy_meilleur_seul']:14.4f}")


if __name__ == "__main__":
    main()
