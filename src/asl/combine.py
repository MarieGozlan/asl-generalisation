"""Combinaison d'un modèle « image » et d'un modèle « points clés », image par image.

Le modèle points clés ne peut répondre que si MediaPipe a trouvé la main. Deux règles :
- repli   : points clés si la main est trouvée, image sinon ;
- moyenne : moyenne des probabilités des deux modèles si la main est trouvée, image sinon.

Chaque côté peut regrouper plusieurs runs (par exemple 3 graines) : leurs probabilités
sont d'abord moyennées (ensemble, cours 5, p. 14 à 20). Les runs doivent avoir été
évalués sur les mêmes images (mêmes options --eval et --eval-max-per-class).

    python -m asl.combine --image runs/e3_image_s0 runs/e3_image_s1 \\
        --keypoints runs/e3_keypoints_s0 runs/e3_keypoints_s1 --out runs/_combinaisons/e3
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import compute_metrics


def _load_side(runs: list[Path], set_file: str):
    """Moyenne des probabilités de plusieurs runs du même côté ; renvoie (clés, y, prob, lettres manquantes)."""
    ref = None
    probs = []
    for r in runs:
        d = np.load(r / "predictions" / set_file, allow_pickle=False)
        cur = (d["keys"], d["y"], d["missing_labels"])
        if ref is None:
            ref = cur
        elif not all(np.array_equal(a, b) for a, b in zip(ref, cur)):
            raise SystemExit(f"{set_file} : {r.name} n'a pas évalué les mêmes images que {runs[0].name}.")
        probs.append(d["prob"].astype(np.float32))
    return ref[0], ref[1], np.mean(probs, axis=0), ref[2]


def combine(image_runs, kp_runs, out=None) -> list[dict]:
    image_runs, kp_runs = [Path(r) for r in image_runs], [Path(r) for r in kp_runs]
    files = lambda r: {p.name for p in (r / "predictions").glob("*.npz")}
    sets = set.intersection(*[files(r) for r in image_runs + kp_runs])
    if not sets:
        raise SystemExit("Aucun jeu commun avec probabilités (.npz) entre les runs image et points clés.")
    rows = []
    for set_file in sorted(sets):
        k_img, y_img, p_img, miss_img = _load_side(image_runs, set_file)
        k_kp, _, p_kp, miss_kp = _load_side(kp_runs, set_file)
        if len(miss_img):
            raise SystemExit(f"{set_file} : le côté image a des images non classées ; donnez des runs --input image.")
        pos = {k: i for i, k in enumerate(k_img)}
        if any(k not in pos for k in k_kp) or len(k_kp) + len(miss_kp) != len(k_img):
            raise SystemExit(f"{set_file} : les runs image et points clés n'ont pas évalué les mêmes images.")
        idx = np.array([pos[k] for k in k_kp], dtype=int)
        found = np.zeros(len(k_img), dtype=bool)
        found[idx] = True

        pred_img = p_img.argmax(1)
        p_kp_full = np.zeros_like(p_img)
        p_kp_full[idx] = p_kp
        repli = np.where(found, p_kp_full.argmax(1), pred_img)
        moyenne = np.where(found, (0.5 * p_img + 0.5 * p_kp_full).argmax(1), pred_img)

        m_img = compute_metrics(y_img, pred_img)
        m_kp = compute_metrics(y_img[idx], p_kp.argmax(1), y_img[~found])
        m_rep = compute_metrics(y_img, repli)
        m_moy = compute_metrics(y_img, moyenne)
        rows.append(dict(
            set=set_file.removesuffix(".npz").replace("__", "/"), n=len(y_img),
            main_trouvee=round(float(found.mean()), 4),
            accuracy_image=round(m_img["accuracy_all"], 4), accuracy_points=round(m_kp["accuracy_all"], 4),
            accuracy_repli=round(m_rep["accuracy_all"], 4), accuracy_moyenne=round(m_moy["accuracy_all"], 4),
            f1_image=round(m_img["f1_macro"], 4), f1_points=round(m_kp["f1_macro"], 4),
            f1_repli=round(m_rep["f1_macro"], 4), f1_moyenne=round(m_moy["f1_macro"], 4),
            # Sur les seules images où la main est trouvée : qui a raison ?
            accuracy_image_si_main=round(float((pred_img[found] == y_img[found]).mean()), 4) if found.any() else None,
            accuracy_points_si_main=round(m_kp["accuracy"], 4) if found.any() else None,
        ))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "combinaison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "combinaison.json").write_text(json.dumps(
            dict(image=[str(r) for r in image_runs], keypoints=[str(r) for r in kp_runs], sets=rows),
            indent=2, ensure_ascii=False))
    return rows


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--image", nargs="+", type=Path, required=True, help="run(s) --input image")
    a.add_argument("--keypoints", nargs="+", type=Path, required=True, help="run(s) --input keypoints")
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--toutes", action="store_true", help="afficher aussi les jeux dégradés")
    args = a.parse_args(argv)
    rows = combine(args.image, args.keypoints, args.out)
    print(f"{'jeu':40s} {'main':>6s} {'image':>7s} {'points':>7s} {'repli':>7s} {'moyenne':>8s}")
    for r in rows:
        if ("+" in r["set"] or r["set"].endswith("sous_ensemble")) and not args.toutes:
            continue
        print(f"{r['set']:40s} {r['main_trouvee']:6.1%} {r['accuracy_image']:7.4f} {r['accuracy_points']:7.4f} "
              f"{r['accuracy_repli']:7.4f} {r['accuracy_moyenne']:8.4f}")


if __name__ == "__main__":
    main()
