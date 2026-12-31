"""Combinaison d'un modèle « image » et d'un modèle « points clés », image par image.

Le modèle points clés ne peut répondre que si MediaPipe a trouvé la main. Deux règles :
- repli   : points clés si la main est trouvée, image sinon ;
- moyenne : (1 - alpha) * image + alpha * points clés si la main est trouvée, image sinon.
  Par défaut alpha = 0,5, fixé à l'avance ; avec --calibrer, alpha est choisi sur des jeux de validation.

Chaque côté peut regrouper plusieurs runs (par exemple 3 graines) : leurs probabilités
sont d'abord moyennées (ensemble, cours 5, p. 14 à 20). Les runs doivent avoir été
évalués sur les mêmes images (mêmes options --eval et --eval-max-per-class) ; sinon,
--intersection compare les modèles sur les seules images communes où la main est trouvée.

Pour chaque jeu, un test de McNemar dit si l'écart entre l'image seule et la moyenne dépasse le hasard.
Avec --out, la combinaison est enregistrée comme un run (results.json et predictions/) :
asl.summarize et asl.analysis la lisent comme les autres.

    # Moyenne simple, 3 graines de chaque côté
    python -m asl.combine --image runs/e4_aug_strong_s{0,1,2} --keypoints runs/kp_s{0,1,2} --out runs/_combinaison

    # Modèle hybride : alpha choisi sur la validation (moyenne des F1 macro synthétique et réel)
    python -m asl.combine --image runs/v3_convnext_tiny --keypoints runs/v3_keypoints_angles \\
        --calibrer synthetic_asl_test asl_letters_valid --intersection --out runs/v3_hybride_convnext_kp
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .bases import BASES
from .metrics import compute_metrics, save_predictions

ALPHAS = [round(0.05 * i, 2) for i in range(21)]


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


class Pair:
    """Un jeu évalué par les deux côtés, aligné image par image."""

    def __init__(self, image_runs, kp_runs, set_file: str, intersection: bool = False):
        keys, y, p_img, miss_img = _load_side(image_runs, set_file)
        k_kp, _, p_kp, miss_kp = _load_side(kp_runs, set_file)
        if len(miss_img):
            raise SystemExit(f"{set_file} : le côté image a des images non classées ; donnez des runs --input image.")
        pos = {k: i for i, k in enumerate(keys)}
        self.partial = any(k not in pos for k in k_kp) or len(k_kp) + len(miss_kp) != len(keys)
        if self.partial and not intersection:
            raise SystemExit(f"{set_file} : les runs image et points clés n'ont pas évalué les mêmes images "
                             f"({len(keys)} et {len(k_kp) + len(miss_kp)}). Relancez-les avec le même "
                             "--eval-max-per-class, ou ajoutez --intersection.")
        common = np.array([k in pos for k in k_kp], dtype=bool)
        idx = np.array([pos[k] for k in k_kp if k in pos], dtype=int)
        found = np.zeros(len(keys), dtype=bool)
        found[idx] = True
        p_full = np.zeros_like(p_img)
        p_full[idx] = p_kp[common]
        # Images différentes des deux côtés : les prédictions des points clés ne disent pas quelles images sans
        # main ont été évaluées, on ne garde donc que les images communes où la main est trouvée.
        keep = found if self.partial else np.ones(len(keys), dtype=bool)
        self.name = set_file.removesuffix(".npz")
        self.keys, self.y, self.found = keys[keep], y[keep], found[keep]
        self.p_img, self.p_kp = p_img[keep], p_full[keep]

    def __len__(self):
        return len(self.y)

    def mix(self, alpha: float) -> np.ndarray:
        """Probabilités combinées : (1 - alpha) * image + alpha * points clés si la main est trouvée, image sinon."""
        return np.where(self.found[:, None], (1 - alpha) * self.p_img + alpha * self.p_kp, self.p_img)


def calibrate(image_runs, kp_runs, bases, alphas=ALPHAS) -> tuple[float, list[dict]]:
    """Choisit alpha sur des jeux de validation : le plus petit qui maximise la moyenne de leurs F1 macro."""
    for b in bases:
        if BASES.get(b, {}).get("default_split", "val") != "val":
            print(f"[ATTENTION] {b} sert de test dans nos protocoles : ne l'utilisez pas pour choisir alpha.")
    pairs = [Pair(image_runs, kp_runs, f"{b}__toute_la_base.npz") for b in bases]
    table = []
    for a in alphas:
        f1 = [compute_metrics(p.y, p.mix(a).argmax(1))["f1_macro"] for p in pairs]
        table.append(dict(alpha=a, score=float(np.mean(f1)), **{f"f1_{b}": v for b, v in zip(bases, f1)}))
    return max(table, key=lambda r: r["score"])["alpha"], table


def mcnemar(ok_a: np.ndarray, ok_b: np.ndarray) -> tuple[int, int, float]:
    """Test exact de McNemar entre deux modèles évalués sur les mêmes images.

    Renvoie (images que seul b reconnaît, images que seul a reconnaît, p-valeur). Une p-valeur faible
    (< 0,05) dit que l'écart serait surprenant si les deux modèles se valaient. Le test suppose des
    images indépendantes : il est optimiste quand elles viennent de la même série de photos.
    """
    only_b, only_a = int((ok_b & ~ok_a).sum()), int((ok_a & ~ok_b).sum())
    n = only_a + only_b
    return only_b, only_a, float(binomtest(only_b, n).pvalue) if n else 1.0


def _save_as_run(out: Path, image_runs, kp_runs, pairs, alpha: float):
    """Écrit la combinaison comme un run ordinaire, avec les réglages du premier run image."""
    def read(run):
        path = run / "results.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    r_img, r_kp = read(image_runs[0]), read(kp_runs[0])
    meta = {e["set"]: e for e in r_img.get("evals", [])}
    (out / "predictions").mkdir(exist_ok=True)
    evals = []
    for p in pairs:
        prob = p.mix(alpha).astype(np.float32)
        np.savez_compressed(out / "predictions" / f"{p.name}.npz", keys=p.keys, y=p.y, prob=prob,
                            missing_labels=np.zeros(0, dtype=int))
        save_predictions(out / "predictions" / f"{p.name}.csv", p.keys, p.y, prob.argmax(1), prob.max(1))
        name = p.name.replace("__", "/")
        e = meta.get(name, {})
        evals.append(dict(compute_metrics(p.y, prob.argmax(1)), set=name, base=e.get("base", name.split("/")[0]),
                          protocol=e.get("protocol", "autre_base"), corruption=e.get("corruption"),
                          severity=e.get("severity", 0), detection_rate=float(p.found.mean()),
                          images_communes=p.partial))

    def total(key):  # le modèle combiné fait tourner les deux réseaux
        v = [r.get(key) for r in (r_img, r_kp)]
        return round(sum(v), 3) if None not in v else None

    cfg = dict(r_img.get("config", {}), input="hybride", alpha=alpha,
               arch=f"{r_img.get('config', {}).get('arch', 'image')}+kp(a={alpha:g})",
               runs_image=[r.name for r in image_runs], runs_points=[r.name for r in kp_runs])
    (out / "results.json").write_text(json.dumps(dict(
        name=out.name, config=cfg, params_M=total("params_M"), latency_ms_gpu=r_img.get("latency_ms_gpu"),
        latency_ms_cpu=total("latency_ms_cpu"), evals=evals), indent=2, ensure_ascii=False), encoding="utf-8")


def combine(image_runs, kp_runs, out=None, alpha: float = 0.5, intersection: bool = False) -> list[dict]:
    image_runs, kp_runs = [Path(r) for r in image_runs], [Path(r) for r in kp_runs]
    files = lambda r: {p.name for p in (r / "predictions").glob("*.npz")}
    sets = set.intersection(*[files(r) for r in image_runs + kp_runs])
    if not sets:
        raise SystemExit("Aucun jeu commun avec probabilités (.npz) entre les runs image et points clés.")
    pairs, rows = [], []
    for set_file in sorted(sets):
        p = Pair(image_runs, kp_runs, set_file, intersection)
        if not len(p):
            print(f"{set_file} : aucune image commune où la main est trouvée, jeu ignoré.")
            continue
        pairs.append(p)
        y, found = p.y, p.found
        pred_img, pred_kp = p.p_img.argmax(1), p.p_kp.argmax(1)
        repli, moyenne = p.mix(1.0).argmax(1), p.mix(alpha).argmax(1)
        m_img = compute_metrics(y, pred_img)
        m_kp = compute_metrics(y[found], pred_kp[found], y[~found])
        m_rep, m_moy = compute_metrics(y, repli), compute_metrics(y, moyenne)
        gagnees, perdues, p_value = mcnemar(pred_img == y, moyenne == y)
        rows.append(dict(
            set=p.name.replace("__", "/"), n=len(y),
            main_trouvee=round(float(found.mean()), 4),
            accuracy_image=round(m_img["accuracy_all"], 4), accuracy_points=round(m_kp["accuracy_all"], 4),
            accuracy_repli=round(m_rep["accuracy_all"], 4), accuracy_moyenne=round(m_moy["accuracy_all"], 4),
            f1_image=round(m_img["f1_macro"], 4), f1_points=round(m_kp["f1_macro"], 4),
            f1_repli=round(m_rep["f1_macro"], 4), f1_moyenne=round(m_moy["f1_macro"], 4),
            # Sur les seules images où la main est trouvée : qui a raison ?
            accuracy_image_si_main=round(float((pred_img[found] == y[found]).mean()), 4) if found.any() else None,
            accuracy_points_si_main=round(m_kp["accuracy"], 4) if found.any() else None,
            # Moyenne contre image seule, image par image
            alpha=alpha, gagnees=gagnees, perdues=perdues, p_mcnemar=float(f"{p_value:.3g}"),
            images="communes, main trouvée" if p.partial else "toutes",
        ))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "combinaison.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "combinaison.json").write_text(json.dumps(
            dict(image=[str(r) for r in image_runs], keypoints=[str(r) for r in kp_runs], alpha=alpha, sets=rows),
            indent=2, ensure_ascii=False), encoding="utf-8")
        _save_as_run(out, image_runs, kp_runs, pairs, alpha)
    return rows


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--image", nargs="+", type=Path, required=True, help="run(s) --input image")
    a.add_argument("--keypoints", nargs="+", type=Path, required=True, help="run(s) --input keypoints")
    g = a.add_mutually_exclusive_group()
    g.add_argument("--alpha", type=float, default=0.5, help="poids des points clés dans la moyenne (défaut : 0,5)")
    g.add_argument("--calibrer", nargs="+", metavar="BASE", default=None,
                   help="choisir alpha sur ces bases de validation (moyenne de leurs F1 macro)")
    a.add_argument("--intersection", action="store_true",
                   help="accepter des images différentes des deux côtés et comparer sur les images communes")
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--toutes", action="store_true", help="afficher aussi les jeux dégradés")
    args = a.parse_args(argv)
    alpha = args.alpha
    if args.calibrer:
        alpha, table = calibrate(args.image, args.keypoints, args.calibrer)
        print("  ".join(f"{k:>10s}" if k == "alpha" else k for k in table[0]))
        for r in table:
            print(f"{r['alpha']:10.2f}  " + "  ".join(f"{v:{len(k)}.4f}" for k, v in r.items() if k != "alpha")
                  + ("  <- retenu" if r["alpha"] == alpha else ""))
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            with open(args.out / "calibrage_alpha.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
    rows = combine(args.image, args.keypoints, args.out, alpha, args.intersection)
    print(f"{'jeu':40s} {'n':>6s} {'main':>6s} {'image':>7s} {'points':>7s} {'repli':>7s} {'moyenne':>8s} "
          f"{'gagnées':>8s} {'perdues':>8s} {'p':>8s}   (alpha = {alpha:g})")
    for r in rows:
        if ("+" in r["set"] or r["set"].endswith("sous_ensemble")) and not args.toutes:
            continue
        print(f"{r['set']:40s} {r['n']:6d} {r['main_trouvee']:6.1%} {r['accuracy_image']:7.4f} "
              f"{r['accuracy_points']:7.4f} {r['accuracy_repli']:7.4f} {r['accuracy_moyenne']:8.4f} "
              f"{r['gagnees']:8d} {r['perdues']:8d} {r['p_mcnemar']:8.2g}"
              + ("" if r["images"] == "toutes" else f"   [{r['images']}]"))


if __name__ == "__main__":
    main()
