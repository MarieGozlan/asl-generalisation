"""Tableaux et figure de synthèse des runs V3 (entraînés en local, voir scripts/runs_v3_local.sh).

    PYTHONPATH=src python scripts/synthese_v3.py --runs data/runs_local --out resultats/v3_generalisation

Produit dans --out :
- par_graine.csv          : une ligne par (run, jeu de test) : accuracy et F1 macro
- synthese.csv            : une ligne par (configuration, jeu de test) : moyenne et écart-type sur les graines
- robustesse_asl_hg.csv   : accuracy sous chaque dégradation (niveau 3, ASL-HG), moyenne et écart-type
- combinaisons.csv        : combinaison image + points clés (règles « repli » et « moyenne »)
- loso_asl_hg.csv         : une personne d'ASL-HG en test à tour de rôle (entraînement sur les autres)
- synthese.png            : accuracy par configuration, un panneau par jeu de test

Accuracy sur toutes les images : en mode points clés, une image sans main détectée compte comme une erreur.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Configuration -> (description, runs). L'ordre est celui des tableaux.
CONFIGS = {
    "e3_image":            ("Image entière, sans augmentation (référence, 5 époques)", ["img_s0", "e3_image_s0", "e3_image_s1", "e3_image_s2"]),
    "e3_image_8ep":        ("Référence à 8 époques (contrôle du label smoothing)", ["e3_image_8ep_s0"]),
    "e4_aug_light":        ("Augmentation légère (recadrage, rotation)", ["e4_aug_light_s0"]),
    "e4_aug_strong":       ("Augmentation forte (+ couleurs, flou, gris, effacement)", [f"e4_aug_strong_s{s}" for s in range(3)]),
    "e4_strong_mixup":     ("Augmentation forte + Mixup", ["e4_strong_mixup_s0"]),
    "e4_strong_cutmix":    ("Augmentation forte + CutMix", ["e4_strong_cutmix_s0"]),
    "e4_strong_2phase":    ("Augmentation forte + fine-tuning en deux phases", [f"e4_strong_2phase_s{s}" for s in range(3)]),
    "e4_strong_ls":        ("Augmentation forte + label smoothing 0,1 (8 époques)", [f"e4_strong_ls_s{s}" for s in range(3)]),
    "e4_label_smooth":     ("Label smoothing 0,1 (8 époques)", [f"e4_label_smooth_s{s}" for s in range(3)]),
    "e3_crop":             ("Image recadrée sur la main (cascade MediaPipe)", [f"e3_crop_s{s}" for s in range(3)]),
    "e4_crop_strong":      ("Image recadrée + augmentation forte", [f"e4_crop_strong_s{s}" for s in range(3)]),
    "kp_cascade":          ("Points clés (cascade MediaPipe) + MLP", [f"kp_cascadeF_s{s}" for s in range(3)]),
    "kp_cascade_aug":      ("Points clés (cascade) + MLP, augmentés", [f"kp_cascadeF_aug_s{s}" for s in range(3)]),
}
SETS = {
    "asl_alphabet/test": "Test par blocs (ASL Alphabet)",
    "asl_alphabet_test/toute_la_base": "ASL Alphabet Test",
    "asl_hg/toute_la_base": "ASL-HG",
    "sign_mnist/toute_la_base": "Sign MNIST (cas limite)",
}
COMBINAISONS = {
    "_combinaison_cascadeF": "Image (référence) + points clés",
    "_combinaison_aug_strong_kp": "Image (augmentation forte) + points clés",
    "_combinaison_aug_strong_kpaug": "Image (augmentation forte) + points clés augmentés",
    "_combinaison_crop_strong_kp": "Image recadrée (augmentation forte) + points clés",
    "_combinaison_label_smooth_kp": "Image (label smoothing) + points clés",
    "_combinaison_strong_ls_kp": "Image (augmentation forte + label smoothing) + points clés",
}


def scores(run_dir: Path) -> dict:
    """Accuracy et F1 macro (toutes les images) par jeu de test, hors images dégradées."""
    out = {}
    for e in json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["evals"]:
        if not e.get("corruption") and e["set"] in SETS:
            out[e["set"]] = (e["accuracy_all"], e["f1_macro"])
    for s in SETS:  # jeux évalués après coup (asl.evaluate) : relus dans les prédictions si absents
        f = run_dir / "predictions" / f"{s.replace('/', '__')}.npz"
        if s not in out and f.exists():
            from sklearn.metrics import f1_score
            d = np.load(f)
            n_missing = len(d["missing_labels"])
            y = np.concatenate([d["y"], d["missing_labels"]])
            p = np.concatenate([d["prob"].argmax(1), np.full(n_missing, -1)])
            out[s] = ((p == y).mean(), f1_score(y, p, labels=sorted(set(y)), average="macro"))
    return out


def mean_std(v):
    v = np.asarray(v, dtype=float) * 100
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--runs", type=Path, default=Path("data/runs_local"))
    a.add_argument("--out", type=Path, default=Path("resultats/v3_generalisation"))
    args = a.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    per_seed, summary = [], []
    for cfg, (desc, runs) in CONFIGS.items():
        runs = [r for r in runs if (args.runs / r / "results.json").exists()]
        if not runs:
            continue
        vals = {s: [] for s in SETS}
        for r in runs:
            for s, (acc, f1) in scores(args.runs / r).items():
                vals[s].append((acc, f1))
                per_seed.append(dict(configuration=cfg, run=r, jeu=SETS[s],
                                     accuracy=round(acc * 100, 2), f1_macro=round(f1 * 100, 2)))
        for s, v in vals.items():
            if v:
                am, asd = mean_std([x[0] for x in v])
                fm, fsd = mean_std([x[1] for x in v])
                summary.append(dict(configuration=cfg, description=desc, jeu=SETS[s], n_graines=len(v),
                                    accuracy_moyenne=round(am, 1), accuracy_ecart_type=round(asd, 1),
                                    f1_moyenne=round(fm, 1), f1_ecart_type=round(fsd, 1)))

    def write(name, rows):
        with open(args.out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("par_graine.csv", per_seed)
    write("synthese.csv", summary)

    # Robustesse sur ASL-HG (niveau 3), pour les configurations où elle a été mesurée
    rob = []
    for cfg in ["e3_image", "e4_aug_strong", "e4_label_smooth", "e4_strong_ls"]:
        acc = {}
        for r in CONFIGS[cfg][1]:
            if not (args.runs / r / "results.json").exists():
                continue
            for e in json.loads((args.runs / r / "results.json").read_text(encoding="utf-8"))["evals"]:
                if e.get("protocol") == "robustesse" and e.get("base") == "asl_hg":
                    acc.setdefault(e["corruption"], []).append(e["accuracy_all"])
        for c, v in acc.items():
            m, sd = mean_std(v)
            rob.append(dict(configuration=cfg, degradation=c, niveau=3, n_graines=len(v),
                            accuracy_moyenne=round(m, 1), accuracy_ecart_type=round(sd, 1)))
    if rob:
        write("robustesse_asl_hg.csv", rob)

    comb = []
    for d, desc in COMBINAISONS.items():
        f = args.runs / d / "combinaison.csv"
        if f.exists():
            for row in csv.DictReader(open(f, encoding="utf-8")):
                if row["set"] in SETS:
                    comb.append(dict(combinaison=desc, jeu=SETS[row["set"]], main_trouvee=row["main_trouvee"],
                                     **{k: round(float(row[k]) * 100, 1) for k in
                                        ["accuracy_image", "accuracy_points", "accuracy_repli", "accuracy_moyenne"]}))
    if comb:
        write("combinaisons.csv", comb)

    # LOSO sur ASL-HG (une personne en test à tour de rôle)
    loso = []
    for d, desc in [("loso_kp_asl_hg", "Points clés (cascade)"), ("loso_kp_aug_asl_hg", "Points clés (cascade), augmentés")]:
        f = args.runs / d / "loso_summary.json"
        if f.exists():
            folds = json.loads(f.read_text(encoding="utf-8"))["folds"]
            m, sd = mean_std([x["accuracy"] for x in folds])
            loso.append(dict(modele=desc, n_personnes=len(folds), accuracy_moyenne=round(m, 1),
                             accuracy_ecart_type=round(sd, 1),
                             **{x["personne_test"]: round(x["accuracy"] * 100, 1) for x in folds}))
    if loso:
        write("loso_asl_hg.csv", loso)

    # Figure : principales configurations, un panneau par jeu de test (barres = moyenne, trait = écart-type)
    main_cfgs = ["e3_image", "e4_aug_strong", "e3_crop", "e4_crop_strong", "e4_label_smooth", "kp_cascade"]
    labels = {"e3_image": "Image, référence", "e4_aug_strong": "Image, aug. forte", "e3_crop": "Image recadrée",
              "e4_crop_strong": "Recadrée + aug. forte", "e4_label_smooth": "Label smoothing",
              "kp_cascade": "Points clés (cascade)"}
    idx = {(r["configuration"], r["jeu"]): r for r in summary}
    main_cfgs = [c for c in main_cfgs if any((c, j) in idx for j in SETS.values())]
    fig, axes = plt.subplots(1, len(SETS), figsize=(15, 3.6), sharey=True)
    y = np.arange(len(main_cfgs))
    for ax, jeu in zip(axes, SETS.values()):
        m = [idx[(c, jeu)]["accuracy_moyenne"] if (c, jeu) in idx else 0 for c in main_cfgs]
        sd = [idx[(c, jeu)]["accuracy_ecart_type"] if (c, jeu) in idx else 0 for c in main_cfgs]
        sd = [0 if np.isnan(x) else x for x in sd]
        ax.barh(y, m, height=0.6, color="#257de0")
        ax.errorbar(m, y, xerr=sd, fmt="none", ecolor="#444444", elinewidth=1, capsize=2)
        for yi, (mi, si) in enumerate(zip(m, sd)):
            ax.text(mi + si + 1.5, yi, f"{mi:.0f}", va="center", fontsize=8, color="#333333")
        ax.set_title(jeu, fontsize=10)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("accuracy (%)", fontsize=8)
    axes[0].set_yticks(y, [labels[c] for c in main_cfgs])
    axes[0].invert_yaxis()
    fig.suptitle("Entraînement sur ASL Alphabet ; test sur une partie non vue d'ASL Alphabet et sur trois autres bases (moyenne ± écart-type sur les graines)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out / "synthese.png", dpi=160)
    print(f"Écrit dans {args.out} : par_graine.csv, synthese.csv, robustesse_asl_hg.csv, combinaisons.csv, synthese.png")


if __name__ == "__main__":
    main()
