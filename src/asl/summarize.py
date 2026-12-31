"""Rassemble les résultats de toutes les expériences en tableaux et figures pour le rapport.

    python -m asl.summarize            # lit runs/**/results.json

Produit dans runs/_synthese/ :
- tous_les_resultats.csv  : une ligne par (expérience, jeu évalué)
- protocoles.csv          : même base (aléatoire / blocs / personnes) vs autre base
- robustesse.csv          : accuracy par dégradation et par niveau
- figures : protocoles.png, robustesse_<exp>.png, robustesse_comparaison.png,
              matrice_inter_bases_<groupe>.png, loso.png, pareto_precision_latence.png
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONFIG_KEYS = [
    "input", "arch", "split", "augment", "hflip", "freeze", "two_phase_finetune",
    "selection_metric", "epochs", "lr", "dropout", "label_smoothing",
    "weight_decay", "max_per_class", "img_size", "mix", "mix_alpha", "seed",
]


def _train_label(cfg: dict) -> str:
    if cfg.get("train"):
        return "+".join(cfg["train"])
    if cfg.get("train_domains"):
        return "+".join(cfg["train_domains"])
    if cfg.get("manifest"):
        return "manifest_55_45"
    return "inconnu"


def load_rows(runs: Path):
    rows = []
    for path in sorted(runs.rglob("results.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        cfg = r["config"]
        for e in r["evals"]:
            row = dict(experience=r["name"], dossier=str(path.parent), train=_train_label(cfg))
            row.update({k: cfg.get(k) for k in CONFIG_KEYS})
            if cfg.get("input") == "keypoints":
                row["arch"] = "MLP"
            row.update(
                set=e["set"], base=e.get("base"), protocol=e.get("protocol"),
                corruption=e.get("corruption") or "", severity=e.get("severity", 0),
                accuracy=round(e["accuracy_all"], 4), f1_macro=round(e["f1_macro"], 4),
                accuracy_mains_detectees=round(e["accuracy"], 4),
                couverture=round(e.get("coverage", 1.0), 4),
                detection_main=None if e.get("detection_rate") is None else round(e["detection_rate"], 4),
                n=e["n"] + e.get("n_missing", 0), best_epoch=r.get("best_epoch"),
                params_M=round(r["params_M"], 2) if r.get("params_M") is not None else None,
                latency_ms_gpu=r.get("latency_ms_gpu"),
                latency_ms_cpu=r.get("latency_ms_cpu"),
                train_min=round(r.get("train_seconds", 0) / 60, 1),
            )
            rows.append(row)
    return rows


def write_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def print_table(rows, cols, title):
    if not rows:
        return
    print(f"\n### {title}")
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def fig_protocols(rows, out):
    main = [r for r in rows if r["protocol"] != "robustesse" and "/personne_" not in r["experience"]]
    by_exp = defaultdict(list)
    for r in main:
        by_exp[r["experience"]].append(r)
    if not by_exp:
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(by_exp)), 4.5))
    exps = sorted(by_exp)
    labels = sorted({r["set"] for r in main})
    width = 0.8 / max(1, len(labels))
    cmap = plt.get_cmap("tab10")
    for j, lab in enumerate(labels):
        vals = [next((r["accuracy"] for r in by_exp[e] if r["set"] == lab), np.nan) for e in exps]
        ax.bar(np.arange(len(exps)) + j * width - 0.4 + width / 2, vals, width, label=lab, color=cmap(j % 10))
    ax.set_xticks(range(len(exps)), exps, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Même base (test) et autres bases")
    fig.tight_layout(); fig.savefig(out / "protocoles.png", dpi=130); plt.close(fig)


def fig_robustness(rows, out):
    rob = [r for r in rows if r["protocol"] == "robustesse"]
    by_exp = defaultdict(list)
    for r in rob:
        by_exp[f"{r['experience']} [{r['base']}]"].append(r)
    means = {}
    for exp, rs in by_exp.items():
        clean = next((r["accuracy"] for r in rs if r["corruption"] == "aucune"), np.nan)
        corrs = sorted({r["corruption"] for r in rs if r["corruption"] != "aucune"})
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for c in corrs:
            pts = sorted((r["severity"], r["accuracy"]) for r in rs if r["corruption"] == c)
            ax.plot([0] + [p[0] for p in pts], [clean] + [p[1] for p in pts], marker="o", label=c)
        ax.set_xlabel("niveau de dégradation (0 = image intacte)"); ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.02); ax.legend(fontsize=8); ax.set_title(f"Robustesse — {exp}", fontsize=10)
        fname = exp.replace("/", "_").replace(" [", "__").replace("]", "")
        fig.tight_layout(); fig.savefig(out / f"robustesse_{fname}.png", dpi=130); plt.close(fig)
        sev = sorted({r["severity"] for r in rs if r["corruption"] != "aucune"})
        means[exp] = ([0] + sev, [clean] + [np.mean([r["accuracy"] for r in rs if r["severity"] == s
                                                      and r["corruption"] != "aucune"]) for s in sev])
    if len(means) > 1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for exp, (x, y) in sorted(means.items()):
            ax.plot(x, y, marker="o", label=exp)
        ax.set_xlabel("niveau de dégradation"); ax.set_ylabel("accuracy moyenne sur les dégradations")
        ax.set_ylim(0, 1.02); ax.legend(fontsize=8); ax.set_title("Robustesse — comparaison des expériences")
        fig.tight_layout(); fig.savefig(out / "robustesse_comparaison.png", dpi=130); plt.close(fig)


def fig_cross_matrix(rows, out):
    """Pour chaque groupe (entrée, architecture, augmentation) : lignes = bases d'entraînement, colonnes = bases testées."""
    main = [r for r in rows if r["protocol"] != "robustesse" and "/personne_" not in r["experience"]]
    groups = defaultdict(list)
    for r in main:
        groups[(r["input"], r["arch"], r["augment"])].append(r)
    for (inp, arch, aug), rs in groups.items():
        for r in rs:
            r["_ligne"] = f"{r['train']} ({r['split']})"
        trains = sorted({r["_ligne"] for r in rs})
        bases = sorted({r["base"] for r in rs})
        if len(bases) < 2:
            continue
        m = np.full((len(trains), len(bases)), np.nan)
        for r in rs:
            m[trains.index(r["_ligne"]), bases.index(r["base"])] = r["accuracy"]
        fig, ax = plt.subplots(figsize=(1.3 * len(bases) + 3, 0.6 * len(trains) + 2.5))
        im = ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=1)
        for i in range(len(trains)):
            for j in range(len(bases)):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(bases)), bases, rotation=30, ha="right")
        ax.set_yticks(range(len(trains)), trains)
        ax.set_xlabel("base évaluée"); ax.set_ylabel("entraîné sur")
        ax.set_title(f"Accuracy inter-bases — {inp} / {arch if inp != 'keypoints' else 'MLP'} / augmentation {aug}",
                     fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / f"matrice_inter_bases_{inp}_{arch}_{aug}.png", dpi=130)
        plt.close(fig)


def fig_pareto(rows, out):
    """Trace le front de Pareto F1 macro (hors domaine) vs latence médiane (ms, batch_size=1)."""
    ood = [r for r in rows if r["protocol"] == "autre_base" and "/personne_" not in r["experience"]]
    if not ood:
        ood = [r for r in rows if r["protocol"] != "robustesse" and "/personne_" not in r["experience"]]
    by_exp = defaultdict(list)
    for r in ood:
        by_exp[r["experience"]].append(r)

    pts = []
    for exp, rs in sorted(by_exp.items()):
        lat = rs[0].get("latency_ms_cpu")
        lat_label = "Latence médiane CPU (ms, batch=1)"
        if lat is None:
            lat = rs[0].get("latency_ms_gpu")
            lat_label = "Latence médiane GPU (ms, batch=1)"
        if lat is None:
            continue
        f1_mean = float(np.mean([r["f1_macro"] for r in rs]))
        params = float(rs[0].get("params_M") or 1.0)
        pts.append((lat, f1_mean, params, f"{exp} ({rs[0]['arch']})", lat_label))

    if len(pts) < 2:
        return
    pts.sort(key=lambda t: t[0])
    pareto = []
    best_y = -1.0
    for p in pts:
        if p[1] > best_y:
            pareto.append(p)
            best_y = p[1]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for lat, f1, params, label, _ in pts:
        ax.scatter(lat, f1, s=max(40, params * 25), alpha=0.8)
        ax.annotate(label, (lat, f1), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], linestyle="--", color="crimson", label="Front de Pareto")
    ax.set_xlabel(pts[0][4])
    ax.set_ylabel("F1 macro moyen (hors domaine)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Front de Pareto — Précision hors domaine vs Latence")
    fig.tight_layout()
    fig.savefig(out / "pareto_precision_latence.png", dpi=130)
    plt.close(fig)


def loso(runs: Path, out: Path):
    summaries = [json.loads(p.read_text(encoding="utf-8")) | {"dossier": str(p.parent)} for p in sorted(runs.rglob("loso_summary.json"))]
    if not summaries:
        return []
    fig, ax = plt.subplots(figsize=(7, 4))
    for s in summaries:
        accs = [f["accuracy"] for f in s["folds"]]
        ax.plot(range(len(accs)), accs, marker="o",
                label=f"{s['name']} : {s['accuracy_moyenne']:.2f} ± {s['accuracy_ecart_type']:.2f}")
    ax.set_xticks(range(len(summaries[0]["folds"])), [f["personne_test"] for f in summaries[0]["folds"]])
    ax.set_xlabel("personne en test"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    ax.set_title("Une personne en test à tour de rôle (leave-one-subject-out)")
    fig.tight_layout(); fig.savefig(out / "loso.png", dpi=130); plt.close(fig)
    return [dict(experience=s["name"], personnes=len(s["persons"]), accuracy_moyenne=round(s["accuracy_moyenne"], 4),
                 ecart_type=round(s["accuracy_ecart_type"], 4)) for s in summaries]


def main(runs="runs"):
    runs = Path(runs)
    out = runs / "_synthese"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(runs)
    if not rows:
        print(f"Aucun résultat dans {runs}/")
        return
    write_csv(rows, out / "tous_les_resultats.csv")
    main_rows = [r for r in rows if r["protocol"] != "robustesse"]
    write_csv(main_rows, out / "protocoles.csv")
    rob = [r for r in rows if r["protocol"] == "robustesse"]
    write_csv(rob, out / "robustesse.csv")

    print_table([r for r in main_rows if "/personne_" not in r["experience"]],
                ["experience", "input", "arch", "augment", "train", "split", "set", "protocol", "accuracy",
                 "f1_macro", "params_M", "latency_ms_cpu", "train_min"],
                "Même base et autres bases")
    if rob:
        agg = defaultdict(list)
        for r in rob:
            if r["corruption"] != "aucune":
                agg[(r["experience"], r["base"], r["corruption"])].append(r["accuracy"])
        clean = {(r["experience"], r["base"]): r["accuracy"] for r in rob if r["corruption"] == "aucune"}
        print_table([dict(experience=e, base=b, corruption=c, intacte=clean.get((e, b)),
                          moyenne_niveaux=round(np.mean(v), 4))
                     for (e, b, c), v in sorted(agg.items())],
                    ["experience", "base", "corruption", "intacte", "moyenne_niveaux"],
                    "Robustesse (accuracy moyenne sur les niveaux testés)")
    lo = loso(runs, out)
    print_table(lo, ["experience", "personnes", "accuracy_moyenne", "ecart_type"], "Leave-one-subject-out")
    fig_protocols(rows, out)
    fig_robustness(rows, out)
    fig_cross_matrix(rows, out)
    fig_pareto(rows, out)
    print(f"\nTableaux et figures dans {out}/")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--runs", default="runs")
    main(a.parse_args().runs)
