"""Étude des hyperparamètres du modèle à points clés (MLP) : un seul réglage changé à la fois, 3 graines.

    PYTHONPATH=src python scripts/etude_mlp.py --jobs 4

Question : les réglages choisis sur la base d'entraînement sont-ils aussi les meilleurs sur des bases jamais
vues ? Chaque modèle est entraîné sur ASL Alphabet (1 000 images par lettre, découpage par blocs), comme les
runs kp_cascadeF de scripts/runs_v3_local.sh, puis évalué sur ASL Alphabet Test, ASL-HG et Sign MNIST.
Les réglages qui se détachent sont ensuite réentraînés sur 10 nouvelles graines (confirmation).

Les points clés suffisent (data/keypoints/<base>__cascade.npz) : ni images ni GPU, 1 à 3 minutes par
modèle. Un modèle déjà entraîné est sauté : le script peut être relancé après une coupure.

Écrit dans --out : par_graine.csv, etude_mlp.csv et confirmation.csv (moyenne, écart-type, valeur p),
correlations.csv, courbes_reference.csv et README.md (tableaux lisibles) ; dans --out et --figures : la figure
etude_mlp (effet de chaque réglage, courbes d'apprentissage, validation contre bases jamais vues).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.stats import dunnett, spearmanr

from asl.metrics import COULEURS, GRIS, style_rapport

# Réglage étudié -> (valeur affichée, options de asl.run). Options vides = réglage de référence.
ETUDE = {
    "Taux d'apprentissage": [("3e-4", "--lr 3e-4"), ("1e-3", "--lr 1e-3"), ("3e-3", ""), ("1e-2", "--lr 1e-2"),
                             ("3e-2", "--lr 3e-2")],
    "Taille des lots": [("32", "--batch-size 32"), ("64", "--batch-size 64"), ("256", ""),
                        ("1024", "--batch-size 1024")],
    "Neurones par couche": [("32", "--mlp-hidden 32"), ("64", "--mlp-hidden 64"), ("256", ""),
                            ("1024", "--mlp-hidden 1024")],
    "Couches cachées": [("0", "--mlp-layers 0"), ("1", "--mlp-layers 1"), ("2", ""), ("4", "--mlp-layers 4")],
    "Dropout": [("0", "--dropout 0"), ("0,2", ""), ("0,5", "--dropout 0.5")],
    "Weight decay": [("0", "--weight-decay 0"), ("1e-4", ""), ("1e-2", "--weight-decay 1e-2"),
                     ("1", "--weight-decay 1")],
    "Label smoothing": [("0", ""), ("0,1", "--label-smoothing 0.1"), ("0,2", "--label-smoothing 0.2")],
    "Évolution du taux": [("one-cycle", ""), ("constant", "--scheduler constant"), ("cosinus", "--scheduler cosine"),
                          ("paliers", "--scheduler step"), ("cyclique", "--scheduler cyclic")],
    "BatchNorm": [("avec", ""), ("sans", "--no-mlp-batchnorm")],
    "Augmentation des points": [("sans", ""), ("avec", "--augment light")],
    "Arrêt anticipé": [("15 époques", ""), ("sans", "--patience 0")],
}
# Réglages tracés dans etude_mlp.pdf, avec un titre assez court pour un petit panneau
EN_COURBES = {"Taux d'apprentissage": r"Taux ($\times 10^{-3}$)", "Taille des lots": "Taille des lots",
              "Neurones par couche": "Neurones", "Couches cachées": "Couches cachées", "Dropout": "Dropout",
              "Weight decay": "Weight decay"}
REFERENCE = "reference"
COURBES = "patience_0"  # la référence sans arrêt anticipé, évaluée à chaque époque (--suivi)
# Les réglages qui gagnent le plus sur une base jamais vue. Choisis parmi 27, ils peuvent devoir leur avance au
# hasard : ils sont comparés à la référence sur de nouvelles graines, à partir de PREMIERE_NOUVELLE.
A_CONFIRMER = ["augment_light", "label-smoothing_0.1", "no-mlp-batchnorm"]
PREMIERE_NOUVELLE = 10

TRAIN = "asl_alphabet"
# Mesure -> (titre, jeu évalué) ; la validation est l'accuracy qui sert à choisir l'époque.
MESURES = {"validation": ("Validation (même base)", None), "blocs": ("Test par blocs", f"{TRAIN}/test"),
           "aat": ("ASL Alphabet Test", "asl_alphabet_test/toute_la_base"),
           "asl_hg": ("ASL-HG", "asl_hg/toute_la_base"), "mnist": ("Sign MNIST", "sign_mnist/toute_la_base")}
SERIES = ["validation", "aat", "asl_hg"]
MARQUES = ["o", "s", "^"]


def configurations() -> dict[str, tuple[str, str, str]]:
    """{nom: (réglage, valeur, options)} ; la référence n'est entraînée qu'une fois."""
    out = {REFERENCE: ("Référence", "", "")}
    for reglage, valeurs in ETUDE.items():
        for valeur, options in valeurs:
            if options:
                out[options.strip("-").replace("--", "_").replace(" ", "_")] = (reglage, valeur, options)
    return out


# ---------------------------------------------------------------------------
# Entraînements
# ---------------------------------------------------------------------------
def _threads(n: int):
    import torch
    torch.set_num_threads(n)


def _entraine(argv: list[str], dossier: str, garder: bool) -> float:
    """Un entraînement, dans un processus du groupe ; la sortie va dans <dossier>.log."""
    from asl.run import main
    t0 = time.time()
    with open(f"{dossier}.log", "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        main(argv)
    if not garder:  # seuls les scores servent à l'étude
        for d in ("predictions", "figures"):
            shutil.rmtree(Path(dossier) / d, ignore_errors=True)
    return time.time() - t0


def nouvelles_graines(args) -> range:
    return range(PREMIERE_NOUVELLE, PREMIERE_NOUVELLE + args.confirmer)


def entrainer(args):
    configs = configurations()
    prevus = [(nom, g) for g in range(args.graines) for nom in configs]
    prevus += [(nom, g) for g in nouvelles_graines(args) for nom in [REFERENCE, *A_CONFIRMER]]
    a_faire = [(nom, g) for nom, g in prevus if not (args.runs / f"{nom}_s{g}" / "results.json").exists()]
    commun = ["--input", "keypoints", "--train", TRAIN, "--eval", "asl_alphabet_test", "asl_hg", "sign_mnist",
              "--max-per-class", "1000", "--eval-max-per-class", "500", "--no-save-model", "--no-latency",
              "--out-dir", str(args.runs)] + (["--epochs", str(args.epochs)] if args.epochs else [])
    args.runs.mkdir(parents=True, exist_ok=True)
    print(f"{len(a_faire)} entraînements à faire ({args.jobs} en parallèle), {len(prevus) - len(a_faire)} déjà faits")
    t0 = time.time()
    with ProcessPoolExecutor(args.jobs, initializer=_threads,
                             initargs=(max(1, (os.cpu_count() or 4) // args.jobs // 2),)) as pool:
        futurs = {}
        for nom, g in a_faire:
            run = f"{nom}_s{g}"
            argv = [*commun, *configs[nom][2].split(), "--name", run, "--seed", str(g)]
            if nom == COURBES:
                argv.append("--suivi")
            futurs[pool.submit(_entraine, argv, str(args.runs / run), nom == REFERENCE)] = run
        for i, f in enumerate(as_completed(futurs), 1):
            reste = (time.time() - t0) / i * (len(futurs) - i)
            print(f"  {i}/{len(futurs)}  {futurs[f]} ({f.result():.0f} s)  reste ~{reste / 60:.0f} min", flush=True)


# ---------------------------------------------------------------------------
# Tableaux
# ---------------------------------------------------------------------------
def scores(run: Path) -> dict:
    """Accuracy (%) d'un run ; une image sans main détectée compte comme une erreur, sauf en validation."""
    r = json.loads((run / "results.json").read_text(encoding="utf-8"))
    acc = {e["set"]: 100 * e["accuracy_all"] for e in r["evals"]}
    return {m: 100 * r["best_val_acc"] if jeu is None else acc[jeu] for m, (_, jeu) in MESURES.items()}


def ecrire(chemin: Path, lignes: list[dict]):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)


def lire(args, noms, graines) -> dict[str, dict[int, dict]]:
    """{configuration: {graine: scores}} des entraînements terminés."""
    out = {nom: {g: scores(args.runs / f"{nom}_s{g}") for g in graines
                 if (args.runs / f"{nom}_s{g}" / "results.json").exists()} for nom in noms}
    return {nom: v for nom, v in out.items() if v}


def moyennes(bruts) -> dict[str, dict[str, tuple[float, float]]]:
    """{configuration: {mesure: (moyenne, écart-type sur les graines)}}."""
    stats = {}
    for nom, par_graine in bruts.items():
        x = np.array([[v[m] for m in MESURES] for v in par_graine.values()])
        et = x.std(axis=0, ddof=1) if len(x) > 1 else np.zeros(len(MESURES))
        stats[nom] = {m: (float(a), float(b)) for m, a, b in zip(MESURES, x.mean(axis=0), et)}
    return stats


def _dunnett(groupes: list[list[float]], temoin: list[float]) -> list[float]:
    return dunnett(*groupes, control=temoin, random_state=0).pvalue.tolist()


def comparer(bruts, pool) -> dict[str, dict[str, float]]:
    """{configuration: {mesure: valeur p}} de l'écart à la référence, par le test de Dunnett.

    Ce test compare plusieurs groupes à un même témoin. p < 0,05 : l'écart dépasse la variation d'une graine à
    l'autre, compte tenu du nombre de comparaisons.
    """
    noms = [n for n, v in bruts.items() if n != REFERENCE and len(v) > 1]
    if not noms or len(bruts.get(REFERENCE, {})) < 2:
        return {}
    valeurs = {m: {n: [v[m] for v in bruts[n].values()] for n in [REFERENCE, *noms]} for m in MESURES}
    par_mesure = pool.map(_dunnett, [[valeurs[m][n] for n in noms] for m in MESURES],
                          [valeurs[m][REFERENCE] for m in MESURES])
    p = {n: {} for n in noms}
    for m, liste in zip(MESURES, par_mesure):
        for n, x in zip(noms, liste):
            p[n][m] = x
    return p


def tableau_csv(bruts, stats, p, chemin: Path):
    """Une ligne par configuration : moyenne, écart-type et valeur p de l'écart à la référence."""
    configs, lignes = configurations(), []
    for nom, s in stats.items():
        reglage, valeur, options = configs[nom]
        ligne = dict(reglage=reglage, valeur=valeur, options=options, n_graines=len(bruts[nom]))
        for m, (moy, et) in s.items():
            ligne |= {f"{m}_moyenne": round(moy, 2), f"{m}_ecart_type": round(et, 2),
                      f"{m}_p": f"{p[nom][m]:.3g}" if nom in p else ""}
        lignes.append(ligne)
    ecrire(chemin, lignes)


def resumer(titre, stats, p):
    """Affiche l'écart de chaque configuration à la référence ; * : significatif."""
    configs, ref = configurations(), stats[REFERENCE]
    print(f"\n{titre}\nRéférence : " + ", ".join(f"{MESURES[m][0]} {a:.1f} ± {b:.1f}" for m, (a, b) in ref.items()))
    for nom, s in stats.items():
        if nom != REFERENCE:
            print(f"  {configs[nom][0] + ' = ' + configs[nom][1]:36s} " + "  ".join(
                f"{m} {s[m][0] - ref[m][0]:+5.1f}{'*' if p.get(nom, {}).get(m, 1) < 0.05 else ' '}" for m in MESURES))


def correlations(stats, out: Path) -> dict[str, float]:
    """Corrélation de rang (Spearman) entre la validation et chaque jeu de test, un point par réglage.

    1 : la validation classe les réglages comme le jeu de test ; 0 : elle ne dit rien ; < 0 : elle trompe.
    """
    lignes = []
    for m, (titre, jeu) in MESURES.items():
        if jeu is not None and len(stats) > 2:
            rho, p = spearmanr([s["validation"][0] for s in stats.values()], [s[m][0] for s in stats.values()])
            lignes.append(dict(jeu=titre, n_reglages=len(stats), spearman=round(float(rho), 3), p=float(f"{p:.3g}")))
            print(f"Validation / {titre:18s} : corrélation de rang {rho:+.2f} (p = {p:.2g})")
    if lignes:
        ecrire(out / "correlations.csv", lignes)
    return {x["jeu"]: x["spearman"] for x in lignes}


def valeurs_de(reglage: str, stats) -> list[tuple[str, str, dict]]:
    """[(valeur, nom de la configuration, scores)] d'un réglage, dans l'ordre, référence comprise."""
    noms = {(r, v): n for n, (r, v, _) in configurations().items()}
    out = [(v, noms[reglage, v] if o else REFERENCE) for v, o in ETUDE[reglage]]
    return [(v, n, stats[n]) for v, n in out if n in stats]


def _ligne_markdown(reglage, v, nom, s, p) -> str:
    cases = [f"{moy:.1f} ± {et:.1f}".replace(".", ",") + (r"\*" if p.get(nom, {}).get(m, 1) < 0.05 else "")
             for m, (moy, et) in s.items()]
    if re.fullmatch(r"\d+e-\d", v):  # 3e-4 -> 3·10⁻⁴
        v = f"{v[:-3]}·10⁻{'⁰¹²³⁴⁵⁶⁷⁸⁹'[int(v[-1])]}"
    return f"| {reglage} | {f'**{v}**' if nom == REFERENCE and v else v} | " + " | ".join(cases) + " |"


def tableau_markdown(stats, p, confirmation, chemin: Path):
    """Tableaux complets, lisibles sur GitHub."""
    entete = ["| Réglage | Valeur | " + " | ".join(titre for titre, _ in MESURES.values()) + " |",
              "|---|---|" + "---|" * len(MESURES)]
    lignes = ["# Hyperparamètres du modèle à points clés", "",
              "Accuracy en %, moyenne ± écart-type sur les graines. Un seul réglage change à la fois ; la valeur de",
              "référence est en gras. \\* : écart à la référence significatif (test de Dunnett, p < 0,05).", "",
              *entete]
    for reglage in ETUDE:
        for i, (v, nom, s) in enumerate(valeurs_de(reglage, stats)):
            lignes.append(_ligne_markdown("" if i else reglage, v, nom, s, p))
    if confirmation:
        configs, (bruts, stats, p) = configurations(), confirmation
        lignes += ["", f"## Confirmation sur {len(bruts[REFERENCE])} nouvelles graines", "",
                   "Les réglages qui gagnent le plus sur une base jamais vue ont pu être favorisés par le hasard. Ils",
                   "sont réentraînés sur des graines qui n'ont pas servi à les choisir, et comparés à la référence de",
                   "la même façon.", "", *entete,
                   *[_ligne_markdown(*configs[nom][:2], nom, s, p) for nom, s in stats.items()]]
    lignes += ["", "## Figure du rapport", "",
               "Trois mesures selon la valeur de six réglages, courbes d'apprentissage de la référence sans arrêt",
               "anticipé, et score sur les bases jamais vues selon la validation (ρ : corrélation de rang).", "",
               "![Effet des réglages](etude_mlp.png)"]
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _panneaux_reglages(axes, stats):
    """Un panneau par réglage ordonné : accuracy selon sa valeur (trait vertical = écart-type sur les graines)."""
    for ax, (reglage, titre) in zip(axes.flat, EN_COURBES.items()):
        valeurs = valeurs_de(reglage, stats)
        x = np.arange(len(valeurs))
        for m, couleur, marque in zip(SERIES, COULEURS, MARQUES):
            moy, et = np.array([s[m] for *_, s in valeurs]).T
            ax.plot(x, moy, color=couleur, marker=marque, markeredgecolor="white", markeredgewidth=0.5,
                    label=MESURES[m][0])
            ax.vlines(x, moy - et, moy + et, color=couleur, linewidth=0.8)
        for xi, (_, nom, _) in zip(x, valeurs):
            if nom == REFERENCE:
                ax.axvspan(xi - 0.32, xi + 0.32, color="#efefef", zorder=0)
        noms = [f"{1000 * float(v):g}".replace(".", ",") if "10^{-3}" in titre else v for v, *_ in valeurs]
        ax.set_xticks(x, noms)
        ax.set_xlim(-0.45, len(valeurs) - 0.55)
        ax.set_title(titre, loc="left")
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (%)")


def courbes_reference(args) -> list[dict]:
    """Accuracy par époque de la référence sans arrêt anticipé, en moyenne sur les graines."""
    runs = [args.runs / f"{COURBES}_s{g}" / "history.csv" for g in range(args.graines)]
    hist = [list(csv.DictReader(open(r, encoding="utf-8"))) for r in runs if r.exists()]
    if not hist:
        return []
    colonnes = {"entrainement": "train_acc", "validation": "val_acc", "aat": "acc_asl_alphabet_test",
                "asl_hg": "acc_asl_hg"}
    lignes = [dict(epoque=int(h[0]["epoch"]), **{nom: round(100 * float(np.mean([float(x[c]) for x in h])), 2)
                                                 for nom, c in colonnes.items()}) for h in zip(*hist)]
    ecrire(args.out / "courbes_reference.csv", lignes)
    return lignes


def _panneau_epoques(ax, courbes):
    """Accuracy de la référence au fil des époques, sans arrêt anticipé."""
    ep = [c["epoque"] for c in courbes]
    ax.plot(ep, [c["entrainement"] for c in courbes], color=GRIS, linestyle="--", linewidth=1, label="Entraînement")
    for m, couleur in zip(SERIES, COULEURS):
        ax.plot(ep, [c[m] for c in courbes], color=couleur)
    ax.set_title("Au fil des époques (%)", loc="left")
    ax.set_xlabel("époque")
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)


def _panneau_validation(ax, stats, rho):
    """Validation contre bases jamais vues, un point par configuration ; rho = corrélation de rang."""
    for m, couleur, marque in zip(SERIES[1:], COULEURS[1:], MARQUES[1:]):
        x, y = zip(*[(s["validation"][0], s[m][0]) for s in stats.values()])
        r = f"{rho.get(MESURES[m][0], float('nan')):+.2f}".replace(".", ",").replace("-", "−")
        ax.scatter(x, y, s=14, color=couleur, marker=marque, edgecolor="white", linewidth=0.4, label=f"ρ = {r}")
    ax.legend(loc="best", handletextpad=0.1, labelspacing=0.25, borderaxespad=0.2)
    ax.set_title("Un point par réglage", loc="left")
    ax.set_xlabel("validation (%)")
    ax.set_ylabel("bases jamais vues (%)")


def figure_etude(stats, courbes, rho, chemins: list[Path]):
    """La figure du rapport : les réglages en haut, les courbes d'apprentissage et la validation en bas."""
    fig = plt.figure(figsize=(3.28, 3.32), layout="constrained")
    haut, bas = fig.subfigures(2, 1, height_ratios=(1.62, 1))
    axes = haut.subplots(2, 3, sharey=True)
    _panneaux_reglages(axes, stats)
    haut.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, handlelength=1.6,
                columnspacing=1.0, handletextpad=0.4)
    gauche, droite = bas.subplots(1, 2, width_ratios=(1.15, 1))
    if courbes:
        _panneau_epoques(gauche, courbes)
    else:
        gauche.axis("off")
    _panneau_validation(droite, stats, rho)
    for chemin in chemins:
        fig.savefig(chemin, dpi=250)
    plt.close(fig)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--runs", type=Path, default=Path("data/etude_mlp"), help="dossier des entraînements")
    a.add_argument("--out", type=Path, default=Path("resultats/etude_mlp"))
    a.add_argument("--figures", type=Path, default=Path("rapport/figures"))
    a.add_argument("--graines", type=int, default=3)
    a.add_argument("--confirmer", type=int, default=10, help="nouvelles graines pour les réglages qui se détachent")
    a.add_argument("--jobs", type=int, default=4, help="entraînements en parallèle")
    a.add_argument("--epochs", type=int, default=None, help="pour un essai rapide (défaut : 80)")
    a.add_argument("--sans-entrainer", action="store_true", help="refaire seulement les tableaux et les figures")
    args = a.parse_args(argv)
    if not args.sans_entrainer:
        entrainer(args)
    for d in (args.out, args.figures):
        d.mkdir(parents=True, exist_ok=True)
    bruts = lire(args, configurations(), range(args.graines))
    nouveaux = lire(args, [REFERENCE, *A_CONFIRMER], nouvelles_graines(args))
    stats, confirmation = moyennes(bruts), None
    with ProcessPoolExecutor(len(MESURES)) as pool:  # quelques secondes de calcul par mesure
        p, p_nouveaux = comparer(bruts, pool), comparer(nouveaux, pool)
    resumer(f"Étude, {args.graines} graines", stats, p)
    tableau_csv(bruts, stats, p, args.out / "etude_mlp.csv")
    if p_nouveaux:
        confirmation = (nouveaux, moyennes(nouveaux), p_nouveaux)
        resumer(f"Confirmation, {len(nouveaux[REFERENCE])} nouvelles graines", *confirmation[1:])
        tableau_csv(*confirmation, args.out / "confirmation.csv")
    configs = configurations()
    ecrire(args.out / "par_graine.csv", [
        dict(zip(("reglage", "valeur", "options"), configs[nom]), graine=g, **{m: round(x, 2) for m, x in v.items()})
        for ensemble in (bruts, nouveaux) for nom, par_graine in ensemble.items() for g, v in par_graine.items()])
    rho = correlations(stats, args.out)
    tableau_markdown(stats, p, confirmation, args.out / "README.md")
    style_rapport()
    figure_etude(stats, courbes_reference(args), rho, [args.figures / "etude_mlp.pdf", args.out / "etude_mlp.png"])
    print(f"\nTableaux dans {args.out}/, figure : {args.figures / 'etude_mlp.pdf'}")


if __name__ == "__main__":
    main()
