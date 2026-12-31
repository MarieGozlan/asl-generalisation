"""Métriques et figures communes à toutes les étapes."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .letters import NUM_CLASSES, STATIC_LETTERS


NO_HAND = -1  # « prédiction » attribuée aux images sans main détectée

# Figures du rapport : trois couleurs, toujours dans cet ordre, distinguables par un lecteur daltonien.
COULEURS = ("#257de0", "#f47230", "#00b894")
GRIS = "#666666"


def style_rapport():
    """Réglages matplotlib des figures du rapport : petite police sans empattement, axes discrets, PDF vectoriel."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
        "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
        "axes.linewidth": 0.6, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e5e5e5",
        "grid.linewidth": 0.5, "xtick.color": GRIS, "ytick.color": GRIS, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
        "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42,
    })


def compute_metrics(y_true, y_pred, missing_labels=()) -> dict:
    """Métriques sur les lettres présentes (images classées + images sans main).

    y_true, y_pred : lettres vraies et prédites des images effectivement classées.
    missing_labels : lettres vraies des images qui n'ont pas pu être classées
    (main non détectée en mode points clés). Chacune compte comme une erreur :
    on lui attribue la prédiction NO_HAND, qui n'est aucune lettre. Elle fait
    donc baisser le rappel de sa lettre, sans créer de faux positif ailleurs.

    `accuracy` et `f1_macro_detected` ne portent que sur les images classées ;
    `accuracy_all` et `f1_macro` portent sur toutes les images.
    """
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    missing = np.asarray(list(missing_labels), dtype=int)
    n, n_missing = len(y_true), len(missing)
    # Toutes les images : celles sans main sont des erreurs (prédiction NO_HAND).
    t_all = np.concatenate([y_true, missing])
    p_all = np.concatenate([y_pred, np.full(n_missing, NO_HAND, dtype=int)])
    labels = sorted(set(t_all.tolist()))
    p, r, f, s = precision_recall_fscore_support(t_all, p_all, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argsort(off, axis=None)[::-1][:8], off.shape)
    labels_det = sorted(set(y_true.tolist()))
    return {
        "n": int(n),
        "n_missing": int(n_missing),
        "coverage": n / max(1, n + n_missing),
        "accuracy": float(accuracy_score(y_true, y_pred)) if n else 0.0,
        "accuracy_all": float(np.mean(t_all == p_all)) if len(t_all) else 0.0,
        "f1_macro": float(f1_score(t_all, p_all, labels=labels, average="macro", zero_division=0))
        if len(t_all) else 0.0,
        "f1_macro_detected": float(f1_score(y_true, y_pred, labels=labels_det, average="macro", zero_division=0))
        if n else 0.0,
        "per_class": {STATIC_LETTERS[k]: {"precision": float(p[q]), "recall": float(r[q]), "f1": float(f[q]),
                                          "support": int(s[q])} for q, k in enumerate(labels)},
        "top_confusions": [{"vraie": STATIC_LETTERS[a], "predite": STATIC_LETTERS[b], "n": int(off[a, b]),
                            "part": float(off[a, b] / max(1, cm[a].sum()))}
                           for a, b in zip(i, j) if off[a, b] > 0],
    }


def plot_confusion(y_true, y_pred, path, title=""):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))).astype(float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)  # normalisée par ligne (rappel)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), STATIC_LETTERS)
    ax.set_yticks(range(NUM_CLASSES), STATIC_LETTERS)
    ax.set_xlabel("Lettre prédite")
    ax.set_ylabel("Lettre vraie")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(history, path, title=""):
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(ep, [h["train_loss"] for h in history], label="train")
    a1.plot(ep, [h["val_loss"] for h in history], label="validation")
    a1.set_xlabel("epoch"); a1.set_ylabel("perte"); a1.legend()
    a2.plot(ep, [h["train_acc"] for h in history], label="train")
    a2.plot(ep, [h["val_acc"] for h in history], label="validation")
    a2.set_xlabel("epoch"); a2.set_ylabel("accuracy"); a2.legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_predictions(path, keys, y_true, y_pred, confidence):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "vraie", "predite", "confiance", "correct"])
        for k, t, p, c in zip(keys, y_true, y_pred, confidence):
            w.writerow([k, STATIC_LETTERS[t], STATIC_LETTERS[p], f"{c:.4f}", int(t == p)])
