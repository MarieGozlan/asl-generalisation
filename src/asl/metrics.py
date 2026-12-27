"""Métriques et figures communes à toutes les étapes."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .letters import NUM_CLASSES, STATIC_LETTERS


def compute_metrics(y_true, y_pred, n_missing: int = 0) -> dict:
    """Métriques sur les lettres présentes dans y_true.

    n_missing : images qui n'ont pas pu être classées (main non détectée en mode
    points clés). Elles comptent comme des erreurs dans `accuracy_all`.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = sorted(set(y_true.tolist()))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argsort(off, axis=None)[::-1][:8], off.shape)
    n = len(y_true)
    acc = float(accuracy_score(y_true, y_pred)) if n else 0.0
    return {
        "n": int(n),
        "n_missing": int(n_missing),
        "coverage": n / max(1, n + n_missing),
        "accuracy": acc,
        "accuracy_all": acc * n / max(1, n + n_missing),
        "f1_macro": (float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) * n / max(1, n + n_missing)) if n else 0.0,
        "f1_macro_detected": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) if n else 0.0,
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
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "vraie", "predite", "confiance", "correct"])
        for k, t, p, c in zip(keys, y_true, y_pred, confidence):
            w.writerow([k, STATIC_LETTERS[t], STATIC_LETTERS[p], f"{c:.4f}", int(t == p)])
