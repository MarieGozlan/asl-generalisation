"""Boucle d'entraînement et prédiction (communes à tous les modèles)."""

from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device):
    """Renvoie (vraies étiquettes, prédictions, confiance de la prédiction, perte moyenne)."""
    model.eval()
    ys, ps, cs, loss_sum, n = [], [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        loss_sum += crit(logits, y).item()
        n += y.numel()
        prob = logits.softmax(1)
        conf, pred = prob.max(1)
        ys.append(y.cpu()); ps.append(pred.cpu()); cs.append(conf.cpu())
    if n == 0:
        return np.array([], int), np.array([], int), np.array([]), 0.0
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(cs).numpy(), loss_sum / n


def train(model, dl_train, dl_val, device, epochs=5, lr=1e-3, weight_decay=1e-4, label_smoothing=0.0,
          patience=3, checkpoint=None, log=print):
    """Entraîne avec AdamW et un taux d'apprentissage « one-cycle ».

    Le meilleur epoch est choisi sur la validation ; ses poids sont rechargés à la fin.
    Le test n'intervient jamais ici.
    """
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if len(dl_train) == 0:
        raise ValueError("Jeu d'entraînement vide (ou plus petit qu'un batch) : réduisez --batch-size.")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(20, epochs * len(dl_train)),
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best_acc, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in dl_train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            n += y.numel()
        yv, pv, _, val_loss = predict(model, dl_val, device)
        val_acc = float((yv == pv).mean()) if len(yv) else 0.0
        h = dict(epoch=epoch, train_loss=loss_sum / max(1, n), train_acc=correct / max(1, n),
                 val_loss=val_loss, val_acc=val_acc, seconds=time.time() - t0)
        history.append(h)
        log(f"epoch {epoch:3d}  train perte {h['train_loss']:.4f} acc {h['train_acc']:.4f}  "
            f"val perte {val_loss:.4f} acc {val_acc:.4f}  ({h['seconds']:.0f} s)")
        if val_acc > best_acc:
            best_acc, bad = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint:
                torch.save(best_state, checkpoint)
        else:
            bad += 1
            if patience and bad >= patience:
                log("Arrêt anticipé : pas d'amélioration sur la validation.")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda h: h["val_acc"])["epoch"] if history else 0
    return history, best_epoch, best_acc
