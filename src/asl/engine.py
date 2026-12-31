"""Boucle d'entraînement, prédiction, sélection 50/50 et benchmark de latence."""

from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn

from .letters import STATIC_LETTERS
from .models import CustomASLCNN, KeypointMLP, set_backbone_trainable

NUM_CLASSES = len(STATIC_LETTERS)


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


def resolve_amp(device: torch.device, precision: str = "auto"):
    """Renvoie (autocast_enabled, dtype, use_grad_scaler) adapté au matériel (RTX 50 vs T4 vs CPU)."""
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32, False
    if precision == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if precision == "fp16":
        return True, torch.float16, True
    # Mode "auto" : bfloat16 si supporté (RTX série 50), sinon float16 (Colab T4)
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    """F1 macro sur un ensemble fixe de classes (24 lettres statiques par défaut)."""
    if len(y_true) == 0:
        return 0.0
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


@torch.no_grad()
def predict_proba(model, loader, device, precision: str = "auto"):
    """Renvoie (vraies étiquettes, matrice de probabilités [N, C], perte moyenne)."""
    model.eval()
    amp_enabled, amp_dtype, _ = resolve_amp(device, precision)
    ys, probs, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(x)
        logits = logits.float()
        loss_sum += crit(logits, y).item()
        n += y.numel()
        ys.append(y.cpu())
        probs.append(logits.softmax(1).cpu())
    if n == 0:
        return np.array([], int), np.empty((0, NUM_CLASSES), dtype=np.float32), 0.0
    return torch.cat(ys).numpy(), torch.cat(probs).numpy(), loss_sum / n


@torch.no_grad()
def predict(model, loader, device, precision: str = "auto"):
    """Renvoie (vraies étiquettes, prédictions, confiance de la prédiction, perte moyenne)."""
    model.eval()
    amp_enabled, amp_dtype, _ = resolve_amp(device, precision)
    ys, ps, cs, loss_sum, n = [], [], [], 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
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


def _infer_keypoint_dim(model, default: int = 63) -> int:
    """Détecte dynamiquement la dimension d'entrée d'un MLP keypoints (63 ou enrichi)."""
    if hasattr(model, "in_dim"):
        return int(model.in_dim)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            return int(m.in_features)
    return default


@torch.no_grad()
def benchmark_latency(model, input_mode: str, img_size: int, device: torch.device,
                      precision: str = "auto", warmup: int = 20, runs: int = 100) -> dict:
    """Mesure la latence médiane d'inférence (batch_size=1) sur GPU (si dispo) et CPU en ms."""
    model.eval()
    if input_mode == "keypoints":
        shape = (1, _infer_keypoint_dim(model))
    else:
        shape = (1, 3, img_size, img_size)
    out = {"latency_ms_gpu": None, "latency_ms_cpu": None}

    if device.type == "cuda":
        amp_enabled, amp_dtype, _ = resolve_amp(device, precision)
        x = torch.randn(shape, device=device)
        for _ in range(warmup):
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                _ = model(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                _ = model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        out["latency_ms_gpu"] = round(float(np.median(times)), 3)

    orig_device = next(model.parameters()).device
    model.to("cpu")
    x_cpu = torch.randn(shape)
    for _ in range(warmup):
        _ = model(x_cpu)
    times_cpu = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(x_cpu)
        times_cpu.append((time.perf_counter() - t0) * 1000.0)
    out["latency_ms_cpu"] = round(float(np.median(times_cpu)), 3)
    model.to(orig_device)
    return out


def _eval_validation(model, dl_val, device, precision: str, selection_metric: str,
                     dl_val_synth=None, dl_val_real=None):
    yv, pv, _, val_loss = predict(model, dl_val, device, precision=precision)
    val_acc = float((yv == pv).mean()) if len(yv) else 0.0
    val_f1 = compute_macro_f1(yv, pv)

    f1_synth, f1_real, score_50_50 = None, None, None
    if dl_val_synth is not None and dl_val_real is not None:
        ys, ps, _, _ = predict(model, dl_val_synth, device, precision=precision)
        yr, pr, _, _ = predict(model, dl_val_real, device, precision=precision)
        f1_synth = compute_macro_f1(ys, ps)
        f1_real = compute_macro_f1(yr, pr)
        score_50_50 = 0.5 * f1_synth + 0.5 * f1_real

    if selection_metric == "score_50_50" and score_50_50 is not None:
        score = score_50_50
    elif selection_metric in ("val_f1", "score_50_50"):
        score = val_f1
    else:
        score = val_acc

    return dict(
        val_loss=val_loss,
        val_acc=val_acc,
        val_f1=val_f1,
        val_f1_synth=f1_synth if f1_synth is not None else -1.0,
        val_f1_real=f1_real if f1_real is not None else -1.0,
        val_score=score,
    )


MIX_DEFAULT_ALPHA = {"mixup": 0.2, "cutmix": 1.0}


def mix_batch(x: torch.Tensor, y: torch.Tensor, mode: str = "none", alpha: float | None = None):
    """Mixup ou CutMix sur un batch d'images (cours 3, p. 68 à 70).

    Renvoie (x mélangé, étiquettes a, étiquettes b, lambda). La perte vaut
    lambda * perte(a) + (1 - lambda) * perte(b).
    - mixup  : x = lambda * x_i + (1 - lambda) * x_j, avec lambda ~ Beta(alpha, alpha) ;
    - cutmix : un rectangle de x_j est collé dans x_i ; lambda = part de x_i qui reste visible.
    Sans effet (lambda = 1) si mode == "none" ou si x n'est pas un batch d'images.
    """
    if mode == "none" or x.dim() != 4 or x.size(0) < 2:
        return x, y, y, 1.0
    alpha = MIX_DEFAULT_ALPHA[mode] if alpha is None else alpha
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    if mode == "mixup":
        return lam * x + (1 - lam) * x[perm], y, y[perm], lam
    if mode == "cutmix":
        h, w = x.shape[2:]
        ch, cw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)  # surface réellement collée
        return x, y, y[perm], lam
    raise ValueError(f"mélange inconnu : {mode}")


SCHEDULERS = ("onecycle", "constant", "cosine", "step", "cyclic")


def build_scheduler(opt, name: str, lr: float, total_steps: int, steps_per_epoch: int):
    """Évolution du taux d'apprentissage, mise à jour après chaque lot. Renvoie None s'il reste constant.

    - onecycle : montée jusqu'à lr puis descente presque à zéro (défaut) ;
    - constant : lr du début à la fin ;
    - cosine   : descente en demi-cosinus de lr à zéro ;
    - step     : lr divisé par 10 au tiers et aux deux tiers de l'entraînement ;
    - cyclic   : allers-retours entre lr / 10 et lr (une montée ou une descente = 4 époques).
    """
    S = torch.optim.lr_scheduler
    if name == "onecycle":
        # OneCycleLR divise par (nb de pas d'échauffement - 1) : il faut au moins 2 pas
        # d'échauffement et au moins 1 pas de décroissance, sinon division par zéro.
        if total_steps < 4:
            return None
        return S.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=max(0.1, 2.0 / total_steps))
    if name == "constant":
        return None
    if name == "cosine":
        return S.CosineAnnealingLR(opt, T_max=total_steps)
    if name == "step":
        return S.StepLR(opt, step_size=max(1, total_steps // 3), gamma=0.1)
    if name == "cyclic":
        return S.CyclicLR(opt, base_lr=lr / 10, max_lr=lr, step_size_up=4 * steps_per_epoch, cycle_momentum=False)
    raise ValueError(f"évolution du taux d'apprentissage inconnue : {name} (choix : {SCHEDULERS})")


def _run_phase(model, dl_train, dl_val, device, phase_id: int, start_epoch: int, num_epochs: int,
               lr: float, weight_decay: float, label_smoothing: float, patience: int,
               precision: str, selection_metric: str, dl_val_synth, dl_val_real,
               best_score: float, best_state, checkpoint, log, mix: str = "none", mix_alpha: float | None = None,
               scheduler: str = "onecycle", monitor: dict | None = None):
    amp_enabled, amp_dtype, use_scaler = resolve_amp(device, precision)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    total_steps = num_epochs * len(dl_train)
    sched = build_scheduler(opt, scheduler, lr, total_steps, len(dl_train))

    scaler = (
        torch.amp.GradScaler(device.type, enabled=use_scaler)
        if device.type == "cuda"
        else torch.amp.GradScaler(enabled=False)
    )

    history, bad = [], 0
    for local_ep in range(num_epochs):
        epoch = start_epoch + local_ep
        t0 = time.time()
        model.train()
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and m.weight is not None and not m.weight.requires_grad:
                m.eval()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in dl_train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            x, y_a, y_b, lam = mix_batch(x, y, mix, mix_alpha)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                loss = lam * crit(logits, y_a) + (1 - lam) * crit(logits, y_b)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if sched is not None and scaler.get_scale() >= scale_before and sched.last_epoch + 1 < total_steps:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if sched is not None and sched.last_epoch + 1 < total_steps:
                    sched.step()
            loss_sum += loss.item() * y.numel()
            pred = logits.argmax(1)
            correct += (lam * (pred == y_a).float() + (1 - lam) * (pred == y_b).float()).sum().item()
            n += y.numel()

        val_m = _eval_validation(model, dl_val, device, precision, selection_metric, dl_val_synth, dl_val_real)
        h = dict(
            epoch=epoch,
            phase=phase_id,
            train_loss=loss_sum / max(1, n),
            train_acc=correct / max(1, n),
            val_loss=val_m["val_loss"],
            val_acc=val_m["val_acc"],
            val_f1=val_m["val_f1"],
            val_score=val_m["val_score"],
            seconds=time.time() - t0,
        )
        for name, (dl, n_missing) in (monitor or {}).items():  # pour les courbes seulement, jamais pour choisir
            ys, ps, _, _ = predict(model, dl, device, precision=precision)
            h[f"acc_{name}"] = float((ys == ps).sum()) / max(1, len(ys) + n_missing)
        history.append(h)

        extra = ""
        if selection_metric == "score_50_50" and val_m["val_f1_real"] >= 0:
            extra = (f" | F1_synth {val_m['val_f1_synth']:.4f} F1_real {val_m['val_f1_real']:.4f} "
                     f"score_50/50 {val_m['val_score']:.4f}")
        elif selection_metric == "val_f1":
            extra = f" | val F1 {val_m['val_f1']:.4f}"
        log(f"epoch {epoch:3d} [P{phase_id}]  train perte {h['train_loss']:.4f} acc {h['train_acc']:.4f}  "
            f"val perte {h['val_loss']:.4f} acc {h['val_acc']:.4f}{extra}  ({h['seconds']:.0f} s)")

        if val_m["val_score"] > best_score:
            best_score, bad = val_m["val_score"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint:
                torch.save(best_state, checkpoint)
        else:
            bad += 1
            if patience and bad >= patience:
                log(f"Arrêt anticipé (Phase {phase_id}) : pas d'amélioration sur {selection_metric}.")
                break
    return history, best_score, best_state


def train(model, dl_train, dl_val, device, epochs=5, lr=1e-3, weight_decay=1e-4, label_smoothing=0.0,
          patience=3, checkpoint=None, log=print, precision: str = "auto",
          two_phase: bool = False, phase1_epochs: int = 2,
          selection_metric: str = "val_acc", dl_val_synth=None, dl_val_real=None,
          freeze_backbone: bool = False, mix: str = "none", mix_alpha: float | None = None,
          scheduler: str = "onecycle", monitor: dict | None = None):
    """Entraîne avec AdamW (1 phase classique, backbone gelé, ou 2 phases gel -> dégel).

    scheduler : évolution du taux d'apprentissage (voir build_scheduler).
    monitor : {nom: (DataLoader, nombre d'images sans main)}, jeux dont l'accuracy est relevée à chaque époque.
    """
    if len(dl_train) == 0:
        raise ValueError("Jeu d'entraînement vide (ou plus petit qu'un batch) : réduisez --batch-size.")

    amp_enabled, amp_dtype, _ = resolve_amp(device, precision)
    log(f"Précision : {precision} -> autocast={amp_enabled} ({amp_dtype}) | métrique sélection : {selection_metric}")
    if selection_metric == "score_50_50" and (dl_val_synth is None or dl_val_real is None):
        log("[AVERTISSEMENT] score_50_50 demandé sans val réelle+synthétique -> repli sur val_f1.")

    history, best_score, best_state = [], -1.0, None
    has_backbone = not isinstance(model, (CustomASLCNN, KeypointMLP))
    can_two_phase = two_phase and (not freeze_backbone) and epochs >= 2 and has_backbone

    if freeze_backbone and has_backbone:
        log(f"Mode backbone gelé ({epochs} époques) : seule la tête est apprise, lr={lr:.1e}")
        set_backbone_trainable(model, False)
        h1, best_score, best_state = _run_phase(
            model, dl_train, dl_val, device, 1, 1, epochs, lr, weight_decay, label_smoothing,
            patience, precision, selection_metric, dl_val_synth, dl_val_real, best_score, best_state, checkpoint, log,
            mix, mix_alpha, scheduler, monitor,
        )
        history.extend(h1)
    elif can_two_phase:
        ep1 = min(max(1, phase1_epochs), epochs - 1)
        ep2 = epochs - ep1
        log(f"Phase 1 ({ep1} époques) : backbone gelé, lr={lr:.1e}, label_smoothing={label_smoothing}")
        set_backbone_trainable(model, False)
        h1, best_score, best_state = _run_phase(
            model, dl_train, dl_val, device, 1, 1, ep1, lr, weight_decay, label_smoothing,
            0, precision, selection_metric, dl_val_synth, dl_val_real, best_score, best_state, checkpoint, log,
            mix, mix_alpha, scheduler, monitor,
        )
        history.extend(h1)

        if best_state is not None:
            model.load_state_dict(best_state)
        lr2 = lr * 0.1
        log(f"Phase 2 ({ep2} époques) : dégel complet, lr={lr2:.1e}, label_smoothing={label_smoothing}")
        set_backbone_trainable(model, True)
        h2, best_score, best_state = _run_phase(
            model, dl_train, dl_val, device, 2, len(history) + 1, ep2, lr2, weight_decay, label_smoothing,
            patience, precision, selection_metric, dl_val_synth, dl_val_real, best_score, best_state, checkpoint, log,
            mix, mix_alpha, scheduler, monitor,
        )
        history.extend(h2)
    else:
        h1, best_score, best_state = _run_phase(
            model, dl_train, dl_val, device, 1, 1, epochs, lr, weight_decay, label_smoothing,
            patience, precision, selection_metric, dl_val_synth, dl_val_real, best_score, best_state, checkpoint, log,
            mix, mix_alpha, scheduler, monitor,
        )
        history.extend(h1)

    if best_state is not None:
        model.load_state_dict(best_state)
    best_row = max(history, key=lambda h: h["val_score"]) if history else None
    best_epoch = best_row["epoch"] if best_row else 0
    return history, best_epoch, best_score
