"""Détection de la main avec MediaPipe : 21 points clés, descripteurs géométriques 3D et boîte englobante."""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .bases import DATA_ROOT, STD_ROOT

MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
]
MODEL_PATH = DATA_ROOT / "models" / "hand_landmarker.task"
KP_ROOT = Path(os.environ.get("ASL_KEYPOINTS", DATA_ROOT / "keypoints"))
WRIST, MIDDLE_MCP = 0, 9
KEYPOINT_DIM = 92  # 63 coordonnées normalisées + 15 angles flexion + 4 angles écartement + 10 distances doigts

FLEXION_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),        # Pouce
    (0, 5, 6), (5, 6, 7), (6, 7, 8),        # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),  # Majeur
    (0, 13, 14), (13, 14, 15), (14, 15, 16),# Annulaire
    (0, 17, 18), (17, 18, 19), (18, 19, 20) # Auriculaire
]
SPREAD_RAYS = [(2, 5), (5, 9), (9, 13), (13, 17)]
FINGERTIP_PAIRS = [(i, j) for idx, i in enumerate((4, 8, 12, 16, 20)) for j in (4, 8, 12, 16, 20)[idx + 1:]]


def _model_file() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for url in MODEL_URLS:
        try:
            urllib.request.urlretrieve(url, MODEL_PATH)
            return MODEL_PATH
        except Exception as e:  # noqa: BLE001
            print(f"Téléchargement impossible depuis {url} : {e}")
    raise RuntimeError("Impossible de télécharger le modèle MediaPipe hand_landmarker.task")


class HandDetector:
    """Enveloppe autour de MediaPipe Hand Landmarker (une main par image)."""

    def __init__(self, min_confidence: float = 0.3, min_side: int = 192):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_model_file())),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.min_side = min_side

    def __call__(self, img: Image.Image):
        """Renvoie (landmarks [21, 3] ou None, boîte (x0, y0, x1, y1) normalisée ou None, main 'Left'/'Right')."""
        img = img.convert("RGB")
        if min(img.size) < self.min_side:
            scale = self.min_side / min(img.size)
            img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.BILINEAR)
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img)))
        res = self.landmarker.detect(mp_img)
        if not res.hand_landmarks:
            return None, None, ""
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
        box = (float(lm[:, 0].min()), float(lm[:, 1].min()), float(lm[:, 0].max()), float(lm[:, 1].max()))
        hand = res.handedness[0][0].category_name if res.handedness else ""
        return lm, box, hand

    def close(self):
        self.landmarker.close()


def geometric_features_np(p: np.ndarray) -> np.ndarray:
    """Calcule 29 invariants géométriques 3D sur les points normalisés [21, 3]."""
    feats = []
    for a, b, c in FLEXION_TRIPLETS:
        v1 = p[a] - p[b]
        v2 = p[c] - p[b]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        feats.append(float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))
    for i, j in SPREAD_RAYS:
        v1 = p[i] - p[WRIST]
        v2 = p[j] - p[WRIST]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        feats.append(float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))
    for i, j in FINGERTIP_PAIRS:
        feats.append(float(np.linalg.norm(p[i] - p[j])))
    return np.asarray(feats, dtype=np.float32)


def _geometric_features_torch(p: torch.Tensor) -> torch.Tensor:
    """Version PyTorch vectorisée des 29 invariants géométriques pour la data augmentation."""
    idx_a = torch.tensor([t[0] for t in FLEXION_TRIPLETS], device=p.device)
    idx_b = torch.tensor([t[1] for t in FLEXION_TRIPLETS], device=p.device)
    idx_c = torch.tensor([t[2] for t in FLEXION_TRIPLETS], device=p.device)
    v1 = p[idx_a] - p[idx_b]
    v2 = p[idx_c] - p[idx_b]
    flex = ((v1 * v2).sum(dim=-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + 1e-6)).clamp(-1.0, 1.0)

    sp_i = torch.tensor([t[0] for t in SPREAD_RAYS], device=p.device)
    sp_j = torch.tensor([t[1] for t in SPREAD_RAYS], device=p.device)
    r1 = p[sp_i] - p[WRIST]
    r2 = p[sp_j] - p[WRIST]
    spread = ((r1 * r2).sum(dim=-1) / (r1.norm(dim=-1) * r2.norm(dim=-1) + 1e-6)).clamp(-1.0, 1.0)

    tip_i = torch.tensor([t[0] for t in FINGERTIP_PAIRS], device=p.device)
    tip_j = torch.tensor([t[1] for t in FINGERTIP_PAIRS], device=p.device)
    dists = (p[tip_i] - p[tip_j]).norm(dim=-1)
    return torch.cat([flex, spread, dists], dim=0)


def normalize_landmarks(lm: np.ndarray, hand: str = "", rotate: bool = False, enriched: bool = True) -> np.ndarray:
    """[21, 3] -> vecteur de 92 nombres (ou 63 si enriched=False)."""
    p = lm.astype(np.float32).copy()
    p -= p[WRIST]
    scale = np.linalg.norm(p[MIDDLE_MCP, :2]) + 1e-6
    p /= scale
    if str(hand).strip().lower() == "left":
        p[:, 0] = -p[:, 0]
    if rotate:
        vx, vy = p[MIDDLE_MCP, 0], p[MIDDLE_MCP, 1]
        ang = np.arctan2(vx, -vy)
        c, s = np.cos(-ang), np.sin(-ang)
        x, y = p[:, 0].copy(), p[:, 1].copy()
        p[:, 0], p[:, 1] = c * x - s * y, s * x + c * y
    coords = p.reshape(-1)
    if not enriched:
        return coords
    return np.concatenate([coords, geometric_features_np(p)], axis=0)


def augment_features(x: torch.Tensor) -> torch.Tensor:
    """Augmentation géométrique cohérente : rotation, échelle, bruit 3D puis recalcul des angles."""
    enriched = x.numel() >= KEYPOINT_DIM
    p = x[:63].view(21, 3).clone()
    ang = float(np.random.uniform(-0.25, 0.25))
    c, s = np.cos(ang), np.sin(ang)
    x0, y0 = p[:, 0].clone(), p[:, 1].clone()
    p[:, 0], p[:, 1] = c * x0 - s * y0, s * x0 + c * y0
    p *= float(np.random.uniform(0.9, 1.1))
    p += torch.randn_like(p) * 0.02
    if not enriched:
        return p.view(-1)
    return torch.cat([p.view(-1), _geometric_features_torch(p)], dim=0)


def cache_path(base: str) -> Path:
    return KP_ROOT / f"{base}.npz"


def extract(base: str, max_per_class: int | None = None, std_root: Path = STD_ROOT, overwrite: bool = False):
    from .data import load_base

    samples = load_base(base, std_root, max_per_class)
    out = cache_path(base)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {} if overwrite or not out.exists() else load_cache(base, raw=True)
    todo = [s for s in samples if s.key not in done]
    print(f"[{base}] {len(samples)} images, {len(todo)} à traiter")
    if todo:
        det = HandDetector()
        t0 = time.time()
        for i, s in enumerate(todo, 1):
            lm, box, hand = det(Image.open(s.path))
            done[s.key] = (lm, box, hand)
            if i % 500 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(todo)}  ({rate:.0f} images/s, reste ~{(len(todo) - i) / rate / 60:.0f} min)")
                _save(out, done)
        det.close()
    n_ok = sum(1 for v in done.values() if v[0] is not None)
    print(f"[{base}] main détectée dans {n_ok}/{len(done)} images ({100 * n_ok / max(1, len(done)):.1f} %)")
    return out


def _save(path: Path, done: dict):
    keys = sorted(done)
    lms = np.full((len(keys), 21, 3), np.nan, dtype=np.float32)
    boxes = np.full((len(keys), 4), np.nan, dtype=np.float32)
    hands = []
    for i, k in enumerate(keys):
        lm, box, hand = done[k]
        if lm is not None:
            lms[i], boxes[i] = lm, box
        hands.append(hand)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, keys=np.array(keys), landmarks=lms, boxes=boxes, hands=np.array(hands))
    tmp.replace(path)


def load_cache(base: str, raw: bool = False, enriched: bool = True):
    path = cache_path(base)
    if not path.exists():
        raise FileNotFoundError(f"Pas de points clés pour {base}. Lancez : python -m asl.keypoints extract {base}")
    z = np.load(path, allow_pickle=False)
    hands_arr = z["hands"] if "hands" in z.files else [""] * len(z["keys"])
    if raw:
        out = {}
        for k, lm, box, hand in zip(z["keys"], z["landmarks"], z["boxes"], hands_arr):
            ok = not np.isnan(lm).any()
            out[str(k)] = (lm if ok else None, tuple(box) if ok else None, str(hand))
        return out
    feats, boxes = {}, {}
    for k, lm, box, hand in zip(z["keys"], z["landmarks"], z["boxes"], hands_arr):
        if not np.isnan(lm).any():
            feats[str(k)] = normalize_landmarks(lm, hand=str(hand), enriched=enriched)
            boxes[str(k)] = tuple(float(v) for v in box)
    return feats, boxes


def load_many(bases, enriched: bool = True):
    feats, boxes = {}, {}
    for b in bases:
        f, bx = load_cache(b, enriched=enriched)
        feats.update(f)
        boxes.update(bx)
    return feats, boxes


def detection_rate(samples, feats) -> float:
    return sum(s.key in feats for s in samples) / max(1, len(samples))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("bases", nargs="+")
    e.add_argument("--max-per-class", type=int, default=None)
    e.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("stats")
    s.add_argument("bases", nargs="+")
    args = a.parse_args(argv)
    if args.cmd == "extract":
        for b in args.bases:
            extract(b, args.max_per_class, overwrite=args.overwrite)
    else:
        for b in args.bases:
            raw = load_cache(b, raw=True)
            ok = sum(v[0] is not None for v in raw.values())
            print(f"{b}: {ok}/{len(raw)} mains détectées ({100 * ok / max(1, len(raw)):.1f} %)")


if __name__ == "__main__":
    main()
