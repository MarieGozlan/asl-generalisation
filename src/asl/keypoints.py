"""Détection de la main avec MediaPipe : 21 points clés et boîte englobante.

MediaPipe Hand Landmarker (Google) renvoie, pour chaque main détectée, 21 points
(le poignet, puis 4 articulations par doigt, du bas jusqu'au bout) avec des
coordonnées x, y normalisées dans l'image et une profondeur relative z.

On s'en sert de deux façons :
- mode "crop"      : la boîte autour des 21 points sert à recadrer l'image sur la main ;
- mode "keypoints" : les 21 points, normalisés, sont l'entrée d'un petit réseau.

Deux jeux de caractéristiques pour le mode "keypoints" (option --kp-features de asl.run) :
- "base"    (63 nombres, partie mono-base du rapport) : coordonnées normalisées ;
- "enrichi" (92 nombres, partie multi-domaines) : les mêmes coordonnées, après symétrie
  main gauche -> droite, plus 29 descripteurs géométriques (15 angles de flexion,
  4 angles d'écartement, 10 distances entre bouts des doigts).

La détection est lente (quelques dizaines d'images par seconde sur le processeur
de Colab) : on la fait une fois par base et on garde le résultat dans
data/keypoints/<base>.npz.

    python -m asl.keypoints extract asl_alphabet --max-per-class 1000
"""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .bases import DATA_ROOT, STD_ROOT

MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
]
MODEL_PATH = DATA_ROOT / "models" / "hand_landmarker.task"
KP_ROOT = Path(os.environ.get("ASL_KEYPOINTS", DATA_ROOT / "keypoints"))
WRIST, MIDDLE_MCP = 0, 9

# Caractéristiques des points clés : "base" (63) ou "enrichi" (92 = 63 + 29 descripteurs géométriques).
KP_FEATURES = {"base": 63, "enrichi": 92}
FEATURES = os.environ.get("ASL_KP_FEATURES", "base")
KEYPOINT_DIM = KP_FEATURES["enrichi"]
FLEXION_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         # pouce
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         # index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   # majeur
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # annulaire
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # auriculaire
]
SPREAD_RAYS = [(2, 5), (5, 9), (9, 13), (13, 17)]
FINGERTIP_PAIRS = [(i, j) for idx, i in enumerate((4, 8, 12, 16, 20)) for j in (4, 8, 12, 16, 20)[idx + 1:]]

# Détecteur utilisé : "cascade" (par défaut) ou "simple" (un seul essai, comme en V2).
# Chaque détecteur a son propre fichier de cache : on peut comparer les deux.
DETECTORS = ("cascade", "simple")
DETECTOR = os.environ.get("ASL_DETECTOR", "cascade")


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


def _gamma(img: Image.Image, g: float | str) -> Image.Image:
    """Correction gamma (g < 1 éclaircit les zones sombres, touche peu les zones claires).

    g = "auto" : gamma adapté à l'image, choisi pour que ses zones sombres (20e centile
    de luminosité) deviennent moyennement claires (0,5). Plus l'image est sombre, plus
    la correction est forte ; une image déjà claire est peu modifiée.
    """
    a = np.asarray(img).astype(np.float32) / 255.0
    if g == "auto":
        lum = np.asarray(img.convert("L")).astype(np.float32) / 255.0
        dark = max(float(np.percentile(lum, 20)), 1e-3)
        g = float(np.clip(np.log(0.5) / np.log(dark), 0.1, 1.0))
    return Image.fromarray((np.power(a, g) * 255).astype(np.uint8))


# Cascade : si MediaPipe ne trouve pas la main, on réessaie sur des versions modifiées de l'image,
# dans cet ordre, jusqu'au premier succès : d'abord les étapes au seuil normal, puis celles au seuil bas.
# Étapes et ordre choisis sur des données de SÉLECTION, jamais de test : la validation par blocs
# d'ASL Alphabet et la partie entraînement de Sign MNIST (inutilisée ailleurs). Critère : part des
# images avec des points justes (jugés par le modèle points clés), en écartant les étapes qui donnent
# surtout des points faux (seuil 0,1 sur l'image brute, image retournée, gamma 0,25 au seuil 0,1).
#   (nom, seuil de confiance, gamma (nombre, "auto") ou None, marge relative, image retournée)
CASCADE = [
    ("original", 0.3, None, 0.0, False),
    ("gamma_auto", 0.3, "auto", 0.0, False),     # mains à contre-jour (silhouettes sombres)
    ("gamma_0.4", 0.3, 0.4, 0.0, False),
    ("marge_0.75", 0.3, None, 0.75, False),     # main qui remplit l'image (Sign MNIST)
    ("marge_0.5_gamma_0.4_seuil_0.1", 0.1, 0.4, 0.5, False),
    ("marge_0.5_seuil_0.1", 0.1, None, 0.5, False),
    ("gamma_0.4_seuil_0.1", 0.1, 0.4, 0.0, False),
    ("gamma_auto_seuil_0.1", 0.1, "auto", 0.0, False),
]


class HandDetector:
    """Enveloppe autour de MediaPipe Hand Landmarker (une main par image).

    cascade=False : un seul essai (seuil min_confidence), comme en V2.
    cascade=True  : en cas d'échec, essais successifs de CASCADE. Les points trouvés sur
                    une image modifiée sont ramenés aux coordonnées de l'image d'origine.
    cascade=None  : suit DETECTOR ("cascade" ou "simple").
    """

    def __init__(self, min_confidence: float = 0.3, min_side: int = 192, cascade: bool | None = None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.cascade = (DETECTOR == "cascade") if cascade is None else cascade
        confs = {min_confidence} | ({c for _, c, *_ in CASCADE} if self.cascade else set())
        self.landmarkers = {}
        for c in confs:
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(_model_file())),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=c,
                min_hand_presence_confidence=c,
            )
            self.landmarkers[c] = vision.HandLandmarker.create_from_options(opts)
        self.min_confidence = min_confidence
        self.min_side = min_side
        self.last_step = ""  # étape de la cascade qui a trouvé la main ("" si aucune)

    def _detect_once(self, img: Image.Image, conf: float):
        if min(img.size) < self.min_side:  # MediaPipe détecte mal les mains dans de très petites images
            scale = self.min_side / min(img.size)
            img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.BILINEAR)
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img)))
        res = self.landmarkers[conf].detect(mp_img)
        if not res.hand_landmarks:
            return None, ""
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
        hand = res.handedness[0][0].category_name if res.handedness else ""
        return lm, hand

    def __call__(self, img: Image.Image):
        """Renvoie (landmarks [21, 3] ou None, boîte (x0, y0, x1, y1) normalisée ou None, main 'Left'/'Right')."""
        img = img.convert("RGB")
        steps = CASCADE if self.cascade else [("original", self.min_confidence, None, 0.0, False)]
        self.last_step = ""
        for name, conf, g, margin, mirror in steps:
            im, w, h = img, *img.size
            if g is not None:
                im = _gamma(im, g)
            pad = int(margin * max(w, h))
            if pad:
                color = tuple(int(c) for c in np.asarray(im).reshape(-1, 3).mean(0))
                im = ImageOps.expand(im, border=pad, fill=color)
            if mirror:
                im = ImageOps.mirror(im)
            lm, hand = self._detect_once(im, conf)
            if lm is None:
                continue
            # Retour aux coordonnées (normalisées) de l'image d'origine.
            if mirror:
                lm[:, 0] = 1.0 - lm[:, 0]
                hand = {"Left": "Right", "Right": "Left"}.get(hand, hand)
            if pad:
                W, H = w + 2 * pad, h + 2 * pad
                lm[:, 0] = (lm[:, 0] * W - pad) / w
                lm[:, 1] = (lm[:, 1] * H - pad) / h
                lm[:, 2] = lm[:, 2] * W / w  # z est exprimé à l'échelle de la largeur de l'image
            box = (float(lm[:, 0].min()), float(lm[:, 1].min()), float(lm[:, 0].max()), float(lm[:, 1].max()))
            self.last_step = name
            return lm, box, hand
        return None, None, ""

    def close(self):
        for lmk in self.landmarkers.values():
            lmk.close()


# ---------------------------------------------------------------------------
# Normalisation des points : invariance à la position, à la taille et à la rotation dans le plan
# ---------------------------------------------------------------------------
def set_features(name: str) -> None:
    """Choisit les caractéristiques des points clés ("base" ou "enrichi") pour toute la suite du programme."""
    global FEATURES
    if name not in KP_FEATURES:
        raise ValueError(f"caractéristiques inconnues : {name} (choix : {tuple(KP_FEATURES)})")
    FEATURES = name


def _enriched(enriched: bool | None) -> bool:
    return (FEATURES == "enrichi") if enriched is None else enriched


def geometric_features_np(p: np.ndarray) -> np.ndarray:
    """29 descripteurs géométriques 3D sur les points normalisés [21, 3] (cosinus d'angles et distances)."""
    feats = []
    for a, b, c in FLEXION_TRIPLETS:
        v1, v2 = p[a] - p[b], p[c] - p[b]
        feats.append(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1.0, 1.0)))
    for i, j in SPREAD_RAYS:
        v1, v2 = p[i] - p[WRIST], p[j] - p[WRIST]
        feats.append(float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1.0, 1.0)))
    for i, j in FINGERTIP_PAIRS:
        feats.append(float(np.linalg.norm(p[i] - p[j])))
    return np.asarray(feats, dtype=np.float32)


def _geometric_features_torch(p: torch.Tensor) -> torch.Tensor:
    """Version PyTorch des 29 descripteurs, recalculés après augmentation des points."""
    def cos(a, b):
        return ((a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-6)).clamp(-1.0, 1.0)

    t = lambda idx: torch.tensor(idx, device=p.device)  # noqa: E731
    fa, fb, fc = (t([tr[k] for tr in FLEXION_TRIPLETS]) for k in range(3))
    flex = cos(p[fa] - p[fb], p[fc] - p[fb])
    si, sj = t([r[0] for r in SPREAD_RAYS]), t([r[1] for r in SPREAD_RAYS])
    spread = cos(p[si] - p[WRIST], p[sj] - p[WRIST])
    ti, tj = t([q[0] for q in FINGERTIP_PAIRS]), t([q[1] for q in FINGERTIP_PAIRS])
    dists = (p[ti] - p[tj]).norm(dim=-1)
    return torch.cat([flex, spread, dists], dim=0)


def normalize_landmarks(lm: np.ndarray, hand: str = "", rotate: bool = False,
                        enriched: bool | None = None) -> np.ndarray:
    """[21, 3] -> vecteur de 63 nombres ("base") ou 92 nombres ("enrichi").

    - centré sur le poignet : la position de la main dans l'image ne compte plus ;
    - divisé par la taille de la main (distance poignet - base du majeur) :
      la distance à la caméra et la taille de la main ne comptent plus ;
    - (option, désactivée) tourné pour que l'axe poignet -> majeur soit vertical.
      On ne le fait pas par défaut : en ASL, l'orientation de la main distingue
      certaines lettres (H horizontal / U vertical, P et Q pointés vers le bas).
    - "enrichi" seulement : une main gauche est ramenée à une main droite (symétrie en x),
      puis on ajoute les 29 descripteurs géométriques.
    enriched=None : suit FEATURES (voir set_features).
    """
    enriched = _enriched(enriched)
    p = lm.astype(np.float32).copy()
    p -= p[WRIST]
    scale = np.linalg.norm(p[MIDDLE_MCP, :2]) + 1e-6
    p /= scale
    if enriched and str(hand).strip().lower() == "left":
        p[:, 0] = -p[:, 0]
    if rotate:
        vx, vy = p[MIDDLE_MCP, 0], p[MIDDLE_MCP, 1]
        ang = np.arctan2(vx, -vy)  # angle par rapport à la verticale (vers le haut)
        c, s = np.cos(-ang), np.sin(-ang)
        x, y = p[:, 0].copy(), p[:, 1].copy()
        p[:, 0], p[:, 1] = c * x - s * y, s * x + c * y
    coords = p.reshape(-1)
    if not enriched:
        return coords
    return np.concatenate([coords, geometric_features_np(p)], axis=0)


def augment_features(x: torch.Tensor) -> torch.Tensor:
    """Augmentation pour les points : petite rotation, changement d'échelle, bruit.

    En mode "enrichi" (92 nombres), les descripteurs géométriques sont recalculés sur les points augmentés.
    """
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


# ---------------------------------------------------------------------------
# Extraction et cache
# ---------------------------------------------------------------------------
def cache_path(base: str) -> Path:
    """Cache des détections d'une base ; un fichier par détecteur (l'ancien cache V2 = détecteur simple)."""
    return KP_ROOT / (f"{base}.npz" if DETECTOR == "simple" else f"{base}__{DETECTOR}.npz")


def extract(base: str, max_per_class: int | None = None, std_root: Path = STD_ROOT, overwrite: bool = False):
    """Détecte la main dans les images d'une base et enregistre le résultat.

    Les images déjà traitées (cache existant) ne sont pas recalculées : on peut
    relancer après une coupure, ou étendre le cache à plus d'images.
    """
    from .data import load_base

    samples = load_base(base, std_root, max_per_class)
    out = cache_path(base)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {} if overwrite or not out.exists() else load_cache(base, raw=True)
    todo = [s for s in samples if s.key not in done]
    print(f"[{base}] {len(samples)} images, {len(todo)} à traiter (détecteur {DETECTOR}, cache {out.name})")
    if todo:
        det = HandDetector()
        t0 = time.time()
        for i, s in enumerate(todo, 1):
            lm, box, hand = det(Image.open(s.path))
            done[s.key] = (lm, box, hand, det.last_step)
            if i % 500 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(todo)}  ({rate:.0f} images/s, reste ~{(len(todo) - i) / rate / 60:.0f} min)")
                _save(out, done)
        det.close()
    n_ok = sum(1 for v in done.values() if v[0] is not None)
    print(f"[{base}] main détectée dans {n_ok}/{len(done)} images ({100 * n_ok / max(1, len(done)):.1f} %)")
    steps = Counter(v[3] for v in done.values() if v[0] is not None)
    if DETECTOR == "cascade" and steps:
        print("  trouvée à l'étape : " + ", ".join(f"{k} {v}" for k, v in steps.most_common()))
    return out


def _save(path: Path, done: dict):
    keys = sorted(done)
    lms = np.full((len(keys), 21, 3), np.nan, dtype=np.float32)
    boxes = np.full((len(keys), 4), np.nan, dtype=np.float32)
    hands, steps = [], []
    for i, k in enumerate(keys):
        lm, box, hand, step = done[k]
        if lm is not None:
            lms[i], boxes[i] = lm, box
        hands.append(hand)
        steps.append(step)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, keys=np.array(keys), landmarks=lms, boxes=boxes, hands=np.array(hands),
                        steps=np.array(steps))
    tmp.replace(path)


def load_cache(base: str, raw: bool = False, enriched: bool | None = None):
    """raw=True : {clé: (landmarks|None, boîte|None, main, étape)} ; sinon (features, boîtes) des images détectées.

    enriched : caractéristiques "enrichi" (92) ou "base" (63) ; None suit FEATURES.
    """
    path = cache_path(base)
    if not path.exists():
        raise FileNotFoundError(f"Pas de points clés pour {base}. Lancez : python -m asl.keypoints extract {base}")
    z = np.load(path, allow_pickle=False)
    hands = z["hands"] if "hands" in z.files else [""] * len(z["keys"])  # anciens caches : pas de main
    if raw:
        out = {}
        steps = z["steps"] if "steps" in z.files else [""] * len(z["keys"])  # anciens caches : pas d'étape
        for k, lm, box, hand, step in zip(z["keys"], z["landmarks"], z["boxes"], hands, steps):
            ok = not np.isnan(lm).any()
            out[str(k)] = (lm if ok else None, tuple(box) if ok else None, str(hand), str(step))
        return out
    feats, boxes = {}, {}
    for k, lm, box, hand in zip(z["keys"], z["landmarks"], z["boxes"], hands):
        if not np.isnan(lm).any():
            feats[str(k)] = normalize_landmarks(lm, hand=str(hand), enriched=enriched)
            boxes[str(k)] = tuple(float(v) for v in box)
    return feats, boxes


def set_detector(name: str) -> None:
    """Choisit le détecteur (et donc le fichier de cache) pour toute la suite du programme."""
    global DETECTOR
    if name not in DETECTORS:
        raise ValueError(f"détecteur inconnu : {name} (choix : {DETECTORS})")
    DETECTOR = name


def load_many(bases, enriched: bool | None = None):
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
    for p in (e, s):
        p.add_argument("--detector", choices=DETECTORS, default=None,
                       help="cascade (défaut) ou simple (un seul essai, comme en V2)")
    args = a.parse_args(argv)
    if args.detector:
        set_detector(args.detector)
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
