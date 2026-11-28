"""Dégradations artificielles pour tester la robustesse (sur le modèle d'ImageNet-C,
Hendrycks & Dietterich, 2019).

Chaque dégradation a 5 niveaux de sévérité (1 = léger, 5 = très fort). Elle est
appliquée aux images de test, jamais vues à l'entraînement. Le tirage aléatoire
(position d'un recadrage, bruit...) dépend de l'image et de la sévérité : deux
modèles sont donc évalués sur exactement les mêmes images dégradées.

Les intensités sont exprimées relativement à la taille de l'image, pour que
« flou niveau 3 » ait le même effet visuel sur une image 200x200 que sur une 400x400.
"""

from __future__ import annotations

import io
from functools import partial

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _side(img):
    return min(img.size)


def gaussian_blur(img, sev, rng):
    radius = [0.6, 1.2, 2.0, 3.0, 4.5][sev - 1] * _side(img) / 200
    return img.filter(ImageFilter.GaussianBlur(radius))


def motion_blur(img, sev, rng):
    """Flou de bougé : moyenne de copies décalées le long d'une direction aléatoire."""
    length = [3, 6, 10, 15, 22][sev - 1] * _side(img) / 200
    angle = rng.uniform(0, np.pi)
    a = np.asarray(img, dtype=np.float32)
    steps = max(2, int(round(length)))
    acc = np.zeros_like(a)
    for t in np.linspace(-length / 2, length / 2, steps):
        dx, dy = int(round(t * np.cos(angle))), int(round(t * np.sin(angle)))
        acc += np.roll(np.roll(a, dy, axis=0), dx, axis=1)
    return Image.fromarray(np.clip(acc / steps, 0, 255).astype(np.uint8))


def dark(img, sev, rng):
    """Photo sous-exposée : luminosité réduite, puis un peu de bruit de capteur."""
    factor = [0.6, 0.45, 0.32, 0.22, 0.14][sev - 1]
    out = ImageEnhance.Brightness(img).enhance(factor)
    a = np.asarray(out, dtype=np.float32)
    a += rng.normal(0, 2 + 2 * sev, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def gaussian_noise(img, sev, rng):
    sigma = [0.04, 0.07, 0.11, 0.16, 0.23][sev - 1] * 255
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, sigma, (img.size[1], img.size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def crop(img, sev, rng):
    """Main en partie coupée : on ne garde qu'une partie de l'image, à une position aléatoire."""
    keep = [0.9, 0.8, 0.7, 0.6, 0.5][sev - 1]
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR)


def occlusion(img, sev, rng):
    """Un carré gris masque une partie de l'image (objet devant la main)."""
    area = [0.05, 0.10, 0.18, 0.27, 0.38][sev - 1]
    w, h = img.size
    side = int(np.sqrt(area * w * h))
    x0, y0 = int(rng.integers(0, max(1, w - side))), int(rng.integers(0, max(1, h - side)))
    out = img.copy()
    out.paste((128, 128, 128), (x0, y0, x0 + side, y0 + side))
    return out


def low_resolution(img, sev, rng):
    target = [64, 48, 32, 24, 16][sev - 1]
    w, h = img.size
    small = img.resize((max(1, w * target // max(w, h)), max(1, h * target // max(w, h))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def jpeg(img, sev, rng):
    quality = [30, 18, 12, 8, 5][sev - 1]
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


CORRUPTIONS = {
    "flou": gaussian_blur,
    "flou_bouge": motion_blur,
    "sombre": dark,
    "bruit": gaussian_noise,
    "recadrage": crop,
    "occultation": occlusion,
    "basse_resolution": low_resolution,
    "jpeg": jpeg,
}
SEVERITIES = [1, 2, 3, 4, 5]


def make(name: str, severity: int):
    """Renvoie une fonction (image, rng) -> image dégradée."""
    if name not in CORRUPTIONS:
        raise ValueError(f"dégradation inconnue : {name} (choix : {list(CORRUPTIONS)})")
    if severity not in SEVERITIES:
        raise ValueError("la sévérité va de 1 à 5")
    return partial(_apply, CORRUPTIONS[name], severity)  # partial plutôt que lambda : transmissible aux workers


def _apply(fn, severity, img, rng):
    return fn(img, severity, rng)


def gallery(img: Image.Image, path, names=None, severities=(1, 3, 5), seed=0):
    """Figure montrant une image et ses versions dégradées (pour le rapport)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = names or list(CORRUPTIONS)
    fig, axes = plt.subplots(len(names), len(severities) + 1, figsize=(2 * (len(severities) + 1), 2 * len(names)))
    for r, n in enumerate(names):
        axes[r, 0].imshow(img); axes[r, 0].set_ylabel(n, fontsize=9)
        axes[r, 0].set_title("originale" if r == 0 else "", fontsize=9)
        for c, s in enumerate(severities, start=1):
            axes[r, c].imshow(make(n, s)(img, np.random.default_rng(seed)))
            if r == 0:
                axes[r, c].set_title(f"niveau {s}", fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
