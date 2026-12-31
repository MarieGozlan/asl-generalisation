"""Crée de fausses bases, dans le format brut de chaque base réelle, pour tester le code sans les données.

    python tests/make_fake_bases.py /tmp/fake_raw
    python tests/make_fake_bases.py points /tmp/data/std /tmp/data/keypoints   # faux points clés

Chaque « lettre » est un rectangle clair dont la position dépend de la lettre ;
chaque base a son propre fond et sa propre taille d'image, pour simuler un
changement de base. Écrit aussi de faux points clés (MediaPipe n'est pas
utilisé dans les tests).
"""

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ALL = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def draw(letter, size, bg, rng):
    k = ALL.index(letter)
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    cx = int(size * (0.2 + 0.6 * ((k * 7) % 26) / 25)) + rng.randint(-size // 30, size // 30)
    cy = int(size * (0.2 + 0.6 * ((k * 11) % 26) / 25)) + rng.randint(-size // 30, size // 30)
    r = size // 8
    d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(220, 180, 150))
    a = np.asarray(img, dtype=np.int16) + np.random.default_rng(rng.randint(0, 10**6)).integers(-15, 15, (size, size, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def main(root):
    root = Path(root)
    rng = random.Random(0)
    # ASL Alphabet : dossiers emboîtés + classes en trop + un dossier de test à ignorer
    base = root / "asl_alphabet" / "asl_alphabet_train" / "asl_alphabet_train"
    for c in ALL + ["del", "nothing", "space"]:
        (base / c).mkdir(parents=True, exist_ok=True)
        for i in range(1, 41):
            (draw(c, 64, (30, 30, 30), rng) if c in ALL else Image.new("RGB", (64, 64))).save(base / c / f"{c}{i}.jpg")
    t = root / "asl_alphabet" / "asl_alphabet_test" / "asl_alphabet_test"
    t.mkdir(parents=True, exist_ok=True)
    draw("A", 64, (30, 30, 30), rng).save(t / "A_test.jpg")

    # ASL Alphabet Test : un dossier par classe
    for c in ALL:
        d = root / "asl_alphabet_test" / "asl-alphabet-test" / c
        d.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            draw(c, 64, (60, 50, 40), rng).save(d / f"{c}_{i}.jpg")

    # Sign Language MNIST : CSV, label 0-25 (pas de J=9 ni Z=25), pixels 28x28
    d = root / "sign_mnist"
    d.mkdir(parents=True, exist_ok=True)
    for name, n in [("sign_mnist_train", 15), ("sign_mnist_test", 5)]:
        with open(d / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label"] + [f"pixel{i}" for i in range(1, 785)])
            for k, c in enumerate(ALL):
                if c in "JZ":
                    continue
                for _ in range(n):
                    px = np.asarray(draw(c, 28, (20, 20, 20), rng).convert("L")).reshape(-1)
                    w.writerow([k] + px.tolist())

    # IEEE Static Hand Gesture ASL : lettre_personne-numéro.png, 8 personnes, + vidéos à ignorer
    d = root / "ieee_static" / "Dataset ASL Hand Gestures"
    d.mkdir(parents=True, exist_ok=True)
    (root / "ieee_static" / "Original videos").mkdir(parents=True, exist_ok=True)
    draw("A", 80, (0, 0, 0), rng).save(root / "ieee_static" / "Original videos" / "a_1-1.png")
    for c in ALL:
        if c in "JZ":
            continue
        for p in range(1, 9):
            bg = (40 + 10 * p, 70, 90)
            for i in range(1, 4):
                draw(c, 80, bg, rng).save(d / f"{c.lower()}_{p}-{i}.png")

    # Massey : handN_<lettre>_..._cropped.png, 5 personnes, chiffres à ignorer
    d = root / "massey" / "Massey"
    d.mkdir(parents=True, exist_ok=True)
    for c in ALL + ["0", "1"]:
        for p in range(1, 6):
            img = draw(c if c in ALL else "A", 72, (0, 0, 0), rng)
            for v in ("bot", "top"):
                img.save(d / f"hand{p}_{c.lower()}_{v}_seg_1_cropped.png")

    # ASL-HG : un dossier par classe (lettres et chiffres) + version traitée à ignorer
    for sub in ("ASL_Raw_Images", "ASL_MediaPipe_Images"):
        for c in ALL + ["0", "5"]:
            d = root / "asl_hg" / sub / c
            d.mkdir(parents=True, exist_ok=True)
            for i in range(5):
                draw(c if c in ALL else "B", 96, (90, 100, 110), rng).save(d / f"{c}_{i}.jpg")

    # Synthetic ASL Alphabet : une partie entraînement et une partie test, avec une classe vide à ignorer
    for sub, n in [("Train_Alphabet", 20), ("Test_Alphabet", 4)]:
        for c in ALL + ["Blank"]:
            d = root / "synthetic_asl" / sub / c
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                draw(c if c in ALL else "A", 80, (rng.randint(0, 120), 80, 60), rng).save(d / f"{c}_{i}.png")

    # ASL Letters (Roboflow) : trois parties, chacune avec ses annotations COCO (boîte autour de la main)
    for sub, n in [("train", 3), ("valid", 3), ("test", 1)]:
        d = root / "asl_letters" / sub
        d.mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        for k, c in enumerate(ALL):
            for i in range(n):
                draw(c, 90, (100, 90, 80), rng).save(d / f"{c}{i}.jpg")
                images.append(dict(id=len(images), file_name=f"{c}{i}.jpg", width=90, height=90))
                annotations.append(dict(id=len(annotations), image_id=len(images) - 1, category_id=k + 1,
                                        bbox=[8, 8, 74, 74]))
        categories = [dict(id=0, name="Letters")] + [dict(id=k + 1, name=c) for k, c in enumerate(ALL)]
        (d / "_annotations.coco.json").write_text(
            json.dumps(dict(images=images, annotations=annotations, categories=categories)), encoding="utf-8")
    print(f"Fausses bases brutes dans {root}")


def fake_keypoints(std_root, kp_root):
    """Écrit de faux caches de points clés (1 image sur 10 sans main détectée)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from asl.data import load_base
    from asl.keypoints import _save, cache_path
    from asl.letters import STATIC_LETTERS

    kp_root = Path(kp_root)
    kp_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for base in sorted(p.name for p in Path(std_root).iterdir() if p.is_dir()):
        done = {}
        for i, s in enumerate(load_base(base, std_root)):
            if i % 10 == 9:
                done[s.key] = (None, None, "", "")
                continue
            k = s.label
            lm = rng.normal(0, 0.01, (21, 3)).astype(np.float32)
            lm[:, 0] += 0.5 + 0.02 * np.arange(21) * np.cos(k)
            lm[:, 1] += 0.5 + 0.02 * np.arange(21) * np.sin(k)
            lm[9, :2] = lm[0, :2] + [0.1, -0.1]
            box = (float(lm[:, 0].min()), float(lm[:, 1].min()), float(lm[:, 0].max()), float(lm[:, 1].max()))
            done[s.key] = (lm, box, "Right", "original")
        _save(kp_root / cache_path(base).name, done)
        print(f"faux points clés : {base} ({len(done)})")
    assert STATIC_LETTERS


if __name__ == "__main__":
    if sys.argv[1] == "points":
        fake_keypoints(*sys.argv[2:4])
    else:
        main(sys.argv[1])
