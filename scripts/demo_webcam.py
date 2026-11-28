"""Démonstration en temps réel avec la webcam (à lancer sur votre ordinateur, pas sur Colab).

    pip install opencv-python mediapipe torch torchvision
    python scripts/demo_webcam.py --run runs/r18_block

Récupérez d'abord le dossier de l'expérience (runs/<nom>/, avec model.pt) depuis
Colab ou votre Drive. Faites un signe face à la caméra ; la lettre prédite et sa
confiance s'affichent. Touche q pour quitter.

Le mode d'entrée du modèle est respecté : image entière, image recadrée sur la
main, ou points clés (dans ces deux derniers cas, MediaPipe détecte la main à
chaque image).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl.data import _square_box, build_transforms  # noqa: E402
from asl.engine import get_device  # noqa: E402
from asl.evaluate import load_run  # noqa: E402
from asl.letters import STATIC_LETTERS  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--mirror", action="store_true", help="afficher l'image en miroir")
    args = a.parse_args()

    device = get_device()
    model, cfg = load_run(args.run, device)
    _, tf = build_transforms(cfg.img_size, "none")
    detector = None
    if cfg.input in ("crop", "keypoints"):
        from asl.keypoints import HandDetector, normalize_landmarks
        detector = HandDetector()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Webcam introuvable")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        text, color = "main non détectée", (0, 0, 255)
        x = None
        if cfg.input == "image":
            x = tf(img).unsqueeze(0)
        else:
            lm, box, _ = detector(img)
            if lm is not None:
                x0, y0, x1, y1 = _square_box(box, *img.size)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0), 2)
                if cfg.input == "crop":
                    x = tf(img.crop((x0, y0, x1, y1))).unsqueeze(0)
                else:
                    x = torch.as_tensor(normalize_landmarks(lm)).unsqueeze(0)
        if x is not None:
            with torch.no_grad():
                prob = model(x.to(device)).softmax(1)[0].cpu().numpy()
            k = int(np.argmax(prob))
            text, color = f"{STATIC_LETTERS[k]}  ({prob[k]:.0%})", (0, 200, 0)
        cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.imshow("ASL - q pour quitter", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
