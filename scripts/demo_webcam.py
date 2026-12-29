"""Démonstration en temps réel avec la webcam (à lancer en local, pas sur Colab).

Exemples :
    # Modèle simple (CNN, DINOv2 ou Keypoints) avec lissage temporel sur 7 frames
    python scripts/demo_webcam.py --run runs/v3_convnext_tiny --mirror --smooth 7

    # Architecture hybride V3 (ConvNeXt + Keypoints 92D avec fallback automatique)
    python scripts/demo_webcam.py --run runs/v3_convnext_tiny --kp-run runs/v3_keypoints_angles --alpha 0.35 --mirror --smooth 7
"""

import argparse
from collections import deque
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
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", type=Path, required=True, help="dossier du modèle principal (image, crop ou keypoints)")
    a.add_argument("--kp-run", type=Path, default=None, help="optionnel : modèle keypoints pour fusion tardive (hybride)")
    a.add_argument("--alpha", type=float, default=0.35, help="poids des keypoints dans la fusion hybride (défaut : 0.35)")
    a.add_argument("--smooth", type=int, default=7, help="fenêtre de lissage temporel en frames (1 = désactivé)")
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--mirror", action="store_true", help="afficher l'image en miroir")
    args = a.parse_args()

    device = get_device()
    model, cfg = load_run(args.run, device)
    _, tf = build_transforms(cfg.img_size, "none", pad_to_square=getattr(cfg, "pad_to_square", True))

    kp_model, kp_enriched = None, True
    if args.kp_run is not None:
        kp_model, _ = load_run(args.kp_run, device)
        kp_enriched = getattr(kp_model, "in_dim", 92) >= 92

    detector = None
    normalize_landmarks = None
    if cfg.input in ("crop", "keypoints") or kp_model is not None:
        from asl.keypoints import HandDetector, normalize_landmarks as _norm_lm
        detector = HandDetector()
        normalize_landmarks = _norm_lm

    prob_window = deque(maxlen=max(1, args.smooth))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Webcam introuvable")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            text, color = "main non detectee", (0, 0, 255)

            lm, box, hand = (None, None, "")
            if detector is not None:
                lm, box, hand = detector(img)
                if box is not None:
                    x0, y0, x1, y1 = _square_box(box, *img.size)
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0), 2)

            prob = None
            mode_tag = ""
            if cfg.input == "image":
                x_img = tf(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    prob = model(x_img).softmax(1)[0].cpu().numpy()
                if kp_model is not None and lm is not None:
                    feats = normalize_landmarks(lm, hand=hand, enriched=kp_enriched)
                    x_kp = torch.as_tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        p_kp = kp_model(x_kp).softmax(1)[0].cpu().numpy()
                    prob = (1.0 - args.alpha) * prob + args.alpha * p_kp
                    mode_tag = " [Hybride]"
                elif kp_model is not None:
                    mode_tag = " [Fallback CNN]"
            elif lm is not None:
                if cfg.input == "crop":
                    x0, y0, x1, y1 = _square_box(box, *img.size)
                    x = tf(img.crop((x0, y0, x1, y1))).unsqueeze(0).to(device)
                else:
                    enriched_main = getattr(model, "in_dim", 92) >= 92
                    x = torch.as_tensor(
                        normalize_landmarks(lm, hand=hand, enriched=enriched_main), dtype=torch.float32
                    ).unsqueeze(0).to(device)
                with torch.no_grad():
                    prob = model(x).softmax(1)[0].cpu().numpy()

            if prob is not None:
                prob_window.append(prob)
                avg_prob = np.mean(prob_window, axis=0)
                k = int(np.argmax(avg_prob))
                text = f"{STATIC_LETTERS[k]}  ({avg_prob[k]:.0%}){mode_tag}"
                color = (0, 200, 0)
            else:
                prob_window.clear()

            cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            cv2.imshow("ASL V3 - q pour quitter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if detector is not None:
            detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
