"""Évaluer un modèle déjà entraîné sur d'autres bases (par exemple, plus tard, vos propres photos).

    python -m asl.evaluate --run runs/r18_block --bases mes_photos
    python -m asl.evaluate --run runs/r18_block --bases asl_hg --corruptions flou sombre

Les résultats sont ajoutés à runs/<nom>/results.json (protocole « autre_base »).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .bases import BASES, STD_ROOT
from .data import load_base
from .engine import get_device
from .letters import NUM_CLASSES
from .models import build_model
from .run import Inputs, Logger, evaluate_set, run_corruptions


def load_run(run_dir: Path, device):
    ckpt = torch.load(run_dir / "model.pt", map_location=device)
    cfg_dict = dict(ckpt["config"])
    # Clés absentes des runs antérieurs à certaines options : valeurs de l'époque.
    for _k, _v in {"pad_to_square": False, "hflip": False, "precision": "auto",
                   "corruption_max_images": 1200, "workers": 2, "batch_size": 64,
                   "img_size": 224, "dropout": 0.2,
                   "mlp_hidden": 256, "mlp_layers": 2, "mlp_batchnorm": True}.items():
        cfg_dict.setdefault(_k, _v)
    cfg = argparse.Namespace(**cfg_dict)
    # MLP sur points clés : 63 (base) ou 92 (enrichi) entrées, lu dans le checkpoint si la config ne le dit pas.
    in_feat = 63
    if cfg.input == "keypoints" and "net.0.weight" in ckpt["state_dict"]:
        in_feat = int(ckpt["state_dict"]["net.0.weight"].shape[1])
    if not hasattr(cfg, "kp_features"):
        cfg.kp_features = "enrichi" if in_feat == 92 else "base"
    model = build_model(cfg.input, cfg.arch, NUM_CLASSES, pretrained=False, dropout=cfg.dropout,
                        freeze=False, in_features=in_feat, mlp_hidden=cfg.mlp_hidden,
                        mlp_layers=cfg.mlp_layers, mlp_batchnorm=cfg.mlp_batchnorm).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--bases", nargs="+", required=True)
    a.add_argument("--max-per-class", type=int, default=None)
    a.add_argument("--corruptions", nargs="*", default=["none"])
    a.add_argument("--severities", nargs="*", type=int, default=[1, 3, 5])
    a.add_argument("--corruption-max-images", type=int, default=None,
                   help="nombre d'images dégradées par base (défaut : celui du run)")
    a.add_argument("--std-root", type=Path, default=STD_ROOT)
    args = a.parse_args(argv)

    device = get_device()
    model, cfg = load_run(args.run, device)
    if cfg.input != "image":  # les runs antérieurs à l'option --detector utilisaient le détecteur simple
        from .keypoints import set_detector, set_features
        set_detector(getattr(cfg, "detector", "simple"))
        set_features(cfg.kp_features)
    cfg.std_root = args.std_root
    cfg.corruptions, cfg.severities = args.corruptions, args.severities
    if args.corruption_max_images:
        cfg.corruption_max_images = args.corruption_max_images
    log = Logger(args.run / "log.txt")
    inputs = Inputs(cfg, args.bases)
    results_path = args.run / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    for b in args.bases:
        samples = load_base(b, args.std_root, args.max_per_class, cfg.input == "keypoints")
        # Les bases de validation (choix du poids de l'hybride) ne comptent pas parmi les bases de test.
        protocol = "validation" if BASES.get(b, {}).get("default_split") == "val" else "autre_base"
        m = evaluate_set(model, inputs, samples, f"{b}/toute_la_base", args.run, device, cfg,
                         extra=dict(base=b, protocol=protocol, corruption=None, severity=0))
        log(f"{protocol.replace('_', ' ').upper()} {b} : accuracy {m['accuracy_all']:.4f}, F1 macro {m['f1_macro']:.4f}")
        results["evals"] = [e for e in results["evals"] if e["set"] != m["set"]] + [m]
        if args.corruptions != ["none"]:
            results["evals"] += run_corruptions(model, inputs, samples, b, args.run, device, cfg, log)
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
