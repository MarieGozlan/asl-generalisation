"""Lancer une expérience complète : entraînement puis toutes les évaluations.

Une expérience =
  1. une ou plusieurs bases d'entraînement, chacune découpée en train / validation / test ;
  2. un fine-tuning (ou l'entraînement du réseau sur points clés) ;
  3. des évaluations, enregistrées dans runs/<nom>/results.json :
     - sur le test de chaque base d'entraînement   -> protocole « même base » ;
     - sur ce test dégradé (flou, sombre, ...)      -> robustesse ;
     - sur des bases jamais vues                    -> protocole « autre base ».

Exemples :
    # étape 1 : baseline + robustesse
    python -m asl.run --name r18_block --train asl_alphabet --split block --corruptions all

    # étape 2 : entraîner sur une base, tester sur les autres
    python -m asl.run --name r18_cross --train asl_alphabet --eval sign_mnist massey ieee_static asl_hg

    # étape 2 : découpage par personne, une personne en test à tour de rôle
    python -m asl.run --name r18_loso --train ieee_static --split subject --loso

    # étape 3 : points clés au lieu de l'image
    python -m asl.run --name kp_cross --input keypoints --train asl_alphabet --eval massey ieee_static
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from . import corruptions as C
from .bases import STD_ROOT
from .data import ImageDataset, KeypointDataset, build_transforms, describe, load_base, persons_of, split, stable_seed
from .engine import get_device, predict, set_seed, train
from .letters import NUM_CLASSES
from .metrics import compute_metrics, plot_confusion, plot_curves, save_predictions
from .models import build_model, count_params

DEFAULT_EPOCHS = {"image": 5, "crop": 5, "keypoints": 80}
DEFAULT_LR = {"image": 1e-3, "crop": 1e-3, "keypoints": 3e-3}
DEFAULT_BATCH = {"image": 64, "crop": 64, "keypoints": 256}


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def gather(args, log):
    """Charge les bases et fait les découpages. Renvoie train, val, {base: test}, {base: images}."""
    train, val, tests = [], [], {}
    for b in args.train:
        samples = load_base(b, args.std_root, args.max_per_class)
        tr, va, te = split(samples, args.split, seed=args.seed,
                           test_persons=args.test_persons, val_persons=args.val_persons)
        log(f"[{b}] train : {describe(tr)}")
        log(f"[{b}] val   : {describe(va)}")
        log(f"[{b}] test  : {describe(te)}")
        if args.split == "subject":
            log(f"[{b}] personnes en test : {sorted({s.person for s in te})}, "
                f"en validation : {sorted({s.person for s in va})}")
        train += tr
        val += va
        tests[b] = te
    others = {}
    for b in args.eval or []:
        if b in args.train:
            log(f"[{b}] ignorée en évaluation « autre base » : elle sert déjà à l'entraînement.")
            continue
        others[b] = load_base(b, args.std_root, args.eval_max_per_class)
        log(f"[{b}] évaluation : {describe(others[b])}")
    return train, val, tests, others


def regular_subset(samples, n):
    if not n or len(samples) <= n:
        return samples
    return sorted(samples, key=lambda s: stable_seed(s.key, "subset"))[:n]


class Inputs:
    """Construit les jeux de données selon le mode d'entrée (image / crop / keypoints)."""

    def __init__(self, args, bases):
        self.mode = args.input
        self.tf_train, self.tf_eval = build_transforms(args.img_size, args.augment)
        self.feats, self.boxes = {}, {}
        self.detector = None
        self.known = None
        if self.mode in ("crop", "keypoints"):
            from .keypoints import load_cache, load_many
            self.feats, self.boxes = load_many(bases)
            self.known = set()
            for b in bases:
                self.known |= set(load_cache(b, raw=True))

    def check(self, samples):
        """Vérifie que la détection de la main a été faite pour toutes ces images."""
        if self.known is None:
            return
        absent = [s for s in samples if s.key not in self.known]
        if absent:
            bases = sorted({s.base for s in absent})
            raise SystemExit(f"{len(absent)} images sans détection calculée (bases {bases}). Lancez "
                             f"`python -m asl.keypoints extract {' '.join(bases)} --max-per-class N` avec le même N "
                             f"que --max-per-class / --eval-max-per-class.")

    def train_set(self, samples, augment: bool):
        self.check(samples)
        if self.mode == "keypoints":
            return KeypointDataset(samples, self.feats, augment=augment)
        boxes = self.boxes if self.mode == "crop" else None
        return ImageDataset(samples, self.tf_train if augment else self.tf_eval, boxes=boxes)

    def eval_set(self, samples, corruption=None, tag=""):
        """Renvoie (dataset, clés des images, nb non classables, taux de détection de la main)."""
        if self.mode == "image":
            ds = ImageDataset(samples, self.tf_eval, corruption=corruption, corruption_tag=tag)
            return ds, [s.key for s in samples], 0, None
        if corruption is None:
            self.check(samples)
            feats, boxes = self.feats, self.boxes
        else:  # image dégradée : il faut refaire la détection de la main sur l'image dégradée
            feats, boxes = self._detect(samples, corruption, tag)
        rate = sum(s.key in feats for s in samples) / max(1, len(samples))
        if self.mode == "crop":  # sans main détectée, on garde l'image entière
            ds = ImageDataset(samples, self.tf_eval, boxes=boxes, corruption=corruption, corruption_tag=tag)
            return ds, [s.key for s in samples], 0, rate
        ds = KeypointDataset(samples, feats)
        return ds, ds.keys, ds.n_missing, rate

    def _detect(self, samples, corruption, tag):
        from .keypoints import HandDetector, normalize_landmarks
        if self.detector is None:
            self.detector = HandDetector()
        feats, boxes = {}, {}
        for s in samples:
            img = corruption(Image.open(s.path).convert("RGB"), np.random.default_rng(stable_seed(s.key, tag)))
            lm, box, _ = self.detector(img)
            if lm is not None:
                feats[s.key] = normalize_landmarks(lm)
                boxes[s.key] = box
        return feats, boxes


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate_set(model, inputs, samples, name, out, device, args, corruption=None, tag="", figures=True,
                 extra=None):
    ds, keys, n_missing, rate = inputs.eval_set(samples, corruption, tag)
    dl = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False,
                    num_workers=0 if (inputs.mode == "keypoints" or corruption is not None and inputs.mode != "image")
                    else args.workers)
    y, p, conf, loss = predict(model, dl, device)
    m = compute_metrics(y, p, n_missing)
    m.update(set=name, loss=loss, detection_rate=rate, **(extra or {}))
    safe = name.replace("/", "__")
    (out / "predictions").mkdir(exist_ok=True)
    save_predictions(out / "predictions" / f"{safe}.csv", keys, y, p, conf)
    if figures and len(y):
        (out / "figures").mkdir(exist_ok=True)
        plot_confusion(y, p, out / "figures" / f"confusion__{safe}.png", title=f"{args.name} — {name}")
    if not figures:
        m.pop("per_class", None)
    return m


def run_corruptions(model, inputs, test, base, out, device, args, log):
    names = list(C.CORRUPTIONS) if args.corruptions == ["all"] else args.corruptions
    subset = regular_subset(test, args.corruption_max_images)
    log(f"Robustesse : {len(names)} dégradations x niveaux {args.severities} sur {len(subset)} images de test")
    res = [evaluate_set(model, inputs, subset, f"{base}/test_sous_ensemble", out, device, args, figures=False,
                        extra=dict(base=base, protocol="robustesse", corruption="aucune", severity=0))]
    for n in names:
        for sev in args.severities:
            t0 = time.time()
            m = evaluate_set(model, inputs, subset, f"{base}/test+{n}{sev}", out, device, args,
                             corruption=C.make(n, sev), tag=f"{n}{sev}", figures=False,
                             extra=dict(base=base, protocol="robustesse", corruption=n, severity=sev))
            log(f"  {n:16s} niveau {sev} : accuracy {m['accuracy_all']:.4f}  ({time.time() - t0:.0f} s)")
            res.append(m)
    return res


# ---------------------------------------------------------------------------
# Une expérience
# ---------------------------------------------------------------------------
def run_once(args, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    set_seed(args.seed)
    device = get_device()
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    log(f"=== {args.name} ({out}) — device {device} ===")

    train_s, val_s, tests, others = gather(args, log)
    inputs = Inputs(args, list(args.train) + list(others))
    inputs.check(train_s + val_s + [s for t in tests.values() for s in t] + [s for o in others.values() for s in o])
    if args.input != "image":
        from .keypoints import detection_rate
        log(f"Main détectée : train {detection_rate(train_s, inputs.feats):.1%}, "
            f"val {detection_rate(val_s, inputs.feats):.1%}")

    kw = dict(batch_size=args.batch_size, num_workers=0 if args.input == "keypoints" else args.workers,
              pin_memory=device.type == "cuda")
    ds_tr = inputs.train_set(train_s, augment=args.augment != "none")
    dl_tr = DataLoader(ds_tr, shuffle=True, drop_last=len(ds_tr) > 2 * args.batch_size, **kw)
    dl_va = DataLoader(inputs.train_set(val_s, augment=False), shuffle=False, **kw)

    model = build_model(args.input, args.arch, NUM_CLASSES, pretrained=not args.no_pretrained,
                        dropout=args.dropout, freeze=args.freeze).to(device)
    log(f"Modèle : {args.input} / {args.arch if args.input != 'keypoints' else 'MLP'}, "
        f"{count_params(model) / 1e6:.2f} M paramètres ({count_params(model, True) / 1e6:.2f} M entraînés)")

    t0 = time.time()
    history, best_epoch, best_val = train(model, dl_tr, dl_va, device, epochs=args.epochs, lr=args.lr,
                                          weight_decay=args.weight_decay, label_smoothing=args.label_smoothing,
                                          patience=args.patience, log=log)
    train_time = time.time() - t0
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    (out / "figures").mkdir(exist_ok=True)
    plot_curves(history, out / "figures" / "courbes.png", title=args.name)
    if args.save_model:
        torch.save({"state_dict": model.state_dict(), "config": cfg}, out / "model.pt")

    evals = []
    protocol = {"random": "meme_base_aleatoire", "block": "meme_base_blocs",
                "subject": "meme_base_nouvelles_personnes"}[args.split]
    for b, te in tests.items():
        m = evaluate_set(model, inputs, te, f"{b}/test", out, device, args,
                         extra=dict(base=b, protocol=protocol, corruption=None, severity=0))
        log(f"TEST {b} ({protocol}) : accuracy {m['accuracy_all']:.4f}, F1 macro {m['f1_macro']:.4f}"
            + (f", main détectée {m['detection_rate']:.1%}" if m["detection_rate"] is not None else ""))
        evals.append(m)
    for b, samples in others.items():
        m = evaluate_set(model, inputs, samples, f"{b}/toute_la_base", out, device, args,
                         extra=dict(base=b, protocol="autre_base", corruption=None, severity=0))
        log(f"AUTRE BASE {b} : accuracy {m['accuracy_all']:.4f}, F1 macro {m['f1_macro']:.4f}"
            + (f", main détectée {m['detection_rate']:.1%}" if m["detection_rate"] is not None else ""))
        evals.append(m)
    if args.corruptions and args.corruptions != ["none"]:
        b0 = args.train[0]
        evals += run_corruptions(model, inputs, tests[b0], b0, out, device, args, log)

    results = dict(name=args.name, config=cfg, best_epoch=best_epoch, best_val_acc=best_val,
                   train_seconds=train_time, n_train=len(train_s), n_val=len(val_s),
                   params_M=count_params(model) / 1e6, evals=evals)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log(f"Résultats : {out / 'results.json'}")
    return results


def run_loso(args, out: Path):
    """Leave-one-subject-out : chaque personne passe une fois en test."""
    assert len(args.train) == 1, "--loso fonctionne avec une seule base d'entraînement"
    persons = persons_of(load_base(args.train[0], args.std_root, args.max_per_class))
    if len(persons) < 3 or persons == ["inconnu"]:
        raise SystemExit(f"Personnes identifiées : {persons}. Il en faut au moins 3 pour --loso.")
    folds = []
    for i, p in enumerate(persons):
        fold_args = argparse.Namespace(**vars(args))
        fold_args.split = "subject"
        fold_args.test_persons = [p]
        fold_args.val_persons = [persons[(i + 1) % len(persons)]]
        fold_args.name = f"{args.name}/personne_{p}"
        fold_args.corruptions = ["none"]
        folds.append(run_once(fold_args, out / f"personne_{p}"))
    summary = {"name": args.name, "persons": persons, "folds": []}
    accs = []
    for p, r in zip(persons, folds):
        m = next(e for e in r["evals"] if e["protocol"] == "meme_base_nouvelles_personnes")
        accs.append(m["accuracy_all"])
        summary["folds"].append({"personne_test": p, "accuracy": m["accuracy_all"], "f1_macro": m["f1_macro"]})
    summary["accuracy_moyenne"] = float(np.mean(accs))
    summary["accuracy_ecart_type"] = float(np.std(accs))
    (out / "loso_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"LOSO {args.train[0]} : accuracy {np.mean(accs):.4f} ± {np.std(accs):.4f} sur {len(persons)} personnes")
    return summary


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--name", required=True, help="nom de l'expérience (dossier dans runs/)")
    a.add_argument("--train", nargs="+", required=True, help="base(s) d'entraînement")
    a.add_argument("--eval", nargs="*", default=[], help="bases jamais vues, évaluées en entier")
    a.add_argument("--split", default="block", choices=["random", "block", "subject"])
    a.add_argument("--test-persons", nargs="*", default=None)
    a.add_argument("--val-persons", nargs="*", default=None)
    a.add_argument("--loso", action="store_true", help="une personne en test à tour de rôle")
    a.add_argument("--input", default="image", choices=["image", "crop", "keypoints"])
    a.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v3_small", "mobilenet_v3_large"])
    a.add_argument("--freeze", action="store_true", help="n'entraîner que la dernière couche")
    a.add_argument("--no-pretrained", action="store_true")
    a.add_argument("--augment", default="none", choices=["none", "light", "strong"])
    a.add_argument("--epochs", type=int, default=None)
    a.add_argument("--lr", type=float, default=None)
    a.add_argument("--batch-size", type=int, default=None)
    a.add_argument("--weight-decay", type=float, default=1e-4)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--label-smoothing", type=float, default=0.0)
    a.add_argument("--patience", type=int, default=3, help="0 = pas d'arrêt anticipé")
    a.add_argument("--img-size", type=int, default=224)
    a.add_argument("--max-per-class", type=int, default=None, help="limiter les images d'entraînement par lettre")
    a.add_argument("--eval-max-per-class", type=int, default=None)
    a.add_argument("--corruptions", nargs="*", default=["none"],
                   help="'all', 'none' ou une liste parmi : " + ", ".join(C.CORRUPTIONS))
    a.add_argument("--severities", nargs="*", type=int, default=[1, 3, 5])
    a.add_argument("--corruption-max-images", type=int, default=1200)
    a.add_argument("--no-save-model", dest="save_model", action="store_false")
    a.add_argument("--std-root", type=Path, default=STD_ROOT)
    a.add_argument("--out-dir", type=Path, default=Path("runs"))
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args(argv)
    args.epochs = args.epochs or DEFAULT_EPOCHS[args.input]
    args.lr = args.lr or DEFAULT_LR[args.input]
    args.batch_size = args.batch_size or DEFAULT_BATCH[args.input]
    if args.input == "keypoints" and args.patience == 3:
        args.patience = 15
    return args


def main(argv=None):
    args = parse_args(argv)
    out = args.out_dir / args.name
    if args.loso:
        return run_loso(args, out)
    return run_once(args, out)


if __name__ == "__main__":
    main()
