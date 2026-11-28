"""Modèles : CNN légers pré-entraînés sur ImageNet, et petit réseau sur points clés."""

import torch.nn as nn
from torchvision import models

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
}


def build_cnn(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2, freeze: bool = False):
    """CNN pré-entraîné dont la dernière couche est remplacée par une couche à `num_classes` sorties.

    freeze=True : seule la nouvelle dernière couche est entraînée (« transfer learning »
    au sens du TD) ; sinon tout le réseau est ajusté (fine-tuning complet).
    """
    if name not in ARCHS:
        raise ValueError(f"architecture inconnue : {name} (choix : {list(ARCHS)})")
    ctor, weights = ARCHS[name]
    model = ctor(weights=weights if pretrained else None)

    if freeze:
        for p in model.parameters():
            p.requires_grad = False

    if name.startswith("resnet"):
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    else:  # MobileNetV3 : la dernière couche du classifieur est remplacée
        model.classifier[-2] = nn.Dropout(dropout)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        if not pretrained:
            # MobileNetV3 utilise un momentum BatchNorm de 0.01 : partant de zéro, les
            # statistiques de BN mettent des milliers d'itérations à converger et le modèle
            # reste au niveau du hasard en mode évaluation. On repasse au réglage standard.
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.momentum = 0.1
    return model


class KeypointMLP(nn.Module):
    """Perceptron multicouche : 63 coordonnées -> 24 lettres."""

    def __init__(self, num_classes: int, in_features: int = 63, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(input_mode: str, arch: str, num_classes: int, pretrained=True, dropout=0.2, freeze=False):
    if input_mode == "keypoints":
        return KeypointMLP(num_classes, dropout=max(dropout, 0.1))
    return build_cnn(arch, num_classes, pretrained, dropout, freeze)


def count_params(model, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
