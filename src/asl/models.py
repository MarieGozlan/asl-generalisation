"""Modèles : CNN légers pré-entraînés sur ImageNet, CNN from scratch et MLP sur points clés."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "custom_cnn": (None, None),
    "vit_tiny": (None, None),
}


class CustomASLCNN(nn.Module):
    """CNN léger entraîné from scratch (~1,2 M paramètres) comme baseline sans pré-entraînement."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Bloc 1 : 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Bloc 2 : 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Bloc 3 : 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Bloc 4 : 28 -> 14 -> 1x1
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _head_module(model: nn.Module):
    """Renvoie le module de tête (classifieur final) pour le gel/dégel en 2 phases."""
    if hasattr(model, "fc"):
        return model.fc
    if hasattr(model, "classifier"):
        return model.classifier
    if hasattr(model, "head"):
        return model.head
    return None


def set_backbone_trainable(model: nn.Module, trainable: bool):
    """Gèle ou dégèle le backbone tout en gardant la tête de classification entraînable."""
    if isinstance(model, (CustomASLCNN, KeypointMLP)):
        for p in model.parameters():
            p.requires_grad = True
        return
    for p in model.parameters():
        p.requires_grad = trainable
    head = _head_module(model)
    if head is not None:
        for p in head.parameters():
            p.requires_grad = True


def build_cnn(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2, freeze: bool = False):
    """Construit un CNN (pré-entraîné ou from scratch) avec `num_classes` sorties.

    freeze=True : seule la tête de classification est entraînée (Phase A ou transfer learning).
    """
    if name not in ARCHS:
        raise ValueError(f"architecture inconnue : {name} (choix : {list(ARCHS)})")

    if name == "custom_cnn":
        return CustomASLCNN(num_classes=num_classes, dropout=max(dropout, 0.2))

    if name == "vit_tiny":
        try:
            import timm
        except ImportError as exc:
            raise ImportError("Pour utiliser 'vit_tiny', installez timm : pip install timm") from exc
        model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
        if freeze:
            set_backbone_trainable(model, False)
        return model

    ctor, weights = ARCHS[name]
    model = ctor(weights=weights if pretrained else None)

    if freeze:
        for p in model.parameters():
            p.requires_grad = False

    if name.startswith("resnet"):
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif name.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout, inplace=True), nn.Linear(in_features, num_classes))
    elif name.startswith("convnext"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    else:  # MobileNetV3
        model.classifier[-2] = nn.Dropout(dropout)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        if not pretrained:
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
