"""Modèles : CNN légers pré-entraînés sur ImageNet, ViT/DINOv2, CNN from scratch et MLP sur points clés."""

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
    "dinov2_vits14": (None, None),
    "dinov2_vits14_mlp": (None, None),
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


def _build_dinov2(num_classes: int, pretrained: bool, dropout: float, freeze: bool, mlp_head: bool):
    try:
        import timm
    except ImportError as exc:
        raise ImportError("Pour utiliser DINOv2, installez timm : pip install timm") from exc

    kwargs = dict(pretrained=pretrained, num_classes=num_classes, drop_rate=dropout, img_size=224)
    try:
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", dynamic_img_size=True, **kwargs)
    except TypeError:
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", **kwargs)

    if mlp_head:
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    if freeze:
        set_backbone_trainable(model, False)
    return model


def build_cnn(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2, freeze: bool = False):
    """Construit un modèle vision (CNN, ViT ou DINOv2) avec `num_classes` sorties.

    freeze=True : seule la tête de classification est entraînée.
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

    if name in ("dinov2_vits14", "dinov2_vits14_mlp"):
        return _build_dinov2(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            freeze=freeze,
            mlp_head=(name == "dinov2_vits14_mlp"),
        )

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
    """Perceptron multicouche sur landmarks MediaPipe -> 24 lettres.

    `layers` couches cachées de `hidden` neurones, chacune suivie de BatchNorm (option), ReLU et dropout.
    layers=0 : simple classifieur linéaire.
    """

    def __init__(self, num_classes: int, in_features: int = 63, hidden: int = 256, dropout: float = 0.3,
                 layers: int = 2, batchnorm: bool = True):
        super().__init__()
        self.in_dim = in_features
        blocks, width = [], in_features
        for _ in range(layers):
            blocks.append(nn.Linear(width, hidden))
            if batchnorm:
                blocks.append(nn.BatchNorm1d(hidden))
            blocks += [nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        self.net = nn.Sequential(*blocks, nn.Linear(width, num_classes))

    def forward(self, x):
        return self.net(x)


def build_model(input_mode: str, arch: str, num_classes: int, pretrained=True, dropout=0.2, freeze=False,
                in_features: int = 63, mlp_hidden: int = 256, mlp_layers: int = 2, mlp_batchnorm: bool = True):
    if input_mode == "keypoints":
        return KeypointMLP(num_classes, in_features=in_features, hidden=mlp_hidden, dropout=dropout,
                           layers=mlp_layers, batchnorm=mlp_batchnorm)
    return build_cnn(arch, num_classes, pretrained, dropout, freeze)


def count_params(model, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
