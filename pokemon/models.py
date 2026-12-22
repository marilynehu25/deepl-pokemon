"""Modèles : CNN simple entraîné from scratch (étape 1) et architectures pré-entraînées (étape 2)."""
from __future__ import annotations

import torch.nn as nn
import torchvision.models as tvm


class SimpleCNN(nn.Module):
    """Blocs conv 3×3 → BN → ReLU → max-pool 2×2, puis pooling global, dropout et couche linéaire.

    Avec 5 blocs, une image 224×224 arrive en 7×7 avant le pooling global.
    Une seule convolution par bloc : ~1 GFLOP par image, ~1,6 M de paramètres avec les largeurs par défaut.
    """

    def __init__(self, num_classes: int = 150, widths: tuple[int, ...] = (32, 64, 128, 256, 512),
                 dropout: float = 0.3):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str, num_classes: int = 150, pretrained: bool = True, dropout: float = 0.3,
                **kwargs) -> nn.Module:
    """'simple_cnn' (from scratch) ou une architecture torchvision dont on remplace la tête."""
    if name == "simple_cnn":
        return SimpleCNN(num_classes, dropout=dropout, **kwargs)
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    elif name == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[2].p = dropout
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[0].p = dropout
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"modèle inconnu : {name}")
    return m


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
