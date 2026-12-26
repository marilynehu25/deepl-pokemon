"""Modèles : CNN simple entraîné from scratch (étape 1), architectures pré-entraînées (étape 2) et à attention (étape 4)."""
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
    """'simple_cnn' (from scratch), une architecture torchvision dont on remplace la tête,
    ou 'deit_tiny' (Vision Transformer à patchs 16×16, ~5,5 M de paramètres ; demande la bibliothèque timm)."""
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
    elif name == "deit_tiny":
        import timm  # seulement ici : les autres modèles n'en ont pas besoin
        m = timm.create_model("deit_tiny_patch16_224", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
    else:
        raise ValueError(f"modèle inconnu : {name}")
    return m


# Couches laissées libres selon le mode ; toutes les autres sont figées (cf. TD3)
_TRAINABLE = {
    "head": {"resnet18": ("fc.",), "mobilenet_v3_large": ("classifier.3.",), "efficientnet_b0": ("classifier.1.",)},
    "last_block": {"resnet18": ("layer4.", "fc."),
                   "mobilenet_v3_large": ("features.15.", "features.16.", "classifier."),
                   "efficientnet_b0": ("features.7.", "features.8.", "classifier.")},
}


def freeze_layers(model: nn.Module, name: str, freeze: str) -> nn.Module:
    """'none' : tout est entraîné (fine-tuning complet) · 'last_block' : dernier bloc + classifieur ·
    'head' : dernière couche seulement (transfert d'apprentissage)."""
    if freeze == "none":
        return model
    if freeze not in _TRAINABLE or name not in _TRAINABLE[freeze]:
        raise ValueError(f"freeze={freeze!r} non prévu pour {name}")
    for pname, p in model.named_parameters():
        p.requires_grad = pname.startswith(_TRAINABLE[freeze][name])
    return model


def frozen_batchnorm_eval(model: nn.Module) -> None:
    """Les BatchNorm figées gardent leurs statistiques ImageNet (à appeler après model.train())."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
            m.eval()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
