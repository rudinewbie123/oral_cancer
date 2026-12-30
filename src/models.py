"""Unified model factory supporting 2x2 controlled study, attention placement, and baselines."""
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    convnext_tiny, ConvNeXt_Tiny_Weights,
    densenet121, DenseNet121_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
    resnet50, ResNet50_Weights,
)
from .attention import build_attention


class ClassificationHead(nn.Module):
    """Consistent classification head across all architectures."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.30):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bn = nn.BatchNorm1d(in_features)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = self.pool(x).flatten(1)
        x = self.bn(x)
        x = self.dropout(x)
        return self.fc(x)


class ResNet50Classifier(nn.Module):
    """ResNet-50 with optional attention placed at layer2, layer3, or layer4."""

    STAGE_CHANNELS = {"layer2": 512, "layer3": 1024, "layer4": 2048}

    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.30,
        attention: str = "none",
        sa_kernel: int = 7,
        sa_stage: str = "layer4",
    ):
        super().__init__()
        if sa_stage not in self.STAGE_CHANNELS:
            raise ValueError(f"sa_stage must be one of {list(self.STAGE_CHANNELS.keys())}")
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.sa_stage = sa_stage
        self.attention_kind = attention
        self.attention = build_attention(attention, self.STAGE_CHANNELS[sa_stage], sa_kernel=sa_kernel)
        self.head = ClassificationHead(2048, num_classes, dropout=dropout)
        self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_for_finetune(self, num_stages: int = 2) -> None:
        stages = [self.backbone.layer4, self.backbone.layer3, self.backbone.layer2, self.backbone.layer1]
        for stage in stages[:num_stages]:
            for p in stage.parameters():
                p.requires_grad = True

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        if self.sa_stage == "layer2":
            x = self.attention(x)
        x = self.backbone.layer3(x)
        if self.sa_stage == "layer3":
            x = self.attention(x)
        x = self.backbone.layer4(x)
        if self.sa_stage == "layer4":
            x = self.attention(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats)

    def get_cam_target_layer(self) -> nn.Module:
        return self.backbone.layer4[-1]


class DenseNet121Classifier(nn.Module):
    """DenseNet-121 with optional attention after final dense block (correctly named)."""

    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.30,
        attention: str = "none",
        sa_kernel: int = 7,
    ):
        super().__init__()
        self.backbone = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        self.features = self.backbone.features
        in_features = self.backbone.classifier.in_features
        self.attention_kind = attention
        self.attention = build_attention(attention, in_features, sa_kernel=sa_kernel)
        self.head = ClassificationHead(in_features, num_classes, dropout=dropout)
        self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_for_finetune(self, num_blocks: int = 2) -> None:
        children = list(self.features.children())
        for layer in children[-num_blocks:]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.relu(x, inplace=True)
        x = self.attention(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats)

    def get_cam_target_layer(self) -> nn.Module:
        return self.features.denseblock4


class GenericTorchvisionClassifier(nn.Module):
    """Wrapper for EfficientNet-B0, MobileNetV3-Large, and ConvNeXt-Tiny baselines."""

    def __init__(self, arch: str, num_classes: int = 2, dropout: float = 0.30):
        super().__init__()
        self.arch = arch
        if arch == "efficientnet_b0":
            base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            self.features = base.features
            in_features = base.classifier[-1].in_features
        elif arch == "mobilenet_v3_large":
            base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)
            self.features = base.features
            in_features = base.classifier[0].in_features
        elif arch == "convnext_tiny":
            base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            self.features = base.features
            in_features = base.classifier[-1].in_features
        else:
            raise ValueError(f"Unsupported architecture: {arch}")
        self.head = ClassificationHead(in_features, num_classes, dropout=dropout)
        self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_for_finetune(self, num_blocks: int = 2) -> None:
        children = list(self.features.children())
        for layer in children[-num_blocks:]:
            for p in layer.parameters():
                p.requires_grad = True

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    def get_cam_target_layer(self) -> nn.Module:
        return list(self.features.children())[-1]


def build_model(
    model_name: str,
    num_classes: int = 2,
    dropout: float = 0.30,
    sa_kernel: int = 7,
    sa_stage: str = "layer4",
) -> nn.Module:
    name = model_name.lower()
    if name == "resnet50":
        return ResNet50Classifier(num_classes, dropout, attention="none", sa_stage=sa_stage)
    if name == "resnet50_sa":
        return ResNet50Classifier(num_classes, dropout, attention="sa", sa_kernel=sa_kernel, sa_stage=sa_stage)
    if name == "resnet50_se":
        return ResNet50Classifier(num_classes, dropout, attention="se", sa_stage=sa_stage)
    if name == "resnet50_eca":
        return ResNet50Classifier(num_classes, dropout, attention="eca", sa_stage=sa_stage)
    if name == "resnet50_cbam":
        return ResNet50Classifier(num_classes, dropout, attention="cbam", sa_kernel=sa_kernel, sa_stage=sa_stage)
    if name == "densenet121":
        return DenseNet121Classifier(num_classes, dropout, attention="none")
    if name == "densenet121_sa":
        return DenseNet121Classifier(num_classes, dropout, attention="sa", sa_kernel=sa_kernel)
    if name in ("efficientnet_b0", "mobilenet_v3_large", "convnext_tiny"):
        return GenericTorchvisionClassifier(name, num_classes, dropout)
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def set_bn_eval(module: nn.Module) -> None:
    """Optionally keep BatchNorm layers in eval mode during Phase 2 fine-tuning."""
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        module.eval()
