"""Attention modules for controlled ablation: Spatial Attention (CBAM-SA), SE, ECA, CBAM."""
import math
import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    """CBAM-style Spatial Attention module (Woo et al., 2018).

    Given input feature tensor F in R^{B x C x H x W}:
        M_s(F) = sigmoid(Conv_{k x k}([AvgPool_c(F); MaxPool_c(F)]))  in R^{B x 1 x H x W}
        F'     = M_s(F) * F                                            (broadcast along C)
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("kernel_size must be 3 or 7")
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.last_attention_map = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        cat = torch.cat([avg_out, max_out], dim=1)
        attn = torch.sigmoid(self.conv(cat))
        self.last_attention_map = attn.detach()
        return x * attn


class ChannelAttention(nn.Module):
    """CBAM Channel Attention module."""

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid = max(8, in_channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(x.mean(dim=(2, 3), keepdim=True))
        max_out = self.mlp(x.amax(dim=(2, 3), keepdim=True))
        attn = torch.sigmoid(avg_out + max_out)
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018)."""

    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_attn(self.channel_attn(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block (Hu et al., 2018)."""

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid = max(8, in_channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ECABlock(nn.Module):
    """Efficient Channel Attention block (Wang et al., 2020)."""

    def __init__(self, in_channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log(in_channels, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(3, k)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pool(x).squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = torch.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y


def build_attention(kind: str, in_channels: int, sa_kernel: int = 7) -> nn.Module:
    kind = kind.lower()
    if kind in ("none", "identity"):
        return nn.Identity()
    if kind in ("sa", "spatial"):
        return SpatialAttention(kernel_size=sa_kernel)
    if kind == "se":
        return SEBlock(in_channels)
    if kind == "eca":
        return ECABlock(in_channels)
    if kind == "cbam":
        return CBAM(in_channels, kernel_size=sa_kernel)
    raise ValueError(f"Unknown attention type: {kind}")
