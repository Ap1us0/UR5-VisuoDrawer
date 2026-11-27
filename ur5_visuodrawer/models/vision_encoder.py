"""Dual-camera visual encoder using GroupNorm ResNet18 + SpatialSoftmax (Diffusion Policy / Robomimic best practice)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def _replace_bn_with_gn(module: nn.Module, num_groups: int = 8) -> nn.Module:
    """Recursively replace BatchNorm2d with GroupNorm for stable small-batch & EMA visuomotor training."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = min(num_groups, c)
            while c % g != 0:
                g -= 1
            setattr(module, name, nn.GroupNorm(g, c))
        else:
            _replace_bn_with_gn(child, num_groups=num_groups)
    return module


class SpatialSoftmax(nn.Module):
    """Differentiable 2D spatial expectation pooling: (B, C, H, W) -> (B, 2*C)."""

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.temperature = temperature
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        if h != self.height or w != self.width:
            pos_x, pos_y = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype),
                torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype),
                indexing="ij",
            )
            px, py = pos_x.reshape(-1), pos_y.reshape(-1)
        else:
            px, py = self.pos_x.to(feat.dtype), self.pos_y.to(feat.dtype)

        attn = F.softmax(feat.reshape(b, c, -1) / self.temperature, dim=-1)
        exp_x = torch.sum(attn * px, dim=-1)
        exp_y = torch.sum(attn * py, dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class SingleCameraResNet(nn.Module):
    """Lightweight ResNet18-GN backbone + 1x1 bottleneck + SpatialSoftmax -> feature vector."""

    def __init__(self, out_dim: int = 128, keypoints: int = 32, image_size: int = 128) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        _replace_bn_with_gn(backbone)
        # Keep up to layer3 (256 channels, spatial stride 16 -> 8x8 for 128x128 input) for crisp spatial localization
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )
        self.conv_kp = nn.Conv2d(256, keypoints, kernel_size=1)
        feat_hw = max(1, image_size // 16)
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw)
        self.proj = nn.Sequential(
            nn.Linear(keypoints * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img: (B, 3, H, W) float in [0, 1]."""
        x = (img - 0.5) * 2.0
        f = self.stem(x)
        kp = self.spatial_softmax(self.conv_kp(f))
        return self.proj(kp)


class DualCameraEncoder(nn.Module):
    """Independent visual encoders for front_cam and wrist_cam with optional random crop augmentation."""

    def __init__(self, feat_dim: int = 128, image_size: int = 128, crop_ratio: float = 0.92) -> None:
        super().__init__()
        self.image_size = image_size
        self.crop_size = max(32, int(round(image_size * crop_ratio)))
        self.front_enc = SingleCameraResNet(out_dim=feat_dim, keypoints=32, image_size=self.crop_size)
        self.wrist_enc = SingleCameraResNet(out_dim=feat_dim, keypoints=32, image_size=self.crop_size)
        self.out_dim = feat_dim * 2

    def _crop(self, img: torch.Tensor) -> torch.Tensor:
        """Random crop during training, center crop during eval."""
        _, _, h, w = img.shape
        ch = cw = self.crop_size
        if h <= ch or w <= cw:
            return img
        if self.training:
            top = int(torch.randint(0, h - ch + 1, (1,)).item())
            left = int(torch.randint(0, w - cw + 1, (1,)).item())
        else:
            top = (h - ch) // 2
            left = (w - cw) // 2
        return img[:, :, top : top + ch, left : left + cw]

    def forward(self, front_img: torch.Tensor, wrist_img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f_front = self.front_enc(self._crop(front_img))
        f_wrist = self.wrist_enc(self._crop(wrist_img))
        return f_front, f_wrist
