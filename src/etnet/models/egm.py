"""Edge Guidance Module (EGM) for ET-Net."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import Bottleneck


class EdgeGuidanceModule(nn.Module):
    """Extracts edge-attention representations from early encoder stages."""

    def __init__(
        self,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        edge_classes: int = 2,
        feature_base: int = 64,
    ) -> None:
        super().__init__()
        exp = Bottleneck.expansion
        in_1_channels = encoder_channels[0] * exp
        in_2_channels = encoder_channels[1] * exp
        out_channels = feature_base * exp

        self.input_conv_1 = nn.Sequential(
            nn.Conv2d(in_1_channels, edge_classes, kernel_size=1, bias=False),
            nn.BatchNorm2d(edge_classes),
            nn.ReLU(inplace=True),
            nn.Conv2d(edge_classes, edge_classes, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(edge_classes),
            nn.ReLU(inplace=True),
        )

        self.input_conv_2 = nn.Sequential(
            nn.Conv2d(in_2_channels, edge_classes, kernel_size=1, bias=False),
            nn.BatchNorm2d(edge_classes),
            nn.ReLU(inplace=True),
            nn.Conv2d(edge_classes, edge_classes, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(edge_classes),
            nn.ReLU(inplace=True),
        )

        self.output_edge_conv = nn.Sequential(
            nn.Conv2d(2 * edge_classes, edge_classes, kernel_size=1, bias=False),
            nn.BatchNorm2d(edge_classes),
        )

        self.output_conv = nn.Sequential(
            nn.Conv2d(2 * edge_classes, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_1 = self.input_conv_1(x_1)
        feat_2 = self.input_conv_2(x_2)
        if feat_2.shape[-2:] != feat_1.shape[-2:]:
            feat_2 = F.interpolate(feat_2, size=feat_1.shape[-2:], mode="bilinear", align_corners=False)
        combined = torch.cat((feat_1, feat_2), dim=1)
        return self.output_edge_conv(combined), self.output_conv(combined)
