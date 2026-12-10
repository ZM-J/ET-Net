"""Weighted Aggregation Module (WAM) for ET-Net."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import Bottleneck

from etnet.models.blocks import WeightedBlock


class WeightedAggregationModule(nn.Module):
    """Fuses multi-scale decoder outputs with edge-attention features from EGM."""

    def __init__(
        self,
        decoder_channels: Sequence[int] = (256, 128, 64),
        egm_feature_base: int = 64,
        wam_feature_base: int = 64,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        exp = Bottleneck.expansion
        in_1_channels = decoder_channels[0] * exp
        in_2_channels = decoder_channels[1] * exp
        in_3_channels = decoder_channels[2] * exp
        in_e_channels = egm_feature_base * exp
        out_1_channels = wam_feature_base * exp

        self.weight_1 = WeightedBlock(in_1_channels, out_1_channels)
        self.weight_2 = WeightedBlock(in_2_channels, out_1_channels)
        self.weight_3 = WeightedBlock(in_3_channels, out_1_channels)

        self.output_conv = nn.Sequential(
            nn.Conv2d(out_1_channels + in_e_channels, num_classes, kernel_size=1),
            nn.BatchNorm2d(num_classes),
        )

    def forward(
        self,
        x_1: torch.Tensor,
        x_2: torch.Tensor,
        x_3: torch.Tensor,
        x_e: torch.Tensor,
    ) -> torch.Tensor:
        w1 = self.weight_1(x_1)
        w2 = self.weight_2(x_2)
        if w1.shape[-2:] != w2.shape[-2:]:
            w1 = F.interpolate(w1, size=w2.shape[-2:], mode="bilinear", align_corners=False)
        w12 = w1 + w2

        w3 = self.weight_3(x_3)
        if w12.shape[-2:] != w3.shape[-2:]:
            w12 = F.interpolate(w12, size=w3.shape[-2:], mode="bilinear", align_corners=False)
        w123 = w12 + w3

        fused = torch.cat((w123, x_e), dim=1)
        return self.output_conv(fused)
