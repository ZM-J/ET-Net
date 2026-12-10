"""Building blocks for ET-Net: DecodingBlock and WeightedBlock."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DecodingBlock(nn.Module):
    """Upsampling & depthwise-separable refinement block used in the Decoder."""

    def __init__(self, low_channels: int, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, low_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(low_channels),
            nn.ReLU(inplace=True),
        )
        self.output_conv = nn.Sequential(
            nn.Conv2d(low_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=out_channels,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, low_x: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        proj = self.input_conv(x)
        if proj.shape[-2:] != low_x.shape[-2:]:
            proj = F.interpolate(proj, size=low_x.shape[-2:], mode="bilinear", align_corners=False)
        return self.output_conv(low_x + proj)


class WeightedBlock(nn.Module):
    """Channel-attention weighted feature block used in the Weighted Aggregation Module."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.input_conv(x)
        return feat * self.weight(feat)
