"""Multi-scale Decoder for ET-Net."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torchvision.models.resnet import Bottleneck

from etnet.models.blocks import DecodingBlock


class Decoder(nn.Module):
    """Three-stage top-down decoder using DecodingBlocks."""

    def __init__(
        self,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        decoder_channels: Sequence[int] = (256, 128, 64),
    ) -> None:
        super().__init__()
        exp = Bottleneck.expansion
        self.d_block_1 = DecodingBlock(
            encoder_channels[2] * exp,
            encoder_channels[3] * exp,
            decoder_channels[0] * exp,
        )
        self.d_block_2 = DecodingBlock(
            encoder_channels[1] * exp,
            decoder_channels[0] * exp,
            decoder_channels[1] * exp,
        )
        self.d_block_3 = DecodingBlock(
            encoder_channels[0] * exp,
            decoder_channels[1] * exp,
            decoder_channels[2] * exp,
        )

    def forward(
        self,
        x_1: torch.Tensor,
        x_2: torch.Tensor,
        x_3: torch.Tensor,
        x_4: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out1 = self.d_block_1(x_3, x_4)
        out2 = self.d_block_2(x_2, out1)
        out3 = self.d_block_3(x_1, out2)
        return out1, out2, out3
