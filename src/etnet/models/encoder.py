"""ResNet-50 based Encoder for ET-Net (faithful to MICCAI 2019 paper)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from torchvision.models.resnet import Bottleneck, ResNet, ResNet50_Weights


class Encoder(ResNet):
    """ResNet-50 backbone with optional output stride 1/16 dilation in E-Block 4."""

    def __init__(
        self,
        pretrained: bool = True,
        weights_path: str | None = None,
        output_stride_16: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        replace_stride_with_dilation = [False, False, True] if output_stride_16 else None
        super().__init__(
            block=Bottleneck,
            layers=[3, 4, 6, 3],
            replace_stride_with_dilation=replace_stride_with_dilation,
        )
        self.grad_checkpoint = grad_checkpoint

        if weights_path:
            state_dict = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            self.load_state_dict(state_dict, strict=False)
        elif pretrained:
            state_dict = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
            self.load_state_dict(state_dict, strict=False)

    def _forward_impl(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        if self.grad_checkpoint and self.training:
            out1 = checkpoint(self.layer1, x, use_reentrant=False)
            out2 = checkpoint(self.layer2, out1, use_reentrant=False)
            out3 = checkpoint(self.layer3, out2, use_reentrant=False)
            out4 = checkpoint(self.layer4, out3, use_reentrant=False)
        else:
            out1 = self.layer1(x)
            out2 = self.layer2(out1)
            out3 = self.layer3(out2)
            out4 = self.layer4(out3)
        return out1, out2, out3, out4
