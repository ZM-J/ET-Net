"""ET-Net main architecture."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from etnet.config import ModelConfig
from etnet.models.decoder import Decoder
from etnet.models.egm import EdgeGuidanceModule
from etnet.models.encoder import Encoder
from etnet.models.wam import WeightedAggregationModule


class ETNet(nn.Module):
    """ET-Net: A Generic Edge-aTtention Guidance Network for Medical Image Segmentation."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        cfg = cfg or ModelConfig()
        self.encoder = Encoder(
            pretrained=cfg.pretrained_encoder,
            weights_path=cfg.encoder_weights_path,
            output_stride_16=cfg.output_stride_16,
            grad_checkpoint=cfg.grad_checkpoint,
        )
        self.decoder = Decoder(
            encoder_channels=cfg.encoder_channels,
            decoder_channels=cfg.decoder_channels,
        )
        self.egm = EdgeGuidanceModule(
            encoder_channels=cfg.encoder_channels,
            edge_classes=cfg.egm_edge_classes,
            feature_base=cfg.egm_feature_base,
        )
        self.wam = WeightedAggregationModule(
            decoder_channels=cfg.decoder_channels,
            egm_feature_base=cfg.egm_feature_base,
            wam_feature_base=cfg.wam_feature_base,
            num_classes=cfg.num_classes,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_size = x.shape[-2:]
        enc_1, enc_2, enc_3, enc_4 = self.encoder(x)
        dec_1, dec_2, dec_3 = self.decoder(enc_1, enc_2, enc_3, enc_4)
        edge_logits, edge_feat = self.egm(enc_1, enc_2)
        seg_logits = self.wam(dec_1, dec_2, dec_3, edge_feat)

        if edge_logits.shape[-2:] != input_size:
            edge_logits = F.interpolate(edge_logits, size=input_size, mode="bilinear", align_corners=False)
        if seg_logits.shape[-2:] != input_size:
            seg_logits = F.interpolate(seg_logits, size=input_size, mode="bilinear", align_corners=False)

        return torch.softmax(edge_logits.float(), dim=1), torch.softmax(seg_logits.float(), dim=1)
