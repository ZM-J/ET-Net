"""Unit tests for ET-Net model forward pass and shapes."""

from __future__ import annotations

import torch

from etnet.config import ModelConfig
from etnet.models import ETNet


def test_etnet_forward_cpu() -> None:
    cfg = ModelConfig(pretrained_encoder=False)
    model = ETNet(cfg).eval()
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        edge_pred, seg_pred = model(x)

    assert edge_pred.shape == (2, 2, 512, 512)
    assert seg_pred.shape == (2, 2, 512, 512)
    assert torch.allclose(edge_pred.sum(dim=1), torch.ones(2, 512, 512), atol=1e-5)
    assert torch.allclose(seg_pred.sum(dim=1), torch.ones(2, 512, 512), atol=1e-5)
