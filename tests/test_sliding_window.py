"""Unit tests for sliding-window patch extraction and overlap recomposition."""

from __future__ import annotations

import torch

from etnet.utils.sliding_window import get_test_patches, recompone_overlap


def test_sliding_window_identity() -> None:
    img = torch.randn(1, 2, 180, 210)
    patches, pad_h, pad_w = get_test_patches(img, crop_size=128, stride_size=16)
    assert patches.ndim == 4
    assert patches.shape[1:] == (2, 128, 128)

    reconstructed = recompone_overlap(
        patches, crop_size=128, stride_size=16, img_h=pad_h, img_w=pad_w
    )
    assert torch.allclose(reconstructed[:, :, :180, :210], img, atol=1e-5)
