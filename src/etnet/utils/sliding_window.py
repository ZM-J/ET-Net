"""Sliding-window patch extraction and overlap averaging for full-image inference."""

from __future__ import annotations

import torch


def paint_border(imgs: torch.Tensor, crop_size: int, stride_size: int) -> torch.Tensor:
    """Pad [B, C, H, W] tensor on bottom/right so patches tile evenly with stride_size."""
    _, _, img_h, img_w = imgs.size()
    leftover_h = (crop_size - img_h) % stride_size
    leftover_w = (crop_size - img_w) % stride_size
    if leftover_h == 0 and leftover_w == 0 and img_h >= crop_size and img_w >= crop_size:
        return imgs
    pad_h = max(leftover_h, max(0, crop_size - img_h))
    pad_w = max(leftover_w, max(0, crop_size - img_w))
    full_imgs = torch.zeros(
        (imgs.size(0), imgs.size(1), img_h + pad_h, img_w + pad_w),
        dtype=imgs.dtype,
        device=imgs.device,
    )
    full_imgs[:, :, :img_h, :img_w] = imgs
    return full_imgs


def extract_patches(full_imgs: torch.Tensor, crop_size: int, stride_size: int) -> torch.Tensor:
    """Extract overlapping [N_patches, C, crop_size, crop_size] patches."""
    img_num, img_c, img_h, img_w = full_imgs.size()
    assert (img_h - crop_size) % stride_size == 0
    assert (img_w - crop_size) % stride_size == 0

    n_h = (img_h - crop_size) // stride_size + 1
    n_w = (img_w - crop_size) // stride_size + 1
    patches = full_imgs.unfold(2, crop_size, stride_size).unfold(3, crop_size, stride_size)
    # [B, C, n_h, n_w, crop_size, crop_size] -> [B * n_h * n_w, C, crop_size, crop_size]
    patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous().view(img_num * n_h * n_w, img_c, crop_size, crop_size)
    return patches


def get_test_patches(
    imgs: torch.Tensor, crop_size: int, stride_size: int
) -> tuple[torch.Tensor, int, int]:
    """Pad images and extract overlapping patches, returning (patches, padded_h, padded_w)."""
    padded = paint_border(imgs, crop_size, stride_size)
    patches = extract_patches(padded, crop_size, stride_size)
    return patches, padded.size(2), padded.size(3)


def recompone_overlap(
    preds: torch.Tensor,
    crop_size: int,
    stride_size: int,
    img_h: int,
    img_w: int,
) -> torch.Tensor:
    """Average overlapping patch predictions back into [B, C, img_h, img_w]."""
    assert preds.dim() == 4
    n_h = (img_h - crop_size) // stride_size + 1
    n_w = (img_w - crop_size) // stride_size + 1
    n_patches_img = n_h * n_w
    n_full_imgs = preds.size(0) // n_patches_img
    img_c = preds.size(1)

    full_prob = torch.zeros((n_full_imgs, img_c, img_h, img_w), dtype=preds.dtype, device=preds.device)
    full_sum = torch.zeros((n_full_imgs, img_c, img_h, img_w), dtype=preds.dtype, device=preds.device)

    k = 0
    for i in range(n_full_imgs):
        for h in range(n_h):
            h_start = h * stride_size
            for w in range(n_w):
                w_start = w * stride_size
                full_prob[i, :, h_start : h_start + crop_size, w_start : w_start + crop_size] += preds[k]
                full_sum[i, :, h_start : h_start + crop_size, w_start : w_start + crop_size] += 1.0
                k += 1

    assert k == preds.size(0), f"Expected {preds.size(0)} patches, got {k}"
    return full_prob / full_sum.clamp(min=1.0)
