"""Inference and visualization engine for ET-Net."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from etnet.config import ExperimentConfig
from etnet.data import build_dataset
from etnet.data.transforms import IMAGENET_MEAN
from etnet.models import ETNet
from etnet.utils.sliding_window import get_test_patches, recompone_overlap

matplotlib.use("Agg")
from matplotlib import pyplot as plt


@torch.no_grad()
def predict_dataset(
    cfg: ExperimentConfig,
    checkpoint_path: str | Path,
    split: str = "test",
    save_visuals: bool = True,
) -> Path:
    """Run sliding-window inference and save probability maps, binary masks, and visualizations."""
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    model = ETNet(cfg.model).to(device)

    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    cleaned_state = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned_state)
    model.eval()

    dataset = build_dataset(
        dataset_name=cfg.data.dataset,
        data_root=cfg.data.data_root,
        split=split,  # type: ignore[arg-type]
        mode="predict",
        crop_size=cfg.eval.crop_size,
        use_clahe=cfg.data.use_clahe,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    out_dir = Path(cfg.output_dir) / cfg.name / f"predictions_{split}"
    prob_dir = out_dir / "prob"
    mask_dir = out_dir / "binary"
    vis_dir = out_dir / "visuals"
    prob_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    if save_visuals:
        vis_dir.mkdir(parents=True, exist_ok=True)

    use_amp = cfg.train.amp and device.type == "cuda"
    for item in tqdm(loader, desc=f"Predicting ({split})"):
        image = item["image"].float()
        fov_mask = item["mask"][0].numpy()
        filename = item["filename"][0]
        stem = Path(filename).stem

        _, _, orig_h, orig_w = image.shape
        patches, pad_h, pad_w = get_test_patches(
            image, crop_size=cfg.eval.crop_size, stride_size=cfg.eval.stride_size
        )

        seg_preds: list[torch.Tensor] = []
        edge_preds: list[torch.Tensor] = []
        for start in range(0, patches.size(0), cfg.eval.batch_size):
            batch_patches = patches[start : start + cfg.eval.batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                edge_prob, seg_prob = model(batch_patches)
            seg_preds.append(seg_prob.float().cpu())
            edge_preds.append(edge_prob.float().cpu())

        seg_merged = recompone_overlap(
            torch.cat(seg_preds, dim=0),
            crop_size=cfg.eval.crop_size,
            stride_size=cfg.eval.stride_size,
            img_h=pad_h,
            img_w=pad_w,
        )[0, 1, :orig_h, :orig_w].numpy()

        edge_merged = recompone_overlap(
            torch.cat(edge_preds, dim=0),
            crop_size=cfg.eval.crop_size,
            stride_size=cfg.eval.stride_size,
            img_h=pad_h,
            img_w=pad_w,
        )[0, 1, :orig_h, :orig_w].numpy()

        seg_merged = seg_merged * fov_mask
        binary = (seg_merged >= cfg.eval.threshold).astype(np.uint8) * 255
        prob_u8 = np.clip(seg_merged * 255.0, 0, 255).astype(np.uint8)

        Image.fromarray(prob_u8).save(prob_dir / f"{stem}.png")
        Image.fromarray(binary).save(mask_dir / f"{stem}.png")

        if save_visuals:
            vis_rgb = np.clip((image[0].numpy() + IMAGENET_MEAN) * 255.0, 0, 255).astype(np.uint8)
            vis_rgb = vis_rgb.transpose(1, 2, 0)
            fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=150)
            axes[0].imshow(vis_rgb)
            axes[0].set_title("Input")
            axes[1].imshow(seg_merged, cmap="gray")
            axes[1].set_title("Vessel Prob")
            axes[2].imshow(binary, cmap="gray")
            axes[2].set_title("Binary Mask")
            axes[3].imshow(edge_merged * fov_mask, cmap="gray")
            axes[3].set_title("Edge Attention")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(vis_dir / f"{stem}.png")
            plt.close(fig)

    return out_dir
