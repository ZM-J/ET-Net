"""Sliding-window evaluation engine for ET-Net."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from etnet.config import ExperimentConfig
from etnet.data import build_dataset
from etnet.models import ETNet
from etnet.utils.metrics import (
    compute_od_oc_metrics,
    compute_segmentation_metrics,
    save_roc_curve,
)
from etnet.utils.sliding_window import get_test_patches, recompone_overlap


@torch.no_grad()
def evaluate_model(
    model: ETNet,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    crop_size: int = 128,
    stride_size: int = 16,
    batch_size: int = 16,
    threshold: float = 0.5,
    amp: bool = True,
    num_classes: int = 2,
    save_dir: str | Path | None = None,
) -> dict[str, float]:
    """Evaluate model on full-resolution images using sliding-window overlap averaging."""
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    use_amp = amp and device.type == "cuda"
    for item in tqdm(loader, desc="Evaluating", leave=False):
        image = item["image"].float()  # [1, 3, H, W]
        label = item["label"].long()  # [1, H, W]
        mask = item["mask"].long()    # [1, H, W]

        _, _, orig_h, orig_w = image.shape
        patches, pad_h, pad_w = get_test_patches(image, crop_size=crop_size, stride_size=stride_size)

        patch_preds: list[torch.Tensor] = []
        for start in range(0, patches.size(0), batch_size):
            batch_patches = patches[start : start + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, seg_prob = model(batch_patches)
            patch_preds.append(seg_prob.float().cpu())

        merged = recompone_overlap(
            torch.cat(patch_preds, dim=0),
            crop_size=crop_size,
            stride_size=stride_size,
            img_h=pad_h,
            img_w=pad_w,
        )
        valid_mask = mask[0] == 1
        if num_classes <= 2:
            fg_prob = merged[0, 1, :orig_h, :orig_w]
            all_preds.append(fg_prob[valid_mask].numpy())
        else:
            pred_cls = merged[0, :, :orig_h, :orig_w].argmax(dim=0)
            all_preds.append(pred_cls[valid_mask].numpy())
        all_labels.append(label[0][valid_mask].numpy())

    y_true = np.concatenate(all_labels, axis=0)
    if num_classes <= 2:
        y_pred = np.nan_to_num(np.concatenate(all_preds, axis=0), nan=0.0, posinf=1.0, neginf=0.0)
        metrics = compute_segmentation_metrics(y_pred, y_true, threshold=threshold)
    else:
        y_pred_cls = np.concatenate(all_preds, axis=0)
        metrics = compute_od_oc_metrics(y_pred_cls, y_true)

    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        if num_classes <= 2:
            save_roc_curve(y_pred, y_true, save_path / "roc_curve.png")
        with (save_path / "eval_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return metrics


def run_evaluation(cfg: ExperimentConfig, checkpoint_path: str | Path, split: str = "val") -> dict[str, float]:
    """Load a checkpoint and evaluate it on the requested split."""
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
    model = ETNet(cfg.model).to(device)

    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    # Strip DataParallel 'module.' prefix if loading legacy weights
    cleaned_state = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned_state)

    dataset = build_dataset(
        dataset_name=cfg.data.dataset,
        data_root=cfg.data.data_root,
        split=split,  # type: ignore[arg-type]
        mode="eval",
        crop_size=cfg.eval.crop_size,
        use_clahe=cfg.data.use_clahe,
        num_classes=cfg.model.num_classes,
    )

    save_dir = Path(cfg.output_dir) / cfg.name / f"eval_{split}"
    return evaluate_model(
        model=model,
        dataset=dataset,
        device=device,
        crop_size=cfg.eval.crop_size,
        stride_size=cfg.eval.stride_size,
        batch_size=cfg.eval.batch_size,
        threshold=cfg.eval.threshold,
        amp=cfg.train.amp,
        num_classes=cfg.model.num_classes,
        save_dir=save_dir,
    )
