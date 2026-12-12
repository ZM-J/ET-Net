"""Evaluation metrics and ROC curve plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def compute_segmentation_metrics(
    pred_probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute standard retinal vessel segmentation metrics.

    Args:
        pred_probs: 1D array of foreground probabilities in [0, 1].
        labels: 1D array of binary ground-truth labels {0, 1}.
        threshold: Binarization threshold.
    """
    auc = float(roc_auc_score(labels, pred_probs))
    y_pred = (pred_probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels.astype(np.int64), y_pred, labels=[0, 1]).ravel()

    total = tn + fp + fn + tp
    acc = float((tp + tn) / total) if total > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    dice = float(2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    iou_fg = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    iou_bg = float(tn / (tn + fp + fn)) if (tn + fp + fn) > 0 else 0.0
    miou = 0.5 * (iou_fg + iou_bg)

    return {
        "auc": auc,
        "accuracy": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "dice": dice,
        "iou_fg": iou_fg,
        "miou": miou,
    }


def _binary_dice_and_iou(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    tp = int(np.sum(pred & target))
    fp = int(np.sum(pred & (~target)))
    fn = int(np.sum((~pred) & target))
    dice = float(2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    return dice, iou


def compute_od_oc_metrics(
    pred_classes: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute Optic Disc (OD = class >= 1) and Optic Cup (OC = class == 2) metrics."""
    pred_classes = pred_classes.astype(np.int64)
    labels = labels.astype(np.int64)

    dice_oc, _ = _binary_dice_and_iou(pred_classes == 2, labels == 2)
    dice_od, _ = _binary_dice_and_iou(pred_classes >= 1, labels >= 1)

    ious: list[float] = []
    for cls_id in (0, 1, 2):
        _, cls_iou = _binary_dice_and_iou(pred_classes == cls_id, labels == cls_id)
        ious.append(cls_iou)

    acc = float(np.mean(pred_classes == labels)) if labels.size > 0 else 0.0
    miou = float(np.mean(ious))
    return {
        "auc": 0.0,
        "accuracy": acc,
        "sensitivity": 0.0,
        "specificity": 0.0,
        "dice_oc": dice_oc,
        "dice_od": dice_od,
        "dice": 0.5 * (dice_oc + dice_od),
        "miou": miou,
    }


def save_roc_curve(
    pred_probs: np.ndarray,
    labels: np.ndarray,
    save_path: str | Path,
) -> float:
    """Plot and save the ROC curve, returning the AUC score."""
    fpr, tpr, _ = roc_curve(labels, pred_probs)
    auc = float(roc_auc_score(labels, pred_probs))

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.plot(fpr, tpr, linewidth=2, label=f"ET-Net (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return auc
