"""Lovasz-Softmax loss (adapted from https://github.com/bermanmaxim/LovaszSoftmax)."""

from __future__ import annotations

from itertools import filterfalse

import torch
import torch.nn.functional as F


def _mean(values: list[torch.Tensor] | tuple[torch.Tensor, ...], ignore_nan: bool = False) -> torch.Tensor:
    val_iter = iter(values)
    if ignore_nan:
        val_iter = filterfalse(torch.isnan, val_iter)
    try:
        n = 1
        acc = next(val_iter)
    except StopIteration:
        raise ValueError("Empty mean")
    for n, v in enumerate(val_iter, 2):
        acc = acc + v
    if n == 1:
        return acc
    return acc / n


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute gradient of the Lovasz extension w.r.t. sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def flatten_probas(
    probas: torch.Tensor, labels: torch.Tensor, ignore: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten predictions [B, C, H, W] and labels [B, H, W] in the batch."""
    if probas.dim() == 3:
        probas = probas.unsqueeze(1)
    num_classes = probas.size(1)
    probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, num_classes)
    labels = labels.view(-1)
    if ignore is None:
        return probas, labels
    valid = labels != ignore
    return probas[valid], labels[valid]


def lovasz_softmax_flat(
    probas: torch.Tensor, labels: torch.Tensor, classes: str | list[int] = "present"
) -> torch.Tensor:
    """Multi-class Lovasz-Softmax loss on flattened probabilities."""
    if probas.numel() == 0:
        return probas * 0.0
    num_classes = probas.size(1)
    losses: list[torch.Tensor] = []
    class_to_sum = list(range(num_classes)) if classes in ("all", "present") else classes
    for c in class_to_sum:
        fg = (labels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        class_pred = probas[:, 0] if num_classes == 1 else probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm.data]
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    return _mean(losses)


def lovasz_softmax(
    probas: torch.Tensor,
    labels: torch.Tensor,
    classes: str | list[int] = "present",
    per_image: bool = False,
    ignore: int | None = None,
) -> torch.Tensor:
    """Multi-class Lovasz-Softmax loss.

    Args:
        probas: Class probabilities [B, C, H, W] in [0, 1].
        labels: Ground-truth labels [B, H, W].
        classes: 'all', 'present', or list of class indices.
        per_image: Compute loss per image instead of per batch.
        ignore: Optional void class index to ignore.
    """
    probas = probas.float()
    if per_image:
        loss = _mean(
            [
                lovasz_softmax_flat(
                    *flatten_probas(prob.unsqueeze(0), lab.unsqueeze(0), ignore), classes=classes
                )
                for prob, lab in zip(probas, labels)
            ]
        )
    else:
        loss = lovasz_softmax_flat(*flatten_probas(probas, labels, ignore), classes=classes)
    return loss


def dice_loss(probas: torch.Tensor, labels: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """Binary Dice loss on foreground channel 1."""
    fg_prob = probas[:, 1].float()
    fg_true = (labels == 1).float()
    intersection = (fg_prob * fg_true).sum()
    return 1.0 - (2.0 * intersection + smooth) / (fg_prob.sum() + fg_true.sum() + smooth)


__all__ = ["F", "dice_loss", "lovasz_softmax"]
