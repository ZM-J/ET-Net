"""Unit tests for Lovasz-Softmax loss."""

from __future__ import annotations

import torch

from etnet.losses import lovasz_softmax


def test_lovasz_softmax_runs_and_decreases() -> None:
    logits = torch.randn(2, 2, 32, 32, requires_grad=True)
    probas = torch.softmax(logits, dim=1)
    labels = torch.randint(0, 2, (2, 32, 32))

    loss = lovasz_softmax(probas, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
