"""Unit tests for class-weighted BCE loss."""

import numpy as np
import pytest
import torch

from eyevit5.train.losses import compute_pos_weights, get_loss_fn


def test_pos_weights_calculation():
    # 100 samples, 8 classes with distinct positive rates
    np.random.seed(42)
    labels = np.random.binomial(1, [0.8, 0.4, 0.1, 0.05, 0.05, 0.03, 0.04, 0.2], size=(100, 8))

    weights = compute_pos_weights(labels, mode="full")
    assert weights.shape == (8,)
    assert (weights > 0).all()

    # Rare classes should have higher pos_weight than common classes
    # Class 0 has 80% positives, class 5 has 3% positives
    assert weights[5] > weights[0]

    weights_sqrt = compute_pos_weights(labels, mode="sqrt")
    assert weights_sqrt.shape == (8,)
    assert (weights_sqrt > 0).all()
    assert np.allclose(weights_sqrt.numpy(), np.sqrt(weights.numpy()))


def test_loss_fn_forward():
    pos_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    loss_fn = get_loss_fn(pos_weights)

    logits = torch.randn(4, 8, requires_grad=True)
    targets = torch.randint(0, 2, (4, 8)).float()

    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None
