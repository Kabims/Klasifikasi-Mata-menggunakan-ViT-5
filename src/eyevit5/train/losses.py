"""Loss functions for multi-label ocular disease classification.

Includes:
1. Class-weighted Binary Cross-Entropy with Logits (Proposal §3.5 & Tabel 3.2).
2. Asymmetric Loss (ASL) for Multi-Label Classification (Ridnik et al., ICCV 2021).
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for Multi-Label Classification (Ridnik et al., ICCV 2021).

    Decouples focusing parameters for positive and negative samples (gamma_pos, gamma_neg)
    and introduces probability margin clipping to eliminate easy negative gradients.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.reduction = reduction

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C) raw logits (pre-sigmoid)
        y : (B, C) binary ground-truth labels {0, 1}
        """
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid

        # Asymmetric Clipping on negative probabilities
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        # Basic Binary Cross Entropy components
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # Asymmetric Focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * y
            pt1 = xs_neg * (1.0 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * one_sided_w

        loss = -loss
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def compute_pos_weights(
    train_labels: np.ndarray,
    mode: str = "full",
    clip_max: Optional[float] = None,
) -> torch.Tensor:
    """Compute pos_weight for BCEWithLogitsLoss from training labels.

    Parameters
    ----------
    train_labels : np.ndarray of shape (N, C) containing binary {0, 1}
    mode : 'full' (neg/pos), 'sqrt' (sqrt(neg/pos)), or 'none' (ones)
    clip_max : optional upper clamp limit for extreme weights

    Returns
    -------
    torch.Tensor of shape (C,)
    """
    n_samples, n_classes = train_labels.shape
    pos_counts = train_labels.sum(axis=0)
    neg_counts = n_samples - pos_counts

    # Prevent division by zero
    pos_counts = np.maximum(pos_counts, 1.0)
    weights = neg_counts / pos_counts

    if mode == "sqrt":
        weights = np.sqrt(weights)
    elif mode == "none":
        weights = np.ones_like(weights)

    if clip_max is not None:
        weights = np.clip(weights, a_min=1.0, a_max=clip_max)

    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    logger.info("Computed class pos_weights (%s mode): %s", mode, weights_tensor.tolist())
    return weights_tensor


def get_loss_fn(
    pos_weights_or_type: Optional[torch.Tensor | str] = None,
    pos_weights: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    loss_type: str = "class_weighted_bce",
    asl_gamma_neg: float = 4.0,
    asl_gamma_pos: float = 0.0,
    asl_clip: float = 0.05,
) -> nn.Module:
    """Build loss function (BCEWithLogitsLoss or AsymmetricLoss)."""
    if isinstance(pos_weights_or_type, torch.Tensor):
        pos_weights = pos_weights_or_type
    elif isinstance(pos_weights_or_type, str):
        loss_type = pos_weights_or_type

    if str(loss_type).lower() == "asl":
        logger.info(
            "Using Asymmetric Loss (ASL): gamma_neg=%.1f, gamma_pos=%.1f, clip=%.2f",
            asl_gamma_neg,
            asl_gamma_pos,
            asl_clip,
        )
        return AsymmetricLoss(
            gamma_neg=asl_gamma_neg,
            gamma_pos=asl_gamma_pos,
            clip=asl_clip,
        )

    if pos_weights is not None:
        if device is not None:
            pos_weights = pos_weights.to(device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    return nn.BCEWithLogitsLoss()
