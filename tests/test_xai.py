"""Unit tests for Attention x Gradient xAI module."""

import numpy as np
import pytest
import torch

from eyevit5.constants import NUM_LABELS

pytest.importorskip("timm")
pytest.importorskip("einops")
from eyevit5.models.classifier import ViT5Classifier
from eyevit5.xai.attn_grad import ViT5AttentionGradientExplainer, compute_attn_grad_cam


def test_xai_heatmap_shape_and_range():
    model = ViT5Classifier(num_labels=NUM_LABELS, drop=0.0, drop_path=0.0)
    model.eval()

    x = torch.randn(1, 3, 224, 224)

    # Compute heatmap for class 1
    heatmap = compute_attn_grad_cam(model, x, target_class=1, aggregation="rollout")

    # Shape must be 14x14
    assert heatmap.shape == (14, 14)
    # Range in [0, 1]
    assert np.all(heatmap >= 0.0)
    assert np.all(heatmap <= 1.0)
    # Not NaN
    assert not np.isnan(heatmap).any()


def test_xai_hook_does_not_change_logits():
    model = ViT5Classifier(num_labels=NUM_LABELS, drop=0.0, drop_path=0.0)
    model.eval()

    x = torch.randn(1, 3, 224, 224)

    # Original forward
    with torch.no_grad():
        orig_logits = model(x).clone()

    # With explainer attached
    explainer = ViT5AttentionGradientExplainer(model)
    hooked_logits = model(x).clone()
    explainer.remove_hooks()

    # Logits must be identical
    assert torch.allclose(orig_logits, hooked_logits, atol=1e-5)


def test_xai_vit5_base_heatmap_shape_and_range():
    model = ViT5Classifier(num_labels=NUM_LABELS, drop=0.0, drop_path=0.0, model_name="vit5_base")
    model.eval()

    x = torch.randn(1, 3, 224, 224)
    heatmap = compute_attn_grad_cam(model, x, target_class=1, aggregation="rollout")

    assert heatmap.shape == (14, 14)
    assert np.all(heatmap >= 0.0)
    assert np.all(heatmap <= 1.0)
    assert not np.isnan(heatmap).any()
