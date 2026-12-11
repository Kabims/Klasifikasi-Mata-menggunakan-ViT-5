"""Unit tests for ViT-5 Small architecture and classifier forward pass."""

import pytest
import torch

from eyevit5.constants import EMBED_DIM, NUM_LABELS

pytest.importorskip("timm")
pytest.importorskip("einops")
from eyevit5.models.classifier import ViT5Classifier


def test_vit5_classifier_forward():
    model = ViT5Classifier(num_labels=NUM_LABELS, drop=0.3, drop_path=0.0)
    model.eval()

    # Batch of 2 images (B=2, C=3, H=224, W=224)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)

    # Check shape
    assert logits.shape == (2, NUM_LABELS)

    # Sigmoid output in [0, 1]
    probs = torch.sigmoid(logits)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_no_weight_decay_parameters():
    model = ViT5Classifier(num_labels=NUM_LABELS)
    nwd = model.no_weight_decay()
    assert any("pos_embed" in name for name in nwd)
    assert any("cls_token" in name for name in nwd)
    assert any("reg_token" in name for name in nwd)


def test_vit5_base_classifier_forward():
    model = ViT5Classifier(num_labels=NUM_LABELS, drop=0.3, drop_path=0.0, model_name="vit5_base")
    model.eval()
    assert model.backbone.embed_dim == 768

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (2, NUM_LABELS)
    probs = torch.sigmoid(logits)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
