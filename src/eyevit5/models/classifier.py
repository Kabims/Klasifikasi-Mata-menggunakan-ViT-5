"""ViT-5 multi-label classifier for ODIR-5K (§6 of proposal)."""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

try:
    from timm.models.layers import trunc_normal_
except ImportError:
    from timm.layers import trunc_normal_

from eyevit5.constants import NUM_LABELS
from eyevit5.models.vit5_loader import load_pretrained_weights, vit5_base, vit5_small

logger = logging.getLogger(__name__)


def _build_vit5_backbone(model_name: str, img_size: int, drop_path: float):
    """Instantiate ViT-5 Small or ViT-5 Base backbone."""
    builders = {
        "vit5_small": vit5_small,
        "vit5_base": vit5_base,
    }
    if model_name not in builders:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {list(builders)}.")
    return builders[model_name](
        img_size=img_size,
        num_classes=0,       # Identity head → output (B, embed_dim)
        drop_rate=0.0,       # Avoid F.dropout bug in original code
        drop_path_rate=drop_path,
    )


class ViT5Classifier(nn.Module):
    """ViT-5 (Small / Base) + linear classification head for multi-label ODIR-5K.

    Architecture (from Tabel 3.2 proposal):
    - Backbone: ViT-5 Small (embed_dim=384, heads=6) or ViT-5 Base (embed_dim=768, heads=12)
    - Head: Dropout(0.3) → Linear(embed_dim, num_labels)
    - Output: raw logits (sigmoid applied only during inference/metrics)
    """

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        drop: float = 0.3,
        drop_path: float = 0.05,
        pretrained_path: Optional[str | Path] = None,
        img_size: int = 224,
        model_name: str = "vit5_small",
    ):
        super().__init__()
        self.img_size = img_size
        self.model_name = model_name
        self.backbone = _build_vit5_backbone(model_name, img_size=img_size, drop_path=drop_path)

        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(self.backbone.embed_dim, num_labels),
        )

        # Initialize head
        trunc_normal_(self.head[1].weight, std=0.02)
        nn.init.constant_(self.head[1].bias, 0.0)

        # Load pretrained weights if provided
        if pretrained_path is not None:
            load_pretrained_weights(self.backbone, pretrained_path)
            logger.info("Loaded pretrained %s weights", model_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits (B, num_labels)."""
        features = self.backbone(x)   # (B, 384) — CLS token
        logits = self.head(features)   # (B, num_labels)
        return logits

    def no_weight_decay(self):
        """Parameters that should not have weight decay.
        Includes backbone params + LayerScale gamma params.
        """
        nwd = set()
        # From backbone
        for name in self.backbone.no_weight_decay():
            nwd.add(f"backbone.{name}")
        # LayerScale gamma parameters
        for name, _ in self.named_parameters():
            if "gamma_" in name:
                nwd.add(name)
        return nwd
