"""Attention x Gradient xAI implementation for ViT-5 Small.

Based on Equation 3.6 of the proposal:
    R_c = ReLU( A ⊙ ∂s_c/∂A )

References:
1. Chefer et al., "Generic Attention-model Explainability for Interpreting Bi-modal
   and Encoder-Decoder Transformers", ICCV 2021.
2. Chefer et al., "Transformer Interpretability Beyond Attention Visualization", CVPR 2021.
"""

import logging
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eyevit5.constants import GRID_SIZE, NUM_PATCHES, NUM_REGISTERS

logger = logging.getLogger(__name__)


class ViT5AttentionGradientExplainer:
    """Explainer for ViT-5 using Attention x Gradient (Equation 3.6).

    Captures attention maps and attention gradients for all transformer blocks,
    then aggregates them via rollout or the last block.
    """

    def __init__(self, model: nn.Module):
        """
        Parameters
        ----------
        model : ViT5Classifier instance (must be in eval mode for explanation)
        """
        self.model = model
        self.model.eval()

        self.attn_maps: list[torch.Tensor] = []
        self.attn_grads: dict[int, torch.Tensor] = {}
        self.hooks = []
        self._patched_forwards = {}

        self._setup_hooks()

    def _set_grad(self, idx: int, grad: torch.Tensor):
        """Store captured attention gradient keyed by forward map index."""
        self.attn_grads[idx] = grad

    def _setup_hooks(self):
        """Monkeypatch attention blocks to capture attention maps and register gradient hooks."""
        blocks = self.model.backbone.blocks

        for i, blk in enumerate(blocks):
            attn_mod = blk.attn
            self._patched_forwards[i] = attn_mod.forward

            def make_forward(block_idx, orig_forward, attn_module):
                def hooked_forward(x):
                    B, N, C = x.shape
                    reg_idx = N - attn_module.num_registers

                    qkv = attn_module.qkv(x).reshape(B, N, 3, attn_module.num_heads, C // attn_module.num_heads)
                    q, k, v = qkv.unbind(dim=2)

                    if attn_module.qk_norm:
                        qk_dtype = q.dtype
                        q = attn_module.q_norm(q).to(qk_dtype)
                        k = attn_module.k_norm(k).to(qk_dtype)

                    if attn_module.rope is not None:
                        q = torch.cat((q[:, :1], attn_module.rope(q[:, 1:reg_idx]), q[:, reg_idx:]), dim=1)
                        k = torch.cat((k[:, :1], attn_module.rope(k[:, 1:reg_idx]), k[:, reg_idx:]), dim=1)
                    if attn_module.rope_reg is not None:
                        q = torch.cat((q[:, :1], q[:, 1:reg_idx], attn_module.rope_reg(q[:, reg_idx:])), dim=1)
                        k = torch.cat((k[:, :1], k[:, 1:reg_idx], attn_module.rope_reg(k[:, reg_idx:])), dim=1)

                    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                    q = q * attn_module.scale
                    attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)

                    # Save attention map with an index-bound hook to capture gradients
                    map_idx = len(self.attn_maps)
                    self.attn_maps.append(attn)
                    attn.register_hook(lambda grad, idx=map_idx: self._set_grad(idx, grad))

                    attn_dropped = attn_module.attn_drop(attn)
                    out = (attn_dropped @ v).transpose(1, 2).reshape(B, N, C)
                    out = attn_module.proj(out)
                    out = attn_module.proj_drop(out)
                    return out

                return hooked_forward

            attn_mod.forward = make_forward(i, attn_mod.forward, attn_mod)

    def remove_hooks(self):
        """Restore original forward methods."""
        blocks = self.model.backbone.blocks
        for i, blk in enumerate(blocks):
            if i in self._patched_forwards:
                blk.attn.forward = self._patched_forwards[i]
        self._patched_forwards.clear()

    @staticmethod
    def _aggregate_to_grid(
        attn_maps: list[torch.Tensor],
        grads: list[torch.Tensor],
        aggregation: str,
        device: torch.device,
    ) -> np.ndarray:
        """Aggregate Attention x Gradient across blocks into a normalized 2D patch grid."""
        N = attn_maps[0].shape[-1]

        if aggregation == "rollout":
            R = torch.eye(N, device=device).unsqueeze(0)  # (1, N, N)
            for A, grad in zip(attn_maps, grads):
                A_grad = torch.clamp(A * grad, min=0.0)   # (B, H, N, N)
                A_bar = A_grad.mean(dim=1)                # (B, N, N)
                R = R + torch.bmm(A_bar, R)
            attributions = R[0]
        elif aggregation == "last_block":
            A_last = attn_maps[-1]
            grad_last = grads[-1]
            A_grad = torch.clamp(A_last * grad_last, min=0.0)
            A_bar = A_grad.mean(dim=1)
            attributions = A_bar[0]
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")

        # Extract CLS row, ONLY patch columns (excluding CLS at idx 0 and register tokens at end)
        total_tokens = attributions.shape[-1]
        num_patches = total_tokens - 1 - NUM_REGISTERS
        grid_size = int(round(num_patches ** 0.5))
        assert grid_size * grid_size == num_patches, f"num_patches {num_patches} is not square!"

        cls_to_patches = attributions[0, 1 : 1 + num_patches]
        grid = cls_to_patches.reshape(grid_size, grid_size).detach().cpu().numpy()

        grid_min = grid.min()
        grid_max = grid.max()
        if grid_max - grid_min > 1e-8:
            grid = (grid - grid_min) / (grid_max - grid_min)
        else:
            grid = np.zeros_like(grid)

        return grid

    def generate_explanation(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        aggregation: str = "rollout",
    ) -> np.ndarray:
        """Generate Attention x Gradient heatmap for target_class (monocular input)."""
        self.attn_maps.clear()
        self.attn_grads.clear()

        # Forward pass in fp32
        input_tensor = input_tensor.float().requires_grad_(False)
        self.model.zero_grad()

        logits = self.model(input_tensor)
        score = logits[0, target_class]
        score.backward()

        num_blocks = len(self.attn_maps)
        if num_blocks == 0 or len(self.attn_grads) == 0:
            raise RuntimeError("No attention maps or gradients were captured!")

        grads = [
            self.attn_grads.get(i, torch.zeros_like(self.attn_maps[i]))
            for i in range(num_blocks)
        ]
        return self._aggregate_to_grid(self.attn_maps, grads, aggregation, input_tensor.device)


def compute_attn_grad_cam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int,
    aggregation: str = "rollout",
) -> np.ndarray:
    """Convenience helper to compute monocular attribution grid."""
    explainer = ViT5AttentionGradientExplainer(model)
    try:
        heatmap = explainer.generate_explanation(
            input_tensor=image_tensor,
            target_class=target_class,
            aggregation=aggregation,
        )
    finally:
        explainer.remove_hooks()
    return heatmap
