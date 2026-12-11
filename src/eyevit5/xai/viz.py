"""Visualization utilities for xAI heatmaps and overlays."""

import logging
from pathlib import Path
from typing import Optional, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np

from eyevit5.constants import LABEL_NAMES, LABELS

logger = logging.getLogger(__name__)


def generate_heatmap_overlay(
    raw_rgb_image: np.ndarray,
    attribution_14x14: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> tuple[np.ndarray, np.ndarray]:
    """Upsample 14x14 attribution grid and generate overlay on un-normalized RGB image.

    Parameters
    ----------
    raw_rgb_image : (H, W, 3) uint8 image in RGB format (NOT z-scored)
    attribution_14x14 : (14, 14) float numpy array in [0, 1]
    alpha : overlay blending factor

    Returns
    -------
    (heatmap_rgb, overlay_rgb)
    """
    h, w = raw_rgb_image.shape[:2]

    # Bicubic upsampling of attribution grid to image resolution
    upsampled = cv2.resize(
        attribution_14x14.astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    # Clip to [0, 1]
    upsampled = np.clip(upsampled, 0.0, 1.0)
    upsampled_uint8 = (upsampled * 255).astype(np.uint8)

    # Apply colormap (cv2 colormaps expect BGR or uint8 grayscale, output BGR)
    colored_bgr = cv2.applyColorMap(upsampled_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Overlay
    raw_float = raw_rgb_image.astype(np.float32)
    heat_float = heatmap_rgb.astype(np.float32)
    overlay = (1.0 - alpha) * raw_float + alpha * heat_float
    overlay_rgb = np.clip(overlay, 0, 255).astype(np.uint8)

    return heatmap_rgb, overlay_rgb


def plot_xai_panel(
    raw_rgb_image: np.ndarray,
    attribution_14x14: np.ndarray,
    image_id: str,
    target_class: int | str,
    target_prob: float,
    ground_truth_labels: list[str],
    alpha: float = 0.45,
    aggregation_mode: str = "rollout",
) -> plt.Figure:
    """Create a 3-column panel: [Crop Fundus | Heatmap | Overlay]."""
    if isinstance(target_class, int):
        target_lbl = LABELS[target_class]
    else:
        target_lbl = target_class

    disease_name = LABEL_NAMES.get(target_lbl, target_lbl)
    gt_str = ", ".join(ground_truth_labels) if ground_truth_labels else "None"

    heatmap_rgb, overlay_rgb = generate_heatmap_overlay(
        raw_rgb_image=raw_rgb_image,
        attribution_14x14=attribution_14x14,
        alpha=alpha,
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=150)

    axes[0].imshow(raw_rgb_image)
    axes[0].set_title(f"Crop Fundus ({raw_rgb_image.shape[0]}×{raw_rgb_image.shape[1]})", fontsize=11)
    axes[0].axis("off")

    im1 = axes[1].imshow(heatmap_rgb)
    axes[1].set_title(f"Attention × Gradient ({aggregation_mode})", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(overlay_rgb)
    axes[2].set_title(f"Overlay (α={alpha})", fontsize=11)
    axes[2].axis("off")

    fig.suptitle(
        f"Image: {image_id} | Target: {disease_name} [{target_lbl}] (Prob: {target_prob:.3f})\n"
        f"Ground Truth: [{gt_str}]",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    return fig


def save_xai_visualization(
    fig: plt.Figure,
    output_path: str | Path,
):
    """Save matplotlib figure to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved xAI panel to %s", output_path)
