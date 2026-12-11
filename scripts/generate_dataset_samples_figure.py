"""Generate a clean 8-class OIA-ODIR sample figure (raw vs FOV-cropped 224x224).

Uses deterministic, artifact-free, single-label fundus images from the official
OIA-ODIR Training Set and applies the exact ``preprocess_image`` routine (called on BGR
before converting to RGB for display) so the visualization matches the training pipeline.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eyevit5.data.preprocess import preprocess_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Deterministic single-label, artifact-free samples from OIA-ODIR Training Set
SAMPLE_SPECS: list[tuple[str, str, str, str]] = [
    ("(a)", "N", "Normal", "10_right.jpg"),
    ("(b)", "D", "Diabetic Retinopathy", "2_right.jpg"),
    ("(c)", "G", "Glaucoma", "153_left.jpg"),
    ("(d)", "C", "Cataract", "0_left.jpg"),
    ("(e)", "A", "AMD", "48_left.jpg"),
    ("(f)", "H", "Hypertension", "28_left.jpg"),
    ("(g)", "M", "Pathological Myopia", "18_left.jpg"),
    ("(h)", "O", "Others", "9_right.jpg"),
]


def build_dataset_samples_figure(
    img_dir: Path,
    out_path: Path,
    target_size: int = 224,
    threshold: int = 10,
    margin: int = 5,
    dpi: int = 300,
) -> Path:
    """Create the 8-class raw vs FOV-cropped comparison panel and save it to ``out_path``."""
    if not img_dir.exists():
        raise FileNotFoundError(f"Training image directory not found: {img_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.0, 12.6), dpi=dpi, facecolor="white")
    # Columns: [raw_L, crop_L, gutter, raw_R, crop_R] across 4 rows
    gs = GridSpec(
        4,
        5,
        figure=fig,
        width_ratios=[1.15, 0.92, 0.22, 1.15, 0.92],
        wspace=0.08,
        hspace=0.42,
    )

    for idx, (tag, code, name, fname) in enumerate(SAMPLE_SPECS):
        img_path = img_dir / fname
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read sample image: {img_path}")

        h_raw, w_raw = img_bgr.shape[:2]
        # Important: preprocess_image expects BGR so grayscale conversion matches training pipeline
        proc_bgr = preprocess_image(
            img_bgr,
            target_size=target_size,
            threshold=threshold,
            margin=margin,
            interpolation=cv2.INTER_LANCZOS4,
        )

        raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)

        row = idx // 2
        col_offset = 0 if (idx % 2 == 0) else 3

        # Invisible spanning axis for centered pair header
        ax_hdr = fig.add_subplot(gs[row, col_offset : col_offset + 2])
        ax_hdr.axis("off")
        ax_hdr.set_title(
            f"{tag} {name} ({code}) — {fname}",
            fontsize=11,
            fontweight="bold",
            pad=18,
            loc="center",
        )

        ax_raw = fig.add_subplot(gs[row, col_offset])
        ax_raw.imshow(raw_rgb)
        ax_raw.set_title(f"Citra Mentah ({w_raw}×{h_raw})", fontsize=9.2, pad=4)
        ax_raw.set_xticks([])
        ax_raw.set_yticks([])
        for spine in ax_raw.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#777777")
            spine.set_linewidth(0.8)

        ax_crop = fig.add_subplot(gs[row, col_offset + 1])
        ax_crop.imshow(proc_rgb)
        ax_crop.set_title(f"Crop FOV ({target_size}×{target_size})", fontsize=9.2, pad=4)
        ax_crop.set_xticks([])
        ax_crop.set_yticks([])
        for spine in ax_crop.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#777777")
            spine.set_linewidth(0.8)

    fig.subplots_adjust(left=0.03, right=0.97, top=0.94, bottom=0.03)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved 8-class OIA-ODIR sample figure to %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 8-class OIA-ODIR sample panel (raw vs 224x224 FOV crop)"
    )
    parser.add_argument(
        "--img-dir",
        type=str,
        default="D:/Proposal/OIA-ODIR/Training Set/Images",
        help="Path to OIA-ODIR Training Set Images directory",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="D:/Project TA/prism-uploads/contoh-dataset-oia-odir-8kelas.png",
        help="Output PNG path for the 8-class sample panel",
    )
    parser.add_argument("--target-size", type=int, default=224, help="Processed resolution (default 224)")
    parser.add_argument("--threshold", type=int, default=10, help="Grayscale FOV threshold (default 10)")
    parser.add_argument("--margin", type=int, default=5, help="FOV bounding box margin (default 5)")
    args = parser.parse_args()

    build_dataset_samples_figure(
        img_dir=Path(args.img_dir),
        out_path=Path(args.out),
        target_size=args.target_size,
        threshold=args.threshold,
        margin=args.margin,
    )


if __name__ == "__main__":
    main()
