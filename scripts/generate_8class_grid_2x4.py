"""Generate a 2x4 composite figure of representative 8-class OIA-ODIR fundus images.

Reads 8 verified pure single-label fundus images (one per class in N, D, G, C,
A, H, M, O), performs uniform square FOV cropping with thin symmetric padding,
and arranges them in a clean 2-row by 4-column high-resolution (300 DPI) grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_IMAGES_DIR = Path(r"D:\Proposal\OIA-ODIR\Training Set\Images")
DEFAULT_OUTPUT_PATH = Path(r"D:\Project TA\figures\contoh-dataset-8kelas.png")

SAMPLES: list[tuple[str, str, str]] = [
    ("N", "1_left.jpg", "(a) Normal (N)"),
    ("D", "26_left.jpg", "(b) Diabetic\nRetinopathy (D)"),
    ("G", "583_right.jpg", "(c) Glaucoma (G)"),
    ("C", "103_left.jpg", "(d) Cataract (C)"),
    ("A", "43_left.jpg", "(e) AMD (A)"),
    ("H", "23_left.jpg", "(f) Hypertension (H)"),
    ("M", "35_left.jpg", "(g) Pathological\nMyopia (M)"),
    ("O", "6_left.jpg", "(h) Others (O)"),
]


def crop_square_fov(
    bgr: np.ndarray,
    threshold: int = 10,
    border_frac: float = 0.015,
    out_size: int = 600,
) -> np.ndarray:
    """Crop the fundus FOV bounding box and center-pad symmetrically to a square RGB tile."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > threshold
    ys, xs = np.nonzero(mask)
    if len(ys) == 0 or len(xs) == 0:
        raise ValueError("Empty foreground mask when cropping FOV.")

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cropped = bgr[y0 : y1 + 1, x0 : x1 + 1]

    ch, cw = cropped.shape[:2]
    side = max(ch, cw)
    pad = max(8, int(round(border_frac * side)))
    canvas_side = side + 2 * pad

    canvas = np.zeros((canvas_side, canvas_side, 3), dtype=np.uint8)
    y_off = (canvas_side - ch) // 2
    x_off = (canvas_side - cw) // 2
    canvas[y_off : y_off + ch, x_off : x_off + cw] = cropped

    resized_bgr = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)


def build_grid_figure(
    images_dir: Path,
    output_path: Path,
    tile_size: int = 600,
    dpi: int = 300,
) -> None:
    """Build and save the 2x4 composite image with readable sub-labels below each panel."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(6.0, 3.7),
        dpi=dpi,
        facecolor="white",
    )
    fig.patch.set_facecolor("white")

    for ax, (_, filename, label) in zip(axes.flat, SAMPLES):
        img_path = images_dir / filename
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read fundus image: {img_path}")

        tile_rgb = crop_square_fov(bgr, out_size=tile_size)
        ax.imshow(tile_rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(
            0.5,
            -0.04,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="semibold",
            color="#111111",
        )

    fig.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.10,
        wspace=0.07,
        hspace=0.30,
    )
    fig.savefig(
        output_path,
        dpi=dpi,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate 2x4 8-class OIA-ODIR representative fundus figure."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Directory containing raw OIA-ODIR fundus images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output PNG path for the 2x4 composite figure.",
    )
    parser.add_argument("--tile-size", type=int, default=600)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    build_grid_figure(
        images_dir=args.images_dir,
        output_path=args.output,
        tile_size=args.tile_size,
        dpi=args.dpi,
    )
    print(f"Saved 2x4 8-class composite figure to: {args.output}")


if __name__ == "__main__":
    main()

