"""Generate the clean system workflow diagram (Gambar 3.1) for Chapter III.

Draws an unambiguous 2-row workflow where FOV cropping and 224x224 resizing
precede the patient-level dataset split, and Z-Score normalization statistics
plus data augmentation are performed exclusively from the training split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

DEFAULT_OUTPUT_PATH = Path(r"D:\Project TA\figures\FlowChartProposal.drawio.png")


def _draw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#111827",
    sub_color: str = "#374151",
) -> None:
    """Draw a rounded rectangle node centered at (cx, cy) with title and subtitle."""
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy + h * 0.22,
        title,
        ha="center",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        cx,
        cy - h * 0.17,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.6,
        linespacing=1.25,
        color=sub_color,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    ls: str = "-",
    lw: float = 1.6,
    rad: float = 0.0,
) -> None:
    """Draw a clean directional arrow between two points."""
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5.5,head_width=3.6",
        color=color,
        linestyle=ls,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)


def build_flowchart(output_path: Path, dpi: int = 300) -> None:
    """Build and save the Chapter III system workflow figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12.2, 4.7), dpi=dpi, facecolor="white")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.65, 5.05)
    ax.axis("off")

    bw = 2.55
    bh = 1.28
    xs = [1.50, 4.55, 7.60, 10.65]
    y_top = 4.25
    y_bot = 1.45

    # Row 1: Left -> Right
    _draw_box(
        ax,
        xs[0],
        y_top,
        bw,
        bh,
        "1. Input Dataset OIA-ODIR",
        "10.000 Citra Fundus RGB\n& Kata Kunci Kiri/Kanan",
        fc="#FEF3C7",
        ec="#D97706",
    )
    _draw_box(
        ax,
        xs[1],
        y_top,
        bw,
        bh,
        "2. Penyaringan & Label",
        "Hapus Non-Fundus (5 Citra)\n9.995 Citra, 8 Kelas N–O",
        fc="#E0F2FE",
        ec="#0284C7",
    )
    _draw_box(
        ax,
        xs[2],
        y_top,
        bw,
        bh,
        "3. Prapemrosesan Citra",
        "FOV Cropping (>10, margin 5)\n& Resize 224×224 Lanczos",
        fc="#E0F2FE",
        ec="#0284C7",
    )
    _draw_box(
        ax,
        xs[3],
        y_top,
        bw,
        bh,
        "4. Pembagian Tingkat Pasien",
        "Train (6.997) | Val (998)\n& Test On-site (2.000)",
        fc="#EDE9FE",
        ec="#7C3AED",
    )

    # Row 2: Right -> Left serpentine continuation (clear numbered order 5 -> 6 -> 7 -> 8)
    _draw_box(
        ax,
        xs[3],
        y_bot,
        bw,
        bh,
        "5. Normalisasi & Augmentasi",
        "Z-Score μ, σ khusus Train\nAugmentasi hanya pada Train",
        fc="#DCFCE7",
        ec="#16A34A",
    )
    _draw_box(
        ax,
        xs[2],
        y_bot,
        bw,
        bh,
        "6. Pelatihan ViT-5 Small",
        "Fine-Tuning 224×224 RGB\nSqrt-Weighted BCE + AdamW",
        fc="#FCE7F3",
        ec="#DB2777",
    )
    _draw_box(
        ax,
        xs[1],
        y_bot,
        bw,
        bh,
        "7. Penalaan Threshold (Val)",
        "Grid τ* [0,05–0,98]\nBatas presisi min. 0,15",
        fc="#FEF9C3",
        ec="#CA8A04",
    )
    _draw_box(
        ax,
        xs[0],
        y_bot,
        bw,
        bh,
        "8. Evaluasi & xAI (Test)",
        "Macro F1, AUC, Kappa, ODIR\n& Heatmap Attention × Grad",
        fc="#DBEAFE",
        ec="#2563EB",
    )

    # Primary flow arrows
    for i in range(3):
        _draw_arrow(ax, (xs[i] + bw / 2.0 + 0.03, y_top), (xs[i + 1] - bw / 2.0 - 0.03, y_top))

    # Down arrow from step 4 to step 5
    _draw_arrow(ax, (xs[3], y_top - bh / 2.0 - 0.03), (xs[3], y_bot + bh / 2.0 + 0.03))

    # Row 2 arrows: Right -> Left (5 -> 6 -> 7 -> 8)
    for i in [3, 2, 1]:
        _draw_arrow(ax, (xs[i] - bw / 2.0 - 0.03, y_bot), (xs[i - 1] + bw / 2.0 + 0.03, y_bot))

    # Dashed bypass arrow from Step 3 (pre-normalized 224x224 RGB) to Step 8 (xAI overlay)
    # Routed cleanly through the middle corridor between top and bottom rows
    y_mid = (y_top + y_bot) / 2.0
    ax.plot(
        [xs[2], xs[2], xs[0]],
        [y_top - bh / 2.0 - 0.03, y_mid, y_mid],
        color="#64748B",
        linestyle="--",
        linewidth=1.35,
        zorder=1,
    )
    _draw_arrow(
        ax,
        (xs[0], y_mid),
        (xs[0], y_bot + bh / 2.0 + 0.03),
        color="#64748B",
        ls="--",
        lw=1.35,
    )
    ax.text(
        (xs[0] + xs[2]) / 2.0,
        y_mid + 0.14,
        "Salinan citra crop RGB 224×224 pra-normalisasi untuk visualisasi overlay xAI",
        ha="center",
        va="bottom",
        fontsize=8.6,
        style="italic",
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9),
        zorder=5,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(output_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate Chapter III system workflow figure.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    build_flowchart(output_path=args.output, dpi=args.dpi)
    print(f"Saved flowchart to: {args.output}")


if __name__ == "__main__":
    main()
