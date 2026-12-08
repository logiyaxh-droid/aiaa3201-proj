# -*- coding: utf-8 -*-
"""Build upgraded 2-row x 6-col CVPR Teaser (Figure 1) contrasting:
  Row 1 (Compressed REDS-Real, HF-starved):
    GT | RealBasicVSR | DOVE (5B) | OSEDiff (1.3B) | RBV WSI (1x) | RVF WSI (1x)
  Row 2 (Optical MVSR4x #263, HF-overshot):
    GT | RBV Base (0,0) | Fixed WSI (0.5,1.0) [ringing] | AdaWSI-Phys (1x) | Head Re-Cal (1x) | AdaSoup-ReCal (1x) [clean]

Directly shows BOTH halves of the paper's core story in one glance:
  (1) Why 1-pass decoupled WSI beats 5B/1.3B diffusion on compressed footage;
  (2) Why fixed WSI causes ringing on optical blur and why input-adaptive AdaWSI / AdaSoup-ReCal is essential.
"""
from __future__ import annotations

import argparse
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_ORIG_TEASER = os.path.join(REPO_ROOT, "paper", "fig", "fig_teaser_2row.png")
QUAL_PNG = os.path.join(REPO_ROOT, "results", "figures", "adaptive_wsi", "fig_qualitative_mvsr_vlq.png")
OUT_PDF = os.path.join(REPO_ROOT, "paper", "fig", "fig_teaser_2row.pdf")
OUT_PNG = os.path.join(REPO_ROOT, "paper", "fig", "fig_teaser_2row.png")


def extract_row1_reds(orig_teaser: str) -> list[np.ndarray]:
    """Slice Row 1 (brick wall & pipes) from unified REDS-Real teaser (6 flush tiles)."""
    arr = np.asarray(Image.open(orig_teaser).convert("RGB"))
    # Row 1 band is y=398..741, x=3..2061 (6 equal tiles of ~343px)
    y0, y1 = 404, 735  # 6px trim removes top/bottom borders of highlighted cols 4-5
    x_start = 3
    tile_w = (2061 - 3) / 6.0
    tiles = []
    for c in range(6):
        xa = int(round(x_start + c * tile_w)) + 6
        xb = int(round(x_start + (c + 1) * tile_w)) - 6
        tiles.append(arr[y0:y1, xa:xb])
    return tiles


def extract_row2_mvsr() -> list[np.ndarray]:
    """Slice MVSR4x #263 (windows & smooth concrete wall showing Fixed WSI ringing vs AdaSoup-ReCal)."""
    arr = np.asarray(Image.open(QUAL_PNG).convert("RGB"))
    # Row 1 of fig_qualitative_mvsr_vlq.png is y=451..771 (320px tall)
    # Column bands: 1=Base(472..791), 2=Fixed(835..1155), 3=AdaWSI(1198..1518),
    #               4=HeadReCal(1560..1883), 5=AdaSoupReCal(1923..2247), 6=GT(2288..2608)
    # Bottom ~50px holds the metric badge; crop top 256px (y_rel=8..264) & center 256px horizontally
    # so zero badge or border pixels remain and window mullions + concrete wall ringing stay centered.
    y_base = 451
    ya, yb = y_base + 8, y_base + 264  # 256px tall
    col_bounds = [
        (2288, 2608),  # GT
        (472, 791),    # RBV Base (0,0)
        (835, 1155),   # Fixed WSI (0.5,1.0)
        (1198, 1518),  # AdaWSI-Phys (1x)
        (1560, 1883),  # Head Re-Cal (1x)
        (1923, 2247),  # AdaSoup-ReCal (zero, 1x)
    ]
    tiles = []
    for x0, x1 in col_bounds:
        cx = (x0 + x1) // 2
        tiles.append(arr[ya:yb, cx - 128 : cx + 128])
    return tiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig-teaser", default=DEFAULT_ORIG_TEASER, help="Path to unified 6-col REDS-Real teaser PNG")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    row1_tiles = extract_row1_reds(args.orig_teaser)
    row2_tiles = extract_row2_mvsr()

    row1_titles = [
        "Ground Truth",
        "RealBasicVSR (Base)",
        "DOVE (5B, 1 FPS)",
        "OSEDiff (1.3B)",
        "RBV WSI (1×)",
        "RVF WSI (1×)",
    ]
    row2_titles = [
        "Ground Truth",
        "RBV Base (0, 0)",
        "Fixed WSI (0.5, 1.0)",
        "AdaWSI-Phys (1×)",
        "Head Re-Cal (1×)",
        "AdaSoup-ReCal (1×)",
    ]

    mm = 1.0 / 25.4
    label_w_mm = 5.4
    grid_w_mm = 168.6
    w_mm = label_w_mm + grid_w_mm
    tile_mm = grid_w_mm / 6.0  # 28.1 mm square
    title_h_mm = 4.5
    mid_gap_mm = 5.6  # room for Row 2 titles
    h_mm = title_h_mm + tile_mm + mid_gap_mm + tile_mm

    fig = plt.figure(figsize=(w_mm * mm, h_mm * mm))
    left_x = label_w_mm / w_mm
    tile_w = (grid_w_mm / 6.0) / w_mm
    tile_h = tile_mm / h_mm
    row1_y = (tile_mm + mid_gap_mm) / h_mm
    row2_y = 0.0

    # Row labels on the left margin
    fig.text(
        left_x * 0.45, row1_y + tile_h * 0.5,
        "REDS-Real\n(Compressed)",
        rotation=90, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1E3A5F",
    )
    fig.text(
        left_x * 0.45, row2_y + tile_h * 0.5,
        "MVSR4x\n(Optical Blur)",
        rotation=90, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#7B341E",
    )

    # Plot Row 1
    for c_i, tile in enumerate(row1_tiles):
        ax = fig.add_axes([left_x + c_i * tile_w, row1_y, tile_w, tile_h])
        ax.imshow(tile, interpolation="bicubic", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            if c_i in (4, 5):
                sp.set_edgecolor("#15803D" if c_i == 5 else "#1B3B5C")
                sp.set_linewidth(1.15)
            else:
                sp.set_visible(False)
        ax.set_title(
            row1_titles[c_i],
            fontsize=7.6,
            pad=2.4,
            fontweight="bold" if c_i in (4, 5) else "normal",
            color="#15803D" if c_i == 5 else ("#1B3B5C" if c_i == 4 else "#111827"),
        )

    # Plot Row 2
    for c_i, tile in enumerate(row2_tiles):
        ax = fig.add_axes([left_x + c_i * tile_w, row2_y, tile_w, tile_h])
        ax.imshow(tile, interpolation="bicubic", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            if c_i == 2:
                sp.set_edgecolor("#C53030")
                sp.set_linewidth(1.15)
            elif c_i == 5:
                sp.set_edgecolor("#15803D")
                sp.set_linewidth(1.25)
            else:
                sp.set_visible(False)
        ax.set_title(
            row2_titles[c_i],
            fontsize=7.6,
            pad=2.4,
            fontweight="bold" if c_i in (2, 5) else "normal",
            color="#B91C1C" if c_i == 2 else ("#15803D" if c_i == 5 else "#111827"),
        )
        # Subtle crisp pill tags for Fixed WSI ringing vs Adaptive clean
        if c_i == 2:
            ax.text(
                0.5, 0.04, "ringing (LP 0.447)", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEE2E2", edgecolor="#DC2626", alpha=0.90, lw=0.5),
            )
        elif c_i == 5:
            ax.text(
                0.5, 0.04, "clean (LP 0.385)", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#14532D",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#DCFCE7", edgecolor="#16A34A", alpha=0.90, lw=0.5),
            )

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved upgraded adaptive CVPR Teaser: {OUT_PDF}")


if __name__ == "__main__":
    main()
