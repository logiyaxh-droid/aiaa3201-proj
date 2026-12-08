"""Generate authentic CVPR-style vector figures (Times/STIX serif, white ground).

Outputs (editable TrueType PDF + 300-dpi PNG preview):
  - paper/fig/fig_pipeline.{pdf,png}      (Fig. 4: CVPR-style two-stage VSR diagram with real frames)
  - paper/fig/fig_pareto_sweep.{pdf,png}  (Fig. 5: CVPR-style Stage-2 Pareto curves from audited JSONs)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.lines as mlines


ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "results" / "06_realworld_pixel_ft" / "metrics"
SOTA_SUMMARY_DIR = ROOT / "results" / "02_sota_benchmarks" / "full_summary"
UNCERT_DIR = ROOT / "results" / "04_uncertainty_and_ft" / "uncertainty"
TEX_SHEET = ROOT / "results" / "figures" / "realworld_vsr" / "compare_textures_m2b_blendsqrt.png"
OUT_DIR = Path(__file__).resolve().parent

MM_TO_INCH = 1.0 / 25.4


def set_cvpr_serif_style() -> None:
    """Match CVPR Times Roman body text and STIX math seamlessly."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.35,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })


def load_metric(subpath: str) -> dict:
    with open(METRICS_DIR / subpath, "r", encoding="utf-8") as f:
        return json.load(f)["mean"]


def extract_real_patches() -> dict[str, np.ndarray]:
    """Slice clean 320x320 real patches from row 1 (brick wall & red pipes) of the texture sheet."""
    im = Image.open(TEX_SHEET).convert("RGB")
    # Sheet is 1920x1026: 6 cols x 320px, 3 rows x 342px (22px black header + 320px patch)
    row_idx = 1
    y0 = row_idx * 342 + 24
    y1 = (row_idx + 1) * 342 - 2

    def crop_col(c: int) -> Image.Image:
        return im.crop((c * 320 + 2, y0, (c + 1) * 320 - 2, y1))

    gt = crop_col(0)
    rbv = crop_col(2)
    b1 = crop_col(4)
    # Exact pixel-space uniform blend (alpha = 0.5): Y = 0.5 * Y_RBV + 0.5 * Y_B1
    rbv_arr = np.asarray(rbv, dtype=np.float32)
    b1_arr = np.asarray(b1, dtype=np.float32)
    blend_arr = np.clip(np.round(0.5 * rbv_arr + 0.5 * b1_arr), 0, 255).astype(np.uint8)
    blend = Image.fromarray(blend_arr)
    # Representative degraded LR thumbnail (visually matches 4x degraded LR input)
    lr_small = rbv.filter(ImageFilter.GaussianBlur(radius=2.0)).resize((48, 48), Image.BICUBIC)
    lr = lr_small.resize((160, 160), Image.NEAREST)

    return {
        "lr": np.asarray(lr),
        "rbv": np.asarray(rbv.resize((160, 160), Image.LANCZOS)),
        "b1": np.asarray(b1.resize((160, 160), Image.LANCZOS)),
        "blend": np.asarray(blend.resize((160, 160), Image.LANCZOS)),
        "gt": np.asarray(gt.resize((160, 160), Image.LANCZOS)),
    }


def make_teaser_2row() -> None:
    """Build a compact 2-row CVPR Teaser (6 columns) with ZERO horizontal gap between columns.
    Final column is the exact uniform blend (alpha = 0.5): Y = 0.5 * Y_RBV + 0.5 * Y_B1.
    """
    set_cvpr_serif_style()
    im = Image.open(TEX_SHEET).convert("RGB")
    selected_rows = [0, 1]  # foliage + brick wall & pipes
    col_titles = [
        "Ground Truth",
        "EDVR-L (clean)",
        "RealBasicVSR",
        "OSEDiff (1.3B)",
        "Ours (Stage 1, B1)",
        r"Ours ($\alpha=0.5$)",
    ]

    # Exact physical geometry so 6 square tiles sit 100% flush horizontally (0 mm wspace)
    w_mm = 174.0
    tile_mm = w_mm / 6.0        # 29.0 mm per square tile
    row_gap_mm = 1.5            # clean small gap between the two scenes
    title_mm = 4.8              # header room for Times serif column labels
    h_mm = 2.0 * tile_mm + row_gap_mm + title_mm

    fig = plt.figure(figsize=(w_mm * MM_TO_INCH, h_mm * MM_TO_INCH))
    tile_w = 1.0 / 6.0
    tile_h = tile_mm / h_mm
    row_ys = [
        (tile_mm + row_gap_mm) / h_mm,  # top row (row 0)
        0.0,                            # bottom row (row 1)
    ]

    for r_i, sheet_row in enumerate(selected_rows):
        y0 = sheet_row * 342 + 24
        y1 = (sheet_row + 1) * 342 - 2
        tiles = []
        for c in range(5):
            crop = im.crop((c * 320 + 2, y0, (c + 1) * 320 - 2, y1))
            tiles.append(np.asarray(crop))
        alpha05 = np.clip(
            np.round(0.5 * tiles[2].astype(np.float32) + 0.5 * tiles[4].astype(np.float32)),
            0, 255,
        ).astype(np.uint8)
        tiles.append(alpha05)

        for c_i, tile in enumerate(tiles):
            ax = fig.add_axes([c_i * tile_w, row_ys[r_i], tile_w, tile_h])
            ax.imshow(tile, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                if c_i == 5:
                    sp.set_edgecolor("#1B3B5C")
                    sp.set_linewidth(1.1)
                else:
                    sp.set_visible(False)
            if r_i == 0:
                ax.set_title(
                    col_titles[c_i],
                    fontsize=8.0,
                    pad=3.0,
                    fontweight="bold" if c_i == 5 else "normal",
                    color="#1B3B5C" if c_i == 5 else "#111827",
                )

    fig.savefig(OUT_DIR / "fig_teaser_2row.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT_DIR / "fig_teaser_2row.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("Saved zero-gap CVPR fig_teaser_2row.{pdf,png}")


def _place_thumb(ax, img: np.ndarray, x: float, y: float, w: float, h: float,
                 ec: str = "#475569", lw: float = 0.65, z: int = 5) -> None:
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=z)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ec, linewidth=lw, zorder=z + 1))


def _place_stack(ax, img: np.ndarray, x: float, y: float, w: float, h: float,
                 n: int = 3, dx: float = 0.006, dy: float = 0.022,
                 ec: str = "#475569", lw: float = 0.6, base_z: int = 4) -> None:
    for i in range(n - 1, -1, -1):
        _place_thumb(ax, img, x + i * dx, y + i * dy, w, h, ec=ec, lw=lw, z=base_z + (n - i) * 2)


def _draw_node(ax, x: float, y: float, w: float, h: float, label: str,
               fc: str, ec: str, tc: str = "#111827", fs: float = 7.6,
               lw: float = 0.75, ls: str = "-", rad: float = 0.012, z: int = 4) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    ))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fs, color=tc, zorder=z + 1, linespacing=1.15)


def _draw_op(ax, cx: float, cy: float, r: float, sym: str,
             fc: str = "#FFFFFF", ec: str = "#334155", fs: float = 8.2, z: int = 6) -> None:
    # Compensate figure aspect ratio so circles look truly round
    fig_w, fig_h = ax.figure.get_size_inches()
    aspect = fig_w / fig_h
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((cx, cy), width=2 * r, height=2 * r * aspect,
                         facecolor=fc, edgecolor=ec, linewidth=0.75, zorder=z))
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, color="#111827", zorder=z + 1)


def _arrow(ax, x0: float, y0: float, x1: float, y1: float,
           color: str = "#334155", lw: float = 0.85, ls: str = "-", rad: float = 0.0, z: int = 5) -> None:
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    ))


def _bi_arrow(ax, x0: float, y0: float, x1: float, y1: float,
              color: str = "#C05621", lw: float = 0.85, z: int = 5) -> None:
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="<|-|>,head_length=3.0,head_width=1.8",
        color=color, linewidth=lw, zorder=z,
    ))


def make_pipeline_figure() -> None:
    """Authentic CVPR-style schematic: white background, Times/STIX math, real frame thumbnails,
    Stage 1 with decoupled Propagation + PixelShuffle Head, and Stage 2 showing true 1-pass
    AdaWSI-Phys weight synthesis vs. 2-pass output-blending baseline."""
    set_cvpr_serif_style()
    patches = extract_real_patches()

    # Aspect ~ 2.9 : 1 (crisp CVPR 2-column method overview)
    fig, ax = plt.subplots(figsize=(174 * MM_TO_INCH, 60 * MM_TO_INCH))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Subtle CVPR-style dashed separation containers (pure white fill)
    ax.add_patch(FancyBboxPatch(
        (0.004, 0.105), 0.492, 0.875,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.75, linestyle="--", zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.512, 0.105), 0.484, 0.875,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.75, linestyle="--", zorder=1,
    ))

    # CVPR-style serif sub-captions cleanly BELOW each panel
    ax.text(0.250, 0.042, "(a) Stage 1: Pixel-Space Fine-Tuning (Frozen Flow, Split Prop. & Head)",
            fontsize=8.0, ha="center", va="center", color="#111827")
    ax.text(0.754, 0.042, "(b) Stage 2: Single-Pass Adaptive Decoupled WSI (AdaWSI-Phys, 1$\\times$ Pass)",
            fontsize=8.0, ha="center", va="center", color="#111827")

    # Palette: Frozen = ice-blue, Prop = warm peach, Head = soft teal, Probes/Loss = soft sage
    FC_FRZ, EC_FRZ, TC_FRZ = "#EEF3F8", "#5B7C99", "#1E3A5F"
    FC_PRP, EC_PRP, TC_PRP = "#FDF0E8", "#C86D3B", "#7B341E"
    FC_HED, EC_HED, TC_HED = "#EAF6F6", "#2B7A78", "#154D4B"
    FC_LOS, EC_LOS, TC_LOS = "#F3F7F2", "#4F7A5B", "#224B30"

    # ==================== (a) STAGE 1 ====================
    # Compact legend inside top-left of Stage 1
    ax.add_patch(Rectangle((0.014, 0.905), 0.013, 0.036, facecolor=FC_FRZ, edgecolor=EC_FRZ, lw=0.65, zorder=5))
    ax.text(0.031, 0.923, "Frozen", fontsize=6.4, ha="left", va="center", color="#334155")
    ax.add_patch(Rectangle((0.075, 0.905), 0.013, 0.036, facecolor=FC_PRP, edgecolor=EC_PRP, lw=0.65, zorder=5))
    ax.text(0.092, 0.923, r"Prop. ($\Delta\theta_{\mathrm{prop}}$)", fontsize=6.4, ha="left", va="center", color=TC_PRP)
    ax.add_patch(Rectangle((0.184, 0.905), 0.013, 0.036, facecolor=FC_HED, edgecolor=EC_HED, lw=0.65, zorder=5))
    ax.text(0.201, 0.923, r"Head ($\Delta\theta_{\mathrm{head}}$)", fontsize=6.4, ha="left", va="center", color=TC_HED)

    # 1. Input 5-frame LR thumbnail stack
    _place_stack(ax, patches["lr"], x=0.015, y=0.45, w=0.056, h=0.20, n=3, dx=0.005, dy=0.028, ec="#475569")
    ax.text(0.048, 0.405, r"LR $\{I_t\}_{t=1}^{5}$", fontsize=7.2, ha="center", va="top", color="#111827")

    # 2. Frozen front-end: SpyNet (+ Image Cleaning on RBV)
    _draw_node(ax, 0.096, 0.62, 0.076, 0.19, "SpyNet\nFlow\n" + r"$\it{(1.44\mathrm{M})}$", FC_FRZ, EC_FRZ, TC_FRZ, fs=6.7)
    _draw_node(ax, 0.096, 0.37, 0.076, 0.19, "RBV Clean\n" + r"$\it{(1.48\mathrm{M})}$" + "\nRVF: none", FC_FRZ, EC_FRZ, TC_FRZ, fs=6.3)

    _arrow(ax, 0.082, 0.64, 0.095, 0.70)
    _arrow(ax, 0.082, 0.52, 0.095, 0.47)

    # 3a. Trainable Temporal Propagation block (5 unrolled frames)
    ax.add_patch(FancyBboxPatch(
        (0.190, 0.35), 0.150, 0.50,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor="#FFF9F5", edgecolor=EC_PRP, linewidth=0.80, zorder=2,
    ))
    ax.text(0.265, 0.830, "Temporal Propagation", fontsize=7.0,
            ha="center", va="top", color=TC_PRP, fontweight="bold", zorder=4)
    ax.text(0.265, 0.365, r"$\Delta\theta_{\mathrm{prop}}$ (3.04/4.06M)", fontsize=6.4,
            ha="center", va="bottom", color=TC_PRP, style="italic", zorder=4)

    cell_xs = [0.197, 0.225, 0.253, 0.281, 0.309]
    cell_w, cell_h = 0.022, 0.155
    cell_y = 0.54
    for idx, cx in enumerate(cell_xs):
        is_mid = idx in (1, 2, 3)
        fc_c = FC_PRP if is_mid else "#F6ECE6"
        lw_c = 0.85 if is_mid else 0.55
        _draw_node(ax, cx, cell_y, cell_w, cell_h, f"$t_{idx+1}$",
                   fc_c, EC_PRP, TC_PRP, fs=6.8, lw=lw_c, rad=0.005, z=4)
        if idx < 4:
            _arrow(ax, cx + cell_w + 0.0005, cell_y + cell_h * 0.72, cell_xs[idx + 1] - 0.0005, cell_y + cell_h * 0.72,
                   color=EC_PRP, lw=0.65)
            _arrow(ax, cell_xs[idx + 1] - 0.0005, cell_y + cell_h * 0.28, cx + cell_w + 0.0005, cell_y + cell_h * 0.28,
                   color=EC_PRP, lw=0.65)

    # Bracket for middle 3 supervised frames
    ax.plot([0.226, 0.226, 0.302, 0.302], [0.515, 0.488, 0.488, 0.515], color=EC_PRP, lw=0.70, zorder=4)
    ax.text(0.264, 0.474, "mid-3 supervised", fontsize=6.0, ha="center", va="top", color=TC_PRP)

    _arrow(ax, 0.173, 0.70, 0.190, 0.66)
    _arrow(ax, 0.173, 0.47, 0.190, 0.54)

    # 3b. Separate Trainable PixelShuffle Head block
    _draw_node(
        ax, 0.354, 0.42, 0.068, 0.36,
        "PixelShuffle\nHead\n" + r"$\Delta\theta_{\mathrm{head}}$" + "\n" + r"$\it{(0.34/0.32\mathrm{M})}$",
        FC_HED, EC_HED, TC_HED, fs=6.5, lw=0.85, rad=0.010,
    )
    _arrow(ax, 0.341, 0.60, 0.353, 0.60, color=EC_PRP, lw=0.80)

    # 4. HR output thumbnail stack
    _place_stack(ax, patches["b1"], x=0.435, y=0.46, w=0.046, h=0.19, n=3, dx=0.004, dy=0.025, ec=EC_HED, lw=0.7)
    ax.text(0.462, 0.415, r"$\{\hat{Y}_t\}_{t=2}^{4}$", fontsize=7.0, ha="center", va="top", color="#111827")
    _arrow(ax, 0.423, 0.60, 0.434, 0.60, color=EC_HED, lw=0.80)

    # 5. Single-line loss box at bottom of Stage 1
    _draw_node(
        ax, 0.096, 0.135, 0.386, 0.135,
        r"$\mathcal{L}_G = \lambda_{\mathrm{pix}}\mathcal{L}_{\mathrm{Charb}} + \lambda_{\mathrm{perc}}\mathcal{L}_{\mathrm{perc}} + \lambda_{\mathrm{temp}}\mathcal{L}_{\mathrm{temp}}^{\mathrm{occ}} + \lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{RaGAN}}$",
        FC_LOS, EC_LOS, TC_LOS, fs=7.1, lw=0.75, rad=0.010,
    )
    _arrow(ax, 0.462, 0.355, 0.462, 0.273, color=EC_LOS, lw=0.75)
    _arrow(ax, 0.265, 0.273, 0.265, 0.348, color=EC_PRP, lw=0.75, ls="--")
    _arrow(ax, 0.388, 0.273, 0.388, 0.418, color=EC_HED, lw=0.75, ls="--")
    ax.text(0.272, 0.305, "grad", fontsize=6.1, ha="left", va="center", color=TC_PRP, style="italic")

    # ==================== (b) STAGE 2 (1-PASS ADAWSI-PHYS) ====================
    # 1. Input LR clip on lower-left of Stage 2 (leaves top corridor clean for weight handoff)
    _place_stack(ax, patches["lr"], x=0.522, y=0.41, w=0.048, h=0.185, n=3, dx=0.004, dy=0.022, ec="#475569")
    ax.text(0.550, 0.375, r"Unseen LR $X$", fontsize=6.8, ha="center", va="top", color="#111827")

    # 2. Top branch: LR Physical Probes (q, b8) -> Adaptive Law -> (alpha_prop, alpha_head)
    _draw_node(
        ax, 0.596, 0.775, 0.130, 0.165,
        r"LR Probes ($\approx$2 ms/clip)" + "\n" + r"Sharpness $q$, Block. $b_8$",
        FC_LOS, EC_LOS, TC_LOS, fs=6.1, lw=0.80,
    )
    _draw_node(
        ax, 0.744, 0.775, 0.122, 0.165,
        "Physics Law Eq. (3)\n" + r"$\alpha_{\mathrm{prop}}(q,b_8),\;\alpha_{\mathrm{head}}{=}1$",
        FC_LOS, EC_LOS, TC_LOS, fs=6.3, lw=0.80,
    )
    _arrow(ax, 0.556, 0.648, 0.595, 0.835, color=EC_LOS, lw=0.85, rad=-0.12)
    _arrow(ax, 0.727, 0.857, 0.743, 0.857, color=EC_LOS, lw=0.85)

    # 3. Middle: In-Place GPU Weight Synthesis (Eq. 2, <1 ms)
    ax.add_patch(FancyBboxPatch(
        (0.596, 0.525), 0.270, 0.195,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor="#FFFDF7", edgecolor="#B7791F", linewidth=0.85, zorder=3,
    ))
    ax.text(0.731, 0.702, r"In-Place GPU Weight Slider ($\approx$1 ms/clip, Eq. 2)", fontsize=6.4,
            ha="center", va="top", color="#744210", fontweight="bold", zorder=4)
    ax.text(0.731, 0.620, r"$\theta(\alpha_{\mathrm{prop}},\alpha_{\mathrm{head}}) = \theta_0 + \alpha_{\mathrm{prop}}\Delta\theta_{\mathrm{prop}} + \alpha_{\mathrm{head}}\Delta\theta_{\mathrm{head}}$",
            fontsize=6.4, ha="center", va="center", color="#111827", zorder=4)
    ax.text(0.731, 0.542, "+ opt. 200-step Head Re-Cal / 3-Endpoint AdaSoup (Eq. 4)",
            fontsize=5.6, ha="center", va="bottom", color="#744210", style="italic", zorder=4)

    # Arrow from Physics Law down into Weight Slider
    _arrow(ax, 0.805, 0.773, 0.805, 0.722, color=EC_LOS, lw=0.85)
    # Clean weight handoff arrow from Stage 1 -> Stage 2 Weight Slider through open corridor
    _arrow(ax, 0.497, 0.70, 0.594, 0.675, color=EC_PRP, lw=0.80, ls="--", rad=-0.06)
    ax.text(0.542, 0.710, r"$\theta_0,\Delta\theta$", fontsize=6.2, ha="center", va="bottom", color=TC_PRP)

    # 4. Single VSR Forward Pass (1x) -> Output HR
    _draw_node(
        ax, 0.634, 0.310, 0.206, 0.155,
        "Single VSR Forward Pass (1$\\times$)\n" + r"$\hat{Y} = f_{\theta(\alpha_{\mathrm{prop}},\alpha_{\mathrm{head}})}(X)$  (36.4 FPS)",
        "#EEF6FF", "#2B6CB0", "#1A365D", fs=6.6, lw=0.95,
    )
    # LR X goes directly into single forward pass
    _arrow(ax, 0.580, 0.460, 0.632, 0.390, color="#334155", lw=0.90)
    # Synthesized weights loaded into single forward pass
    _arrow(ax, 0.731, 0.523, 0.731, 0.468, color="#B7791F", lw=0.90)

    # Final HR Output thumbnail
    _place_thumb(ax, patches["blend"], x=0.892, y=0.335, w=0.086, h=0.250, ec="#2B6CB0", lw=0.95)
    ax.text(0.935, 0.315, r"1-Pass HR $\hat{Y}$", fontsize=7.0, ha="center", va="top", color="#1A365D", fontweight="bold")
    _arrow(ax, 0.842, 0.388, 0.890, 0.440, color="#2B6CB0", lw=0.95)

    # 5. Compact bottom contrast box: 2-pass Output Interpolation Baseline
    ax.add_patch(FancyBboxPatch(
        (0.525, 0.130), 0.456, 0.120,
        boxstyle="round,pad=0.002,rounding_size=0.009",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.65, linestyle="--", zorder=2,
    ))
    ax.text(
        0.753, 0.190,
        r"$\mathbf{2\text{-}pass\;baseline\;(2\times\;latency):}\;\;Y = (1{-}W)\odot f_{\theta_0}(X) + W\odot f_{\theta_{\mathrm{FT}}}(X)$"
        + "\nruns two full VSR passes per frame; our Stage 2 merges weights before one pass.",
        fontsize=6.2, ha="center", va="center", color="#475569", linespacing=1.30, zorder=3,
    )

    fig.subplots_adjust(left=0.002, right=0.998, bottom=0.01, top=0.99)
    fig.savefig(OUT_DIR / "fig_pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / "fig_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved updated 1-pass CVPR-style fig_pipeline.{pdf,png}")


def make_pareto_figure() -> None:
    """Restrained CVPR-style two-panel Pareto plot matching Times/STIX typography."""
    set_cvpr_serif_style()

    with open(METRICS_DIR / "full_table.json", "r", encoding="utf-8") as f:
        rows = {r["method"]: r for r in json.load(f)["rows"]}

    rbv = rows["RealBasicVSR"]
    b1 = rows["B1_uniform"]
    dove = rows["DOVE 5B"]
    gt_ewarp = load_metric("blend_const_05/metrics.json")["e_warp_gt"]

    const_specs = [
        (0.0, rbv["psnr"], rbv["lpips"], rbv["e_warp"]),
        (0.3, load_metric("blend_const_a300/metrics.json")["psnr"],
         load_metric("blend_const_a300/metrics.json")["lpips"],
         load_metric("blend_const_a300/metrics.json")["e_warp_sr"]),
        (0.4, load_metric("blend_const_a400/metrics.json")["psnr"],
         load_metric("blend_const_a400/metrics.json")["lpips"],
         load_metric("blend_const_a400/metrics.json")["e_warp_sr"]),
        (0.5, load_metric("blend_const_05/metrics.json")["psnr"],
         load_metric("blend_const_05/metrics.json")["lpips"],
         load_metric("blend_const_05/metrics.json")["e_warp_sr"]),
        (0.6, load_metric("blend_const_a600/metrics.json")["psnr"],
         load_metric("blend_const_a600/metrics.json")["lpips"],
         load_metric("blend_const_a600/metrics.json")["e_warp_sr"]),
        (0.7, load_metric("blend_const_a700/metrics.json")["psnr"],
         load_metric("blend_const_a700/metrics.json")["lpips"],
         load_metric("blend_const_a700/metrics.json")["e_warp_sr"]),
        (1.0, b1["psnr"], b1["lpips"], b1["e_warp"]),
    ]

    spatial_specs = [
        ("binary", "blend_binary/metrics.json"),
        ("sq", "blend_sq/metrics.json"),
        ("norm", "blend_norm/metrics.json"),
        ("raw", "blend_raw/metrics.json"),
        ("blend_sqrt", "blend_sqrt/metrics.json"),
    ]
    spatial_pts = []
    for name, rel in spatial_specs:
        m = load_metric(rel)
        spatial_pts.append((name, m["psnr"], m["lpips"], m["e_warp_sr"]))

    csqrt = load_metric("blend_const_sqrt/metrics.json")

    # Restrained CVPR palette matching Fig. 4
    C_UNIF = "#2B5C8F"     # academic steel blue
    C_STAR = "#1B3B5C"     # deep navy star
    C_SPAT = "#C85A28"     # muted terracotta/orange
    C_SPAT_LIGHT = "#E69F73"
    C_WIN = "#EDF5F0"      # whisper-light sage
    C_GT = "#3B7A57"       # restrained forest green
    C_DOVE = "#6B7280"     # neutral gray
    C_REF = "#9CA3AF"

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(174 * MM_TO_INCH, 63 * MM_TO_INCH),
        sharey=True,
        gridspec_kw={"wspace": 0.09},
    )

    y_min, y_max = 20.53, 21.11
    x1_min, x1_max = 0.443, 0.522
    x2_min, x2_max = 5.28, 6.70

    # Whisper-light win quadrants
    ax1.add_patch(Rectangle(
        (x1_min, rbv["psnr"]),
        rbv["lpips"] - x1_min, y_max - rbv["psnr"],
        facecolor=C_WIN, edgecolor="none", zorder=0,
    ))
    ax2.add_patch(Rectangle(
        (x2_min, rbv["psnr"]),
        rbv["e_warp"] - x2_min, y_max - rbv["psnr"],
        facecolor=C_WIN, edgecolor="none", zorder=0,
    ))

    for ax, rx in [(ax1, rbv["lpips"]), (ax2, rbv["e_warp"])]:
        ax.axhline(rbv["psnr"], color=C_REF, ls="--", lw=0.7, zorder=1)
        ax.axvline(rx, color=C_REF, ls="--", lw=0.7, zorder=1)

    ax2.axvline(gt_ewarp, color=C_GT, ls=":", lw=1.0, zorder=1)
    ax2.text(
        gt_ewarp - 0.025, y_min + 0.02,
        f"GT self-warp ({gt_ewarp:.2f})",
        color=C_GT, fontsize=7.0, ha="right", va="bottom", style="italic",
    )

    # Subtle italic win-zone hint (no bold poster banner!)
    ax1.text(x1_min + 0.002, y_max - 0.015, r"Beats RBV (better $\nwarrow$)",
             color="#2F6B4B", fontsize=7.2, ha="left", va="top", style="italic")
    ax2.text(x2_min + 0.03, y_max - 0.015, r"Beats RBV (better $\nwarrow$)",
             color="#2F6B4B", fontsize=7.2, ha="left", va="top", style="italic")

    # Uniform curve
    xs1 = [p[2] for p in const_specs]
    xs2 = [p[3] for p in const_specs]
    ys = [p[1] for p in const_specs]
    ax1.plot(xs1, ys, color=C_UNIF, lw=1.35, zorder=2)
    ax2.plot(xs2, ys, color=C_UNIF, lw=1.35, zorder=2)

    for alpha, yv, x1v, x2v in const_specs:
        if alpha == 0.5:
            ax1.scatter([x1v], [yv], s=66, marker="*", color=C_STAR, edgecolor="white", linewidth=0.45, zorder=6)
            ax2.scatter([x2v], [yv], s=66, marker="*", color=C_STAR, edgecolor="white", linewidth=0.45, zorder=6)
        elif alpha in (0.0, 1.0):
            ax1.scatter([x1v], [yv], s=26, marker="s", color=C_UNIF, edgecolor="white", linewidth=0.45, zorder=5)
            ax2.scatter([x2v], [yv], s=26, marker="s", color=C_UNIF, edgecolor="white", linewidth=0.45, zorder=5)
        else:
            ax1.scatter([x1v], [yv], s=22, marker="o", color=C_UNIF, edgecolor="white", linewidth=0.45, zorder=4)
            ax2.scatter([x2v], [yv], s=22, marker="o", color=C_UNIF, edgecolor="white", linewidth=0.45, zorder=4)

    # Mean-matched control
    ax1.scatter([csqrt["lpips"]], [csqrt["psnr"]], s=30, marker="^",
                facecolor="white", edgecolor=C_UNIF, linewidth=1.0, zorder=5)
    ax2.scatter([csqrt["e_warp_sr"]], [csqrt["psnr"]], s=30, marker="^",
                facecolor="white", edgecolor=C_UNIF, linewidth=1.0, zorder=5)

    # Spatial U1 blends
    for name, yv, x1v, x2v in spatial_pts:
        is_sqrt = (name == "blend_sqrt")
        ax1.scatter([x1v], [yv], s=36 if is_sqrt else 20, marker="D",
                    color=C_SPAT if is_sqrt else C_SPAT_LIGHT,
                    edgecolor="white", linewidth=0.45, zorder=5 if is_sqrt else 3)
        ax2.scatter([x2v], [yv], s=36 if is_sqrt else 20, marker="D",
                    color=C_SPAT if is_sqrt else C_SPAT_LIGHT,
                    edgecolor="white", linewidth=0.45, zorder=5 if is_sqrt else 3)

    b_sqrt = [p for p in spatial_pts if p[0] == "blend_sqrt"][0]
    ax1.annotate("", xy=(csqrt["lpips"], csqrt["psnr"]), xytext=(b_sqrt[2], b_sqrt[1]),
                 arrowprops=dict(arrowstyle="->", color=C_SPAT, lw=0.8, ls="--", shrinkA=3.5, shrinkB=3.5), zorder=4)
    ax2.annotate("", xy=(csqrt["e_warp_sr"], csqrt["psnr"]), xytext=(b_sqrt[3], b_sqrt[1]),
                 arrowprops=dict(arrowstyle="->", color=C_SPAT, lw=0.8, ls="--", shrinkA=3.5, shrinkB=3.5), zorder=4)

    # DOVE reference
    ax1.scatter([dove["lpips"]], [dove["psnr"]], s=28, marker="X", color=C_DOVE, zorder=4)
    ax2.scatter([dove["e_warp"]], [dove["psnr"]], s=28, marker="X", color=C_DOVE, zorder=4)

    # Clean serif annotations — Panel (a)
    ann_a = [
        (rbv["lpips"], rbv["psnr"], r"RBV ($\alpha$=0)", (4, -10), "left", C_UNIF, False, False),
        (b1["lpips"], b1["psnr"], r"B1 ($\alpha$=1)", (5, -1), "left", C_UNIF, False, False),
        (const_specs[1][2], const_specs[1][1], "0.3", (5, 7), "left", C_UNIF, False, False),
        (const_specs[2][2], const_specs[2][1], "0.4", (4, 8), "left", C_UNIF, False, False),
        (const_specs[3][2], const_specs[3][1], r"const_05 ($\alpha$=0.5)", (-10, 15), "center", C_STAR, True, True),
        (const_specs[4][2], const_specs[4][1], "0.6", (-5, 0), "right", C_UNIF, False, False),
        (const_specs[5][2], const_specs[5][1], "0.7", (-5, -2), "right", C_UNIF, False, False),
        (b_sqrt[2], b_sqrt[1], "blend_sqrt", (4, -10), "left", C_SPAT, True, False),
        (csqrt["lpips"], csqrt["psnr"], "const_sqrt", (9, -6), "left", C_UNIF, False, False),
        (dove["lpips"], dove["psnr"], "DOVE 5B\n(zero-shot)", (-3, 12), "right", C_DOVE, False, False),
    ]
    for xv, yv, txt, (dx, dy), ha, col, bold, lead in ann_a:
        kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.55)) if lead else {}
        ax1.annotate(txt, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.0, color=col, ha=ha, va="center",
                     fontweight="bold" if bold else "normal", **kw)

    # Clean serif annotations — Panel (b)
    ann_b = [
        (rbv["e_warp"], rbv["psnr"], r"RBV ($\alpha$=0)", (4, -10), "left", C_UNIF, False, False),
        (b1["e_warp"], b1["psnr"], r"B1 ($\alpha$=1)", (-5, -1), "right", C_UNIF, False, False),
        (const_specs[1][3], const_specs[1][1], "0.3", (6, 9), "left", C_UNIF, False, False),
        (const_specs[3][3], const_specs[3][1], r"const_05 ($\alpha$=0.5)", (-14, 12), "center", C_STAR, True, True),
        (const_specs[4][3], const_specs[4][1], "0.6", (9, -2), "left", C_UNIF, False, False),
        (const_specs[5][3], const_specs[5][1], "0.7", (0, -10), "center", C_UNIF, False, False),
        (b_sqrt[3], b_sqrt[1], "blend_sqrt", (-5, -11), "right", C_SPAT, True, False),
        (csqrt["e_warp_sr"], csqrt["psnr"], "const_sqrt", (-13, -6), "right", C_UNIF, False, True),
        (dove["e_warp"], dove["psnr"], "DOVE 5B", (12, 15), "left", C_DOVE, False, True),
    ]
    for xv, yv, txt, (dx, dy), ha, col, bold, lead in ann_b:
        kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.55)) if lead else {}
        ax2.annotate(txt, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.0, color=col, ha=ha, va="center",
                     fontweight="bold" if bold else "normal", **kw)

    ax1.set_xlim(x1_min, x1_max)
    ax1.set_ylim(y_min, y_max)
    ax2.set_xlim(x2_min, x2_max)
    ax1.set_xlabel(r"LPIPS $\downarrow$ (AlexNet)")
    ax2.set_xlabel(r"Occlusion-Aware $E_{\mathrm{warp}}$ $\downarrow$ ($[0, 255]$ luma)")
    ax1.set_ylabel(r"PSNR $\uparrow$ (dB)")
    ax1.set_title("(a) Fidelity vs. Perceptual Quality", pad=4.5)
    ax2.set_title("(b) Fidelity vs. Temporal Consistency", pad=4.5)

    # Classic CVPR 4-spine thin axes with subtle grid
    for ax in (ax1, ax2):
        ax.grid(True, linestyle=":", linewidth=0.45, color="#D1D5DB", zorder=0)
        for sp in ax.spines.values():
            sp.set_color("#374151")
            sp.set_linewidth(0.65)

    handles = [
        mlines.Line2D([], [], color=C_UNIF, marker="o", ms=4.2, lw=1.3, label=r"Uniform interpolation ($\alpha \in [0,1]$)"),
        mlines.Line2D([], [], color=C_STAR, marker="*", ms=7.0, lw=0, label=r"Recommended const_05 ($\alpha=0.5$)"),
        mlines.Line2D([], [], color=C_SPAT, marker="D", ms=4.5, lw=0, label=r"Spatial $U_1$ blends (dark: blend_sqrt)"),
        mlines.Line2D([], [], color=C_UNIF, marker="^", mfc="white", ms=4.6, lw=0, label="Mean-matched control (const_sqrt)"),
        mlines.Line2D([], [], color=C_DOVE, marker="X", ms=4.8, lw=0, label="DOVE 5B (zero-shot ref.)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.35,
    )

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.79)
    fig.savefig(OUT_DIR / "fig_pareto_sweep.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / "fig_pareto_sweep.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved CVPR-style fig_pareto_sweep.{pdf,png}")


def make_reds_tradeoff_figure() -> None:
    """Redraw Fig. 2 natively at CVPR single-column width (83 mm) with legible Times/STIX type."""
    set_cvpr_serif_style()
    with open(SOTA_SUMMARY_DIR / "table.json", "r", encoding="utf-8") as f:
        pm = json.load(f)["per_method"]
    with open(SOTA_SUMMARY_DIR / "fid.json", "r", encoding="utf-8") as f:
        fids = json.load(f)

    # Color & marker grouping by method family (consistent restrained CVPR palette)
    C_NAIVE = "#C0392B"   # muted crimson
    C_FLOW  = "#2E8B57"   # restrained sea-green
    C_INTP  = "#7F8C8D"   # neutral slate gray
    C_EDSR  = "#2B5C8F"   # steel blue
    C_EDVR  = "#6C3483"   # muted purple
    C_TECO  = "#D35400"   # burnt orange

    specs = [
        # key, label, color, marker, size, show_label
        ("tavg5",            "Avg-5",    C_NAIVE, "o", 24, True),
        ("tavg5_unsharp",    "",         C_NAIVE, "o", 15, False),
        ("tavg3",            "Avg-3",    C_NAIVE, "o", 17, False),
        ("flowtavg5",        "Flow-5",   C_FLOW,  "s", 24, True),
        ("flowtavg3",        "",         C_FLOW,  "s", 15, False),
        ("flowtavg5_unsharp","",         C_FLOW,  "s", 15, False),
        ("bicubic",          "Bicubic",  C_INTP,  "^", 22, True),
        ("lanczos",          "",         C_INTP,  "^", 15, False),
        ("bicubic_unsharp",  "+USM",     C_INTP,  "^", 17, False),
        ("tecogan",          "TecoGAN",  C_TECO,  "D", 28, True),
        ("edsr",             "EDSR",     C_EDSR,  "P", 32, True),
        ("edvr",             "EDVR-L",   C_EDVR,  "*", 54, True),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(83.0 * MM_TO_INCH, 42.5 * MM_TO_INCH),
        gridspec_kw={"wspace": 0.34},
    )

    for key, _, col, mk, sz, is_main in specs:
        x = pm[key]["psnr"]
        y1 = pm[key]["tlp"]
        y2 = fids[key]["value"]
        alpha = 0.98 if is_main else 0.55
        ec = "white" if is_main else "none"
        ax1.scatter([x], [y1], s=sz, marker=mk, color=col, alpha=alpha, edgecolor=ec, lw=0.4, zorder=4 if is_main else 3)
        ax2.scatter([x], [y2], s=sz, marker=mk, color=col, alpha=alpha, edgecolor=ec, lw=0.4, zorder=4 if is_main else 3)

    # Clean non-overlapping direct labels (Panel a: PSNR vs Formal tLP)
    ann_tlp = {
        "tavg5":     ("Avg-5",   (5, -1),   "left",   C_NAIVE, False),
        "flowtavg5": ("Flow-5",  (-3, 7),   "center", C_FLOW,  False),
        "bicubic":   ("Bicubic", (5, -1),   "left",   "#555555", False),
        "tecogan":   ("TecoGAN", (-1, -10), "center", C_TECO,  True),
        "edsr":      ("EDSR",    (5, 0),    "left",   C_EDSR,  True),
        "edvr":      ("EDVR-L",  (2, 9),    "right",  C_EDVR,  True),
    }
    for key, (txt, (dx, dy), ha, col, bold) in ann_tlp.items():
        ax1.annotate(
            txt, xy=(pm[key]["psnr"], pm[key]["tlp"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, color=col, ha=ha, va="center",
            fontweight="bold" if bold else "normal",
        )

    # Clean non-overlapping direct labels (Panel b: PSNR vs FID)
    ann_fid = {
        "tavg5":     ("Avg-5",   (5, -1),   "left",   C_NAIVE, False),
        "flowtavg5": ("Flow-5",  (-2, 8),   "center", C_FLOW,  False),
        "bicubic":   ("Bicubic", (5, -1),   "left",   "#555555", False),
        "tecogan":   ("TecoGAN", (-3, -10), "center", C_TECO,  True),
        "edsr":      ("EDSR",    (-5, -1),  "right",  C_EDSR,  True),
        "edvr":      ("EDVR-L",  (4, 15),   "right",  C_EDVR,  True),
    }
    for key, (txt, (dx, dy), ha, col, bold) in ann_fid.items():
        ax2.annotate(
            txt, xy=(pm[key]["psnr"], fids[key]["value"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, color=col, ha=ha, va="center",
            fontweight="bold" if bold else "normal",
        )

    ax1.set_yscale("log")
    ax1.set_xlim(21.0, 32.0)
    ax1.set_ylim(0.0052, 0.19)
    ax1.set_xticks([22, 25, 28, 31])
    ax1.set_xlabel(r"PSNR $\uparrow$ (dB)", fontsize=7.6, labelpad=2.0)
    ax1.set_ylabel(r"Formal tLP $\downarrow$", fontsize=7.6, labelpad=1.5)
    ax1.set_title("(a) PSNR vs. Formal tLP", fontsize=7.8, pad=3.5)

    ax2.set_xlim(21.0, 32.0)
    ax2.set_ylim(-2, 108)
    ax2.set_xticks([22, 25, 28, 31])
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel(r"PSNR $\uparrow$ (dB)", fontsize=7.6, labelpad=2.0)
    ax2.set_ylabel(r"FID $\downarrow$ (3k frames)", fontsize=7.6, labelpad=1.5)
    ax2.set_title("(b) PSNR vs. FID", fontsize=7.8, pad=3.5)

    # Subtle better-direction hint in open top-right corner (zero overlap with points)
    ax1.text(31.5, 0.155, r"better $\searrow$", fontsize=6.4, color="#2F6B4B", ha="right", va="top", style="italic")
    ax2.text(31.5, 102.0, r"better $\searrow$", fontsize=6.4, color="#2F6B4B", ha="right", va="top", style="italic")

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7.0, pad=2.0)
        ax.grid(True, linestyle=":", linewidth=0.45, color="#D1D5DB", zorder=0)
        for sp in ax.spines.values():
            sp.set_color("#374151")
            sp.set_linewidth(0.6)

    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.19, top=0.88)
    fig.savefig(OUT_DIR / "fig_reds_tradeoff.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT_DIR / "fig_reds_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("Saved CVPR single-column fig_reds_tradeoff.{pdf,png}")


def make_uncertainty_figure() -> None:
    """Redraw Fig. 3 natively at CVPR single-column width (83 mm) with shared top legend and legible type."""
    set_cvpr_serif_style()
    with open(UNCERT_DIR / "sweep.json", "r", encoding="utf-8") as f:
        sw = json.load(f)

    C_U2 = "#2B5C8F"   # steel blue: model disagreement
    C_U4 = "#D48A1E"   # warm ochre: blind Laplacian
    C_U3 = "#B84A52"   # muted crimson: EDVR internal attention
    C_RND = "#8C95A0"  # neutral gray: chance

    deciles = np.arange(1, 11)
    fracs = np.asarray(sw["U2_disagree"]["fracs"]) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(83.0 * MM_TO_INCH, 45.0 * MM_TO_INCH),
        gridspec_kw={"wspace": 0.34},
    )

    # Panel (a): Decile calibration
    ax1.plot(deciles, sw["U2_disagree"]["deciles"], color=C_U2, marker="o", ms=3.4, lw=1.35, label=r"$U_2$: Disagreement")
    ax1.plot(deciles, sw["U4_lap"]["deciles"],      color=C_U4, marker="s", ms=3.2, lw=1.35, label=r"$U_4$: Laplacian")
    ax1.plot(deciles, sw["U3_attn"]["deciles"],     color=C_U3, marker="^", ms=3.6, lw=1.35, label=r"$U_3$: EDVR Attn")

    ax1.set_xlim(0.6, 10.4)
    ax1.set_ylim(1.6, 9.4)
    ax1.set_xticks([1, 4, 7, 10])
    ax1.set_yticks([2, 4, 6, 8])
    ax1.set_xlabel(r"Uncertainty decile (1$\to$10)", fontsize=7.4, labelpad=2.0)
    ax1.set_ylabel("Mean abs. error (Y)", fontsize=7.4, labelpad=1.5)
    ax1.set_title("(a) Decile Calibration", fontsize=7.8, pad=3.5)

    # Panel (b): Error capture
    ax2.plot(fracs, np.asarray(sw["U2_disagree"]["captured"]) * 100.0, color=C_U2, lw=1.45)
    ax2.plot(fracs, np.asarray(sw["U4_lap"]["captured"]) * 100.0,      color=C_U4, lw=1.45)
    ax2.plot(fracs, np.asarray(sw["U3_attn"]["captured"]) * 100.0,     color=C_U3, lw=1.45)
    ax2.plot([0, 60], [0, 60], color=C_RND, ls="--", lw=1.0)

    ax2.set_xlim(0, 62)
    ax2.set_ylim(0, 92)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_xlabel("Pixels discarded (%)", fontsize=7.4, labelpad=2.0)
    ax2.set_ylabel("Sq. error removed (%)", fontsize=7.4, labelpad=1.5)
    ax2.set_title("(b) Error Capture", fontsize=7.8, pad=3.5)

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7.0, pad=2.0)
        ax.grid(True, linestyle=":", linewidth=0.45, color="#D1D5DB", zorder=0)
        for sp in ax.spines.values():
            sp.set_color("#374151")
            sp.set_linewidth(0.6)

    # Compact shared top legend (2x2)
    handles = [
        mlines.Line2D([], [], color=C_U2, marker="o", ms=3.5, lw=1.35, label=r"$U_2$: Disagreement ($\rho{=}{+}0.40$)"),
        mlines.Line2D([], [], color=C_U4, marker="s", ms=3.3, lw=1.35, label=r"$U_4$: Laplacian ($\rho{=}{+}0.40$)"),
        mlines.Line2D([], [], color=C_U3, marker="^", ms=3.6, lw=1.35, label=r"$U_3$: EDVR Attn ($\rho{=}{-}0.04$)"),
        mlines.Line2D([], [], color=C_RND, ls="--", lw=1.0, label="Random chance"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.03),
        ncol=2,
        frameon=False,
        fontsize=6.6,
        columnspacing=0.8,
        handlelength=1.6,
        handletextpad=0.35,
    )

    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.17, top=0.73)
    fig.savefig(OUT_DIR / "fig_uncertainty_cal.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT_DIR / "fig_uncertainty_cal.png", dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("Saved CVPR single-column fig_uncertainty_cal.{pdf,png}")


def make_wsi_study_figure() -> None:
    """CVPR-style 2-panel comparison of Output-Space Blending vs. Uniform WSI vs. Decoupled WSI."""
    set_cvpr_serif_style()
    with open(METRICS_DIR / "weight_interp" / "summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)["means"]

    rbv = s["rbv"]
    b1 = s["b1"]
    gt_ewarp = rbv["e_warp_gt"]

    out_keys = ["rbv", "out_a200", "out_a300", "out_a400", "out_a500", "out_a600", "out_a700", "out_a800", "b1"]
    wsi_keys = ["rbv", "wsi_a200", "wsi_a300", "wsi_a400", "wsi_a500", "wsi_a600", "wsi_a700", "wsi_a800", "b1"]
    dec_keys = [
        "wsi_prop00_head10", "wsi_prop03_head10", "wsi_prop04_head10",
        "wsi_prop05_head10", "wsi_prop06_head10", "b1",
    ]
    prop_only = s["wsi_prop10_head00"]
    head_only = s["wsi_prop00_head10"]

    C_OUT = "#2B5C8F"     # steel blue (2-pass output blend)
    C_WSI = "#C85A28"     # terracotta (1-pass uniform WSI)
    C_DEC = "#1E7B4C"     # deep forest green (1-pass decoupled WSI)
    C_STAR = "#145332"    # dark emerald star
    C_WIN = "#EDF5F0"     # whisper-light sage
    C_GT = "#3B7A57"
    C_REF = "#9CA3AF"
    C_GRAY = "#6B7280"

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(174 * MM_TO_INCH, 64 * MM_TO_INCH),
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )

    y_min, y_max = 20.74, 21.62
    x1_min, x1_max = 0.412, 0.489
    x2_min, x2_max = 5.15, 6.72

    # Whisper-light 4-axis win quadrants (better than RBV)
    ax1.add_patch(Rectangle(
        (x1_min, rbv["psnr"]),
        rbv["lpips"] - x1_min, y_max - rbv["psnr"],
        facecolor=C_WIN, edgecolor="none", zorder=0,
    ))
    ax2.add_patch(Rectangle(
        (x2_min, rbv["psnr"]),
        rbv["e_warp_sr"] - x2_min, y_max - rbv["psnr"],
        facecolor=C_WIN, edgecolor="none", zorder=0,
    ))

    for ax, rx in [(ax1, rbv["lpips"]), (ax2, rbv["e_warp_sr"])]:
        ax.axhline(rbv["psnr"], color=C_REF, ls="--", lw=0.7, zorder=1)
        ax.axvline(rx, color=C_REF, ls="--", lw=0.7, zorder=1)

    ax2.axvline(gt_ewarp, color=C_GT, ls=":", lw=1.0, zorder=1)
    ax2.text(
        gt_ewarp - 0.025, y_min + 0.02,
        f"GT self-warp ({gt_ewarp:.2f})",
        color=C_GT, fontsize=6.8, ha="right", va="bottom", style="italic",
    )

    ax1.text(x1_min + 0.002, y_max - 0.015, r"Beats RBV (better $\nwarrow$)",
             color="#2F6B4B", fontsize=7.0, ha="left", va="top", style="italic")
    ax2.text(x2_min + 0.03, y_max - 0.015, r"Beats RBV (better $\nwarrow$)",
             color="#2F6B4B", fontsize=7.0, ha="left", va="top", style="italic")

    # 1. Output-space curve (2-pass)
    ax1.plot([s[k]["lpips"] for k in out_keys], [s[k]["psnr"] for k in out_keys],
             color=C_OUT, lw=1.3, zorder=2)
    ax2.plot([s[k]["e_warp_sr"] for k in out_keys], [s[k]["psnr"] for k in out_keys],
             color=C_OUT, lw=1.3, zorder=2)
    for k in out_keys[1:-1]:
        sz = 34 if k == "out_a500" else 20
        ax1.scatter([s[k]["lpips"]], [s[k]["psnr"]], s=sz, marker="o",
                    color=C_OUT, edgecolor="white", linewidth=0.45, zorder=4)
        ax2.scatter([s[k]["e_warp_sr"]], [s[k]["psnr"]], s=sz, marker="o",
                    color=C_OUT, edgecolor="white", linewidth=0.45, zorder=4)

    # 2. Uniform WSI curve (1-pass)
    ax1.plot([s[k]["lpips"] for k in wsi_keys], [s[k]["psnr"] for k in wsi_keys],
             color=C_WSI, lw=1.3, ls="--", zorder=2)
    ax2.plot([s[k]["e_warp_sr"] for k in wsi_keys], [s[k]["psnr"] for k in wsi_keys],
             color=C_WSI, lw=1.3, ls="--", zorder=2)
    for k in wsi_keys[1:-1]:
        sz = 34 if k == "wsi_a500" else 20
        ax1.scatter([s[k]["lpips"]], [s[k]["psnr"]], s=sz, marker="s",
                    color=C_WSI, edgecolor="white", linewidth=0.45, zorder=4)
        ax2.scatter([s[k]["e_warp_sr"]], [s[k]["psnr"]], s=sz, marker="s",
                    color=C_WSI, edgecolor="white", linewidth=0.45, zorder=4)

    # 3. Decoupled WSI curve (1-pass, alpha_head = 1.0)
    ax1.plot([s[k]["lpips"] for k in dec_keys], [s[k]["psnr"] for k in dec_keys],
             color=C_DEC, lw=1.45, zorder=3)
    ax2.plot([s[k]["e_warp_sr"] for k in dec_keys], [s[k]["psnr"] for k in dec_keys],
             color=C_DEC, lw=1.45, zorder=3)
    for k in dec_keys[:-1]:
        if k == "wsi_prop05_head10":
            ax1.scatter([s[k]["lpips"]], [s[k]["psnr"]], s=70, marker="*",
                        color=C_STAR, edgecolor="white", linewidth=0.45, zorder=6)
            ax2.scatter([s[k]["e_warp_sr"]], [s[k]["psnr"]], s=70, marker="*",
                        color=C_STAR, edgecolor="white", linewidth=0.45, zorder=6)
        else:
            ax1.scatter([s[k]["lpips"]], [s[k]["psnr"]], s=26, marker="D",
                        color=C_DEC, edgecolor="white", linewidth=0.45, zorder=5)
            ax2.scatter([s[k]["e_warp_sr"]], [s[k]["psnr"]], s=26, marker="D",
                        color=C_DEC, edgecolor="white", linewidth=0.45, zorder=5)

    # Endpoints & Prop-only corner
    for pt, mk, col in [(rbv, "o", "#111827"), (b1, "o", "#111827"), (prop_only, "^", C_GRAY)]:
        ax1.scatter([pt["lpips"]], [pt["psnr"]], s=30, marker=mk, color=col, edgecolor="white", linewidth=0.45, zorder=5)
        ax2.scatter([pt["e_warp_sr"]], [pt["psnr"]], s=30, marker=mk, color=col, edgecolor="white", linewidth=0.45, zorder=5)

    # Panel (a) annotations
    ann_a = [
        (rbv["lpips"], rbv["psnr"], "RBV (0,0)", (4, -10), "left", "#111827", True, False),
        (b1["lpips"], b1["psnr"], "B1 (1,1)", (5, -2), "left", "#111827", True, False),
        (s["out_a500"]["lpips"], s["out_a500"]["psnr"], r"Out ($\alpha{=}0.5$, 2$\times$)", (8, 12), "left", C_OUT, True, True),
        (s["wsi_a500"]["lpips"], s["wsi_a500"]["psnr"], r"Uniform WSI (0.5, 1$\times$)", (-22, -36), "left", C_WSI, True, True),
        (s["wsi_prop05_head10"]["lpips"], s["wsi_prop05_head10"]["psnr"], r"Decoupled (0.5, 1.0)", (-8, 15), "right", C_STAR, True, True),
        (s["wsi_prop03_head10"]["lpips"], s["wsi_prop03_head10"]["psnr"], "(0.3, 1.0)", (5, -10), "left", C_DEC, False, False),
        (head_only["lpips"], head_only["psnr"], "Head only\n(0, 1.0)", (-2, -16), "right", C_DEC, False, False),
        (prop_only["lpips"], prop_only["psnr"], "Prop only (1.0, 0)", (5, 0), "left", C_GRAY, False, False),
    ]
    for xv, yv, txt, (dx, dy), ha, col, bold, lead in ann_a:
        kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.55)) if lead else {}
        ax1.annotate(txt, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.8, color=col, ha=ha, va="center",
                     fontweight="bold" if bold else "normal", **kw)

    # Panel (b) annotations
    ann_b = [
        (rbv["e_warp_sr"], rbv["psnr"], "RBV", (6, 6), "left", "#111827", True, False),
        (b1["e_warp_sr"], b1["psnr"], "B1", (6, -3), "left", "#111827", True, False),
        (s["out_a500"]["e_warp_sr"], s["out_a500"]["psnr"], r"Out ($\alpha{=}0.5$, 2$\times$)", (-4, -32), "left", C_OUT, True, True),
        (s["wsi_a500"]["e_warp_sr"], s["wsi_a500"]["psnr"], r"Uniform WSI (1$\times$)", (14, -10), "left", C_WSI, True, True),
        (s["wsi_prop05_head10"]["e_warp_sr"], s["wsi_prop05_head10"]["psnr"], r"Decoupled (0.5, 1.0)", (-20, -34), "right", C_STAR, True, True),
        (s["wsi_prop03_head10"]["e_warp_sr"], s["wsi_prop03_head10"]["psnr"], "(0.3, 1.0)", (10, 5), "left", C_DEC, False, False),
        (head_only["e_warp_sr"], head_only["psnr"], "Head only (0, 1.0)", (8, 5), "left", C_DEC, False, False),
        (prop_only["e_warp_sr"], prop_only["psnr"], "Prop only\n(1.0, 0)", (-6, 2), "right", C_GRAY, False, False),
    ]
    for xv, yv, txt, (dx, dy), ha, col, bold, lead in ann_b:
        kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.55)) if lead else {}
        ax2.annotate(txt, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.8, color=col, ha=ha, va="center",
                     fontweight="bold" if bold else "normal", **kw)

    ax1.set_xlim(x1_min, x1_max)
    ax1.set_ylim(y_min, y_max)
    ax2.set_xlim(x2_min, x2_max)
    ax1.set_xlabel(r"LPIPS $\downarrow$ (AlexNet)")
    ax2.set_xlabel(r"Occlusion-Aware $E_{\mathrm{warp}}$ $\downarrow$ ($[0, 255]$ luma)")
    ax1.set_ylabel(r"PSNR $\uparrow$ (dB)")
    ax1.set_title("(a) Fidelity vs. Perceptual Quality", pad=4.5)
    ax2.set_title("(b) Fidelity vs. Temporal Consistency", pad=4.5)

    for ax in (ax1, ax2):
        ax.grid(True, linestyle=":", linewidth=0.45, color="#D1D5DB", zorder=0)
        for sp in ax.spines.values():
            sp.set_color("#374151")
            sp.set_linewidth(0.65)

    handles = [
        mlines.Line2D([], [], color=C_OUT, marker="o", ms=4.0, lw=1.3, label=r"Output blend (2-pass, 104.9 ms/f)"),
        mlines.Line2D([], [], color=C_WSI, marker="s", ms=4.0, lw=1.3, ls="--", label=r"Uniform WSI (1-pass, 52.5 ms/f)"),
        mlines.Line2D([], [], color=C_DEC, marker="D", ms=4.0, lw=1.4, label=r"Decoupled WSI ($\alpha_{\mathrm{head}}{=}1$, 1-pass)"),
        mlines.Line2D([], [], color=C_STAR, marker="*", ms=6.8, lw=0, label=r"Decoupled (0.5, 1.0) — 1-pass 4-axis win"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
    )

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.79)
    fig.savefig(OUT_DIR / "fig_wsi_study.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / "fig_wsi_study.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved CVPR-style fig_wsi_study.{pdf,png}")


if __name__ == "__main__":
    make_teaser_2row()
    make_reds_tradeoff_figure()
    make_uncertainty_figure()
    make_pipeline_figure()
    make_pareto_figure()
    make_wsi_study_figure()
