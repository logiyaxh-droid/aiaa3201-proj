# -*- coding: utf-8 -*-
"""Generate 2x3 Cross-Architecture 5x5 Functional Decoupling Heatmap.

Compares Architecture 1 (RealBasicVSR, Bidirectional CNN, 6.29M) against
Architecture 2 (RealViformer, Unidirectional Channel-Attention Transformer, 5.82M)
on the exact same REDS-Real c9 (30 clips x 9 frames = 270 frames) benchmark.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WSI_DIR = os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp")
PAPER_FIG = os.path.join(REPO_ROOT, "paper", "fig", "fig_wsi_2d_heatmap.pdf")
RES_FIG = os.path.join(REPO_ROOT, "results", "figures", "realworld_vsr", "wsi_2d_heatmap.png")

GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
LABELS = ["0", "0.25", "0.5", "0.75", "1"]


def load_rbv_grid() -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    d = json.load(open(os.path.join(WSI_DIR, "grid_2d_and_stats.json"), encoding="utf-8"))
    g = d["grid_means"]
    mats = {m: np.zeros((5, 5), dtype=np.float64) for m in ("psnr", "lpips", "dists", "e_warp_sr", "tlp")}
    for i, ap in enumerate(GRID):
        for j, ah in enumerate(GRID):
            key = f"{ap:.2f}_{ah:.2f}"
            cell = g[key]
            for m in mats:
                mats[m][i, j] = float(cell[m])
    base = {m: float(mats[m][0, 0]) for m in mats}
    win4 = (
        (mats["psnr"] > base["psnr"])
        & (mats["lpips"] < base["lpips"])
        & (mats["dists"] < base["dists"])
        & (mats["e_warp_sr"] < base["e_warp_sr"])
    )
    return mats, win4, base


def load_rvf_grid() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, float]]:
    d = json.load(open(os.path.join(WSI_DIR, "realviformer_wsi_reds_real.json"), encoding="utf-8"))
    v = d["variants"]
    mats = {m: np.zeros((5, 5), dtype=np.float64) for m in ("psnr", "lpips", "dists", "e_warp_sr", "tlp")}
    for i, ap in enumerate(GRID):
        for j, ah in enumerate(GRID):
            key = f"p{ap:.2f}_h{ah:.2f}"
            cell = v[key]
            for m in mats:
                mats[m][i, j] = float(cell[m])
    base = {m: float(mats[m][0, 0]) for m in mats}
    win4_tlp = (
        (mats["psnr"] > base["psnr"])
        & (mats["lpips"] < base["lpips"])
        & (mats["dists"] < base["dists"])
        & (mats["tlp"] < base["tlp"])
    )
    win4_ew = (
        (mats["psnr"] > base["psnr"])
        & (mats["lpips"] < base["lpips"])
        & (mats["dists"] < base["dists"])
        & (mats["e_warp_sr"] < base["e_warp_sr"])
    )
    return mats, win4_tlp, win4_ew, base


def draw_panel(
    ax,
    mat: np.ndarray,
    win_mask: np.ndarray,
    title: str,
    fmt: str,
    cmap: str,
    vmin: float,
    vmax: float,
    show_ylabel: bool,
    show_xlabel: bool,
    row_tag: str | None = None,
    higher_is_better: bool = True,
):
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", origin="upper")
    # Subtle dashed uniform diagonal alpha_prop = alpha_head behind text
    ax.plot([-0.45, 4.45], [-0.45, 4.45], linestyle="--", color="#334155", linewidth=0.85, alpha=0.45, zorder=2)

    # Annotate every cell with adaptive high-contrast text
    norm_vals = (mat - vmin) / max(vmax - vmin, 1e-12)
    for i in range(5):
        for j in range(5):
            val = mat[i, j]
            nv = norm_vals[i, j]
            txt_color = "#FFFFFF" if (nv < 0.23 or nv > 0.83) else "#0F172A"
            if cmap.endswith("_r"):
                txt_color = "#FFFFFF" if (nv < 0.21 or nv > 0.81) else "#0F172A"
            fw = "bold" if win_mask[i, j] else "normal"
            ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=6.5, color=txt_color, fontweight=fw, zorder=5)
            if win_mask[i, j]:
                ax.add_patch(
                    Rectangle(
                        (j - 0.46, i - 0.46), 0.92, 0.92,
                        fill=False, edgecolor="#15803D", linewidth=1.4, zorder=6,
                    )
                )

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(LABELS, fontsize=6.9)
    ax.set_yticks(range(5))
    ax.set_yticklabels(LABELS, fontsize=6.9)
    ax.set_title(title, fontsize=7.6, fontweight="bold", pad=4.0, color="#0F172A")
    if show_xlabel:
        ax.set_xlabel(r"Upsampling head ratio $\alpha_{\mathrm{head}}$", fontsize=7.3, labelpad=2.5)
    if show_ylabel:
        ax.set_ylabel(r"Propagation ratio $\alpha_{\mathrm{prop}}$", fontsize=7.3, labelpad=2.5)
    if row_tag:
        ax.text(
            -0.52, 0.5, row_tag,
            transform=ax.transAxes, rotation=90, ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.7),
        )

    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#475569")
    ax.tick_params(length=2.2, width=0.6, pad=1.8)
    return im


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    rbv, rbv_win, rbv_base = load_rbv_grid()
    rvf, rvf_win_tlp, rvf_win_ew, rvf_base = load_rvf_grid()

    mm = 1.0 / 25.4
    fig, axes = plt.subplots(2, 3, figsize=(176 * mm, 96 * mm))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.925, bottom=0.125, wspace=0.15, hspace=0.28)

    # Row 1: RealBasicVSR (Bi-CNN, 6.29M)
    draw_panel(
        axes[0, 0], rbv["psnr"], rbv_win,
        f"(a) PSNR (dB $\\uparrow$) [base {rbv_base['psnr']:.2f}]",
        "{:.2f}", "RdYlBu", rbv["psnr"].min() - 0.05, rbv["psnr"].max() + 0.05,
        show_ylabel=True, show_xlabel=False,
        row_tag="RealBasicVSR\n(Bi-CNN, 6.29M)",
    )
    draw_panel(
        axes[0, 1], rbv["lpips"], rbv_win,
        f"(b) LPIPS ($\\downarrow$) [base {rbv_base['lpips']:.3f}]",
        "{:.3f}", "RdYlBu_r", rbv["lpips"].min() - 0.004, rbv["lpips"].max() + 0.004,
        show_ylabel=False, show_xlabel=False,
    )
    draw_panel(
        axes[0, 2], rbv["e_warp_sr"], rbv_win,
        f"(c) $E_{{\\mathrm{{warp}}}}$ ($\\downarrow$) [base {rbv_base['e_warp_sr']:.2f}]",
        "{:.2f}", "RdYlBu_r", rbv["e_warp_sr"].min() - 0.08, rbv["e_warp_sr"].max() + 0.08,
        show_ylabel=False, show_xlabel=False,
    )

    # Row 2: RealViformer (Uni-Transformer, 5.82M)
    draw_panel(
        axes[1, 0], rvf["psnr"], rvf_win_tlp,
        f"(d) PSNR (dB $\\uparrow$) [base {rvf_base['psnr']:.2f}]",
        "{:.2f}", "RdYlBu", rvf["psnr"].min() - 0.05, rvf["psnr"].max() + 0.05,
        show_ylabel=True, show_xlabel=True,
        row_tag="RealViformer\n(Uni-Trans., 5.82M)",
    )
    draw_panel(
        axes[1, 1], rvf["lpips"], rvf_win_tlp,
        f"(e) LPIPS ($\\downarrow$) [base {rvf_base['lpips']:.3f}]",
        "{:.3f}", "RdYlBu_r", rvf["lpips"].min() - 0.004, rvf["lpips"].max() + 0.004,
        show_ylabel=False, show_xlabel=True,
    )
    rvf_tlp_100 = rvf["tlp"] * 100.0
    draw_panel(
        axes[1, 2], rvf_tlp_100, rvf_win_tlp,
        f"(f) Formal tLP ($\\times 10^{{-2}}\\downarrow$) [base {rvf_base['tlp']*100:.2f}]",
        "{:.2f}", "RdYlBu_r", rvf_tlp_100.min() - 0.1, rvf_tlp_100.max() + 0.1,
        show_ylabel=False, show_xlabel=True,
    )

    # Compact legend footer safely inside margins
    fig.text(
        0.50, 0.022,
        "Blue = better, Red = worse  |  Dashed: uniform diagonal ($\\alpha_{\\mathrm{prop}}{=}\\alpha_{\\mathrm{head}}$)  |  "
        "Green box: 1-pass 4-axis win (RBV: 5/5 off-diag; RVF: 7/8 off-diag on tLP, 3/3 on $E_{\\mathrm{warp}}$)",
        ha="center", va="center", fontsize=6.2, color="#334155",
    )

    os.makedirs(os.path.dirname(PAPER_FIG), exist_ok=True)
    os.makedirs(os.path.dirname(RES_FIG), exist_ok=True)
    fig.savefig(PAPER_FIG, dpi=300)
    fig.savefig(RES_FIG, dpi=300)
    plt.close(fig)
    print(f"Saved {PAPER_FIG} and {RES_FIG}")


if __name__ == "__main__":
    main()
