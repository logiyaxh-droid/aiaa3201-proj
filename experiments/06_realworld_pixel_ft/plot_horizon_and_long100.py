# -*- coding: utf-8 -*-
"""Generate compact 3-panel CVPR Figure 4: 5,000-step horizon optimum + 100-frame stability.

Panels:
  (a) In-domain REDS-Real LPIPS vs. training steps (U-shaped optimum at 500-1,500 steps)
  (b) Unseen dual-camera MVSR4x LPIPS vs. training steps (U-shaped optimum; >1.5k flips negative)
  (c) 100-frame unseen handheld E_warp across 99 transitions (-35% chunk-boundary spike reduction)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WSI_DIR = os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp")
PAPER_FIG = os.path.join(REPO_ROOT, "paper", "fig", "fig_horizon_and_long100.pdf")
RES_FIG = os.path.join(REPO_ROOT, "results", "figures", "realworld_vsr", "horizon_and_long100.png")


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    hor = json.load(open(os.path.join(WSI_DIR, "horizon_ablation.json"), encoding="utf-8"))
    l100 = json.load(open(os.path.join(WSI_DIR, "long100_wild.json"), encoding="utf-8"))

    # Parse horizon ablation points
    ckpts = hor["checkpoints"]
    steps = [0] + [int(k) for k in sorted(ckpts.keys(), key=int)]
    rbv_r_lp = float(hor["rbv_reds"]["lpips"])
    rbv_m_lp = float(hor["rbv_mvsr"]["lpips"])

    def series(ds_key: str, var_key: str, metric: str, base_val: float) -> list[float]:
        vals = [base_val]
        for s in steps[1:]:
            vals.append(float(ckpts[str(s)][ds_key][var_key][metric]))
        return vals

    r_b1 = series("reds_real", "b1", "lpips", rbv_r_lp)
    r_out = series("reds_real", "out_a500", "lpips", rbv_r_lp)
    r_wsi = series("reds_real", "wsi_p05_h10", "lpips", rbv_r_lp)

    m_b1 = series("mvsr4x", "b1", "lpips", rbv_m_lp)
    m_out = series("mvsr4x", "out_a500", "lpips", rbv_m_lp)
    m_wsi = series("mvsr4x", "wsi_p04_h10", "lpips", rbv_m_lp)

    # Parse 100-frame mean per-transition E_warp across the 5 handheld videos
    def mean_ew_curve(var_name: str) -> np.ndarray:
        clips = l100["variants"][var_name]["clips"]
        arrs = [np.asarray(clips[c]["per_pair_ewarp"], dtype=np.float64) for c in sorted(clips)]
        return np.mean(arrs, axis=0)

    ew_rbv = mean_ew_curve("rbv")
    ew_b1 = mean_ew_curve("b1")
    ew_out = mean_ew_curve("out_a500")
    ew_wsi = mean_ew_curve("wsi_p03_h10")
    t_idx = np.arange(len(ew_rbv))

    mm = 1.0 / 25.4
    fig, axes = plt.subplots(1, 3, figsize=(176 * mm, 47 * mm))
    fig.subplots_adjust(left=0.062, right=0.992, top=0.80, bottom=0.20, wspace=0.25)

    c_rbv = "#64748B"
    c_b1 = "#DC2626"
    c_out = "#2563EB"
    c_wsi = "#15803D"

    # (a) REDS-Real LPIPS vs training steps
    ax = axes[0]
    ax.axvspan(450, 1600, color="#DCFCE7", alpha=0.55, zorder=0)
    ax.axhline(rbv_r_lp, color=c_rbv, ls="--", lw=0.9, label="RBV base")
    ax.plot(steps, r_b1, color=c_b1, ls=":", marker="o", ms=3.5, lw=1.2, label="Stage-1 B1 (1×)")
    ax.plot(steps, r_out, color=c_out, ls="-", marker="s", ms=3.3, lw=1.35, label="Out blend 0.5 (2×)")
    ax.plot(steps, r_wsi, color=c_wsi, ls="-", marker="^", ms=4.0, lw=1.55, label="Decoupled WSI (1×)")
    ax.set_title("(a) In-Domain REDS-Real LPIPS ($\\downarrow$)", fontsize=7.6, fontweight="bold", pad=4)
    ax.set_xlabel("Training steps (rel. drift 0–4.45%)", fontsize=7.0, labelpad=2)
    ax.set_ylabel("LPIPS ($\\downarrow$)", fontsize=7.0, labelpad=2)
    ax.set_xticks([0, 1500, 3000, 5000])
    ax.set_xticklabels(["0", "1.5k", "3k", "5k"], fontsize=6.7)
    ax.tick_params(axis="y", labelsize=6.7)
    ax.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax.annotate("opt.", xy=(1500, r_wsi[2]), xytext=(2000, 0.4335),
                fontsize=6.4, color=c_wsi, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=c_wsi, lw=0.7))

    # (b) Unseen MVSR4x LPIPS vs training steps
    ax = axes[1]
    ax.axvspan(450, 1600, color="#DCFCE7", alpha=0.55, zorder=0)
    ax.axhline(rbv_m_lp, color=c_rbv, ls="--", lw=0.9)
    ax.plot(steps, m_b1, color=c_b1, ls=":", marker="o", ms=3.5, lw=1.2)
    ax.plot(steps, m_out, color=c_out, ls="-", marker="s", ms=3.3, lw=1.35)
    ax.plot(steps, m_wsi, color=c_wsi, ls="-", marker="^", ms=4.0, lw=1.55)
    ax.set_title("(b) Unseen MVSR4x LPIPS ($\\downarrow$)", fontsize=7.6, fontweight="bold", pad=4)
    ax.set_xlabel("Training steps", fontsize=7.0, labelpad=2)
    ax.set_ylabel("LPIPS ($\\downarrow$, unseen)", fontsize=7.0, labelpad=2)
    ax.set_xticks([0, 1500, 3000, 5000])
    ax.set_xticklabels(["0", "1.5k", "3k", "5k"], fontsize=6.7)
    ax.tick_params(axis="y", labelsize=6.7)
    ax.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax.text(2850, 0.386, "worse than RBV\npast 1.5k", fontsize=6.0, color="#991B1B", ha="left", va="center")

    # (c) 100-frame handheld E_warp across 99 transitions
    ax = axes[2]
    ax.plot(t_idx, ew_rbv, color=c_rbv, ls="--", lw=0.9, alpha=0.85)
    ax.plot(t_idx, ew_b1, color=c_b1, ls=":", lw=1.1, alpha=0.9)
    ax.plot(t_idx, ew_out, color=c_out, ls="-", lw=1.15, alpha=0.9)
    ax.plot(t_idx, ew_wsi, color=c_wsi, ls="-", lw=1.35)
    ax.set_title("(c) 100-Frame Handheld $E_{\\mathrm{warp}}$ ($\\downarrow$)", fontsize=7.6, fontweight="bold", pad=4)
    ax.set_xlabel("Frame transition $t \\to t{+}1$ (chunk=25)", fontsize=7.0, labelpad=2)
    ax.set_ylabel("$E_{\\mathrm{warp}}$ ($\\downarrow$)", fontsize=7.0, labelpad=2)
    ax.set_xticks([0, 24, 49, 74, 98])
    ax.set_xticklabels(["0", "24", "49", "74", "98"], fontsize=6.7)
    ax.tick_params(axis="y", labelsize=6.7)
    ax.set_ylim(2.2, 11.8)
    ax.grid(True, linestyle=":", alpha=0.45, linewidth=0.5)
    ax.annotate("$-35\\%$ spike", xy=(49, ew_wsi[49]), xytext=(56, 9.6),
                fontsize=6.3, color=c_wsi, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=c_wsi, lw=0.75))

    for ax in axes:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.65)
            ax.spines[sp].set_color("#334155")
        ax.tick_params(length=2.2, width=0.6)

    # Single shared legend at top
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=4, frameon=False, fontsize=6.8, handlelength=2.2, columnspacing=1.5,
    )

    os.makedirs(os.path.dirname(PAPER_FIG), exist_ok=True)
    os.makedirs(os.path.dirname(RES_FIG), exist_ok=True)
    fig.savefig(PAPER_FIG, dpi=300)
    fig.savefig(RES_FIG, dpi=300)
    plt.close(fig)
    print(f"Saved {PAPER_FIG} and {RES_FIG}")


if __name__ == "__main__":
    main()
