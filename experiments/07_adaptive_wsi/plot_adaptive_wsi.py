# -*- coding: utf-8 -*-
"""Generate publication-grade figures for Input-Adaptive Decoupled WSI (Exp 07).

Produces three vector PDF + high-DPI PNG figures in results/figures/adaptive_wsi/:
  1. fig_adawsi_phase_space : 2D dimensionless degradation space (sharp_ratio vs
     blockiness_8) across 155 clips from 5 regimes + AdaWSI-Phys contour field.
  2. fig_adawsi_5regime_ridge : Cross-architecture (RBV + RVF) 1D decoupled ridge
     curves across MVSR4x, REDS-Real, REDS-Bicubic, and VideoLQ with AdaWSI-Phys
     vs fixed baselines and honest controls.
  3. fig_adawsi_dynamic100 : 100-frame dynamic 3-regime streaming alpha(t)
     trajectory and per-transition E_warp(t) boundary stability audit.
"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT_DIR = "results/figures/adaptive_wsi"
os.makedirs(OUT_DIR, exist_ok=True)

PROBES = json.load(open("results/07_adaptive_wsi/phase0/probes_5regimes.json", encoding="utf-8"))
P0 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase0/phase0_rbv_5regimes.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase0/phase0_rvf_5regimes.json", encoding="utf-8")),
}
P1 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase1/phase1_rbv_eval.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase1/phase1_rvf_eval.json", encoding="utf-8")),
}
P1B = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase1b/phase1b_rbv_eval.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase1b/phase1b_rvf_eval.json", encoding="utf-8")),
}
P2 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase2/phase2_dyn100_rbv.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase2/phase2_dyn100_rvf.json", encoding="utf-8")),
}


def _phys_eval(q: np.ndarray, b8: np.ndarray, spec: dict) -> np.ndarray:
    pr = spec["params"]
    opt = pr["a_opt"] / (1.0 + np.exp(-np.clip((q - pr["q0"]) / max(pr["tq"], 1e-3), -30, 30)))
    comp = np.maximum(0.0, b8 - pr["b0"])
    boost = pr["a_comp"] * (1.0 - np.exp(-comp / max(pr["tc"], 1e-4)))
    return np.clip(opt + boost, 0.0, spec["a_max"])


def plot_phase_space():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=220)
    ds_styles = {
        "reds_bicubic": ("REDS-Bicubic (clean)", "#1f77b4", "o"),
        "reds_mild": ("REDS-Mild (1st-order)", "#17becf", "s"),
        "mvsr4x": ("MVSR4x (real optical)", "#d62728", "^"),
        "reds_real": ("REDS-Real (2nd-order H.264)", "#ff7f0e", "D"),
        "videolq": ("VideoLQ (blind wild)", "#2ca02c", "P"),
    }

    q_grid = np.linspace(0.75, 2.55, 160)
    b_grid = np.linspace(0.95, 2.05, 160)
    QQ, BB = np.meshgrid(q_grid, b_grid)

    specs = [
        (axes[0], P1B["rbv"]["router_specs"]["adawsi_phys_zero"], "(a) First-Principles Physical Field: AdaWSI-Phys-Zero"),
        (axes[1], P1["rbv"]["router_specs"]["adawsi_phys"], "(b) REDS-Train Calibrated Field: AdaWSI-Phys [TrainCal]"),
    ]
    for ax, spec, title in specs:
        ZZ = _phys_eval(QQ, BB, spec)
        cf = ax.contourf(QQ, BB, ZZ, levels=np.linspace(0.0, 0.55, 12), cmap="YlGnBu", alpha=0.55)
        cs = ax.contour(QQ, BB, ZZ, levels=[0.10, 0.20, 0.30, 0.40, 0.50], colors="#1b263b", linewidths=0.75, linestyles="--")
        ax.clabel(cs, inline=True, fontsize=6.8, fmt="%.2f")
        for ds, (label, col, mk) in ds_styles.items():
            qs = [PROBES[ds][c]["sharp_ratio"] for c in PROBES[ds]]
            bs = [min(PROBES[ds][c]["blockiness_8"], 2.02) for c in PROBES[ds]]
            ax.scatter(qs, bs, s=24, c=col, marker=mk, edgecolors="white", linewidths=0.45, alpha=0.88, label=label, zorder=4)
        ax.axhline(1.015, color="#555", ls=":", lw=0.7, alpha=0.7)
        ax.set_xlim(0.78, 2.52)
        ax.set_ylim(0.95, 2.05)
        ax.set_xlabel("Optical Sharpness Support  (sharp_ratio = |Lap| / |Sobel|)")
        ax.set_ylabel("8×8 Compression Blockiness  (blockiness_8)")
        ax.set_title(title, fontweight="bold")
        cbar = fig.colorbar(cf, ax=ax, pad=0.02, shrink=0.92)
        cbar.set_label(r"Predicted $\alpha_{\mathrm{prop}}$", fontsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_adawsi_phase_space.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_5regime_ridge():
    ridge_a = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 5.8), dpi=220)
    arch_labels = [("rbv", "RealBasicVSR (CNN, 6.29M)"), ("rvf", "RealViformer (Transformer, 5.82M)")]
    ds_panels = [
        ("reds_bicubic", "REDS-Bicubic (Clean)", "psnr", "PSNR (dB) ↑", True),
        ("mvsr4x", "MVSR4x (Real Optical)", "lpips", "LPIPS ↓", False),
        ("reds_real", "REDS-Real (Heavy H.264)", "lpips", "LPIPS ↓", False),
        ("videolq", "VideoLQ (50 Blind Wild)", "musiq", "MUSIQ ↑", True),
    ]

    for row, (arch, arch_title) in enumerate(arch_labels):
        for col, (ds, ds_title, metric, ylabel, higher_better) in enumerate(ds_panels):
            ax = axes[row, col]
            vs = P0[arch]["datasets"][ds]["variants"]
            ys = [vs[f"p{int(round(a*100)):03d}_h100"]["mean"][metric] for a in ridge_a]
            base_y = vs["base"]["mean"][metric]
            out50_y = vs["out50"]["mean"][metric]

            ax.plot(ridge_a, ys, "-o", color="#4a5568", lw=1.6, ms=3.5, label=r"1D Ridge ($\alpha_{\mathrm{head}}=1$)")
            ax.axhline(base_y, color="#718096", ls="--", lw=1.0, label="Zero-shot Base (0,0)")
            ax.axhline(out50_y, color="#805ad5", ls=":", lw=1.1, label="2-pass Out(0.5)")

            # Plot AdaWSI-Phys [TrainCal], AdaWSI-Phys-Zero, Const-Mean, Ridge/CleanOnly
            pts = [
                ("AdaWSI-Phys (TrainCal)", P1[arch]["results"]["adawsi_phys"]["datasets"][ds], "#d62728", "*", 115),
                ("AdaWSI-Phys-Zero", P1B[arch]["results"]["adawsi_phys_zero"]["datasets"][ds], "#2ca02c", "D", 50),
                ("Const-Mean Ctrl", P1[arch]["results"]["ctrl_const_mean"]["datasets"][ds], "#ff7f0e", "X", 55),
                ("CleanOnly / Ridge", P1[arch]["results"]["adawsi_ridge"]["datasets"][ds], "#1f77b4", "v", 45),
            ]
            for lbl, d_item, col_c, mk, sz in pts:
                ax.scatter(
                    [d_item["alpha_mean"]],
                    [d_item["mean"][metric]],
                    color=col_c,
                    marker=mk,
                    s=sz,
                    zorder=6,
                    edgecolors="white",
                    linewidths=0.5,
                    label=lbl,
                )

            if row == 0:
                ax.set_title(ds_title, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{arch_title}\n{ylabel}")
            else:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel(r"Propagation Ratio $\alpha_{\mathrm{prop}}$")
            ax.grid(alpha=0.22, lw=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_adawsi_5regime_ridge.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_dynamic100():
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 5.2), dpi=220, sharex="col")
    seg_colors = [("#e6f2ff", "Seg 1: Clean/Mild\n(0–32)"), ("#fff0e6", "Seg 2: H.264 Collapse\n(33–65)"), ("#fde8e8", "Seg 3: Optical Defocus\n(66–99)")]

    for col, (arch, title) in enumerate([("rbv", "(a) RealBasicVSR (CNN)"), ("rvf", "(b) RealViformer (Transformer)")]):
        d = P2[arch]
        clips = sorted(d["methods"]["adawsi_phys"]["clips"].keys())
        t_frames = np.arange(100)
        a_phys = np.mean([d["methods"]["adawsi_phys"]["clips"][c]["alpha_traj"] for c in clips], axis=0)
        a_ema = np.mean([d["methods"]["adawsi_phys_ema"]["clips"][c]["alpha_traj"] for c in clips], axis=0)

        ax_top = axes[0, col]
        for (s, e, _), (bg, lbl) in zip(d["segments"], seg_colors):
            ax_top.axvspan(s, e, color=bg, alpha=0.75, zorder=0)
            ax_top.text((s + e) / 2.0, 0.525, lbl, ha="center", va="top", fontsize=7.0, color="#333")
        ax_top.step(t_frames, a_phys, where="post", color="#d62728", lw=1.6, label="AdaWSI-Phys (per-chunk)")
        ax_top.step(t_frames, a_ema, where="post", color="#1f77b4", lw=1.4, ls="--", label="AdaWSI-Phys + EMA (0.3)")
        ax_top.set_ylim(0.0, 0.56)
        ax_top.set_title(f"{title}: Dynamic Weight Trajectory", fontweight="bold")
        if col == 0:
            ax_top.set_ylabel(r"Active $\alpha_{\mathrm{prop}}(t)$")
        ax_top.legend(loc="lower left", frameon=True, framealpha=0.85)
        ax_top.grid(alpha=0.22, lw=0.5)

        ax_bot = axes[1, col]
        t_tr = np.arange(99)
        for (s, e, _), (bg, _) in zip(d["segments"], seg_colors):
            ax_bot.axvspan(s, min(e, 99), color=bg, alpha=0.6, zorder=0)
        for m, col_c, ls, lbl in [
            ("base", "#718096", ":", "Base (0,0)"),
            ("p050_h100", "#ff7f0e", "-", "Fixed WSI (0.5, 1.0)"),
            ("adawsi_phys_ema", "#1f77b4", "-", "AdaWSI-Phys + EMA (1-pass)"),
        ]:
            ew_curve = np.nanmean([d["methods"][m]["clips"][c]["per_trans_ewarp"] for c in clips], axis=0)
            ax_bot.plot(t_tr, ew_curve, color=col_c, ls=ls, lw=1.25, alpha=0.9, label=lbl)
        ax_bot.set_xlabel("Frame Index $t$ (5 Unseen Handheld Videos × 100 Frames, chunk=11)")
        if col == 0:
            ax_bot.set_ylabel(r"Mean Transition $E_{\mathrm{warp}}(t)$ ↓")
        ax_bot.legend(loc="upper right", frameon=True, framealpha=0.85)
        ax_bot.grid(alpha=0.22, lw=0.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_adawsi_dynamic100.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_phase_space()
    plot_5regime_ridge()
    plot_dynamic100()
    print("[FIGURES] Saved all 3 Adaptive WSI PDF+PNG figures to", OUT_DIR)
