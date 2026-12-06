# -*- coding: utf-8 -*-
"""Plot Phase 4 comparison: Single-Expert Mixed Training vs Static Soup vs 3-Endpoint AdaSoup-Phys."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT_DIR = "results/figures/adaptive_wsi"
os.makedirs(OUT_DIR, exist_ok=True)

P0 = json.load(open("results/07_adaptive_wsi/phase0/phase0_rbv_5regimes.json", encoding="utf-8"))
P1 = json.load(open("results/07_adaptive_wsi/phase1/phase1_rbv_eval.json", encoding="utf-8"))
P3 = json.load(open("results/07_adaptive_wsi/phase3/phase3_head_recal_rbv.json", encoding="utf-8"))
P4 = json.load(open("results/07_adaptive_wsi/phase4/phase4_mixed_and_adasoup_rbv.json", encoding="utf-8"))


def get_m(method_key: str, ds: str, metric: str) -> float:
    if method_key == "base":
        return P0["datasets"][ds]["variants"]["base"]["mean"][metric]
    if method_key == "p050":
        return P0["datasets"][ds]["variants"]["p050_h100"]["mean"][metric]
    if method_key == "out50":
        return P0["datasets"][ds]["variants"]["out50"]["mean"][metric]
    if method_key == "adawsi":
        return P1["results"]["adawsi_phys"]["datasets"][ds]["mean"][metric]
    if method_key == "recal_zero":
        return P3["results"]["recal_adawsi_zero"]["datasets"][ds]["mean"][metric]
    if method_key == "mixed_p050":
        return P4["mixed"]["mixed_p050_h100"]["datasets"][ds]["mean"][metric]
    if method_key == "soup_fixed":
        return P4["soup"]["soup_fixed_50_50"]["datasets"][ds]["mean"][metric]
    if method_key == "adasoup":
        return P4["soup"]["adasoup_phys"]["datasets"][ds]["mean"][metric]
    raise KeyError(method_key)


def main():
    regimes = [
        ("reds_bicubic", "REDS-Bicubic\n(Clean)"),
        ("reds_mild", "REDS-Mild\n(1st-Order)"),
        ("mvsr4x", "MVSR4x\n(Real Optical)"),
        ("reds_real", "REDS-Real\n(Heavy H.264)"),
    ]
    methods = [
        ("p050", "Fixed WSI (0.5,1.0) [1×]", "#718096"),
        ("out50", "2-pass Out(0.5) [2×]", "#805ad5"),
        ("mixed_p050", "Mixed-Degr. B1_mixed [1×]", "#ff7f0e"),
        ("soup_fixed", "Static 50/50 Soup [1×]", "#1f77b4"),
        ("recal_zero", "Head Re-Cal + AdaWSI [1×]", "#2ca02c"),
        ("adasoup", "3-Endpoint AdaSoup-Phys [1×]", "#d62728"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=220)
    x = np.arange(len(regimes))
    bw = 0.13

    # Panel (a): Delta PSNR vs Zero-shot Base (dB, higher is better)
    ax = axes[0]
    for i, (mk, lbl, col) in enumerate(methods):
        vals = [get_m(mk, ds, "psnr") - get_m("base", ds, "psnr") for ds, _ in regimes]
        ax.bar(x + (i - 2.5) * bw, vals, width=bw, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes])
    ax.set_ylabel(r"$\Delta$PSNR vs Zero-shot Base (dB) ↑")
    ax.set_title("(a) Fidelity Gain Across All 4 Paired Regimes", fontweight="bold")
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # Panel (b): Relative Delta LPIPS vs Zero-shot Base (%, lower is better)
    ax = axes[1]
    for i, (mk, lbl, col) in enumerate(methods):
        vals = [(get_m(mk, ds, "lpips") / get_m("base", ds, "lpips") - 1.0) * 100.0 for ds, _ in regimes]
        ax.bar(x + (i - 2.5) * bw, vals, width=bw, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes])
    ax.set_ylabel(r"Relative $\Delta$LPIPS vs Zero-shot Base (%) ↓")
    ax.set_title("(b) Perceptual Gain Across All 4 Paired Regimes", fontweight="bold")
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_adasoup_5regime.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("[FIGURES] Saved fig_adasoup_5regime.{pdf,png}")


if __name__ == "__main__":
    main()
