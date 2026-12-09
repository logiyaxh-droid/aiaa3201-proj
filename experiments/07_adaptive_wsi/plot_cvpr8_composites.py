# -*- coding: utf-8 -*-
"""Generate two compact, high-density CVPR 8-page composite figures (PDF + PNG).

1. fig_adawsi_and_recal.{pdf,png}:
   (a) 2D dimensionless degradation phase space (q, b8) across 155 clips + AdaWSI-Phys-Zero contours
   (b) RealBasicVSR (CNN) unseen MVSR4x Pareto leap: Linear Ridge vs 2-pass Out(0.5) vs Head Re-Cal (GAN-free & Mild-GAN) & AdaSoup-Phys
   (c) RealViformer (Transformer) unseen MVSR4x Pareto leap: solving the 1-pass LPIPS barrier (< base 0.3814)

2. fig_horizon_dyn_soup.{pdf,png}:
   (a) 5,000-step horizon U-curve on REDS-Real & unseen MVSR4x
   (b) 100-frame dynamic 3-regime streaming alpha_prop(t) trajectories (RBV & RVF, chunk=11) with zero boundary-flicker annotation
   (c) Cross-architecture (RBV + RVF) 3-Endpoint AdaSoup-Phys vs Mixed Training & Static 50/50 Soup across all 4 paired regimes
"""
from __future__ import annotations

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.9,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT_DIR = "results/figures/adaptive_wsi"
PAPER_FIG = "paper/fig"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAPER_FIG, exist_ok=True)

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
P3 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase3/phase3_head_recal_rbv.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase3/phase3_head_recal_rvf.json", encoding="utf-8")),
}
P4 = json.load(open("results/07_adaptive_wsi/phase4/phase4_mixed_and_adasoup_rbv.json", encoding="utf-8"))
P6A = json.load(open("results/07_adaptive_wsi/phase6/phase6a_mild_gan_head_recal.json", encoding="utf-8"))
P6B = json.load(open("results/07_adaptive_wsi/phase6/phase6b_rvf_adasoup.json", encoding="utf-8"))
P8A = json.load(open("results/07_adaptive_wsi/phase8a/phase8a_adasoup_recal.json", encoding="utf-8"))
HOR = json.load(open("results/06_realworld_pixel_ft/metrics/weight_interp/horizon_ablation.json", encoding="utf-8"))


def _phys_eval(q: np.ndarray, b8: np.ndarray, spec: dict) -> np.ndarray:
    pr = spec["params"]
    opt = pr["a_opt"] / (1.0 + np.exp(-np.clip((q - pr["q0"]) / max(pr["tq"], 1e-3), -30, 30)))
    comp = np.maximum(0.0, b8 - pr["b0"])
    boost = pr["a_comp"] * (1.0 - np.exp(-comp / max(pr["tc"], 1e-4)))
    return np.clip(opt + boost, 0.0, spec["a_max"])


def plot_adawsi_and_recal():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85), dpi=220)

    # Panel (a): 2D dimensionless degradation phase space + AdaWSI-Phys-Zero contour
    ax = axes[0]
    ds_styles = {
        "reds_bicubic": ("Bicubic", "#1f77b4", "o"),
        "reds_mild": ("Mild Opt.", "#17becf", "s"),
        "mvsr4x": ("MVSR4x", "#d62728", "^"),
        "reds_real": ("REDS-Real", "#ff7f0e", "D"),
        "videolq": ("VideoLQ", "#2ca02c", "P"),
    }
    q_grid = np.linspace(0.75, 2.55, 140)
    b_grid = np.linspace(0.95, 2.05, 140)
    QQ, BB = np.meshgrid(q_grid, b_grid)
    spec = P1B["rbv"]["router_specs"]["adawsi_phys_zero"]
    ZZ = _phys_eval(QQ, BB, spec)
    cf = ax.contourf(QQ, BB, ZZ, levels=np.linspace(0.0, 0.55, 12), cmap="YlGnBu", alpha=0.52)
    cs = ax.contour(QQ, BB, ZZ, levels=[0.10, 0.20, 0.30, 0.40, 0.50], colors="#1b263b", linewidths=0.7, linestyles="--")
    ax.clabel(
        cs,
        inline=True,
        fontsize=6.4,
        fmt="%.2f",
        manual=[(0.95, 1.035), (0.95, 1.072), (1.12, 1.12), (1.41, 1.82), (1.66, 1.82)],
    )
    for ds, (label, col, mk) in ds_styles.items():
        qs = [PROBES[ds][c]["sharp_ratio"] for c in PROBES[ds]]
        bs = [min(PROBES[ds][c]["blockiness_8"], 2.02) for c in PROBES[ds]]
        ax.scatter(qs, bs, s=20, c=col, marker=mk, edgecolors="white", linewidths=0.4, alpha=0.88, label=label, zorder=4)
    ax.axhline(1.015, color="#555", ls=":", lw=0.7, alpha=0.7)
    ax.set_xlim(0.78, 2.52)
    ax.set_ylim(0.95, 2.05)
    ax.set_xlabel(r"Optical Sharpness $q = |\nabla^2 Y|/|\nabla Y|$")
    ax.set_ylabel(r"$8{\times}8$ Compression Blockiness $b_8$")
    ax.set_title("(a) 2D Phase Space & AdaWSI-Phys-Zero", fontweight="bold")
    cbar = fig.colorbar(cf, ax=ax, pad=0.015, shrink=0.92)
    cbar.set_label(r"$\alpha_{\mathrm{prop}}$", fontsize=7.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.88, ncol=2, fontsize=6.1, handletextpad=0.2, columnspacing=0.5)

    # Panels (b) & (c): MVSR4x Pareto breakthrough on RBV & RVF
    ridge_a = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    for idx, (arch, title, soup_pt, recal_zero_pt, recal_hyb_pt) in enumerate([
        (
            "rbv",
            "(b) RBV (CNN) · Unseen MVSR4x Frontier",
            P4["soup"]["adasoup_phys"]["datasets"]["mvsr4x"]["mean"],
            P8A["rbv"]["adasoup_recal_zero"]["datasets"]["mvsr4x"]["mean"],
            P8A["rbv"]["adasoup_hybrid_recal"]["datasets"]["mvsr4x"]["mean"],
        ),
        (
            "rvf",
            "(c) RVF (Transf.) · Unseen MVSR4x Frontier",
            P6B["rvf_adasoup_phys"]["datasets"]["mvsr4x"]["mean"],
            P8A["rvf"]["adasoup_recal_zero"]["datasets"]["mvsr4x"]["mean"],
            P8A["rvf"]["adasoup_hybrid_recal"]["datasets"]["mvsr4x"]["mean"],
        ),
    ]):
        ax = axes[idx + 1]
        vs = P0[arch]["datasets"]["mvsr4x"]["variants"]
        xs = [vs[f"p{int(round(a*100)):03d}_h100"]["mean"]["lpips"] for a in ridge_a]
        ys = [vs[f"p{int(round(a*100)):03d}_h100"]["mean"]["psnr"] for a in ridge_a]
        ax.plot(xs, ys, "-o", color="#4a5568", lw=1.45, ms=3.4, label=r"Linear Ridge ($\alpha_h{=}1$)")

        base_m = vs["base"]["mean"]
        ax.axvline(base_m["lpips"], color="#718096", ls="--", lw=0.85, alpha=0.65)
        ax.axhline(base_m["psnr"], color="#718096", ls="--", lw=0.85, alpha=0.65)

        pts = [
            ("Zero-shot Base", base_m, "#718096", "s", 46),
            ("2-pass Out(0.5) [2×]", vs["out50"]["mean"], "#805ad5", "P", 70),
            ("AdaWSI-Phys [1×]", P1[arch]["results"]["adawsi_phys"]["datasets"]["mvsr4x"]["mean"], "#ff7f0e", "^", 54),
            ("Head Re-Cal (GAN-free) [1×]", P3[arch]["results"]["recal_adawsi_zero"]["datasets"]["mvsr4x"]["mean"], "#2ca02c", "D", 48),
            ("AdaSoup-Phys [1×]", soup_pt, "#1f77b4", "h", 64),
            ("AdaSoup-Hybrid-ReCal [1×]", recal_hyb_pt, "#e67e22", "p", 74),
            ("AdaSoup-ReCal (zero) [1×]", recal_zero_pt, "#d62728", "*", 155),
        ]
        for lbl, m, col_c, mk, sz in pts:
            ax.scatter([m["lpips"]], [m["psnr"]], color=col_c, marker=mk, s=sz, edgecolors="white", linewidths=0.55, zorder=6, label=lbl)

        ax.invert_xaxis()
        ax.set_xlabel("MVSR4x LPIPS ↓  (right = sharper)")
        ax.set_ylabel("MVSR4x PSNR (dB) ↑")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.22, lw=0.5)
        ax.text(0.03, 0.96, "Upper-right:\n↑→ Better than Base", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.4, color="#2f6f3e",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#eefaf0", edgecolor="#8cc89a", lw=0.6))

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.075), columnspacing=1.0, handletextpad=0.35)
    plt.tight_layout(rect=[0, 0.085, 1, 1])
    for ext in ("pdf", "png"):
        dst = os.path.join(OUT_DIR, f"fig_adawsi_and_recal.{ext}")
        fig.savefig(dst, bbox_inches="tight")
        if ext == "pdf":
            shutil.copyfile(dst, os.path.join(PAPER_FIG, "fig_adawsi_and_recal.pdf"))
    plt.close(fig)
    print("[COMPOSITE 1] Saved fig_adawsi_and_recal.{pdf,png}")


def plot_horizon_dyn_soup():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85), dpi=220)

    # Panel (a): 5,000-step Horizon U-Curve (REDS-Real WSI(0.5,1.0) & MVSR4x Out(0.5) LPIPS)
    ax = axes[0]
    steps = HOR["eval_steps"]
    reds_lp = [HOR["checkpoints"][str(s)]["reds_real"]["wsi_p05_h10"]["lpips"] for s in steps]
    reds_ps = [HOR["checkpoints"][str(s)]["reds_real"]["wsi_p05_h10"]["psnr"] for s in steps]
    mvsr_lp = [HOR["checkpoints"][str(s)]["mvsr4x"]["out_a500"]["lpips"] for s in steps]

    ax.axvspan(500, 1500, color="#e8f5e9", alpha=0.85, zorder=0, label="Optimum (500–1.5k)")
    l1, = ax.plot(steps, reds_lp, "-o", color="#1f77b4", lw=1.6, ms=4.5, label="REDS-Real WSI LPIPS ↓")
    l2, = ax.plot(steps, mvsr_lp, "-s", color="#d62728", lw=1.6, ms=4.5, label="MVSR4x Out(0.5) LPIPS ↓")
    ax.axhline(HOR["rbv_mvsr"]["lpips"], color="#d62728", ls=":", lw=0.9, alpha=0.7)
    ax.text(650, HOR["rbv_mvsr"]["lpips"] + 0.0022, "MVSR4x Base (0.395)", color="#b22222", fontsize=6.3)
    ax.set_xlabel("Stage-1 Fine-Tuning Steps (RBV)")
    ax.set_ylabel("LPIPS ↓  (lower is better)")
    ax.set_xticks(steps)
    ax.set_xticklabels(["500", "1.5k", "3.0k", "5.0k"])
    ax.set_title("(a) 5k-Step Horizon U-Curve", fontweight="bold")
    ax.grid(alpha=0.22, lw=0.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3, = ax2.plot(steps, reds_ps, "--^", color="#2ca02c", lw=1.35, ms=4.2, label="REDS-Real PSNR ↑")
    ax2.set_ylabel("REDS-Real PSNR (dB) ↑", color="#2ca02c")
    ax2.tick_params(axis="y", colors="#2ca02c")
    ax.legend([l1, l2, l3], [l.get_label() for l in (l1, l2, l3)], loc="center right", bbox_to_anchor=(0.98, 0.56), frameon=True, framealpha=0.92, fontsize=6.2)

    # Panel (b): 100-frame Dynamic 3-Regime Streaming alpha(t) (BOTH RBV & RVF)
    ax = axes[1]
    seg_colors = [("#e6f2ff", "Clean\n(0–32)"), ("#fff0e6", "H.264\n(33–65)"), ("#fde8e8", "Defocus\n(66–99)")]
    t_frames = np.arange(100)
    for (s, e, _), (bg, lbl) in zip(P2["rbv"]["segments"], seg_colors):
        ax.axvspan(s, e, color=bg, alpha=0.72, zorder=0)
        ax.text((s + e) / 2.0, 0.545, lbl, ha="center", va="top", fontsize=6.7, color="#333", fontweight="bold")
    for arch, col_c, ls, lbl in [
        ("rbv", "#d62728", "-", "RBV AdaWSI-Phys (bound. Ew 6.94 < 7.29)"),
        ("rbv_ema", "#1f77b4", "--", "RBV + EMA (bound. Ew 6.96)"),
        ("rvf", "#2ca02c", "-", "RVF AdaWSI-Phys (bound. Ew 6.00 < 6.07)"),
    ]:
        if arch == "rbv_ema":
            clips = sorted(P2["rbv"]["methods"]["adawsi_phys_ema"]["clips"].keys())
            traj = np.mean([P2["rbv"]["methods"]["adawsi_phys_ema"]["clips"][c]["alpha_traj"] for c in clips], axis=0)
        else:
            clips = sorted(P2[arch]["methods"]["adawsi_phys"]["clips"].keys())
            traj = np.mean([P2[arch]["methods"]["adawsi_phys"]["clips"][c]["alpha_traj"] for c in clips], axis=0)
        ax.step(t_frames, traj, where="post", color=col_c, lw=1.55, ls=ls, label=lbl)
    ax.set_ylim(0.0, 0.57)
    ax.set_xlim(0, 99)
    ax.set_xlabel("Frame Index $t$ (5 Unseen 100f Streams, chunk=11)")
    ax.set_ylabel(r"Active $\alpha_{\mathrm{prop}}(t)$")
    ax.set_title("(b) Dynamic 100f Stream: Smooth Regime Tracking", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.90, fontsize=6.1)
    ax.grid(alpha=0.22, lw=0.5)

    # Panel (c): Cross-Architecture (RBV + RVF) 3-Endpoint AdaSoup-Phys vs Static Soup & Mixed
    ax = axes[2]
    regimes = [("reds_bicubic", "Bicubic"), ("reds_mild", "Mild"), ("mvsr4x", "MVSR4x"), ("reds_real", "REDS-Real")]
    x = np.arange(len(regimes))
    bw = 0.165

    def rbv_dp(key, ds):
        b = P0["rbv"]["datasets"][ds]["variants"]["base"]["mean"]["psnr"]
        if key == "mixed":
            v = P4["mixed"]["mixed_p050_h100"]["datasets"][ds]["mean"]["psnr"]
        elif key == "static":
            v = P4["soup"]["soup_fixed_50_50"]["datasets"][ds]["mean"]["psnr"]
        elif key == "adasoup":
            v = P4["soup"]["adasoup_phys"]["datasets"][ds]["mean"]["psnr"]
        else:
            v = P8A["rbv"]["adasoup_recal_zero"]["datasets"][ds]["mean"]["psnr"]
        return v - b

    def rvf_dp(key, ds):
        b = P0["rvf"]["datasets"][ds]["variants"]["base"]["mean"]["psnr"]
        if key == "static":
            v = P6B["rvf_soup_fixed_50_50"]["datasets"][ds]["mean"]["psnr"]
        elif key == "adasoup":
            v = P6B["rvf_adasoup_phys"]["datasets"][ds]["mean"]["psnr"]
        else:
            v = P8A["rvf"]["adasoup_recal_zero"]["datasets"][ds]["mean"]["psnr"]
        return v - b

    bw = 0.132
    ax.bar(x - 2.5 * bw, [rbv_dp("mixed", d) for d, _ in regimes], width=bw, color="#ff7f0e", label="RBV B1_mixed")
    ax.bar(x - 1.5 * bw, [rbv_dp("static", d) for d, _ in regimes], width=bw, color="#9ecae1", label="RBV Static 50/50")
    ax.bar(x - 0.5 * bw, [rbv_dp("adasoup", d) for d, _ in regimes], width=bw, color="#3182bd", label="RBV AdaSoup-Phys")
    ax.bar(x + 0.5 * bw, [rbv_dp("recal", d) for d, _ in regimes], width=bw, color="#08519c", label="RBV AdaSoup-ReCal (zero)")
    ax.bar(x + 1.5 * bw, [rvf_dp("adasoup", d) for d, _ in regimes], width=bw, color="#fb6a4a", label="RVF AdaSoup-Phys")
    ax.bar(x + 2.5 * bw, [rvf_dp("recal", d) for d, _ in regimes], width=bw, color="#a50f15", label="RVF AdaSoup-ReCal (zero)")

    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes])
    ax.set_ylabel(r"$\Delta$PSNR vs Zero-Shot Base (dB) ↑")
    ax.set_title("(c) Cross-Arch 3-Endpoint AdaSoup-Phys", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.90, fontsize=6.0, ncol=1)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        dst = os.path.join(OUT_DIR, f"fig_horizon_dyn_soup.{ext}")
        fig.savefig(dst, bbox_inches="tight")
        if ext == "pdf":
            shutil.copyfile(dst, os.path.join(PAPER_FIG, "fig_horizon_dyn_soup.pdf"))
    plt.close(fig)
    print("[COMPOSITE 2] Saved fig_horizon_dyn_soup.{pdf,png}")


if __name__ == "__main__":
    plot_adawsi_and_recal()
    plot_horizon_dyn_soup()
