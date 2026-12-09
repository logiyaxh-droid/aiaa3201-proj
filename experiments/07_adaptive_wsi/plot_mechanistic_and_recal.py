# -*- coding: utf-8 -*-
"""Generate publication-grade figures for Phase 5 (Mechanistic Proof) & Phase 3 (Head Re-Cal).

Outputs to results/figures/adaptive_wsi/:
  1. fig_mechanistic_proof.{pdf,png} : 3-panel mechanistic proof (PSD overshoot on
     MVSR4x vs REDS-Real, 25-frame recurrent amplification curves, submodule flip).
  2. fig_recal_pareto_breakthrough.{pdf,png} : Cross-architecture Pareto frontier
     showing 1-pass Post-WSI Head Re-Cal + AdaWSI dominating linear WSI & 2-pass Out(0.5).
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
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUT_DIR = "results/figures/adaptive_wsi"
os.makedirs(OUT_DIR, exist_ok=True)

P0 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase0/phase0_rbv_5regimes.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase0/phase0_rvf_5regimes.json", encoding="utf-8")),
}
P1 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase1/phase1_rbv_eval.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase1/phase1_rvf_eval.json", encoding="utf-8")),
}
P3 = {
    "rbv": json.load(open("results/07_adaptive_wsi/phase3/phase3_head_recal_rbv.json", encoding="utf-8")),
    "rvf": json.load(open("results/07_adaptive_wsi/phase3/phase3_head_recal_rvf.json", encoding="utf-8")),
}
P5 = json.load(open("results/07_adaptive_wsi/phase5/phase5_mechanistic_probe.json", encoding="utf-8"))
P8B = json.load(open("results/07_adaptive_wsi/phase8b/phase8b_edvr_nonrecurrent.json", encoding="utf-8"))


def plot_mechanistic_proof():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=220)

    # Panel (a): High-Frequency Energy Ratio E_hi / GT on REDS-Real vs MVSR4x
    ax = axes[0]
    tags = ["base_00", "head_01", "dec_05_10", "prop_10"]
    labels = ["Base\n(0,0)", "Head\n(0,1)", "Decoupled\n(0.5,1.0)", "Prop\n(1,0)"]
    x = np.arange(len(tags))
    w = 0.20

    def _ratio(arch, ds, tag):
        return P5[arch]["psd"][ds][tag]["e_high"] / P5[arch]["psd"][ds]["gt"]["e_high"]

    rbv_rr = [_ratio("rbv", "reds_real", t) for t in tags]
    rvf_rr = [_ratio("rvf", "reds_real", t) for t in tags]
    rbv_mv = [_ratio("rbv", "mvsr4x", t) for t in tags]
    rvf_mv = [_ratio("rvf", "mvsr4x", t) for t in tags]

    ax.bar(x - 1.5 * w, rbv_rr, width=w, color="#1f77b4", label="RBV · REDS-Real")
    ax.bar(x - 0.5 * w, rvf_rr, width=w, color="#6baed6", label="RVF · REDS-Real")
    ax.bar(x + 0.5 * w, rbv_mv, width=w, color="#d62728", label="RBV · MVSR4x")
    ax.bar(x + 1.5 * w, rvf_mv, width=w, color="#fc9272", label="RVF · MVSR4x")
    ax.axhline(1.0, color="#222", ls="--", lw=1.0, label="GT Reference (1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"High-Freq PSD Energy Ratio ($E_{\mathrm{hi}} / E_{\mathrm{hi}}^{\mathrm{GT}}$)")
    ax.set_title("(a) Spectral Mechanism: Starved vs Overshot", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85, ncol=1, fontsize=6.7)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    # Panel (b): 25-Frame Recurrent Feature Amplification Curves
    ax = axes[1]
    t = np.arange(25)
    rbv_fwd = P5["rbv"]["recurrent_drift"]["prop_only"]["fwd"]
    rbv_bwd = P5["rbv"]["recurrent_drift"]["prop_only"]["bwd"]
    rvf_prop = P5["rvf"]["recurrent_drift"]["prop_only"]["prop_out"]
    rvf_head = P5["rvf"]["recurrent_drift"]["head_only"]["rgb"]
    rbv_head = P5["rbv"]["recurrent_drift"]["head_only"]["rgb"]
    edvr_body = P8B["drift_25f_control"]["body_only_rec_feat"]

    ax.plot(t, rbv_fwd, "-o", ms=2.4, lw=1.55, color="#1f77b4", label="RBV Fwd Prop (+60%, rec.)")
    ax.plot(t, rbv_bwd, "-s", ms=2.4, lw=1.55, color="#d62728", label="RBV Bwd Prop (+86%, rec.)")
    ax.plot(t, rvf_prop, "-^", ms=2.4, lw=1.55, color="#2ca02c", label="RVF Unidir Prop (+71%, rec.)")
    ax.plot(t, edvr_body, "-d", ms=2.4, lw=1.55, color="#9467bd", label="EDVR-L Body (0.97×, non-rec.)")
    ax.plot(t, rbv_head, "--", lw=1.35, color="#7f7f7f", label="RBV/RVF Head RGB (~0.02–0.03)")
    ax.plot(t, rvf_head, ":", lw=1.2, color="#333333")
    ax.set_xlabel("Frame Index $t$ (Unseen 25-Frame Sequence)")
    ax.set_ylabel(r"Relative Feature Drift $\|\Delta\Phi_t\|_2 / \|\Phi_t^{(0)}\|_2$")
    ax.set_title("(b) Recurrent Growth vs Non-Rec. & Head", fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.05), frameon=True, framealpha=0.92, fontsize=5.9)
    ax.grid(alpha=0.22, lw=0.5)

    # Panel (c): Sub-Module Functional Flip (Delta PSNR vs Delta E_warp on REDS-Real)
    ax = axes[2]
    rbv_sub = P5["rbv"]["submodules_reds_real"]
    rvf_sub = P5["rvf"]["submodules_reds_real"]
    rbv_b = rbv_sub["base_00"]
    rvf_b = rvf_sub["base_00"]

    items = [
        ("RBV\nBwd", rbv_sub["only_bwd_prop"]["psnr"] - rbv_b["psnr"], (rbv_sub["only_bwd_prop"]["lpips"] / rbv_b["lpips"] - 1) * 100),
        ("RBV\nFwd", rbv_sub["only_fwd_prop"]["psnr"] - rbv_b["psnr"], (rbv_sub["only_fwd_prop"]["lpips"] / rbv_b["lpips"] - 1) * 100),
        ("RBV\nPixShuf", rbv_sub["only_upsample"]["psnr"] - rbv_b["psnr"], (rbv_sub["only_upsample"]["lpips"] / rbv_b["lpips"] - 1) * 100),
        ("RVF\nEnc+Lat", rvf_sub["only_enc_latent"]["psnr"] - rvf_b["psnr"], (rvf_sub["only_enc_latent"]["lpips"] / rvf_b["lpips"] - 1) * 100),
        ("RVF\nDec+Ref", rvf_sub["only_dec_refine"]["psnr"] - rvf_b["psnr"], (rvf_sub["only_dec_refine"]["lpips"] / rvf_b["lpips"] - 1) * 100),
        ("RVF\nPixShuf", rvf_sub["only_upconv"]["psnr"] - rvf_b["psnr"], (rvf_sub["only_upconv"]["lpips"] / rvf_b["lpips"] - 1) * 100),
    ]
    xs = np.arange(len(items))
    dpsnr = [it[1] for it in items]
    dlpips = [it[2] for it in items]
    colors_ps = ["#e34a33" if v < 0 else "#2b8cbe" for v in dpsnr]
    ax.bar(xs - 0.18, dpsnr, width=0.34, color=colors_ps, label=r"$\Delta$PSNR (dB, ↑ better)")
    ax.axhline(0.0, color="#333", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.0)
    ax.set_ylabel(r"$\Delta$PSNR vs Base (dB)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xs + 0.18, dlpips, "D-", color="#1b9e77", ms=4.5, lw=1.3, label=r"$\Delta$LPIPS (%, ↓ better)")
    ax2.set_ylabel(r"$\Delta$LPIPS vs Base (%)", color="#1b9e77")
    ax2.tick_params(axis="y", colors="#1b9e77")
    ax.set_ylim(-0.26, 0.17)
    ax.set_title("(c) Exact Flip at PixelShuffle Upsampling", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.90, fontsize=6.7)
    ax.grid(axis="y", alpha=0.22, lw=0.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        dst = os.path.join(OUT_DIR, f"fig_mechanistic_proof.{ext}")
        fig.savefig(dst, bbox_inches="tight")
        if ext == "pdf" and os.path.isdir("paper/fig"):
            shutil.copyfile(dst, os.path.join("paper/fig", "fig_mechanistic_proof.pdf"))
    plt.close(fig)


def plot_recal_pareto():
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6), dpi=220)
    ridge_a = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]

    for row, (arch, arch_name) in enumerate([("rbv", "RealBasicVSR (CNN, 6.29M)"), ("rvf", "RealViformer (Transformer, 5.82M)")]):
        for col, (ds, ds_name) in enumerate([("reds_real", "REDS-Real (Heavy 2nd-Order H.264)"), ("mvsr4x", "MVSR4x (Unseen Dual-Camera Optical)")]):
            ax = axes[row, col]
            vs = P0[arch]["datasets"][ds]["variants"]
            xs = [vs[f"p{int(round(a*100)):03d}_h100"]["mean"]["lpips"] for a in ridge_a]
            ys = [vs[f"p{int(round(a*100)):03d}_h100"]["mean"]["psnr"] for a in ridge_a]
            ax.plot(xs, ys, "-o", color="#4a5568", lw=1.6, ms=3.8, label=r"Linear Decoupled WSI Ridge ($\alpha_{\mathrm{head}}=1$)")

            # Key reference points
            pts = [
                ("Zero-shot Base (0,0)", vs["base"]["mean"], "#718096", "s", 55),
                ("2-pass Out(0.5) [2×]", vs["out50"]["mean"], "#805ad5", "P", 75),
                ("Linear AdaWSI-Phys [1×]", P1[arch]["results"]["adawsi_phys"]["datasets"][ds]["mean"], "#ff7f0e", "^", 65),
                ("Head Re-Cal (0.4) [1×]", P3[arch]["results"]["recal_p040"]["datasets"][ds]["mean"], "#1f77b4", "D", 60),
                ("Head Re-Cal + AdaWSI-Phys [1×]", P3[arch]["results"]["recal_adawsi_phys"]["datasets"][ds]["mean"], "#d62728", "*", 130),
                ("Head Re-Cal + AdaWSI-Zero [1×]", P3[arch]["results"]["recal_adawsi_zero"]["datasets"][ds]["mean"], "#2ca02c", "*", 130),
            ]
            for lbl, m, col_c, mk, sz in pts:
                ax.scatter([m["lpips"]], [m["psnr"]], color=col_c, marker=mk, s=sz, edgecolors="white", linewidths=0.6, zorder=6, label=lbl)

            ax.invert_xaxis()  # right = better LPIPS (lower), up = better PSNR (higher) => top-right is strictly Pareto better!
            ax.set_xlabel("LPIPS ↓  (right = better perception)")
            ax.set_ylabel("PSNR (dB) ↑" if col == 1 else f"{arch_name}\nPSNR (dB) ↑")
            if row == 0:
                ax.set_title(ds_name, fontweight="bold")
            ax.grid(alpha=0.22, lw=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_recal_pareto_breakthrough.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_mechanistic_proof()
    plot_recal_pareto()
    print("[FIGURES] Saved mechanistic proof + head recal Pareto figures to", OUT_DIR)
