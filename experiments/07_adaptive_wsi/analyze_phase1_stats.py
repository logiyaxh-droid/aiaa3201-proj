# -*- coding: utf-8 -*-
"""Statistical audit & unified 5-regime table generator for Phase 0 + Phase 1.

Computes exact paired Wilcoxon signed-rank tests (two-sided) comparing
AdaWSI-Phys against:
  - Zero-shot base (0, 0)
  - Fixed single-pass baselines (p000_h100, p030_h100, p050_h100, u50)
  - 2-pass output blend (out50)
  - Learned multi-feature routers (AdaWSI-Ridge, AdaWSI-MLP)
  - Negative controls (CleanOnly, Global Const-Mean, Shuffled-Ada)
both per dataset and pooled across the Unified 4-Paired-Regime Stream (105 clips)
and Unified 5-Regime Stream (155 clips).
"""
from __future__ import annotations

import json
import os
import numpy as np
from scipy import stats


DS_PAIRED = ["reds_bicubic", "reds_mild", "mvsr4x", "reds_real"]
DS_ALL = DS_PAIRED + ["videolq"]


def wilcoxon_pair(a: list[float], b: list[float], lower_better: bool = True) -> dict:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    wins = int(np.sum(diff < 0)) if lower_better else int(np.sum(diff > 0))
    n = len(diff)
    if np.allclose(diff, 0.0):
        p = 1.0
    else:
        _, p = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {
        "n": n,
        "wins": wins,
        "delta_mean": float(np.mean(diff)),
        "p": float(p),
    }


def composite_utility_clip(r: dict, b: dict, paired: bool) -> float:
    """Balanced normalized multi-axis utility relative to zero-shot base."""
    if paired:
        u_ps = (r["psnr"] - b["psnr"]) / 0.20
        u_lp = -(r["lpips"] - b["lpips"]) / max(0.03 * b["lpips"], 1e-4)
        u_di = -0.35 * (r["dists"] - b["dists"]) / max(0.05 * b["dists"], 1e-4)
        tl = r["tlp"] if r.get("tlp") is not None else b["tlp"]
        ew = r["e_warp"] if r.get("e_warp") is not None else b["e_warp"]
        u_tl = -0.35 * (tl - b["tlp"]) / max(0.10 * b["tlp"], 1e-4)
        u_ew = -0.35 * (ew - b["e_warp"]) / max(0.08 * b["e_warp"], 1e-4)
        return float(u_ps + u_lp + u_di + u_tl + u_ew)
    else:
        u_m = (r["musiq"] - b["musiq"]) / 3.0
        ew = r["e_warp"] if r.get("e_warp") is not None else b["e_warp"]
        u_ew = -0.35 * (ew - b["e_warp"]) / max(0.05 * b["e_warp"], 1e-4)
        return float(u_m + u_ew)


def analyze_arch(arch: str):
    p0 = json.load(open(f"results/07_adaptive_wsi/phase0/phase0_{arch}_5regimes.json", encoding="utf-8"))
    p1 = json.load(open(f"results/07_adaptive_wsi/phase1/phase1_{arch}_eval.json", encoding="utf-8"))

    # Collect unified per-clip maps for every method
    methods: dict[str, dict[str, dict[str, dict]]] = {}
    for k in ("base", "u50", "out50", "p000_h100", "p020_h100", "p030_h100", "p040_h100", "p050_h100", "p060_h100", "p100_h100"):
        methods[k] = {ds: p0["datasets"][ds]["variants"][k]["clips"] for ds in DS_ALL}
    for k, rdata in p1["results"].items():
        methods[k] = {ds: rdata["datasets"][ds]["clips"] for ds in DS_ALL}

    base_map = methods["base"]

    # Compute pooled multi-axis utility across all 155 clips and 105 paired clips
    print(f"\n{'='*95}\nARCHITECTURE: {arch.upper()}  (720p E2E: {p1['latency_720p']['fps']:.1f} FPS, overhead {p1['latency_720p']['overhead_pct']:.2f}%)\n{'='*95}")
    print(f"{'Method':18s} | {'U_5reg':>7s} | {'U_4pair':>7s} | {'MVSR LP':>7s} {'MVSR PS':>7s} | {'REDS-R LP':>9s} {'REDS-R PS':>9s} | {'VLQ MUSIQ':>9s}")
    print("-" * 95)

    u_all_by_m = {}
    u_pair_by_m = {}
    show_order = [
        "base", "p000_h100", "p030_h100", "p050_h100", "u50", "out50",
        "ctrl_clean_only", "adawsi_ridge", "adawsi_mlp",
        "ctrl_const_mean", "ctrl_shuffled", "adawsi_phys",
    ]
    for m in show_order:
        if m not in methods:
            continue
        u_all, u_pair = [], []
        for ds in DS_ALL:
            paired = ds != "videolq"
            for c in sorted(base_map[ds].keys()):
                u = composite_utility_clip(methods[m][ds][c], base_map[ds][c], paired)
                u_all.append(u)
                if paired:
                    u_pair.append(u)
        u_all_by_m[m] = u_all
        u_pair_by_m[m] = u_pair
        mv_lp = np.mean([methods[m]["mvsr4x"][c]["lpips"] for c in base_map["mvsr4x"]])
        mv_ps = np.mean([methods[m]["mvsr4x"][c]["psnr"] for c in base_map["mvsr4x"]])
        rr_lp = np.mean([methods[m]["reds_real"][c]["lpips"] for c in base_map["reds_real"]])
        rr_ps = np.mean([methods[m]["reds_real"][c]["psnr"] for c in base_map["reds_real"]])
        vq_mu = np.mean([methods[m]["videolq"][c]["musiq"] for c in base_map["videolq"]])
        print(
            f"{m:18s} | {np.mean(u_all):+7.3f} | {np.mean(u_pair):+7.3f} | "
            f"{mv_lp:7.4f} {mv_ps:7.3f} | {rr_lp:9.4f} {rr_ps:9.3f} | {vq_mu:9.3f}"
        )

    print(f"\n[{arch.upper()} PAIRED WILCOXON: adawsi_phys vs Controls (higher U_5reg is better)]")
    stats_out = {}
    for ref in ("base", "p000_h100", "p030_h100", "p050_h100", "ctrl_clean_only", "adawsi_ridge", "adawsi_mlp", "ctrl_const_mean", "ctrl_shuffled"):
        w5 = wilcoxon_pair(u_all_by_m["adawsi_phys"], u_all_by_m[ref], lower_better=False)
        w4 = wilcoxon_pair(u_pair_by_m["adawsi_phys"], u_pair_by_m[ref], lower_better=False)
        # Also MVSR4x LPIPS, REDS-Real LPIPS, VideoLQ MUSIQ
        mv_clips = sorted(base_map["mvsr4x"].keys())
        rr_clips = sorted(base_map["reds_real"].keys())
        vq_clips = sorted(base_map["videolq"].keys())
        w_mv = wilcoxon_pair(
            [methods["adawsi_phys"]["mvsr4x"][c]["lpips"] for c in mv_clips],
            [methods[ref]["mvsr4x"][c]["lpips"] for c in mv_clips],
            lower_better=True,
        )
        w_rr = wilcoxon_pair(
            [methods["adawsi_phys"]["reds_real"][c]["lpips"] for c in rr_clips],
            [methods[ref]["reds_real"][c]["lpips"] for c in rr_clips],
            lower_better=True,
        )
        w_vq = wilcoxon_pair(
            [methods["adawsi_phys"]["videolq"][c]["musiq"] for c in vq_clips],
            [methods[ref]["videolq"][c]["musiq"] for c in vq_clips],
            lower_better=False,
        )
        stats_out[ref] = {"u_5reg": w5, "u_4pair": w4, "mvsr_lpips": w_mv, "reds_real_lpips": w_rr, "vlq_musiq": w_vq}
        print(
            f"  vs {ref:16s} | U5: {w5['wins']:3d}/155 (p={w5['p']:.2e}) | "
            f"MVSR_LP: {w_mv['wins']:2d}/15 (p={w_mv['p']:.2e}) | "
            f"REDSR_LP: {w_rr['wins']:2d}/30 (p={w_rr['p']:.2e}) | "
            f"VLQ_M: {w_vq['wins']:2d}/50 (p={w_vq['p']:.2e})"
        )
    return stats_out


def main():
    summary = {}
    for arch in ("rbv", "rvf"):
        summary[arch] = analyze_arch(arch)
    os.makedirs("results/07_adaptive_wsi/phase1", exist_ok=True)
    with open("results/07_adaptive_wsi/phase1/wilcoxon_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
