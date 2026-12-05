# -*- coding: utf-8 -*-
"""Full 5x5 decoupled WSI grid (alpha_prop x alpha_head) + paired Wilcoxon tests.

Reuses already-computed grid points from results/06_realworld_pixel_ft/metrics/weight_interp/
and evaluates only missing (alpha_prop, alpha_head) points under the exact same
REDS-Real c9 build, checkpoint, and metric stack as eval_weight_interp.py.
Also computes paired Wilcoxon signed-rank p-values and clip win counts across
REDS-Real (30 clips), MVSR4x (15 clips), and VideoLQ (50 clips), and renders
a 3-panel 2D mechanism heatmap figure for the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (
    REPO_ROOT,
    HERE,
    os.path.join(REPO_ROOT, "experiments", "04_uncertainty_and_ft", "quality_metrics"),
    os.path.join(REPO_ROOT, "experiments", "05_generative_priors"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C
from evalkit import metrics as EM
from eval_weight_interp import (
    aggregate_clip_rows,
    dump_json,
    interpolate_state_dict,
    read_rgb,
    score_clip,
    tensor_to_u8_list,
)
from models.ua_realbasicvsr import UARBVSR
from train_rbv_ft import load_ckpt


GRID_VALS = [0.0, 0.25, 0.5, 0.75, 1.0]

EXISTING_MAP = {
    (0.0, 0.0): "rbv.json",
    (1.0, 1.0): "b1.json",
    (0.5, 0.5): "wsi_a500.json",
    (0.0, 0.5): "wsi_prop00_head05.json",
    (0.0, 1.0): "wsi_prop00_head10.json",
    (0.5, 0.0): "wsi_prop05_head00.json",
    (0.5, 1.0): "wsi_prop05_head10.json",
    (1.0, 0.0): "wsi_prop10_head00.json",
    (1.0, 0.5): "wsi_prop10_head05.json",
}


def paired_wilcoxon(a: list[float], b: list[float], lower_is_better: bool) -> dict:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    wins = int(np.sum(diff < 0) if lower_is_better else np.sum(diff > 0))
    n = int(len(diff))
    if np.allclose(diff, 0.0):
        p = 1.0
    else:
        try:
            _, p = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
            p = float(p)
        except Exception:
            p = 1.0
    # 95% bootstrap CI on mean difference (a - b)
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, n, size=(2000, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "n": n,
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "delta": float(diff.mean()),
        "rel_pct": float(100.0 * diff.mean() / max(abs(xb.mean()), 1e-12)),
        "ci95": [ci_lo, ci_hi],
        "wins": wins,
        "p_wilcoxon": p,
    }


def compute_all_stats(wsi_dir: str) -> dict:
    out: dict = {"reds_real": {}, "mvsr4x": {}, "videolq": {}}

    def load_reds(fname: str) -> dict[str, dict]:
        d = json.load(open(os.path.join(wsi_dir, fname), encoding="utf-8"))
        return d.get("clips") or d["clip_means"]

    reds_pairs = [
        ("wsi_p05_h10_vs_rbv", "wsi_prop05_head10.json", "rbv.json"),
        ("wsi_p03_h10_vs_rbv", "wsi_prop03_head10.json", "rbv.json"),
        ("out_a500_vs_rbv", "out_a500.json", "rbv.json"),
        ("wsi_a500_vs_out_a500", "wsi_a500.json", "out_a500.json"),
        ("wsi_p05_h10_vs_out_a500", "wsi_prop05_head10.json", "out_a500.json"),
        ("wsi_p05_h10_vs_b1", "wsi_prop05_head10.json", "b1.json"),
    ]
    for name, fa, fb in reds_pairs:
        ca, cb = load_reds(fa), load_reds(fb)
        clips = sorted(set(ca) & set(cb))
        out["reds_real"][name] = {}
        for m, lib in (("psnr", False), ("ssim", False), ("lpips", True), ("dists", True), ("tlp", True), ("e_warp_sr", True)):
            out["reds_real"][name][m] = paired_wilcoxon(
                [ca[c][m] for c in clips], [cb[c][m] for c in clips], lower_is_better=lib
            )

    def to_clip_map(obj) -> dict[str, dict]:
        if isinstance(obj, dict):
            return obj
        return {item["clip"]: item for item in obj}

    # MVSR4x (15 clips)
    mvsr = json.load(open(os.path.join(wsi_dir, "cross_mvsr4x.json"), encoding="utf-8"))["variants"]
    for name, ka, kb in (
        ("out_a500_vs_rbv", "out_a500", "rbv"),
        ("wsi_p04_h10_vs_rbv", "wsi_p04_h10", "rbv"),
        ("wsi_p05_h10_vs_rbv", "wsi_p05_h10", "rbv"),
        ("b1_vs_rbv", "b1", "rbv"),
    ):
        ca, cb = to_clip_map(mvsr[ka]["clips"]), to_clip_map(mvsr[kb]["clips"])
        clips = sorted(set(ca) & set(cb))
        out["mvsr4x"][name] = {}
        for m, lib in (("psnr", False), ("lpips", True), ("dists", True), ("e_warp", True)):
            out["mvsr4x"][name][m] = paired_wilcoxon(
                [ca[c][m] for c in clips], [cb[c][m] for c in clips], lower_is_better=lib
            )

    # VideoLQ (50 clips)
    vlq = json.load(open(os.path.join(wsi_dir, "cross_vlq.json"), encoding="utf-8"))["variants"]
    for name, ka, kb in (
        ("wsi_p05_h10_vs_rbv", "wsi_p05_h10", "rbv"),
        ("wsi_p05_h10_vs_out_a500", "wsi_p05_h10", "out_a500"),
        ("b1_vs_rbv", "b1", "rbv"),
        ("out_a500_vs_rbv", "out_a500", "rbv"),
    ):
        ca, cb = to_clip_map(vlq[ka]["clips"]), to_clip_map(vlq[kb]["clips"])
        clips = sorted(set(ca) & set(cb))
        out["videolq"][name] = {}
        for m, lib in (("musiq", False), ("e_warp", True)):
            out["videolq"][name][m] = paired_wilcoxon(
                [ca[c][m] for c in clips], [cb[c][m] for c in clips], lower_is_better=lib
            )

    return out


def plot_2d_heatmap(grid: dict, rbv_mean: dict, out_pdf: str, out_png: str) -> None:
    vals = GRID_VALS
    n = len(vals)
    d_psnr = np.zeros((n, n))
    d_lpips = np.zeros((n, n))
    d_ewarp = np.zeros((n, n))
    win4 = np.zeros((n, n), dtype=bool)

    for i, ah in enumerate(vals):        # y-axis: alpha_head (bottom=0 -> top=1)
        for j, ap in enumerate(vals):    # x-axis: alpha_prop (left=0 -> right=1)
            m = grid[f"{ap:.2f}_{ah:.2f}"]
            d_psnr[i, j] = m["psnr"] - rbv_mean["psnr"]
            d_lpips[i, j] = 100.0 * (m["lpips"] - rbv_mean["lpips"]) / rbv_mean["lpips"]
            d_ewarp[i, j] = 100.0 * (m["e_warp_sr"] - rbv_mean["e_warp_sr"]) / rbv_mean["e_warp_sr"]
            win4[i, j] = (
                m["psnr"] > rbv_mean["psnr"]
                and m["lpips"] < rbv_mean["lpips"]
                and m["dists"] < rbv_mean["dists"]
                and m["e_warp_sr"] < rbv_mean["e_warp_sr"]
            )

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35), constrained_layout=True)
    panels = [
        (d_psnr, r"(a) $\Delta$PSNR vs. RBV (dB, $\uparrow$)", "RdBu", -0.55, 0.55, lambda v: f"{v:+.2f}"),
        (d_lpips, r"(b) $\Delta$LPIPS vs. RBV (%, $\downarrow$)", "RdBu_r", -10.0, 10.0, lambda v: f"{v:+.1f}%"),
        (d_ewarp, r"(c) $\Delta E_{\mathrm{warp}}$ vs. RBV (%, $\downarrow$)", "RdBu_r", -10.0, 10.0, lambda v: f"{v:+.1f}%"),
    ]
    labels = [f"{v:.2g}" for v in vals]

    for ax, (mat, title, cmap, vmin, vmax, fmt) in zip(axes, panels):
        im = ax.imshow(mat, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels)
        ax.set_xlabel(r"Propagation ratio $\alpha_{\mathrm{prop}}$ (3.04M)")
        ax.set_title(title, fontweight="bold")
        for i in range(n):
            for j in range(n):
                val = mat[i, j]
                norm = (val - vmin) / (vmax - vmin)
                txt_color = "white" if (norm < 0.22 or norm > 0.78) else "#111111"
                ax.text(j, i, fmt(val), ha="center", va="center", fontsize=7.6,
                        color=txt_color, fontweight="bold" if win4[i, j] else "normal")
                if win4[i, j]:
                    rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                         fill=False, edgecolor="#16a34a", linewidth=2.0)
                    ax.add_patch(rect)
        # Mark diagonal (uniform WSI) faintly
        ax.plot([0, n - 1], [0, n - 1], ls="--", lw=0.8, color="#444444", alpha=0.55)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7.5)

    axes[0].set_ylabel(r"Upsampling head ratio $\alpha_{\mathrm{head}}$ (0.34M)")
    # Add compact legend note on green box
    fig.suptitle(
        r"Functional Decoupling Grid ($\alpha_{\mathrm{prop}} \times \alpha_{\mathrm{head}}$, 1-pass WSI, 30$\times$9 REDS-Real) — green boxes = 4-Axis Win over RBV",
        fontsize=9.5, fontweight="bold", y=1.03,
    )
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("RBVSR_DATA", r"E:\aiaa3201_wsi_tmp\data\reds_real_c9"))
    ap.add_argument("--b1", default=r"E:\aiaa3201_wsi_tmp\runs\B1_uniform\last.pth")
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp"))
    args = ap.parse_args()

    dev = "cuda"
    t0 = time.time()
    grid_means: dict[str, dict] = {}
    missing_pts: list[tuple[float, float]] = []

    for ap_v in GRID_VALS:
        for ah_v in GRID_VALS:
            key = f"{ap_v:.2f}_{ah_v:.2f}"
            cache_f = os.path.join(args.out_dir, f"grid_p{int(round(ap_v*100)):03d}_h{int(round(ah_v*100)):03d}.json")
            existing_name = EXISTING_MAP.get((ap_v, ah_v))
            if existing_name and os.path.exists(os.path.join(args.out_dir, existing_name)):
                d = json.load(open(os.path.join(args.out_dir, existing_name), encoding="utf-8"))
                grid_means[key] = d["mean"]
            elif os.path.exists(cache_f):
                d = json.load(open(cache_f, encoding="utf-8"))
                grid_means[key] = d["mean"]
            else:
                missing_pts.append((ap_v, ah_v))

    print(f"[grid] cached={len(grid_means)}/25, to_eval={len(missing_pts)}", flush=True)

    if missing_pts:
        gt_root = os.path.join(args.data, "GT")
        lq_root = os.path.join(args.data, "LQ")
        clips = sorted(d for d in os.listdir(gt_root) if os.path.isdir(os.path.join(gt_root, d)))
        print(f"[load] loading {len(clips)} clips from {args.data}", flush=True)
        gts_by_clip, lqs_by_clip, ids_by_clip = {}, {}, {}
        for c in clips:
            fnames = sorted(f for f in os.listdir(os.path.join(gt_root, c)) if f.endswith(".png"))
            ids_by_clip[c] = [int(os.path.splitext(f)[0]) for f in fnames]
            gts_by_clip[c] = [read_rgb(os.path.join(gt_root, c, f)) for f in fnames]
            lqs = [read_rgb(os.path.join(lq_root, c, f)) for f in fnames]
            lqs_by_clip[c] = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0

        model = UARBVSR(dev)
        sd_rbv = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
        load_ckpt(args.b1, model)
        sd_b1 = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
        model.net.eval()

        lp = EM.LPIPS(device=dev)
        dists = C.DistsMetric(device=dev)
        gt_caches = {c: {} for c in clips}

        for idx, (ap_v, ah_v) in enumerate(missing_pts, 1):
            ts = time.time()
            sd_i = interpolate_state_dict(sd_rbv, sd_b1, ap_v, ah_v)
            model.net.load_state_dict(sd_i, strict=True)
            rows = {}
            with torch.no_grad():
                for c in clips:
                    x = lqs_by_clip[c].to(dev)
                    y = model.infer_sequence(x, chunk=9)
                    preds = tensor_to_u8_list(y)
                    rows[c] = score_clip(preds, gts_by_clip[c], ids_by_clip[c], lp, dists, dev, gt_caches[c])
            mean = aggregate_clip_rows(rows)
            key = f"{ap_v:.2f}_{ah_v:.2f}"
            grid_means[key] = mean
            cache_f = os.path.join(args.out_dir, f"grid_p{int(round(ap_v*100)):03d}_h{int(round(ah_v*100)):03d}.json")
            dump_json(cache_f, {"alpha_prop": ap_v, "alpha_head": ah_v, "mean": mean, "clips": rows})
            print(f"  [{idx:2d}/{len(missing_pts)}] ({ap_v:.2f},{ah_v:.2f}) "
                  f"PSNR={mean['psnr']:.3f} LPIPS={mean['lpips']:.4f} DISTS={mean['dists']:.4f} "
                  f"E_warp={mean['e_warp_sr']:.3f} ({time.time()-ts:.1f}s)", flush=True)

    rbv_mean = grid_means["0.00_0.00"]
    wilcoxon_stats = compute_all_stats(args.out_dir)

    summary = {
        "grid_vals": GRID_VALS,
        "grid_means": grid_means,
        "wilcoxon_stats": wilcoxon_stats,
        "elapsed_sec": time.time() - t0,
    }
    dump_json(os.path.join(args.out_dir, "grid_2d_and_stats.json"), summary)

    out_pdf = os.path.join(REPO_ROOT, "paper", "fig", "fig_wsi_2d_heatmap.pdf")
    out_png = os.path.join(REPO_ROOT, "results", "figures", "realworld_vsr", "wsi_2d_heatmap.png")
    plot_2d_heatmap(grid_means, rbv_mean, out_pdf, out_png)
    print(f"[done] saved grid_2d_and_stats.json + heatmap in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
