# -*- coding: utf-8 -*-
"""Generate publication-grade qualitative visual comparison on MVSR4x & VideoLQ (Phase 8C).

Shows side-by-side full context frame + zoomed high-detail patches on:
  - Top 2 rows: Unseen real dual-camera MVSR4x (showing Fixed p050 ringing/over-sharpening
    vs Base vs Linear AdaWSI-Phys vs Head Re-Cal (Mild-GAN) vs Unified AdaSoup-ReCal vs GT)
  - Bottom 2 rows: Blind wild internet VideoLQ (showing LR Bicubic & Base blockiness/blur
    vs Fixed p050 vs Linear AdaWSI-Phys vs Head Re-Cal (Mild-GAN) vs Unified AdaSoup-ReCal)

Outputs:
  results/figures/adaptive_wsi/fig_qualitative_mvsr_vlq.{pdf,png}
  paper/fig/fig_qualitative_mvsr_vlq.pdf
"""
from __future__ import annotations

import json
import os
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

VIS_ROOT = "results/07_adaptive_wsi/phase8a/visuals"
OUT_DIR = "results/figures/adaptive_wsi"
PAPER_FIG = "paper/fig"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAPER_FIG, exist_ok=True)


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def select_best_crop(ref_a: np.ndarray, ref_b: np.ndarray, guide: np.ndarray, crop: int = 144) -> tuple[int, int, int]:
    """Pick a high-texture square crop with strong visual contrast between ref_a and ref_b."""
    h, w = guide.shape[:2]
    c = min(crop, h // 2, w // 2)
    c = max(c, 96)
    g_gray = cv2.cvtColor(guide, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(g_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    diff = np.abs(ref_a.astype(np.float32) - ref_b.astype(np.float32)).mean(axis=2) / 255.0
    score_map = (edge ** 0.7) * (diff + 0.015)

    # Stay away from 5% border
    by, bx = max(16, int(0.06 * h)), max(16, int(0.06 * w))
    best_sc, best_yx = -1.0, (by, bx)
    stride = max(16, c // 6)
    for y in range(by, max(by + 1, h - by - c), stride):
        for x in range(bx, max(bx + 1, w - bx - c), stride):
            sc = float(score_map[y:y + c, x:x + c].mean())
            if sc > best_sc:
                best_sc = sc
                best_yx = (y, x)
    return best_yx[0], best_yx[1], c


def load_clip_metrics():
    p0 = json.load(open("results/07_adaptive_wsi/phase0/phase0_rbv_5regimes.json", encoding="utf-8"))
    p1 = json.load(open("results/07_adaptive_wsi/phase1/phase1_rbv_eval.json", encoding="utf-8"))
    p6a = json.load(open("results/07_adaptive_wsi/phase6/phase6a_mild_gan_head_recal.json", encoding="utf-8"))
    p8a = json.load(open("results/07_adaptive_wsi/phase8a/phase8a_adasoup_recal.json", encoding="utf-8"))
    return p0, p1, p6a, p8a


def main():
    meta = json.load(open(os.path.join(VIS_ROOT, "vis_meta.json"), encoding="utf-8"))
    p0, p1, p6a, p8a = load_clip_metrics()

    # Choose the two most visually expressive MVSR4x clips (#139 signage, #263 facade/windows) and VideoLQ (#031, #037)
    mvsr_clips = ["139", "263"]
    vlq_clips = ["031", "037"]
    manual_crops = {
        ("mvsr4x", "139"): (300, 670, 220),   # "Gewu Building" signage on concrete facade
        ("mvsr4x", "263"): (50, 410, 240),    # Building windows & smooth wall (ringing vs clean)
    }

    fig, axes = plt.subplots(4, 7, figsize=(13.6, 7.6), dpi=240, gridspec_kw={"wspace": 0.04, "hspace": 0.14})

    mvsr_cols = [
        ("context", "Full Frame\n(MVSR4x / VideoLQ)"),
        ("base", "Zero-Shot Base\n(0, 0)"),
        ("fixed_p050", "Fixed WSI\n(0.5, 1.0)"),
        ("adawsi_phys", "Linear AdaWSI\n(1× pass)"),
        ("head_recal_gan", "Head Re-Cal\n(Mild-GAN, 1×)"),
        ("adasoup_recal", "AdaSoup-ReCal\n(Unified, 1×)"),
        ("gt", "Ground Truth\n/ LR Bicubic"),
    ]

    # Rows 0-1: MVSR4x (paired)
    for r, clip in enumerate(mvsr_clips):
        cdir = os.path.join(VIS_ROOT, "mvsr4x", clip)
        gt = read_rgb(os.path.join(cdir, "gt.png"))
        p50 = read_rgb(os.path.join(cdir, "fixed_p050.png"))
        asr = read_rgb(os.path.join(cdir, "adasoup_recal.png"))
        if ("mvsr4x", clip) in manual_crops:
            y, x, cs = manual_crops[("mvsr4x", clip)]
        else:
            y, x, cs = select_best_crop(p50, asr, gt, crop=180)

        m_info = meta["mvsr4x"][clip]
        # Per-clip metrics
        m_dict = {
            "base": p0["datasets"]["mvsr4x"]["variants"]["base"]["clips"][clip],
            "fixed_p050": p0["datasets"]["mvsr4x"]["variants"]["p050_h100"]["clips"][clip],
            "adawsi_phys": p1["results"]["adawsi_phys"]["datasets"]["mvsr4x"]["clips"][clip],
            "head_recal_gan": p6a["rbv"]["gan_00015"]["adawsi_zero"]["datasets"]["mvsr4x"]["clips"][clip],
            "adasoup_recal": p8a["rbv"]["adasoup_recal_zero"]["datasets"]["mvsr4x"]["clips"][clip],
        }

        for ci, (key, col_title) in enumerate(mvsr_cols):
            ax = axes[r, ci]
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_title, fontweight="bold", fontsize=7.6, pad=4)
            if key == "context":
                ax.imshow(gt)
                rect = patches.Rectangle((x, y), cs, cs, linewidth=1.6, edgecolor="#ff2222", facecolor="none")
                ax.add_patch(rect)
                ax.set_ylabel(f"MVSR4x #{clip}\nq={m_info['sharp_ratio']:.2f}, b₈={m_info['blockiness_8']:.2f}", fontsize=7.0, fontweight="bold")
                for sp in ax.spines.values():
                    sp.set_edgecolor("#444"); sp.set_linewidth(0.6)
            else:
                img = read_rgb(os.path.join(cdir, f"{key}.png"))
                patch = img[y:y + cs, x:x + cs]
                ax.imshow(patch)
                if key in m_dict:
                    mm = m_dict[key]
                    badge = f"{mm['psnr']:.2f}dB | {mm['lpips']:.3f}"
                    bg = "#e6f5ea" if key in ("head_recal_gan", "adasoup_recal") else "#fff5f0" if key == "fixed_p050" else "#ffffff"
                    ax.text(
                        0.5, 0.03, badge, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=6.2, fontweight="bold" if key == "adasoup_recal" else "normal",
                        color="#111", bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor="#555", alpha=0.88, lw=0.45),
                    )
                elif key == "gt":
                    ax.text(
                        0.5, 0.03, "Ground Truth", transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=6.2, fontweight="bold", color="#111",
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#eef4ff", edgecolor="#4477aa", alpha=0.88, lw=0.45),
                    )
                for sp in ax.spines.values():
                    sp.set_edgecolor("#1b7837" if key == "adasoup_recal" else "#888")
                    sp.set_linewidth(1.5 if key == "adasoup_recal" else 0.5)

    # Rows 2-3: VideoLQ (blind)
    vlq_cols = [
        ("context", ""),
        ("base", ""),
        ("fixed_p050", ""),
        ("adawsi_phys", ""),
        ("head_recal_gan", ""),
        ("adasoup_recal", ""),
        ("lr_bicubic", ""),
    ]
    for r_off, clip in enumerate(vlq_clips):
        r = r_off + 2
        cdir = os.path.join(VIS_ROOT, "videolq", clip)
        base_img = read_rgb(os.path.join(cdir, "base.png"))
        hrc = read_rgb(os.path.join(cdir, "head_recal_gan.png"))
        y, x, cs = select_best_crop(base_img, hrc, hrc, crop=160)
        m_info = meta["videolq"][clip]
        m_dict = {
            "base": p0["datasets"]["videolq"]["variants"]["base"]["clips"][clip]["musiq"],
            "fixed_p050": p0["datasets"]["videolq"]["variants"]["p050_h100"]["clips"][clip]["musiq"],
            "adawsi_phys": p1["results"]["adawsi_phys"]["datasets"]["videolq"]["clips"][clip]["musiq"],
            "head_recal_gan": p6a["rbv"]["gan_00015"]["adawsi_phys"]["datasets"]["videolq"]["clips"][clip]["musiq"],
            "adasoup_recal": p8a["rbv"]["adasoup_recal_zero"]["datasets"]["videolq"]["clips"][clip]["musiq"],
        }

        for ci, (key, _) in enumerate(vlq_cols):
            ax = axes[r, ci]
            ax.set_xticks([]); ax.set_yticks([])
            if key == "context":
                ax.imshow(hrc)
                rect = patches.Rectangle((x, y), cs, cs, linewidth=1.6, edgecolor="#ff2222", facecolor="none")
                ax.add_patch(rect)
                ax.set_ylabel(f"VideoLQ #{clip}\nq={m_info['sharp_ratio']:.2f}, b₈={m_info['blockiness_8']:.2f}", fontsize=7.0, fontweight="bold")
                for sp in ax.spines.values():
                    sp.set_edgecolor("#444"); sp.set_linewidth(0.6)
            else:
                img = read_rgb(os.path.join(cdir, f"{key}.png"))
                patch = img[y:y + cs, x:x + cs]
                ax.imshow(patch)
                if key in m_dict:
                    badge = f"MUSIQ {m_dict[key]:.1f}"
                    bg = "#e6f5ea" if key in ("head_recal_gan", "adawsi_phys") else "#ffffff"
                    ax.text(
                        0.5, 0.03, badge, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=6.2, fontweight="bold" if key == "head_recal_gan" else "normal",
                        color="#111", bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor="#555", alpha=0.88, lw=0.45),
                    )
                elif key == "lr_bicubic":
                    ax.text(
                        0.5, 0.03, "LR Bicubic ×4", transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=6.2, color="#333",
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#f5f5f5", edgecolor="#888", alpha=0.88, lw=0.45),
                    )
                for sp in ax.spines.values():
                    sp.set_edgecolor("#1b7837" if key in ("head_recal_gan", "adasoup_recal") else "#888")
                    sp.set_linewidth(1.3 if key in ("head_recal_gan", "adasoup_recal") else 0.5)

    for ext in ("pdf", "png"):
        dst = os.path.join(OUT_DIR, f"fig_qualitative_mvsr_vlq.{ext}")
        fig.savefig(dst, bbox_inches="tight")
        if ext == "pdf":
            shutil.copyfile(dst, os.path.join(PAPER_FIG, "fig_qualitative_mvsr_vlq.pdf"))
    plt.close(fig)
    print("[QUALITATIVE] Saved fig_qualitative_mvsr_vlq.{pdf,png}")


if __name__ == "__main__":
    main()
