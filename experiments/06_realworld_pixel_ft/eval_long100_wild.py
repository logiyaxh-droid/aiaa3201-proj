# -*- coding: utf-8 -*-
"""100-frame long-horizon temporal stability audit on unseen handheld Wild videos.

Addresses the short-clip (9-frame / 5-frame) evaluation boundary by evaluating
5 unseen handheld smartphone recordings (demos/wild_source/ A-E, 100 contiguous
frames each = 500 frames, 495 temporal transitions) under RealBasicVSR 2nd-order
real-world degradation (320x180 -> 1280x720, x4).

Compares 5 compact models over full 100-frame sequences:
  - RealBasicVSR (0, 0) [1-pass]
  - Stage-1 B1 (1, 1)   [1-pass]
  - Output blend (0.5)  [2-pass]
  - Decoupled WSI (0.3, 1.0) [1-pass]
  - Decoupled WSI (0.5, 1.0) [1-pass]

Logs:
  1. Aggregate 500-frame PSNR, SSIM, LPIPS, DISTS, formal tLP, and E_warp.
  2. Frame-by-frame E_warp(t) and LPIPS(t) curves (early 0-24 vs late 75-99 drift).
  3. Publication plot (paper/fig/fig_long100_stability.pdf).
  4. 100-frame 1080p 2x2 comparison video (demos/realworld_vsr/wild_E_100f_wsi_demo2x2.mp4).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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

import build_reds_real as BR
import common as C
from evalkit import metrics as EM
from evalkit import temporal as ET
from eval_weight_interp import (
    dump_json,
    interpolate_state_dict,
    tensor_to_u8_list,
)
from models.ua_realbasicvsr import UARBVSR
from score_reds_real import _e_warp_pair
from train_rbv_ft import load_ckpt


SOURCES = [
    ("A_traffic", "VID_20261116_113830.mp4"),
    ("B_indoor", "VID_20261116_114235.mp4"),
    ("C_corridor", "VID_20261116_145154.mp4"),
    ("D_night_bush", "VID_20261116_212712.mp4"),
    ("E_night_sign", "VID_20261116_212859.mp4"),
]


def extract_center_720p(mp4_path: str, start: int = 50, count: int = 100) -> list[np.ndarray]:
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {mp4_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(count):
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        # Center crop 1280x720 (or resize if smaller)
        if h >= 720 and w >= 1280:
            y0 = (h - 720) // 2
            x0 = (w - 1280) // 2
            rgb = rgb[y0:y0 + 720, x0:x0 + 1280]
        else:
            rgb = cv2.resize(rgb, (1280, 720), interpolation=cv2.INTER_AREA)
        frames.append(np.ascontiguousarray(rgb))
    cap.release()
    assert len(frames) == count, f"Expected {count} frames from {mp4_path}, got {len(frames)}"
    return frames


def degrade_to_lr(gt_frames: list[np.ndarray], seed: int, ffmpeg: str) -> list[np.ndarray]:
    rng = random.Random(seed)
    deg = BR.degrade(gt_frames, rng, ffmpeg)
    lrs = [
        np.clip(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
        for f in deg
    ]
    return lrs


def score_long_clip(
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    lp: EM.LPIPS,
    dists: C.DistsMetric,
    dev: str,
    gt_cache: dict,
) -> dict:
    n = len(preds)
    pY = np.stack([EM.luma(x) for x in preds])
    gY = np.stack([EM.luma(x) for x in gts])
    psnr_per = [float(EM.psnr_mean(pY[i:i+1], gY[i:i+1])) for i in range(n)]
    ssim_per = EM.ssim_gpu(pY, gY, device=dev)
    lp_per = lp.pair(np.stack(preds), np.stack(gts), bs=4)
    dists_per = dists.per_frame(preds, gts, bs=2)

    pairs = [(i, i + 1) for i in range(n - 1)]
    sr_prev = np.stack([preds[a] for a, _ in pairs])
    sr_cur = np.stack([preds[b] for _, b in pairs])
    d_sr = lp.pair(sr_prev, sr_cur, bs=4)

    if "d_gt" in gt_cache:
        d_gt = gt_cache["d_gt"]
        eg = gt_cache["e_warp_gt_list"]
    else:
        gt_prev = np.stack([gts[a] for a, _ in pairs])
        gt_cur = np.stack([gts[b] for _, b in pairs])
        d_gt = lp.pair(gt_prev, gt_cur, bs=4)
        eg = []
        for a, b in pairs:
            e_g, _, _ = _e_warp_pair(gts[a], gts[b], 3.0)
            eg.append(float(e_g) if e_g is not None else np.nan)
        gt_cache["d_gt"] = d_gt
        gt_cache["e_warp_gt_list"] = eg

    es = []
    for a, b in pairs:
        e_s, _, _ = _e_warp_pair(preds[a], preds[b], 3.0)
        es.append(float(e_s) if e_s is not None else np.nan)

    es_arr = np.asarray(es, dtype=np.float64)
    eg_arr = np.asarray(eg, dtype=np.float64)
    tlp_arr = np.abs(d_sr - d_gt)

    return {
        "psnr": float(np.mean(psnr_per)),
        "ssim": float(np.mean(ssim_per)),
        "lpips": float(np.mean(lp_per)),
        "dists": float(np.mean(dists_per)),
        "tlp": float(np.mean(tlp_arr)),
        "e_warp_sr": float(np.nanmean(es_arr)),
        "e_warp_gt": float(np.nanmean(eg_arr)),
        "lpips_early25": float(np.mean(lp_per[:25])),
        "lpips_late25": float(np.mean(lp_per[-25:])),
        "ewarp_early25": float(np.nanmean(es_arr[:25])),
        "ewarp_late25": float(np.nanmean(es_arr[-25:])),
        "per_frame_lpips": [float(v) for v in lp_per],
        "per_pair_ewarp": [None if np.isnan(v) else float(v) for v in es_arr],
        "per_pair_ewarp_gt": [None if np.isnan(v) else float(v) for v in eg_arr],
    }


def make_2x2_demo(
    out_mp4: str,
    panels: list[tuple[str, list[np.ndarray]]],
    ffmpeg: str,
) -> None:
    """Render 1920x1080 24fps H.264 2x2 comparison video with 2x loupe inset."""
    assert len(panels) == 4
    n = len(panels[0][1])
    # Pick highest-gradient 160x160 ROI on middle frame of panel 3 (Decoupled WSI)
    mid = panels[3][1][n // 2]
    gray = cv2.cvtColor(mid, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                   cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    roi_sz = 140
    best_s, best_yx = -1.0, (200, 400)
    for y in range(60, 720 - roi_sz - 60, 40):
        for x in range(60, 1280 - roi_sz - 60, 40):
            s = float(mag[y:y+roi_sz, x:x+roi_sz].mean())
            if s > best_s:
                best_s, best_yx = s, (y, x)
    ry, rx = best_yx

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "24", "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for t in range(n):
        quads = []
        for label, seq in panels:
            fr = seq[t].copy()
            # Draw ROI box on full 1280x720 frame
            cv2.rectangle(fr, (rx, ry), (rx + roi_sz, ry + roi_sz), (40, 230, 80), 3)
            # Resize to 960x540 quadrant
            q = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
            # Paste 2x magnified inset in bottom-right (224x224)
            crop = seq[t][ry:ry+roi_sz, rx:rx+roi_sz]
            inset = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_NEAREST)
            q[540-232:540-8, 960-232:960-8] = inset
            cv2.rectangle(q, (960-232, 540-232), (960-8, 540-8), (40, 230, 80), 2)
            # Label banner
            cv2.rectangle(q, (8, 8), (430, 42), (15, 15, 15), -1)
            cv2.putText(q, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
            quads.append(q)
        top = np.concatenate([quads[0], quads[1]], axis=1)
        bot = np.concatenate([quads[2], quads[3]], axis=1)
        canvas = np.concatenate([top, bot], axis=0)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc}")


def plot_long100(results: dict, out_pdf: str, out_png: str) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), constrained_layout=True)

    styles = [
        ("rbv", "RealBasicVSR (1x)", "#64748b", "--", 1.4),
        ("b1", "Stage-1 B1 (1x)", "#ef4444", ":", 1.4),
        ("out_a500", "Output blend 0.5 (2x)", "#2563eb", "-", 1.7),
        ("wsi_p05_h10", "Decoupled WSI (0.5, 1.0) [1x]", "#16a34a", "-", 2.0),
    ]
    clips = sorted(results["variants"]["rbv"]["clips"].keys())

    # Panel (a): mean LPIPS(t) across 5 clips for t=0..99
    ax = axes[0]
    t_f = np.arange(100)
    for key, label, col, ls, lw in styles:
        mat = np.array([results["variants"][key]["clips"][c]["per_frame_lpips"] for c in clips])
        ax.plot(t_f, mat.mean(axis=0), label=label, color=col, ls=ls, lw=lw)
    ax.set_xlabel("Frame index $t$ (100-frame unseen handheld sequence)")
    ax.set_ylabel(r"LPIPS $\downarrow$ (mean over 5 videos)")
    ax.set_title("(a) Perceptual Stability Across 100 Frames", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, frameon=True, loc="upper right")

    # Panel (b): mean E_warp(t) across 5 clips for t=0..98 + GT reference
    ax = axes[1]
    t_p = np.arange(99)
    gt_mat = np.array([results["variants"]["rbv"]["clips"][c]["per_pair_ewarp_gt"] for c in clips], dtype=np.float64)
    ax.plot(t_p, np.nanmean(gt_mat, axis=0), label="GT self-warping", color="#111111", ls="-.", lw=1.2, alpha=0.7)
    for key, label, col, ls, lw in styles:
        mat = np.array([results["variants"][key]["clips"][c]["per_pair_ewarp"] for c in clips], dtype=np.float64)
        ax.plot(t_p, np.nanmean(mat, axis=0), label=label, color=col, ls=ls, lw=lw)
    ax.set_xlabel("Transition index $t \\to t+1$ (99 pairs/clip)")
    ax.set_ylabel(r"Occlusion-aware $E_{\mathrm{warp}}$ $\downarrow$")
    ax.set_title(r"(b) Temporal Warping Stability ($E_{\mathrm{warp}}$)", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, frameon=True, loc="upper right")

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1", default=r"E:\aiaa3201_wsi_tmp\runs\B1_uniform\last.pth")
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp", "long100_wild.json"))
    ap.add_argument("--demo-out", default=os.path.join(REPO_ROOT, "demos", "realworld_vsr", "wild_E_100f_wsi_demo2x2.mp4"))
    ap.add_argument("--chunk", type=int, default=25)
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    dev = "cuda"
    t0 = time.time()
    src_dir = os.path.join(REPO_ROOT, "demos", "wild_source")

    gts_by_clip: dict[str, list[np.ndarray]] = {}
    lqs_by_clip: dict[str, torch.Tensor] = {}
    for idx, (cname, fname) in enumerate(SOURCES):
        mp4 = os.path.join(src_dir, fname)
        gts = extract_center_720p(mp4, start=50, count=100)
        lrs = degrade_to_lr(gts, seed=20261205 + idx, ffmpeg=ffmpeg)
        gts_by_clip[cname] = gts
        lqs_by_clip[cname] = torch.from_numpy(np.stack(lrs)).permute(0, 3, 1, 2).float() / 255.0
        print(f"[prep] {cname}: 100 frames degraded ({time.time()-t0:.1f}s)", flush=True)

    model = UARBVSR(dev)
    sd_rbv = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
    load_ckpt(args.b1, model)
    sd_b1 = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
    model.net.eval()

    lp = EM.LPIPS(device=dev)
    dists = C.DistsMetric(device=dev)
    gt_caches = {cname: {} for cname, _ in SOURCES}

    def run_sd(sd: dict[str, torch.Tensor]) -> dict[str, list[np.ndarray]]:
        model.net.load_state_dict(sd, strict=True)
        model.net.eval()
        out = {}
        with torch.no_grad():
            for cname, _ in SOURCES:
                y = model.infer_sequence(lqs_by_clip[cname].to(dev), chunk=args.chunk)
                out[cname] = tensor_to_u8_list(y)
        return out

    preds_rbv = run_sd(sd_rbv)
    preds_b1 = run_sd(sd_b1)
    preds_out50 = {
        c: [np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
            for a, b in zip(preds_rbv[c], preds_b1[c])]
        for c in preds_rbv
    }
    preds_wsi_p03 = run_sd(interpolate_state_dict(sd_rbv, sd_b1, 0.3, 1.0))
    preds_wsi_p05 = run_sd(interpolate_state_dict(sd_rbv, sd_b1, 0.5, 1.0))

    variant_preds = {
        "rbv": preds_rbv,
        "b1": preds_b1,
        "out_a500": preds_out50,
        "wsi_p03_h10": preds_wsi_p03,
        "wsi_p05_h10": preds_wsi_p05,
    }

    results = {"n_clips": len(SOURCES), "frames_per_clip": 100, "chunk": args.chunk, "variants": {}}
    for vname, pmap in variant_preds.items():
        clips_res = {}
        for cname, _ in SOURCES:
            clips_res[cname] = score_long_clip(pmap[cname], gts_by_clip[cname], lp, dists, dev, gt_caches[cname])
        mean = {}
        for k in ("psnr", "ssim", "lpips", "dists", "tlp", "e_warp_sr", "e_warp_gt",
                  "lpips_early25", "lpips_late25", "ewarp_early25", "ewarp_late25"):
            mean[k] = float(np.mean([clips_res[c][k] for c in clips_res]))
        results["variants"][vname] = {"mean": mean, "clips": clips_res}
        print(f"[{vname:12s}] PSNR={mean['psnr']:.3f} LPIPS={mean['lpips']:.4f} "
              f"(early={mean['lpips_early25']:.4f} late={mean['lpips_late25']:.4f}) "
              f"DISTS={mean['dists']:.4f} tLP={mean['tlp']:.4f} "
              f"E_warp={mean['e_warp_sr']:.3f} (GT={mean['e_warp_gt']:.3f})", flush=True)

    results["elapsed_sec"] = time.time() - t0
    dump_json(args.out_json, results)

    # Plot stability curve
    plot_long100(
        results,
        os.path.join(REPO_ROOT, "paper", "fig", "fig_long100_stability.pdf"),
        os.path.join(REPO_ROOT, "results", "figures", "realworld_vsr", "long100_stability.png"),
    )

    # Render 100-frame 2x2 demo on E_night_sign (rich signage & textures)
    make_2x2_demo(
        args.demo_out,
        [
            ("RealBasicVSR (1x)", preds_rbv["E_night_sign"]),
            ("Stage-1 B1 (1x)", preds_b1["E_night_sign"]),
            ("Output Blend a=0.5 (2x)", preds_out50["E_night_sign"]),
            ("Decoupled WSI (0.5, 1.0) [1x]", preds_wsi_p05["E_night_sign"]),
        ],
        ffmpeg=ffmpeg,
    )
    print(f"[done] saved {args.out_json} + demo {args.demo_out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
