# -*- coding: utf-8 -*-
"""Generate 1080p high-contrast processed demo video for Mandatory Vimeo-LR (vimeo90k_test).

Showcases 4 diverse 7-frame Vimeo-90K septuplets (112x64 LR -> 448x256 HR) comparing:
  - Left: Animated Before <-> After sliding wipe (LR Bicubic x4 <-> Ours: AdaSoup-ReCal 1x)
  - Right 2x2: LR Bicubic x4 | Zero-Shot Base (0,0) / Center-Frame GT | Ours: AdaSoup-ReCal (1x)
  - Bottom HUD: Live LR probes (q, b8) & exact center-frame (im4) PSNR/LPIPS gain
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (
    REPO_ROOT,
    HERE,
    os.path.join(REPO_ROOT, "experiments", "07_adaptive_wsi"),
    os.path.join(REPO_ROOT, "experiments", "06_realworld_pixel_ft"),
    os.path.join(REPO_ROOT, "experiments", "04_uncertainty_and_ft", "quality_metrics"),
    os.path.join(REPO_ROOT, "experiments", "05_generative_priors"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_adawsi_demos import (
    BG_DARK,
    MAIN_H,
    W_OUT,
    close_writer,
    fit_letterbox,
    load_arch_bundle,
    make_header,
    make_hud,
    open_writer,
    policy_zero_opt,
    render_wipe_panel,
    wipe_curve,
)
from evalkit import metrics as EM
from eval_weight_interp import read_rgb
from phase0_five_regime_probe import infer_clip
from probes import extract_analytic_probes


def score_frame(pred: np.ndarray, gt: np.ndarray, lp: EM.LPIPS) -> tuple[float, float]:
    pY = EM.luma(pred)[None, ...]
    gY = EM.luma(gt)[None, ...]
    psnr = float(EM.psnr_mean(pY, gY))
    lpv = float(lp.pair(pred[None, ...], gt[None, ...], bs=1)[0])
    return psnr, lpv


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", "/mnt/data/aiaa3201_adaptive_wsi")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--vimeo-root", default=os.path.join(default_work, "assets", "data", "vimeo_sample"))
    ap.add_argument("--out", default=os.path.join(default_work, "demos_adaptive_wsi_v2", "04_vimeo_lr_mandatory_1080p.mp4"))
    args = ap.parse_args()

    clips = ["00055/0723", "00015/0384", "00065/0462", "00003/0926"]
    dev = "cuda"
    t0 = time.time()

    lp = EM.LPIPS(device=dev)
    rbv = load_arch_bundle("rbv", args.work_root, dev)

    fps = 24
    proc = open_writer(args.out, fps=fps, crf=18)
    assert proc.stdin is not None

    LW = 1040
    RW = W_OUT - LW - 4  # 876
    sub_w = (RW - 4) // 2  # 436
    sub_h = (MAIN_H - 4) // 2  # 508
    n_steps = 84  # 3.5s per clip -> 14.0s total
    seq = [0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]

    for clip in clips:
        lr_dir = os.path.join(args.vimeo_root, "low_resolution", clip)
        gt_path = os.path.join(args.vimeo_root, "target", clip, "im4.png")
        lqs = [read_rgb(os.path.join(lr_dir, f"im{i}.png")) for i in range(1, 8)]
        gt4 = read_rgb(gt_path)
        lq_t = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0

        pr = extract_analytic_probes(lq_t.to(dev))
        sw = policy_zero_opt(pr)

        p_bic = [cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC) for f in lqs]

        rbv["slider_lin"]._cur_ap = None
        rbv["slider_lin"]._cur_ah = None
        rbv["slider_lin"].set_alphas(0.0, 0.0)
        p_base = infer_clip("rbv", rbv["model_obj"], lq_t, dev, chunk=7)

        rbv["slider_soup"].set_weights(*sw)
        p_ours = infer_clip("rbv", rbv["model_obj"], lq_t, dev, chunk=7)
        torch.cuda.empty_cache()

        ps_bic, lp_bic = score_frame(p_bic[3], gt4, lp)
        ps_base, lp_base = score_frame(p_base[3], gt4, lp)
        ps_ours, lp_ours = score_frame(p_ours[3], gt4, lp)
        print(
            f"  [Vimeo {clip}] Bic={ps_bic:.2f}/{lp_bic:.3f} | Base={ps_base:.2f}/{lp_base:.3f} | Ours={ps_ours:.2f}/{lp_ours:.3f}",
            flush=True,
        )

        hud = make_hud(
            "MANDATORY: VIMEO-LR",
            (64, 158, 255),
            f"Vimeo-90K Septuplet {clip} (112x64 LR -> 448x256 HR, 7 frames)  ·  Before <-> After Wipe",
            f"LR Probes: q = {pr['sharp_ratio']:.2f}, b8 = {pr['blockiness_8']:.3f}  |  Center-frame (im4) GT metrics; full 7,824-clip table in Paper & Docs",
            f"PSNR: {ps_bic:.2f} -> {ps_ours:.2f} dB (+{ps_ours - ps_bic:.2f}) | LPIPS: {lp_bic:.3f} -> {lp_ours:.3f}",
        )

        h_hdr = 30
        eh = sub_h - h_hdr
        gt_tile, _, _, _ = fit_letterbox(gt4, sub_w, eh)

        for k in range(n_steps):
            fi = seq[(k // 3) % len(seq)]
            frac = wipe_curve(k / n_steps)

            # Left: large aspect-preserving wipe of full 448x256 frame scaled cleanly into LW x (MAIN_H - 38)
            w_bic, _, _, _ = fit_letterbox(p_bic[fi], LW, MAIN_H - 38)
            w_ours, _, _, _ = fit_letterbox(p_ours[fi], LW, MAIN_H - 38)
            left_pane = render_wipe_panel(
                w_bic, w_ours, frac,
                f"LR Bicubic x4 ({ps_bic:.2f} dB)",
                f"Ours: AdaSoup-ReCal ({ps_ours:.2f} dB)",
                (245, 130, 75), (80, 232, 148),
                f"Vimeo-LR {clip} (Frame {fi + 1}/7) — Sliding Wipe",
                f"+{ps_ours - ps_bic:.2f} dB over Bicubic",
            )

            # Right 2x2: LR Bicubic | Base / GT(im4) | Ours
            b_bic, _, _, _ = fit_letterbox(p_bic[fi], sub_w, eh)
            b_base, _, _, _ = fit_letterbox(p_base[fi], sub_w, eh)
            b_ours, _, _, _ = fit_letterbox(p_ours[fi], sub_w, eh)

            t_tl = np.vstack([make_header(sub_w, h_hdr, f"LR Bicubic ({ps_bic:.2f} dB)", "", (150, 165, 185)), b_bic])
            t_tr = np.vstack([make_header(sub_w, h_hdr, f"RBV Base ({ps_base:.2f} dB · LP {lp_base:.3f})", "", (245, 150, 80)), b_base])
            t_bl = np.vstack([make_header(sub_w, h_hdr, "Ground Truth (Center Frame im4)", "", (110, 195, 255)), gt_tile])
            t_br = np.vstack([make_header(sub_w, h_hdr, f"Ours: AdaSoup ({ps_ours:.2f} dB · LP {lp_ours:.3f})", "", (80, 232, 148), highlight=True), b_ours])

            vdiv = np.full((sub_h, 4, 3), BG_DARK, dtype=np.uint8)
            hdiv = np.full((4, sub_w * 2 + 4, 3), BG_DARK, dtype=np.uint8)
            right_pane = np.vstack([np.hstack([t_tl, vdiv, t_tr]), hdiv, np.hstack([t_bl, vdiv, t_br])])
            if right_pane.shape[1] < RW:
                right_pane = np.hstack([right_pane, np.full((right_pane.shape[0], RW - right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])
            if right_pane.shape[0] < MAIN_H:
                right_pane = np.vstack([right_pane, np.full((MAIN_H - right_pane.shape[0], right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])

            mid_div = np.full((MAIN_H, 4, 3), (10, 13, 18), dtype=np.uint8)
            frame = np.vstack([np.hstack([left_pane, mid_div, right_pane[:, :RW]]), hud])
            proc.stdin.write(frame.tobytes())

    close_writer(proc, args.out)
    print(f"[DONE] Vimeo-LR mandatory demo rendered in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
