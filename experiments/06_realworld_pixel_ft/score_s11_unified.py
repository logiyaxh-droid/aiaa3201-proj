# -*- coding: utf-8 -*-
"""Score s11-inferred external baselines (Bicubic, OSEDiff, RBV->OSEDiff, DOVE 5B)
locally against the exact same REDS-Real c9 GT using eval_weight_interp.score_clip.

Produces unified_external_baselines.json so every method (Bicubic, RBV, DOVE 5B,
OSEDiff 1.3B, RBV->OSEDiff, Stage-1 B1, Output blend, Spatial blend_sqrt,
Uniform WSI, and Decoupled WSI) is evaluated on the EXACT SAME 270 frames under
the EXACT SAME metric stack!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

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
    read_rgb,
    score_clip,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"E:\aiaa3201_wsi_tmp\data\reds_real_c9")
    ap.add_argument("--infer-dir", default=r"E:\aiaa3201_wsi_tmp\s11_infer")
    ap.add_argument("--methods", nargs="+", default=["bicubic", "osediff", "rbv_osediff", "dove"])
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp"))
    args = ap.parse_args()

    dev = "cuda"
    t0 = time.time()
    gt_root = os.path.join(args.data, "GT")
    lq_root = os.path.join(args.data, "LQ")
    clips = sorted(d for d in os.listdir(gt_root) if os.path.isdir(os.path.join(gt_root, d)))

    gts, lqs, ids = {}, {}, {}
    for c in clips:
        fnames = sorted(f for f in os.listdir(os.path.join(gt_root, c)) if f.endswith(".png"))
        ids[c] = [int(os.path.splitext(f)[0]) for f in fnames]
        gts[c] = [read_rgb(os.path.join(gt_root, c, f)) for f in fnames]
        lqs[c] = [read_rgb(os.path.join(lq_root, c, f)) for f in fnames]

    lp = EM.LPIPS(device=dev)
    dists = C.DistsMetric(device=dev)
    gt_caches = {c: {} for c in clips}

    summary = {}
    for m in args.methods:
        ts = time.time()
        rows = {}
        for c in clips:
            h, w = gts[c][0].shape[:2]
            if m == "bicubic":
                preds = [cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC) for lr in lqs[c]]
            else:
                mdir = os.path.join(args.infer_dir, m, c)
                preds = []
                for fid in ids[c]:
                    im = read_rgb(os.path.join(mdir, f"{fid:08d}.png"))
                    if im.shape[:2] != (h, w):
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC)
                    preds.append(im)
            rows[c] = score_clip(preds, gts[c], ids[c], lp, dists, dev, gt_caches[c])
        mean = aggregate_clip_rows(rows)
        summary[m] = mean
        dump_json(os.path.join(args.out_dir, f"ext_{m}.json"), {"name": m, "mean": mean, "clip_means": rows})
        print(f"[{m:12s}] PSNR={mean['psnr']:.3f} SSIM={mean['ssim']:.4f} "
              f"LPIPS={mean['lpips']:.4f} DISTS={mean['dists']:.4f} "
              f"tLP={mean['tlp']:.4f} E_warp={mean['e_warp_sr']:.3f} (GT={mean['e_warp_gt']:.3f}) "
              f"({time.time()-ts:.1f}s)", flush=True)

    dump_json(os.path.join(args.out_dir, "unified_external_baselines.json"), {
        "dataset": args.data,
        "methods": summary,
        "elapsed_sec": time.time() - t0,
    })
    print(f"[done] saved unified_external_baselines.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
