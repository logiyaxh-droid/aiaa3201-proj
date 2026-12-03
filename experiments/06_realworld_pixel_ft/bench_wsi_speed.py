# -*- coding: utf-8 -*-
"""Measure inference latency, FPS, and peak VRAM: 1-pass WSI vs 2-pass Output Blend vs 3-pass Spatial U1."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (REPO_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_weight_interp import dump_json, interpolate_state_dict
from models import warp as W
from models.ua_realbasicvsr import UARBVSR
from train_rbv_ft import load_ckpt


def bench_fn(fn, n_frames: int, warmup: int = 2, reps: int = 7) -> dict:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    med = float(np.median(times))
    return {
        "reps": reps,
        "clip_sec_median": med,
        "clip_sec_min": float(np.min(times)),
        "clip_sec_std": float(np.std(times)),
        "ms_per_frame_median": med * 1000.0 / n_frames,
        "fps_median": n_frames / med,
        "peak_vram_mb": float(peak_mb),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-ckpt", required=True)
    ap.add_argument("--rbv-ckpt", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--height", type=int, default=180)
    ap.add_argument("--width", type=int, default=320)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    x = torch.rand(args.frames, 3, args.height, args.width, device=dev, dtype=torch.float32)

    m_rbv = UARBVSR(dev, freeze_ref=False, ckpt_path=args.rbv_ckpt)
    m_rbv.net.eval()
    sd_rbv = {k: v.detach().cpu().clone() for k, v in m_rbv.net.state_dict().items()}

    m_b1 = UARBVSR(dev, freeze_ref=False, ckpt_path=args.rbv_ckpt)
    load_ckpt(args.b1_ckpt, m_b1)
    m_b1.net.eval()
    sd_b1 = {k: v.detach().cpu().clone() for k, v in m_b1.net.state_dict().items()}

    m_wsi = UARBVSR(dev, freeze_ref=False, ckpt_path=args.rbv_ckpt)
    m_wsi.net.load_state_dict(interpolate_state_dict(sd_rbv, sd_b1, 0.5, 0.5), strict=True)
    m_wsi.net.eval()

    # 1. Single-pass WSI (1 model in VRAM)
    del m_rbv, m_b1
    torch.cuda.empty_cache()
    res_wsi = bench_fn(lambda: m_wsi.infer_sequence(x, chunk=args.frames), args.frames)

    # 2. Reload both models for 2-pass output blend & 3-pass spatial sqrt(U1) blend
    del m_wsi
    torch.cuda.empty_cache()
    m_rbv = UARBVSR(dev, freeze_ref=False, ckpt_path=args.rbv_ckpt)
    m_rbv.net.eval()
    m_b1 = UARBVSR(dev, freeze_ref=False, ckpt_path=args.rbv_ckpt)
    m_b1.net.load_state_dict(sd_b1, strict=True)
    m_b1.net.eval()

    def run_out_blend():
        y0 = m_rbv.infer_sequence(x, chunk=args.frames)
        y1 = m_b1.infer_sequence(x, chunk=args.frames)
        return 0.5 * y0 + 0.5 * y1

    def run_spatial_blend():
        y0 = m_rbv.infer_sequence(x, chunk=args.frames)
        y0f = torch.flip(m_rbv.infer_sequence(torch.flip(x, dims=[-1]), chunk=args.frames), dims=[-1])
        u = W.uncertainty_u1(y0, y0f)
        w = torch.sqrt(u.clamp(0, 1))
        y1 = m_b1.infer_sequence(x, chunk=args.frames)
        return (1.0 - w) * y0 + w * y1

    res_out = bench_fn(run_out_blend, args.frames)
    res_spatial = bench_fn(run_spatial_blend, args.frames)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "input_shape": [args.frames, 3, args.height, args.width],
        "output_shape": [args.frames, 3, args.height * 4, args.width * 4],
        "wsi_1pass": res_wsi,
        "output_blend_2pass": res_out,
        "spatial_u1_3pass": res_spatial,
        "speedup_wsi_vs_out": res_out["ms_per_frame_median"] / res_wsi["ms_per_frame_median"],
        "speedup_wsi_vs_spatial": res_spatial["ms_per_frame_median"] / res_wsi["ms_per_frame_median"],
    }
    dump_json(args.out, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
