# -*- coding: utf-8 -*-
"""Phase 2: 100-Frame Variable-Degradation Dynamic Streaming Stress Test.

Tests Per-Chunk Input-Adaptive Decoupled WSI on 5 unseen 100-frame handheld
smartphone videos (500 frames total, 495 transitions) where the degradation
regime switches dynamically mid-video:
  - Segment 1 (frames  0..32): Clean / mild capture (x4 bicubic + subtle optical blur)
  - Segment 2 (frames 33..65): Sudden bitrate collapse (heavy 2nd-order H.264 compression)
  - Segment 3 (frames 66..99): Sudden optical defocus (strong uncompressed Gaussian PSF)

Evaluates BOTH RealBasicVSR (CNN) and RealViformer (Transformer) using the
EXACT zero-leakage routers calibrated strictly on REDS-train in Phase 1:
  - base (0, 0)
  - Fixed p000_h100, Fixed p030_h100, Fixed p050_h100, Fixed u50 (0.5, 0.5)
  - 2-pass out50
  - Per-Chunk AdaWSI-Phys (no EMA vs EMA beta=0.3)
  - Per-Chunk AdaWSI-Ridge (EMA beta=0.3)
Tracks per-frame PSNR/LPIPS, per-transition E_warp (including exact chunk and
regime-transition boundaries), and the real-time alpha_prop(t) trajectory!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (
    REPO_ROOT,
    HERE,
    os.path.join(REPO_ROOT, "experiments", "06_realworld_pixel_ft"),
    os.path.join(REPO_ROOT, "experiments", "04_uncertainty_and_ft", "quality_metrics"),
    os.path.join(REPO_ROOT, "experiments", "05_generative_priors"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evalkit import metrics as EM
from evalkit import temporal as ET
from eval_weight_interp import dump_json, read_rgb, tensor_to_u8_list
from models.ua_realbasicvsr import UARBVSR
from phase0_five_regime_probe import infer_clip
from phase1_calibrate_and_eval import ANALYTIC_FEATS, PhysRouter, RidgeRouter
from probes import extract_analytic_probes
from run_s11_realviformer_wsi import load_realviformer
from score_reds_real import _e_warp_pair
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider
import common as C


SEG_BOUNDS = [(0, 33, "clean_mild"), (33, 66, "heavy_h264"), (66, 100, "optical_defocus")]


def _compress_h264_frames(frames_rgb: list[np.ndarray], bitrate_kbps: int = 80) -> list[np.ndarray]:
    """Compress a short RGB frame sequence with libx264 via ffmpeg and decode back."""
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames_rgb[0].shape[:2]
    # ensure even dims for yuv420p
    eh, ew = (h // 2) * 2, (w // 2) * 2
    with tempfile.TemporaryDirectory() as td:
        in_dir = os.path.join(td, "in")
        out_dir = os.path.join(td, "out")
        os.makedirs(in_dir)
        os.makedirs(out_dir)
        for i, f in enumerate(frames_rgb):
            cv2.imwrite(os.path.join(in_dir, f"{i:04d}.png"), cv2.cvtColor(f[:eh, :ew], cv2.COLOR_RGB2BGR))
        mp4 = os.path.join(td, "tmp.mp4")
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-framerate", "24",
                "-i", os.path.join(in_dir, "%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps*2}k",
                mp4,
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", mp4,
                os.path.join(out_dir, "%04d.png"),
            ],
            check=True,
        )
        dec = []
        for i in range(len(frames_rgb)):
            p = os.path.join(out_dir, f"{i+1:04d}.png")
            if not os.path.isfile(p):
                p = os.path.join(out_dir, f"{i:04d}.png")
            img = read_rgb(p)
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            dec.append(img)
        return dec


def build_dynamic_stream_lq(gt_frames: list[np.ndarray], clip_name: str) -> list[np.ndarray]:
    """Apply 3-segment dynamic variable degradation across 100 frames (720p -> 180p LR)."""
    assert len(gt_frames) == 100
    h_int = int(hashlib.sha256(f"dyn100|{clip_name}".encode()).hexdigest()[:16], 16)
    np_rng = np.random.default_rng(h_int)
    h, w = gt_frames[0].shape[:2]
    lr_frames: list[np.ndarray] = []

    # Segment 1 (0..32): Clean/mild optical capture (sigma=0.6 + bicubic x4)
    for f in gt_frames[0:33]:
        img = f.astype(np.float32) / 255.0
        img = cv2.GaussianBlur(img, (5, 5), sigmaX=0.6, sigmaY=0.6, borderType=cv2.BORDER_REFLECT_101)
        t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
        lr = F.interpolate(t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True)
        u8 = np.clip(lr.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
        lr_frames.append(u8)

    # Segment 2 (33..65): Sudden bitrate collapse (2nd-order blur + H.264 60kbps + x4 + JPEG/H.264)
    seg2_mid = []
    for f in gt_frames[33:66]:
        img = f.astype(np.float32) / 255.0
        img = cv2.GaussianBlur(img, (9, 9), sigmaX=1.4, sigmaY=1.4, borderType=cv2.BORDER_REFLECT_101)
        # intermediate resize & blur
        img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        img = np.clip(img + np_rng.normal(0.0, 3.0 / 255.0, img.shape).astype(np.float32), 0.0, 1.0)
        seg2_mid.append(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))
    seg2_comp = _compress_h264_frames(seg2_mid, bitrate_kbps=120)
    # Downsample to x4 LR and apply realistic streaming H.264 at LR (creates real 8x8/4x4 blockiness)
    seg2_lr_pre = [cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA) for f in seg2_comp]
    seg2_lr = _compress_h264_frames(seg2_lr_pre, bitrate_kbps=55)
    lr_frames.extend(seg2_lr)

    # Segment 3 (66..99): Sudden optical defocus (strong uncompressed Gaussian PSF sigma=3.2 + bicubic x4)
    for f in gt_frames[66:100]:
        img = f.astype(np.float32) / 255.0
        img = cv2.GaussianBlur(img, (21, 21), sigmaX=3.2, sigmaY=3.2, borderType=cv2.BORDER_REFLECT_101)
        t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
        lr = F.interpolate(t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True)
        lr_np = lr.squeeze(0).permute(1, 2, 0).numpy()
        lr_np = lr_np + np_rng.normal(0.0, 0.8 / 255.0, lr_np.shape).astype(np.float32)
        u8 = np.clip(lr_np * 255.0 + 0.5, 0, 255).astype(np.uint8)
        lr_frames.append(u8)

    return lr_frames


def ensure_dynamic_wild_dataset(gt_root: str, lq_root: str) -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    clips = sorted(d for d in os.listdir(gt_root) if os.path.isdir(os.path.join(gt_root, d)))
    out = {}
    for c in clips:
        gt_dir = os.path.join(gt_root, c)
        lq_dir = os.path.join(lq_root, c)
        fnames = sorted(f for f in os.listdir(gt_dir) if f.endswith(".png"))[:100]
        gts = [read_rgb(os.path.join(gt_dir, fn)) for fn in fnames]
        if os.path.isdir(lq_dir) and len([f for f in os.listdir(lq_dir) if f.endswith(".png")]) == 100:
            lqs = [read_rgb(os.path.join(lq_dir, fn)) for fn in fnames]
        else:
            print(f"[DYN100 PREP] Building 3-segment dynamic LR for {c}...", flush=True)
            os.makedirs(lq_dir, exist_ok=True)
            lqs = build_dynamic_stream_lq(gts, c)
            for fn, img in zip(fnames, lqs):
                cv2.imwrite(os.path.join(lq_dir, fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        out[c] = (lqs, gts)
    return out


def infer_chunked_dynamic(
    arch: str,
    model_obj,
    slider: DecoupledWeightSlider,
    lq_t: torch.Tensor,
    chunk_size: int,
    alpha_fn,
    ema_beta: float,
    dev: str,
) -> tuple[list[np.ndarray], list[float], list[dict]]:
    """Run 1-pass chunked inference with optional per-chunk adaptive weight switching."""
    n = lq_t.shape[0]
    preds: list[np.ndarray] = []
    alpha_traj: list[float] = []
    chunk_logs: list[dict] = []
    prev_a: float | None = None

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        sub = lq_t[s:e]
        p_dict = extract_analytic_probes(sub.to(dev))
        raw_a, ah = alpha_fn(p_dict)
        if prev_a is not None and ema_beta > 0.0:
            ap = float(ema_beta * prev_a + (1.0 - ema_beta) * raw_a)
        else:
            ap = float(raw_a)
        prev_a = ap
        slider.set_alphas(ap, ah)
        y_chunk = infer_clip(arch, model_obj, sub, dev, chunk=e - s)
        preds.extend(y_chunk)
        alpha_traj.extend([ap] * (e - s))
        chunk_logs.append({
            "start": s,
            "end": e,
            "raw_alpha": float(raw_a),
            "used_alpha": float(ap),
            "blockiness_8": float(p_dict["blockiness_8"]),
            "sharp_ratio": float(p_dict["sharp_ratio"]),
        })
    return preds, alpha_traj, chunk_logs


def score_dynamic_clip(preds: list[np.ndarray], gts: list[np.ndarray], lp: EM.LPIPS, dists_m: C.DistsMetric, dev: str) -> dict:
    pp, gg = np.stack(preds), np.stack(gts)
    pY = np.stack([EM.luma(x) for x in preds])
    gY = np.stack([EM.luma(x) for x in gts])

    psnr_pf = [float(EM.psnr_mean(pY[i:i + 1], gY[i:i + 1])) for i in range(len(preds))]
    lpips_pf = lp.pair(pp, gg, bs=5).tolist()
    dists_pf = dists_m.per_frame(preds, gts, bs=2).tolist()
    ew_pt = []
    for a, b in zip(preds[:-1], preds[1:]):
        e, _, _ = _e_warp_pair(a, b, 3.0)
        ew_pt.append(float(e) if e is not None else float("nan"))

    tlp_all = float(ET.tlp(preds, gts, list(range(len(preds))), lp)["value"])
    seg_stats = {}
    for s, e, sname in SEG_BOUNDS:
        seg_ew = [x for x in ew_pt[s:min(e - 1, len(ew_pt))] if math.isfinite(x)]
        seg_tlp = float(ET.tlp(preds[s:e], gts[s:e], list(range(e - s)), lp)["value"])
        seg_stats[sname] = {
            "psnr": float(np.mean(psnr_pf[s:e])),
            "lpips": float(np.mean(lpips_pf[s:e])),
            "dists": float(np.mean(dists_pf[s:e])),
            "tlp": seg_tlp,
            "e_warp": float(np.mean(seg_ew)) if seg_ew else None,
        }

    return {
        "overall": {
            "psnr": float(np.mean(psnr_pf)),
            "lpips": float(np.mean(lpips_pf)),
            "dists": float(np.mean(dists_pf)),
            "tlp": tlp_all,
            "e_warp": float(np.nanmean(ew_pt)),
        },
        "segments": seg_stats,
        "per_frame_psnr": psnr_pf,
        "per_frame_lpips": lpips_pf,
        "per_trans_ewarp": ew_pt,
    }


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--phase1-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--archs", nargs="+", default=["rbv", "rvf"], choices=["rbv", "rvf"])
    ap.add_argument("--chunk-size", type=int, default=11)
    args = ap.parse_args()
    if args.phase1_dir is None:
        args.phase1_dir = os.path.join(args.work_root, "runs", "phase1")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase2")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    gt_root = os.path.join(args.work_root, "assets", "data", "wild_100f_gt")
    lq_root = os.path.join(args.work_root, "assets", "data", "wild_100f_dyn_lq")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")

    clip_data = ensure_dynamic_wild_dataset(gt_root, lq_root)
    clips = sorted(clip_data.keys())
    print(f"[DYN100] Loaded {len(clips)} clips x 100 frames (chunk={args.chunk_size})", flush=True)

    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)

    for arch in args.archs:
        p1 = json.load(open(os.path.join(args.phase1_dir, f"phase1_{arch}_eval.json"), encoding="utf-8"))
        phys_spec = p1["router_specs"]["adawsi_phys"]
        p_vals = [phys_spec["params"][k] for k in ("a_opt", "q0", "tq", "a_comp", "b0", "tc")]
        r_phys = PhysRouter(p_vals, a_max=phys_spec["a_max"])

        print(f"\n================ PHASE 2 DYNAMIC STREAM: {arch.upper()} ================", flush=True)
        if arch == "rbv":
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            load_ckpt(os.path.join(ckpt_root, "B1_uniform_last.pth"), model_obj)
            sd_ft = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            slider = DecoupledWeightSlider(model_obj.net, sd_base, sd_ft, arch="rbv", device=dev)
        else:
            model_obj = load_realviformer(
                os.path.join(args.work_root, "assets", "RealViformer"),
                os.path.join(ckpt_root, "realviformer_weights.pth"),
                dev,
            )
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.state_dict().items()}
            ck_ft = torch.load(os.path.join(ckpt_root, "realviformer_ft_step1500.pth"), map_location="cpu", weights_only=False)
            sd_ft = {k: v.clone() for k, v in sd_base.items()}
            for k, v in ck_ft["trainable_params"].items():
                sd_ft[k] = v.clone()
            slider = DecoupledWeightSlider(model_obj, sd_base, sd_ft, arch="rvf", device=dev)

        methods = {
            "base": (lambda p: (0.0, 0.0), 0.0),
            "ft": (lambda p: (1.0, 1.0), 0.0),
            "p000_h100": (lambda p: (0.0, 1.0), 0.0),
            "p030_h100": (lambda p: (0.3, 1.0), 0.0),
            "p050_h100": (lambda p: (0.5, 1.0), 0.0),
            "adawsi_phys": (lambda p: (r_phys.predict_one(p), 1.0), 0.0),
            "adawsi_phys_ema": (lambda p: (r_phys.predict_one(p), 1.0), 0.3),
        }

        res_arch = {"arch": arch, "chunk_size": args.chunk_size, "segments": SEG_BOUNDS, "methods": {}}
        preds_cache = {}
        for mname, (afn, beta) in methods.items():
            m_clips = {}
            for c in clips:
                lqs, gts = clip_data[c]
                lq_t = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0
                preds, traj, clogs = infer_chunked_dynamic(
                    arch, model_obj, slider, lq_t, args.chunk_size, afn, beta, dev
                )
                if mname in ("base", "ft"):
                    preds_cache.setdefault(mname, {})[c] = preds
                sc = score_dynamic_clip(preds, gts, lp, dists_m, dev)
                sc["alpha_traj"] = traj
                sc["chunk_logs"] = clogs
                m_clips[c] = sc
            torch.cuda.empty_cache()

            agg_ov = {k: float(np.mean([m_clips[c]["overall"][k] for c in clips])) for k in ("psnr", "lpips", "dists", "tlp", "e_warp")}
            agg_seg = {
                sname: {k: float(np.mean([m_clips[c]["segments"][sname][k] for c in clips])) for k in ("psnr", "lpips", "dists", "tlp", "e_warp")}
                for _, _, sname in SEG_BOUNDS
            }
            res_arch["methods"][mname] = {"overall": agg_ov, "segments": agg_seg, "clips": m_clips}
            print(
                f"  [{mname:16s}] ALL: PSNR={agg_ov['psnr']:.3f} LPIPS={agg_ov['lpips']:.4f} DISTS={agg_ov['dists']:.4f} tLP={agg_ov['tlp']:.4f} Ew={agg_ov['e_warp']:.3f} | "
                f"Seg1(clean) LP={agg_seg['clean_mild']['lpips']:.4f} | "
                f"Seg2(h264) LP={agg_seg['heavy_h264']['lpips']:.4f} | "
                f"Seg3(blur) LP={agg_seg['optical_defocus']['lpips']:.4f}",
                flush=True,
            )

        # Also score 2-pass out50 from cached base + ft
        m_clips = {}
        for c in clips:
            _, gts = clip_data[c]
            preds = [
                np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
                for a, b in zip(preds_cache["base"][c], preds_cache["ft"][c])
            ]
            m_clips[c] = score_dynamic_clip(preds, gts, lp, dists_m, dev)
        agg_ov = {k: float(np.mean([m_clips[c]["overall"][k] for c in clips])) for k in ("psnr", "lpips", "dists", "tlp", "e_warp")}
        agg_seg = {
            sname: {k: float(np.mean([m_clips[c]["segments"][sname][k] for c in clips])) for k in ("psnr", "lpips", "dists", "tlp", "e_warp")}
            for _, _, sname in SEG_BOUNDS
        }
        res_arch["methods"]["out50"] = {"overall": agg_ov, "segments": agg_seg, "clips": m_clips}
        print(
            f"  [{'out50':16s}] ALL: PSNR={agg_ov['psnr']:.3f} LPIPS={agg_ov['lpips']:.4f} DISTS={agg_ov['dists']:.4f} tLP={agg_ov['tlp']:.4f} Ew={agg_ov['e_warp']:.3f} | "
            f"Seg1(clean) LP={agg_seg['clean_mild']['lpips']:.4f} | "
            f"Seg2(h264) LP={agg_seg['heavy_h264']['lpips']:.4f} | "
            f"Seg3(blur) LP={agg_seg['optical_defocus']['lpips']:.4f}",
            flush=True,
        )

        out_path = os.path.join(args.out_dir, f"phase2_dyn100_{arch}.json")
        dump_json(out_path, res_arch)
        print(f"[SAVED] {out_path}", flush=True)
        del model_obj, slider
        torch.cuda.empty_cache()

    print("\n[PHASE 2 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
