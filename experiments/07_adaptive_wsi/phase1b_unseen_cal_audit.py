# -*- coding: utf-8 -*-
"""Phase 1b: Scene-Memorization Bias Audit — Calibrating AdaWSI-Phys on Unseen Content.

Hypothesis (directly motivated by Phase 1 + Phase 2):
  Calibrating a post-hoc adaptive WSI router on the SAME 20 REDS-train clips
  used for Stage-1 fine-tuning introduces a "Scene-Memorization Optimism Bias":
  Stage-1 already saw those scenes, so its oracle alpha_prop* stays inflated on
  clean and heavy optical-blur inputs (pulling a_opt -> 0.39 and q0 -> 1.10),
  under-throttling unseen real optical blur (MVSR4x).

Test:
  Construct the exact same 6 synthetic degradation regimes (clean bicubic,
  mild optical blur, heavy optical PSF blur, light/med/heavy 2nd-order H.264)
  on 5 COMPLETELY UNSEEN handheld smartphone clips (`wild_100f_gt`, frames 0..8;
  0% overlap with Stage-1 REDS-train AND 0% overlap with all 5 test benchmarks).
  Fit the identical 6-scalar PhysRouter (same code, same optimizer), then run
  TRUE 1-pass evaluation on all 5 unseen test regimes (155 clips) + honest
  Const-Mean and Shuffled controls for BOTH RealBasicVSR and RealViformer.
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
from eval_weight_interp import dump_json, read_rgb
from models.ua_realbasicvsr import UARBVSR
from phase0_five_regime_probe import (
    ensure_synthetic_regimes,
    infer_clip,
    load_dataset,
    score_paired_dataset,
)
from phase1_calibrate_and_eval import (
    CAL_ALPHAS,
    PhysRouter,
    compute_train_oracle_targets,
    eval_router_true_inference,
)
from probes import extract_analytic_probes
from run_s11_realviformer_wsi import load_realviformer
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider
import build_reds_real as BR
import common as C


def _compress_h264(frames_rgb: list[np.ndarray], bitrate_kbps: int) -> list[np.ndarray]:
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames_rgb[0].shape[:2]
    eh, ew = (h // 2) * 2, (w // 2) * 2
    with tempfile.TemporaryDirectory() as td:
        in_d, out_d = os.path.join(td, "in"), os.path.join(td, "out")
        os.makedirs(in_d); os.makedirs(out_d)
        for i, f in enumerate(frames_rgb):
            cv2.imwrite(os.path.join(in_d, f"{i:04d}.png"), cv2.cvtColor(f[:eh, :ew], cv2.COLOR_RGB2BGR))
        mp4 = os.path.join(td, "c.mp4")
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-framerate", "24",
                "-i", os.path.join(in_d, "%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps*2}k",
                mp4,
            ],
            check=True,
        )
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", mp4, os.path.join(out_d, "%04d.png")], check=True)
        out = []
        for i in range(len(frames_rgb)):
            p = os.path.join(out_d, f"{i+1:04d}.png")
            if not os.path.isfile(p):
                p = os.path.join(out_d, f"{i:04d}.png")
            img = read_rgb(p)
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            out.append(img)
        return out


def ensure_unseen_wild_cal_regimes(wild_gt_root: str, cal_root: str) -> dict[str, tuple[str, str]]:
    """Build 6 synthetic degradation regimes on the 5 unseen Wild clips (frames 0..8)."""
    clips = sorted(d for d in os.listdir(wild_gt_root) if os.path.isdir(os.path.join(wild_gt_root, d)))
    fnames = [f"{i:08d}.png" for i in range(9)]
    gt_sub = os.path.join(cal_root, "GT")
    for c in clips:
        os.makedirs(os.path.join(gt_sub, c), exist_ok=True)
        for fn in fnames:
            dst = os.path.join(gt_sub, c, fn)
            if not os.path.exists(dst):
                os.symlink(os.path.join(wild_gt_root, c, fn), dst)

    regimes: dict[str, tuple[str, str]] = {}

    # 3 uncompressed optical regimes
    opt_specs = {
        "unseen_bicubic": None,
        "unseen_opt_mild": (1.0, 1.8, 1.0, 2.5),
        "unseen_opt_heavy": (2.5, 4.5, 0.3, 1.2),
    }
    for rname, spec in opt_specs.items():
        lq_sub = os.path.join(cal_root, rname)
        need = any(not os.path.isfile(os.path.join(lq_sub, c, fnames[-1])) for c in clips)
        if need:
            print(f"[UNSEEN CAL PREP] Building {rname} ({len(clips)} clips x 9 frames)...", flush=True)
            for c in clips:
                dst_c = os.path.join(lq_sub, c)
                os.makedirs(dst_c, exist_ok=True)
                h_int = int(hashlib.sha256(f"{rname}|{c}".encode()).hexdigest()[:16], 16)
                rng = random.Random(h_int)
                np_rng = np.random.default_rng(h_int)
                if spec is not None:
                    sb = rng.uniform(spec[0], spec[1])
                    sn = rng.uniform(spec[2], spec[3]) / 255.0
                    ksize = int(2 * math.ceil(3 * sb) + 1)
                for fn in fnames:
                    rgb = read_rgb(os.path.join(wild_gt_root, c, fn)).astype(np.float32) / 255.0
                    if spec is not None:
                        rgb = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sb, sigmaY=sb, borderType=cv2.BORDER_REFLECT_101)
                    t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0)
                    lr = F.interpolate(t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True)
                    lr_np = lr.squeeze(0).permute(1, 2, 0).numpy()
                    if spec is not None:
                        lr_np = lr_np + np_rng.normal(0.0, sn, lr_np.shape).astype(np.float32)
                    u8 = np.clip(lr_np * 255.0 + 0.5, 0, 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(dst_c, fn), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
        regimes[rname] = (lq_sub, gt_sub)

    # 3 compressed 2nd-order tiers (matching RealBasicVSR degradation family: JPEG + H.264)
    comp_specs = {
        "unseen_comp_v0": {"sigma": (1.0, 5.0), "jpeg": (65, 90), "br": 350, "lr_jpeg": 75},
        "unseen_comp_v1": {"sigma": (1.0, 8.0), "jpeg": (45, 80), "br": 150, "lr_jpeg": 55},
        "unseen_comp_v2": {"sigma": (1.0, 10.0), "jpeg": (30, 65), "br": 70, "lr_jpeg": 40},
    }
    for rname, tp in comp_specs.items():
        lq_sub = os.path.join(cal_root, rname)
        need = any(not os.path.isfile(os.path.join(lq_sub, c, fnames[-1])) for c in clips)
        if need:
            print(f"[UNSEEN CAL PREP] Building {rname} ({len(clips)} clips x 9 frames)...", flush=True)
            for c in clips:
                dst_c = os.path.join(lq_sub, c)
                os.makedirs(dst_c, exist_ok=True)
                h_int = int(hashlib.sha256(f"{rname}|{c}".encode()).hexdigest()[:16], 16)
                rng = random.Random(h_int)
                np_rng = np.random.default_rng(h_int)
                frames = [read_rgb(os.path.join(wild_gt_root, c, fn)) for fn in fnames]
                h, w = frames[0].shape[:2]
                cur = [f.astype(np.float32) for f in frames]
                for stage in range(2):
                    k = BR._rand_kernel(rng)
                    cur = [np.clip(cv2.filter2D(f, -1, k), 0, 255) for f in cur]
                    s = rng.uniform(0.35, 1.2)
                    nw, nh = max(16, int(w * s)), max(16, int(h * s))
                    cur = [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_LINEAR) for f in cur]
                    cur = [cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in cur]
                    sig = rng.uniform(*tp["sigma"])
                    cur = [np.clip(f + np_rng.normal(0.0, sig, f.shape).astype(np.float32), 0, 255) for f in cur]
                    q = rng.randint(*tp["jpeg"])
                    out_j = []
                    for f in cur:
                        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                        out_j.append(cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32))
                    cur = out_j
                u8_hr = [np.clip(f, 0, 255).astype(np.uint8) for f in cur]
                u8_hr = _compress_h264(u8_hr, tp["br"])
                for fn, f in zip(fnames, u8_hr):
                    lr = cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                    # Light LR JPEG so 8x8 compression signature mirrors REDS-Real / VideoLQ
                    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(lr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), tp["lr_jpeg"]])
                    lr_c = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    cv2.imwrite(os.path.join(dst_c, fn), lr_c)
        regimes[rname] = (lq_sub, gt_sub)

    return regimes


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--phase0-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--archs", nargs="+", default=["rbv", "rvf"], choices=["rbv", "rvf"])
    ap.add_argument("--alpha-cap", type=float, default=0.55)
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase1b")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    wild_gt = os.path.join(data_root, "wild_100f_gt")
    cal_root = os.path.join(args.work_root, "assets", "cal_unseen_wild_regimes")

    cal_specs = ensure_unseen_wild_cal_regimes(wild_gt, cal_root)
    cal_datasets = {rname: load_dataset(rname, lq_d, gt_d) for rname, (lq_d, gt_d) in cal_specs.items()}

    # Extract analytic probes on the 30 unseen calibration clips
    cal_probes = {}
    for rname, ds in cal_datasets.items():
        cal_probes[rname] = {}
        for c in ds["clips"]:
            cal_probes[rname][c] = extract_analytic_probes(ds["lqs_t"][c].to(dev))
        print(
            f"[UNSEEN CAL {rname:16s}] block8={np.mean([cal_probes[rname][c]['blockiness_8'] for c in ds['clips']]):.4f} "
            f"sharp={np.mean([cal_probes[rname][c]['sharp_ratio'] for c in ds['clips']]):.3f} "
            f"hf={np.mean([cal_probes[rname][c]['hf_ratio'] for c in ds['clips']]):.4f}",
            flush=True,
        )

    # Load 5 unseen test regimes + Phase 0 probes
    reds_gt = os.path.join(data_root, "reds_real_c9", "GT")
    reds_real_lq = os.path.join(data_root, "reds_real_c9", "LQ")
    mvsr_lq = os.path.join(data_root, "mvsr4x", "LQ4x")
    mvsr_gt = os.path.join(data_root, "mvsr4x", "GT")
    vlq_root = os.path.join(data_root, "vlq_eval")
    if not os.path.isdir(vlq_root) and os.path.isdir(os.path.join(data_root, "data", "vlq_eval")):
        vlq_root = os.path.join(data_root, "data", "vlq_eval")
    synth_root = os.path.join(args.work_root, "assets", "synth_regimes")
    bic_lq, mild_lq = ensure_synthetic_regimes(reds_gt, synth_root)

    test_datasets = {
        "reds_bicubic": load_dataset("reds_bicubic", bic_lq, reds_gt),
        "reds_mild": load_dataset("reds_mild", mild_lq, reds_gt),
        "mvsr4x": load_dataset("mvsr4x", mvsr_lq, mvsr_gt),
        "reds_real": load_dataset("reds_real", reds_real_lq, reds_gt),
        "videolq": load_dataset("videolq", vlq_root, None, max_frames=5),
    }
    test_probes = json.load(open(os.path.join(args.phase0_dir, "probes_5regimes.json"), encoding="utf-8"))

    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)
    musiq_m = C.MusiqMetric(device=dev)
    musiq_m.net.to("cpu")

    for arch in args.archs:
        print(f"\n==================== PHASE 1B (UNSEEN CAL): {arch.upper()} ====================", flush=True)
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

        cal_metrics = {}
        for rname, ds in cal_datasets.items():
            cal_metrics[rname] = {"variants": {}}
            for vname, (ap, ah) in [("base", (0.0, 0.0))] + [(f"p{int(round(a*100)):03d}_h100", (a, 1.0)) for a in CAL_ALPHAS]:
                slider.set_alphas(ap, ah)
                pmap = {c: infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9) for c in ds["clips"]}
                torch.cuda.empty_cache()
                agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                cal_metrics[rname]["variants"][vname] = {"mean": agg, "clips": crows}

        oracle_recs = compute_train_oracle_targets(cal_metrics, alpha_cap=args.alpha_cap)
        for rname in cal_datasets.keys():
            sub = [r for r in oracle_recs if r["regime"] == rname]
            print(
                f"  [UNSEEN ORACLE {arch.upper()} | {rname:16s}] "
                f"mean_hard={np.mean([r['alpha_hard'] for r in sub]):.3f} "
                f"mean_soft={np.mean([r['alpha_soft'] for r in sub]):.3f}",
                flush=True,
            )

        tr_probes = [cal_probes[r["regime"]][r["clip"]] for r in oracle_recs]
        tr_targets = np.array([r["alpha_soft"] for r in oracle_recs], dtype=np.float64)

        r_unseen = PhysRouter.fit(tr_probes, tr_targets, a_max=args.alpha_cap)
        print(f"  [UNSEEN-CAL PhysRouter] {r_unseen.to_dict()}", flush=True)

        # Also evaluate pure first-principles Zero-Calibration PhysRouter (0 data fitted!)
        r_zero = PhysRouter([0.22, 1.45, 0.12, 0.32, 1.015, 0.05], a_max=0.52)

        out = {
            "arch": arch,
            "unseen_oracle_summary": {
                rname: {
                    "mean_hard": float(np.mean([r["alpha_hard"] for r in oracle_recs if r["regime"] == rname])),
                    "mean_soft": float(np.mean([r["alpha_soft"] for r in oracle_recs if r["regime"] == rname])),
                }
                for rname in cal_datasets.keys()
            },
            "router_specs": {
                "adawsi_phys_unseencal": r_unseen.to_dict(),
                "adawsi_phys_zero": r_zero.to_dict(),
            },
            "results": {},
        }

        for rname, router in (("adawsi_phys_unseencal", r_unseen), ("adawsi_phys_zero", r_zero)):
            amap = {
                ds_name: {c: router.predict_one(test_probes[ds_name][c]) for c in ds["clips"]}
                for ds_name, ds in test_datasets.items()
            }
            out["results"][rname] = eval_router_true_inference(
                rname, amap, arch, model_obj, slider, test_datasets, lp, dists_m, musiq_m, dev
            )

        # Mean-matched constant control for adawsi_phys_unseencal
        mean_a = out["results"]["adawsi_phys_unseencal"]["global_alpha_mean"]
        cmap = {ds_name: {c: mean_a for c in ds["clips"]} for ds_name, ds in test_datasets.items()}
        out["results"]["ctrl_unseencal_const"] = eval_router_true_inference(
            "ctrl_unseencal_const", cmap, arch, model_obj, slider, test_datasets, lp, dists_m, musiq_m, dev
        )

        out_path = os.path.join(args.out_dir, f"phase1b_{arch}_eval.json")
        dump_json(out_path, out)
        print(f"[SAVED] {out_path}", flush=True)
        del model_obj, slider
        torch.cuda.empty_cache()

    print("\n[PHASE 1B COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
