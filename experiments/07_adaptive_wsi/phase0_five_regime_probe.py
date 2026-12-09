# -*- coding: utf-8 -*-
"""Phase 0: Five-Regime 1D Decoupled Ridge Scan & Degradation Probe Calibration.

Evaluates RealBasicVSR (CNN) and RealViformer (Transformer) across a 5-regime
degradation spectrum:
  1. reds_bicubic (30x9) : clean anti-aliased x4 bicubic
  2. reds_mild    (30x9) : mild 1st-order optical blur + light sensor noise
  3. mvsr4x       (15x5) : unseen real dual-camera x4 optical capture
  4. reds_real    (30x9) : heavy 2nd-order real-world degradation
  5. videolq      (50x5) : blind severe internet video (no GT)

For every clip, records:
  - Full 1D decoupled ridge metrics (alpha_head=1.0, alpha_prop in
    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]) + base (0,0), u50 (0.5,0.5),
    and 2-pass out50.
  - All candidate LR degradation/content probes (S1 RBV clean, S2 analytic,
    S3 SpyNet flow, S4 blind LR MUSIQ/NIQE).
  - Spearman correlation between each probe and per-clip Oracle alpha_prop*,
    both across the 5-regime spectrum and within individual datasets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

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
from probes import (
    extract_analytic_probes,
    extract_iqa_probes,
    extract_rbv_clean_probe,
    extract_spynet_probe,
)
from run_s11_realviformer_wsi import infer_rvf, load_realviformer
from score_reds_real import _e_warp_pair
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider
import common as C


RIDGE_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def _make_variants() -> dict[str, tuple[float, float] | str]:
    v: dict[str, tuple[float, float] | str] = {
        "base": (0.0, 0.0),
        "u50": (0.5, 0.5),
        "out50": "out50",
    }
    for ap in RIDGE_ALPHAS:
        v[f"p{int(round(ap * 100)):03d}_h100"] = (ap, 1.0)
    return v


def ensure_synthetic_regimes(reds_gt_root: str, out_root: str) -> tuple[str, str]:
    """Deterministically build reds_bicubic_c9 and reds_mild_c9 from reds_real_c9/GT."""
    bic_lq = os.path.join(out_root, "reds_bicubic_c9", "LQ")
    mild_lq = os.path.join(out_root, "reds_mild_c9", "LQ")
    clips = sorted(d for d in os.listdir(reds_gt_root) if os.path.isdir(os.path.join(reds_gt_root, d)))

    # 1. Clean anti-aliased bicubic x4
    need_bic = False
    for c in clips:
        fnames = sorted(f for f in os.listdir(os.path.join(reds_gt_root, c)) if f.endswith(".png"))
        dst_c = os.path.join(bic_lq, c)
        if not os.path.isdir(dst_c) or len([f for f in os.listdir(dst_c) if f.endswith(".png")]) != len(fnames):
            need_bic = True
            break

    if need_bic:
        print(f"[PREP] Building clean reds_bicubic_c9 ({len(clips)} clips)...", flush=True)
        for c in clips:
            src_c = os.path.join(reds_gt_root, c)
            dst_c = os.path.join(bic_lq, c)
            os.makedirs(dst_c, exist_ok=True)
            fnames = sorted(f for f in os.listdir(src_c) if f.endswith(".png"))
            for fn in fnames:
                rgb = read_rgb(os.path.join(src_c, fn))
                t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                lr = F.interpolate(t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True)
                u8 = np.clip(lr.squeeze(0).permute(1, 2, 0).numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
                cv2.imwrite(os.path.join(dst_c, fn), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))

    # 2. Mild 1st-order optical blur + subtle sensor noise (no H.264/JPEG crushing)
    need_mild = False
    for c in clips:
        fnames = sorted(f for f in os.listdir(os.path.join(reds_gt_root, c)) if f.endswith(".png"))
        dst_c = os.path.join(mild_lq, c)
        if not os.path.isdir(dst_c) or len([f for f in os.listdir(dst_c) if f.endswith(".png")]) != len(fnames):
            need_mild = True
            break

    if need_mild:
        print(f"[PREP] Building mild 1st-order optical reds_mild_c9 ({len(clips)} clips)...", flush=True)
        meta = {}
        for c in clips:
            src_c = os.path.join(reds_gt_root, c)
            dst_c = os.path.join(mild_lq, c)
            os.makedirs(dst_c, exist_ok=True)
            fnames = sorted(f for f in os.listdir(src_c) if f.endswith(".png"))
            h_int = int(hashlib.sha256(f"reds_mild_v1|{c}".encode()).hexdigest()[:16], 16)
            rng = random.Random(h_int)
            np_rng = np.random.default_rng(h_int)
            # Clip-level optical blur kernel sigma in [0.8, 1.8] and light noise [1.0, 3.5]/255
            sigma_blur = rng.uniform(0.8, 1.8)
            sigma_noise = rng.uniform(1.0, 3.5) / 255.0
            ksize = int(2 * math.ceil(3 * sigma_blur) + 1)
            meta[c] = {"sigma_blur": sigma_blur, "sigma_noise": sigma_noise * 255.0}
            for fn in fnames:
                rgb = read_rgb(os.path.join(src_c, fn)).astype(np.float32) / 255.0
                blurred = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sigma_blur, sigmaY=sigma_blur, borderType=cv2.BORDER_REFLECT_101)
                t = torch.from_numpy(blurred).permute(2, 0, 1).float().unsqueeze(0)
                lr = F.interpolate(t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True)
                lr_np = lr.squeeze(0).permute(1, 2, 0).numpy()
                noise = np_rng.normal(0.0, sigma_noise, lr_np.shape).astype(np.float32)
                u8 = np.clip((lr_np + noise) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                cv2.imwrite(os.path.join(dst_c, fn), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
        dump_json(os.path.join(out_root, "reds_mild_c9", "meta.json"), meta)

    return bic_lq, mild_lq


def load_dataset(name: str, lq_root: str, gt_root: str | None, max_frames: int | None = None) -> dict:
    clips = sorted(d for d in os.listdir(lq_root) if os.path.isdir(os.path.join(lq_root, d)))
    lqs_u8, lqs_t, gts_u8 = {}, {}, {}
    for c in clips:
        fnames = sorted(
            f for f in os.listdir(os.path.join(lq_root, c))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        )
        if not fnames:
            continue
        if max_frames is not None:
            fnames = fnames[:max_frames]
        frames = [read_rgb(os.path.join(lq_root, c, f)) for f in fnames]
        lqs_u8[c] = frames
        lqs_t[c] = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
        if gt_root is not None:
            gfnames = sorted(
                f for f in os.listdir(os.path.join(gt_root, c))
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            )[:len(fnames)]
            gts_u8[c] = [read_rgb(os.path.join(gt_root, c, f)) for f in gfnames]
    valid_clips = sorted(lqs_t.keys())
    return {
        "name": name,
        "paired": gt_root is not None,
        "clips": valid_clips,
        "lqs_u8": lqs_u8,
        "lqs_t": lqs_t,
        "gts_u8": gts_u8,
    }


@torch.no_grad()
def infer_clip(arch: str, model_obj, lq_t: torch.Tensor, dev: str, chunk: int = 9) -> list[np.ndarray]:
    """Unified inference wrapper returning list of uint8 RGB frames."""
    if arch == "rbv":
        _, _, h, w = lq_t.shape
        ph, pw = (-h) % 4, (-w) % 4
        t = lq_t.to(dev)
        if ph or pw:
            t = F.pad(t, (0, pw, 0, ph), mode="replicate")
        try:
            y = model_obj.infer_sequence(t, chunk=chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            y = model_obj.infer_sequence(t, chunk=2)
        y = y[:, :, :h * 4, :w * 4]
        return tensor_to_u8_list(y)
    elif arch == "rvf":
        t = lq_t.unsqueeze(0).to(dev)  # [1, N, 3, H, W]
        try:
            y = infer_rvf(model_obj, t)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # chunked fallback for very large VideoLQ clips
            outs = []
            n = lq_t.shape[0]
            for s in range(0, n, 2):
                ys = infer_rvf(model_obj, lq_t[s:s + 2].unsqueeze(0).to(dev))
                outs.append(ys.squeeze(0).cpu())
                torch.cuda.empty_cache()
            y = torch.cat(outs, dim=0).unsqueeze(0)
        return tensor_to_u8_list(y.squeeze(0))
    raise ValueError(arch)


def _compute_ewarp_clip(preds: list[np.ndarray]) -> float | None:
    ew = []
    for a, b in zip(preds[:-1], preds[1:]):
        e, _, _ = _e_warp_pair(a, b, 3.0)
        if e is not None:
            ew.append(e)
    return float(np.mean(ew)) if ew else None


def score_paired_dataset(
    preds_map: dict[str, list[np.ndarray]],
    gts_map: dict[str, list[np.ndarray]],
    clips: list[str],
    lp: EM.LPIPS,
    dists_m: C.DistsMetric,
    dev: str,
) -> tuple[dict, dict]:
    # Parallelize CPU Farneback E_warp
    with ThreadPoolExecutor(max_workers=8) as ex:
        ew_map = dict(ex.map(lambda c: (c, _compute_ewarp_clip(preds_map[c])), clips))

    clip_rows = {}
    for c in clips:
        pr = preds_map[c]
        gt = gts_map[c]
        h = min(pr[0].shape[0], gt[0].shape[0])
        w = min(pr[0].shape[1], gt[0].shape[1])
        pr = [p[:h, :w] for p in pr]
        gt = [g[:h, :w] for g in gt]
        pp, gg = np.stack(pr), np.stack(gt)
        pY = np.stack([EM.luma(x) for x in pr])
        gY = np.stack([EM.luma(x) for x in gt])
        psnr_y = float(EM.psnr_mean(pY, gY))
        ssim_y = float(EM.ssim_gpu(pY, gY, device=dev).mean())
        lp_val = float(lp.pair(pp, gg, bs=3).mean())
        di_val = float(dists_m.per_frame(pr, gt, bs=1).mean())
        tlp_res = ET.tlp(pr, gt, list(range(len(pr))), lp) if len(pr) >= 2 else {"value": None}
        clip_rows[c] = {
            "psnr": psnr_y,
            "ssim": ssim_y,
            "lpips": lp_val,
            "dists": di_val,
            "tlp": float(tlp_res["value"]) if tlp_res.get("value") is not None else None,
            "e_warp": ew_map[c],
        }

    agg = {}
    for m in ("psnr", "ssim", "lpips", "dists", "tlp", "e_warp"):
        vals = [clip_rows[c][m] for c in clips if clip_rows[c][m] is not None]
        agg[m] = float(np.mean(vals)) if vals else None
    return agg, clip_rows


def score_blind_dataset(
    preds_map: dict[str, list[np.ndarray]],
    clips: list[str],
    musiq_m: C.MusiqMetric,
    dev: str,
) -> tuple[dict, dict]:
    with ThreadPoolExecutor(max_workers=8) as ex:
        ew_map = dict(ex.map(lambda c: (c, _compute_ewarp_clip(preds_map[c])), clips))

    musiq_m.net.to(dev)
    clip_rows = {}
    for c in clips:
        pr = preds_map[c]
        clip_rows[c] = {
            "musiq": float(np.mean(musiq_m.per_frame(pr[:5], bs=1))),
            "e_warp": ew_map[c],
        }
    musiq_m.net.to("cpu")
    torch.cuda.empty_cache()

    agg = {
        m: float(np.mean([clip_rows[c][m] for c in clips if clip_rows[c][m] is not None]))
        for m in ("musiq", "e_warp")
    }
    return agg, clip_rows


def compute_oracle_and_correlations(arch_res: dict, probes_all: dict) -> dict:
    """Compute per-clip Oracle alpha_prop* and Spearman rho with every probe."""
    ridge_keys = [(ap, f"p{int(round(ap * 100)):03d}_h100") for ap in RIDGE_ALPHAS]

    oracle_records = []  # list of (ds, clip, alpha_opt_util, alpha_opt_lpips_floor)
    per_ds_summary = {}

    for ds, ds_data in arch_res["datasets"].items():
        paired = ds_data["paired"]
        vs = ds_data["variants"]
        clips = sorted(vs["base"]["clips"].keys())
        ds_util_alphas, ds_lp_alphas = [], []

        for c in clips:
            if paired:
                b_ps = vs["base"]["clips"][c]["psnr"]
                b_lp = vs["base"]["clips"][c]["lpips"]
                b_di = vs["base"]["clips"][c]["dists"]
                b_ew = vs["base"]["clips"][c]["e_warp"] or 1.0

                # 1. Normalized balanced multi-axis utility relative to base:
                #    +Delta_PSNR / 0.20  - Delta_LPIPS / (0.04 * b_lp) - 0.5 * Delta_Ewarp / (0.10 * b_ew)
                def _util(k):
                    r = vs[k]["clips"][c]
                    u_ps = (r["psnr"] - b_ps) / 0.25
                    u_lp = -(r["lpips"] - b_lp) / max(0.03 * b_lp, 1e-4)
                    u_di = -0.35 * (r["dists"] - b_di) / max(0.05 * b_di, 1e-4)
                    ew = r["e_warp"] if r["e_warp"] is not None else b_ew
                    u_ew = -0.35 * (ew - b_ew) / max(0.08 * b_ew, 1e-4)
                    return u_ps + u_lp + u_di + u_ew

                best_ap_util = max(ridge_keys, key=lambda pair: _util(pair[1]))[0]

                # 2. LPIPS-optimal subject to PSNR >= base - 0.05 dB (soft fidelity guard)
                feas = [pair for pair in ridge_keys if vs[pair[1]]["clips"][c]["psnr"] >= b_ps - 0.05]
                if not feas:
                    feas = [max(ridge_keys, key=lambda pair: vs[pair[1]]["clips"][c]["psnr"])]
                best_ap_lp = min(feas, key=lambda pair: vs[pair[1]]["clips"][c]["lpips"])[0]
            else:
                # Blind VideoLQ: maximize MUSIQ gain penalized by excessive E_warp jump
                b_m = vs["base"]["clips"][c]["musiq"]
                b_ew = vs["base"]["clips"][c]["e_warp"] or 1.0

                def _util_vlq(k):
                    r = vs[k]["clips"][c]
                    u_m = (r["musiq"] - b_m) / 3.0
                    ew = r["e_warp"] if r["e_warp"] is not None else b_ew
                    u_ew = -0.5 * max(0.0, (ew - b_ew) / max(0.05 * b_ew, 1e-4))
                    return u_m + u_ew

                best_ap_util = max(ridge_keys, key=lambda pair: _util_vlq(pair[1]))[0]
                best_ap_lp = max(ridge_keys, key=lambda pair: vs[pair[1]]["clips"][c]["musiq"])[0]

            ds_util_alphas.append(best_ap_util)
            ds_lp_alphas.append(best_ap_lp)
            oracle_records.append({
                "dataset": ds,
                "clip": c,
                "alpha_util": float(best_ap_util),
                "alpha_lp_guard": float(best_ap_lp),
            })

        per_ds_summary[ds] = {
            "n_clips": len(clips),
            "mean_oracle_alpha_util": float(np.mean(ds_util_alphas)),
            "median_oracle_alpha_util": float(np.median(ds_util_alphas)),
            "mean_oracle_alpha_lp_guard": float(np.mean(ds_lp_alphas)),
            "oracle_util_hist": {str(a): int(sum(1 for x in ds_util_alphas if x == a)) for a in RIDGE_ALPHAS},
        }

    # Compute Spearman rho across (a) all 5 regimes, (b) paired 4 regimes, (c) each dataset individually
    probe_names = sorted(next(iter(probes_all["reds_real"].values())).keys())

    def _corr_subset(recs, target_key):
        out = {}
        y = np.array([r[target_key] for r in recs], dtype=np.float64)
        if np.std(y) < 1e-12:
            return {}
        for pn in probe_names:
            x = np.array([probes_all[r["dataset"]][r["clip"]].get(pn, float("nan")) for r in recs], dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 6 or np.std(x[mask]) < 1e-12:
                continue
            rho, pval = stats.spearmanr(x[mask], y[mask])
            out[pn] = {"rho": float(rho), "p": float(pval), "n": int(mask.sum())}
        return dict(sorted(out.items(), key=lambda kv: abs(kv[1]["rho"]), reverse=True))

    paired_recs = [r for r in oracle_records if r["dataset"] != "videolq"]
    correlations = {
        "all_5_regimes_util": _corr_subset(oracle_records, "alpha_util"),
        "paired_4_regimes_util": _corr_subset(paired_recs, "alpha_util"),
        "paired_4_regimes_lp_guard": _corr_subset(paired_recs, "alpha_lp_guard"),
        "within_dataset_util": {
            ds: _corr_subset([r for r in oracle_records if r["dataset"] == ds], "alpha_util")
            for ds in arch_res["datasets"].keys()
        },
        "within_dataset_lp_guard": {
            ds: _corr_subset([r for r in oracle_records if r["dataset"] == ds], "alpha_lp_guard")
            for ds in arch_res["datasets"].keys()
        },
    }
    return {
        "per_dataset_oracle": per_ds_summary,
        "correlations": correlations,
        "records": oracle_records,
    }


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--archs", nargs="+", default=["rbv", "rvf"], choices=["rbv", "rvf"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--skip-niqe", action="store_true")
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase0")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    reds_gt = os.path.join(data_root, "reds_real_c9", "GT")
    reds_real_lq = os.path.join(data_root, "reds_real_c9", "LQ")
    mvsr_lq = os.path.join(data_root, "mvsr4x", "LQ4x")
    mvsr_gt = os.path.join(data_root, "mvsr4x", "GT")
    vlq_root = os.path.join(data_root, "vlq_eval")
    if not os.path.isdir(vlq_root) and os.path.isdir(os.path.join(data_root, "data", "vlq_eval")):
        vlq_root = os.path.join(data_root, "data", "vlq_eval")

    synth_root = os.path.join(args.work_root, "assets", "synth_regimes")
    bic_lq, mild_lq = ensure_synthetic_regimes(reds_gt, synth_root)

    datasets = {
        "reds_bicubic": load_dataset("reds_bicubic", bic_lq, reds_gt),
        "reds_mild": load_dataset("reds_mild", mild_lq, reds_gt),
        "mvsr4x": load_dataset("mvsr4x", mvsr_lq, mvsr_gt),
        "reds_real": load_dataset("reds_real", reds_real_lq, reds_gt),
        "videolq": load_dataset("videolq", vlq_root, None, max_frames=5),
    }
    print("[DATA] Loaded 5 regimes:", {k: len(v["clips"]) for k, v in datasets.items()}, flush=True)

    # 1. Load RBV base once to extract S1 (image_cleaning) + S2 (analytic) + S3 (SpyNet) + S4 (IQA)
    probes_path = os.path.join(args.out_dir, "probes_5regimes.json")
    if os.path.isfile(probes_path):
        print(f"[PROBES] Loading cached {probes_path}", flush=True)
        probes_all = json.load(open(probes_path, encoding="utf-8"))
    else:
        print("[PROBES] Extracting S1 (RBV clean), S2 (analytic), S3 (SpyNet), S4 (LR IQA)...", flush=True)
        t0 = time.time()
        rbv_base_path = os.path.join(ckpt_root, "RealBasicVSR_x4.pth")
        rbv_model = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base_path)
        rbv_model.net.eval()

        musiq_m = C.MusiqMetric(device=dev)
        niqe_m = None
        if not args.skip_niqe:
            try:
                import pyiqa
                niqe_m = pyiqa.create_metric("niqe", device=dev)
            except Exception as e:
                print(f"[WARN] NIQE unavailable: {e}", flush=True)

        probes_all = {}
        for ds_name, ds in datasets.items():
            probes_all[ds_name] = {}
            for c in ds["clips"]:
                t_lq = ds["lqs_t"][c].to(dev)
                p = {}
                p.update(extract_analytic_probes(t_lq))
                p.update(extract_rbv_clean_probe(rbv_model.net, t_lq))
                p.update(extract_spynet_probe(rbv_model.net.basicvsr.spynet, t_lq))
                p.update(extract_iqa_probes(ds["lqs_u8"][c], musiq_metric=musiq_m, niqe_metric=niqe_m, max_frames=5))
                probes_all[ds_name][c] = p
                del t_lq
            torch.cuda.empty_cache()
            # Print compact per-regime summary of key probes
            keys_show = ["clean_l1", "noise_mad", "blockiness_8", "sharp_ratio", "hf_ratio", "lr_musiq", "lr_niqe", "flow_mag"]
            summ = {
                k: round(float(np.nanmean([probes_all[ds_name][c].get(k, float("nan")) for c in ds["clips"]])), 4)
                for k in keys_show
            }
            print(f"  [PROBE {ds_name:12s}] {summ}", flush=True)

        dump_json(probes_path, probes_all)
        del rbv_model, musiq_m, niqe_m
        torch.cuda.empty_cache()
        print(f"[PROBES] Done in {time.time() - t0:.1f}s -> {probes_path}", flush=True)

    # 2. Evaluate full 1D decoupled ridge across all 5 regimes for each architecture
    variants = _make_variants()
    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)
    musiq_m = C.MusiqMetric(device=dev)
    musiq_m.net.to("cpu")

    for arch in args.archs:
        out_path = os.path.join(args.out_dir, f"phase0_{arch}_5regimes.json")
        t_arch = time.time()
        print(f"\n================ ARCHITECTURE: {arch.upper()} ================", flush=True)

        if arch == "rbv":
            rbv_base_path = os.path.join(ckpt_root, "RealBasicVSR_x4.pth")
            b1_ckpt_path = os.path.join(ckpt_root, "B1_uniform_last.pth")
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base_path)
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            load_ckpt(b1_ckpt_path, model_obj)
            sd_ft = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            slider = DecoupledWeightSlider(model_obj.net, sd_base, sd_ft, arch="rbv", device=dev)
        else:
            rvf_repo = os.path.join(args.work_root, "assets", "RealViformer")
            rvf_base = os.path.join(ckpt_root, "realviformer_weights.pth")
            rvf_ft = os.path.join(ckpt_root, "realviformer_ft_step1500.pth")
            model_obj = load_realviformer(rvf_repo, rvf_base, dev)
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.state_dict().items()}
            ck_ft = torch.load(rvf_ft, map_location="cpu", weights_only=False)
            sd_ft = {k: v.clone() for k, v in sd_base.items()}
            for k, v in ck_ft["trainable_params"].items():
                sd_ft[k] = v.clone()
            slider = DecoupledWeightSlider(model_obj, sd_base, sd_ft, arch="rvf", device=dev)

        sw_ms = slider.benchmark_switch_ms(200)
        cache_mb = slider.cache_memory_mb()
        print(f"[{arch.upper()}] DecoupledWeightSlider switch={sw_ms:.4f} ms, cache={cache_mb:.2f} MB", flush=True)

        # Resume support if partial exists
        if os.path.isfile(out_path):
            arch_res = json.load(open(out_path, encoding="utf-8"))
        else:
            arch_res = {
                "arch": arch,
                "gpu": torch.cuda.get_device_name(0),
                "slider_switch_ms": sw_ms,
                "slider_cache_mb": cache_mb,
                "datasets": {},
            }

        for ds_name, ds in datasets.items():
            if ds_name in arch_res["datasets"] and len(arch_res["datasets"][ds_name]["variants"]) == len(variants):
                print(f"[{arch.upper()} | {ds_name}] Already complete, skipping.", flush=True)
                continue

            print(f"\n--- [{arch.upper()} | {ds_name} ({len(ds['clips'])} clips)] ---", flush=True)
            ds_out = {"paired": ds["paired"], "n_clips": len(ds["clips"]), "variants": {}}

            # Run base (0,0) and ft (1,1) first so we can form 2-pass out50 without re-running
            def _run_pair(ap, ah):
                slider.set_alphas(ap, ah)
                pmap = {}
                for c in ds["clips"]:
                    pmap[c] = infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9)
                torch.cuda.empty_cache()
                return pmap

            preds_base = _run_pair(0.0, 0.0)
            preds_ft = _run_pair(1.0, 1.0)

            for vname, spec in variants.items():
                if spec == (0.0, 0.0):
                    pmap = preds_base
                elif spec == (1.0, 1.0):
                    pmap = preds_ft
                elif spec == "out50":
                    pmap = {
                        c: [
                            np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
                            for a, b in zip(preds_base[c], preds_ft[c])
                        ]
                        for c in ds["clips"]
                    }
                else:
                    pmap = _run_pair(spec[0], spec[1])

                if ds["paired"]:
                    agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                    print(
                        f"  {vname:10s} PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} "
                        f"LPIPS={agg['lpips']:.4f} DISTS={agg['dists']:.4f} "
                        f"tLP={agg['tlp']:.4f} E_warp={agg['e_warp']:.3f}",
                        flush=True,
                    )
                else:
                    agg, crows = score_blind_dataset(pmap, ds["clips"], musiq_m, dev)
                    print(
                        f"  {vname:10s} MUSIQ={agg['musiq']:.3f} HR_Ewarp={agg['e_warp']:.3f}",
                        flush=True,
                    )
                ds_out["variants"][vname] = {"mean": agg, "clips": crows}

            arch_res["datasets"][ds_name] = ds_out
            dump_json(out_path, arch_res)

        # Compute Oracle and probe correlations
        oracle_info = compute_oracle_and_correlations(arch_res, probes_all)
        arch_res["oracle_and_correlations"] = oracle_info
        arch_res["elapsed_sec"] = time.time() - t_arch
        dump_json(out_path, arch_res)

        print(f"\n[{arch.upper()} ORACLE SUMMARY]", flush=True)
        for ds_name, info in oracle_info["per_dataset_oracle"].items():
            print(
                f"  {ds_name:12s}: mean_a_util={info['mean_oracle_alpha_util']:.3f} "
                f"med_a_util={info['median_oracle_alpha_util']:.3f} "
                f"mean_a_lp={info['mean_oracle_alpha_lp_guard']:.3f}",
                flush=True,
            )
        print(f"[{arch.upper()} TOP PROBE CORRELATIONS (All 5 Regimes, Utility Oracle)]", flush=True)
        for pn, st in list(oracle_info["correlations"]["all_5_regimes_util"].items())[:10]:
            print(f"  {pn:20s}: rho={st['rho']:+.4f} (p={st['p']:.2e})", flush=True)
        print(f"[{arch.upper()} TOP PROBE CORRELATIONS (Paired 4 Regimes, LPIPS-Guard Oracle)]", flush=True)
        for pn, st in list(oracle_info["correlations"]["paired_4_regimes_lp_guard"].items())[:8]:
            print(f"  {pn:20s}: rho={st['rho']:+.4f} (p={st['p']:.2e})", flush=True)
        print(f"[{arch.upper()} TOP PROBE CORRELATIONS (Within MVSR4x, LPIPS-Guard Oracle)]", flush=True)
        for pn, st in list(oracle_info["correlations"]["within_dataset_lp_guard"].get("mvsr4x", {}).items())[:6]:
            print(f"  {pn:20s}: rho={st['rho']:+.4f} (p={st['p']:.2e})", flush=True)

        del model_obj, slider
        torch.cuda.empty_cache()

    print("\n[PHASE 0 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
