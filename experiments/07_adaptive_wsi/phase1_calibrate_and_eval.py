# -*- coding: utf-8 -*-
"""Phase 1: Zero-Leakage Calibration (REDS-train only) & True 1-Pass Evaluation
of Input-Adaptive Decoupled WSI across 5 Unseen Test Regimes (RBV + RVF).

Strict zero-leakage protocol:
  - Calibration/training uses ONLY the 20 REDS-train clips (`train_sample_sharp`)
    under 6 synthetic degradation regimes spanning the full 2D compression x
    optical-blur space:
      1. tr_bicubic   : clean anti-aliased x4 bicubic
      2. tr_opt_mild  : mild 1st-order optical blur (sigma 0.8-1.8) + light noise
      3. tr_opt_heavy : strong uncompressed 1st-order optical PSF blur (sigma 2.2-4.2)
      4. tr_v0        : light 2nd-order compressed (train_lr/v0)
      5. tr_v1        : medium 2nd-order compressed (train_lr/v1)
      6. tr_v2        : heavy 2nd-order compressed (train_lr/v2)
  - ZERO test clips (reds_bicubic, reds_mild, mvsr4x, reds_real, videolq) are
    ever touched during calibration or hyperparameter selection.
  - All candidate routers use STRICTLY resolution-invariant, motion-free
    degradation features (no resolution_area, no flow_mag cheats).
  - Final evaluation runs TRUE 1-pass inference with DecoupledWeightSlider on
    every clip across all 5 unseen test regimes, paired with honest controls:
    fixed baselines, 2-pass out50, Global Mean-Matched Constant, and Shuffled-alpha.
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
import torch.nn as nn
import torch.nn.functional as F
from scipy import optimize, stats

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
from phase0_five_regime_probe import (
    ensure_synthetic_regimes,
    infer_clip,
    load_dataset,
    score_blind_dataset,
    score_paired_dataset,
)
from probes import extract_analytic_probes, extract_rbv_clean_probe
from run_s11_realviformer_wsi import load_realviformer
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider
import common as C


CAL_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
CAL_FRAMES = list(range(20, 29))  # 9 contiguous frames matching test window

# Strictly resolution-invariant, motion-free dimensionless analytic probes
ANALYTIC_FEATS = [
    "blockiness_8",
    "blockiness_4",
    "sharp_ratio",
    "hf_ratio",
    "mf_ratio",
    "spec_centroid",
    "noise_mad",
    "chroma_mad",
    "nsr",
    "flat_frac",
]

CLEAN_FEATS = [
    "clean_l1",
    "clean_l2",
    "clean_p90",
    "clean_p99",
    "clean_sharp_ratio",
    "clean_rel_grad",
]


def ensure_train_calibration_regimes(
    train_gt_root: str,
    train_lr_root: str,
    cal_root: str,
) -> dict[str, tuple[str, str]]:
    """Prepare 6 synthetic regimes on the 20 REDS-train clips (frames 20..28)."""
    clips = sorted(d for d in os.listdir(train_gt_root) if os.path.isdir(os.path.join(train_gt_root, d)))
    fnames = [f"{i:08d}.png" for i in CAL_FRAMES]

    gt_sub = os.path.join(cal_root, "GT")
    for c in clips:
        os.makedirs(os.path.join(gt_sub, c), exist_ok=True)
        for fn in fnames:
            dst = os.path.join(gt_sub, c, fn)
            if not os.path.exists(dst):
                os.symlink(os.path.join(train_gt_root, c, fn), dst)

    regimes: dict[str, tuple[str, str]] = {}

    # 1. Existing compressed tiers v0, v1, v2 (symlink frames 20..28)
    for tier in ("v0", "v1", "v2"):
        lq_sub = os.path.join(cal_root, f"tr_{tier}")
        for c in clips:
            os.makedirs(os.path.join(lq_sub, c), exist_ok=True)
            for fn in fnames:
                dst = os.path.join(lq_sub, c, fn)
                if not os.path.exists(dst):
                    os.symlink(os.path.join(train_lr_root, tier, c, fn), dst)
        regimes[f"tr_{tier}"] = (lq_sub, gt_sub)

    # 2. Clean bicubic, mild optical blur, heavy uncompressed optical PSF blur
    synth_specs = {
        "tr_bicubic": None,
        "tr_opt_mild": (0.8, 1.8, 1.0, 3.0),     # blur sigma [0.8, 1.8], noise [1, 3]/255
        "tr_opt_heavy": (2.2, 4.2, 0.3, 1.5),    # heavy pure optical PSF blur, minimal noise (dual-cam style)
    }
    for rname, spec in synth_specs.items():
        lq_sub = os.path.join(cal_root, rname)
        need = any(
            not os.path.isfile(os.path.join(lq_sub, c, fnames[-1]))
            for c in clips
        )
        if need:
            print(f"[CAL PREP] Building {rname} ({len(clips)} clips x 9 frames)...", flush=True)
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
                    rgb = read_rgb(os.path.join(train_gt_root, c, fn)).astype(np.float32) / 255.0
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

    return regimes


def compute_train_oracle_targets(cal_metrics: dict, alpha_cap: float = 0.55) -> list[dict]:
    """Compute per-(regime, clip) optimal alpha_prop* on REDS-train under multi-axis utility.

    Utility rewards PSNR preservation, AlexNet LPIPS improvement, DISTS improvement,
    and temporal stability (tLP + E_warp) relative to base (0, 0).
    """
    records = []
    for rname, rdata in cal_metrics.items():
        vs = rdata["variants"]
        clips = sorted(vs["base"]["clips"].keys())
        for c in clips:
            b = vs["base"]["clips"][c]
            best_a, best_u = 0.0, -1e9
            utils_by_a = {}
            for ap in CAL_ALPHAS:
                k = f"p{int(round(ap * 100)):03d}_h100"
                r = vs[k]["clips"][c]
                # Balanced multi-axis utility (normalized to ~O(1) per axis)
                u_ps = (r["psnr"] - b["psnr"]) / 0.15
                u_lp = -(r["lpips"] - b["lpips"]) / max(0.025 * b["lpips"], 1e-4)
                u_di = -0.35 * (r["dists"] - b["dists"]) / max(0.05 * b["dists"], 1e-4)
                u_tl = -0.45 * ((r["tlp"] or b["tlp"]) - b["tlp"]) / max(0.10 * b["tlp"], 1e-4)
                u_ew = -0.35 * ((r["e_warp"] or b["e_warp"]) - b["e_warp"]) / max(0.08 * b["e_warp"], 1e-4)
                # Penalize PSNR drop below base more strongly (asymmetric fidelity guard)
                if r["psnr"] < b["psnr"]:
                    u_ps *= 1.5
                u = float(u_ps + u_lp + u_di + u_tl + u_ew)
                utils_by_a[str(ap)] = u
                if u > best_u:
                    best_u = u
                    best_a = ap
            # Soft-argmax (temperature-smoothed) target to reduce grid quantization noise
            vals = np.array([utils_by_a[str(ap)] for ap in CAL_ALPHAS], dtype=np.float64)
            w = np.exp(np.clip((vals - vals.max()) / 0.6, -30, 0))
            w /= w.sum()
            soft_a = float(np.clip(np.sum(w * np.array(CAL_ALPHAS)), 0.0, alpha_cap))
            records.append({
                "regime": rname,
                "clip": c,
                "alpha_hard": float(min(best_a, alpha_cap)),
                "alpha_soft": soft_a,
                "utils": utils_by_a,
            })
    return records


# --------------------------------------------------------- Router Implementations

class PhysRouter:
    """2-probe analytic physics law calibrated strictly on REDS-train.

    alpha_prop = clip( a_opt * sigmoid((sharp_ratio - q0) / tq)
                     + a_comp * (1 - exp(-max(0, blockiness_8 - b0) / tc)), 0, a_max )
    """

    def __init__(self, params: list[float], a_max: float = 0.55):
        self.params = [float(x) for x in params]
        self.a_max = float(a_max)

    def predict_one(self, p: dict[str, float]) -> float:
        a_opt, q0, tq, a_comp, b0, tc = self.params
        opt = a_opt / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - q0) / max(tq, 1e-3), -30, 30)))
        comp = max(0.0, p["blockiness_8"] - b0)
        boost = a_comp * (1.0 - math.exp(-comp / max(tc, 1e-4)))
        return float(np.clip(opt + boost, 0.0, self.a_max))

    @classmethod
    def fit(cls, probes_list: list[dict[str, float]], targets: np.ndarray, a_max: float = 0.55) -> "PhysRouter":
        def loss(x):
            r = cls(x, a_max=a_max)
            preds = np.array([r.predict_one(p) for p in probes_list], dtype=np.float64)
            return float(np.mean((preds - targets) ** 2))

        bounds = [
            (0.05, 0.40),   # a_opt
            (1.10, 1.90),   # q0 (optical sharpness threshold)
            (0.05, 0.40),   # tq (transition smoothness)
            (0.10, 0.60),   # a_comp (compression boost)
            (1.00, 1.05),   # b0 (blockiness baseline)
            (0.01, 0.25),   # tc (compression saturation scale)
        ]
        best_res = None
        for seed_x in (
            [0.25, 1.45, 0.15, 0.35, 1.015, 0.06],
            [0.20, 1.35, 0.12, 0.40, 1.010, 0.04],
            [0.30, 1.55, 0.20, 0.30, 1.020, 0.10],
        ):
            res = optimize.minimize(loss, seed_x, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        return cls(best_res.x, a_max=a_max)

    def to_dict(self) -> dict:
        names = ["a_opt", "q0", "tq", "a_comp", "b0", "tc"]
        return {"type": "PhysRouter", "a_max": self.a_max, "params": dict(zip(names, self.params))}


class CleanOnlyRouter:
    """Naive monotonic router using ONLY RealBasicVSR's clean_l1 (negative control)."""

    def __init__(self, params: list[float], a_max: float = 0.55):
        self.params = [float(x) for x in params]
        self.a_max = float(a_max)

    def predict_one(self, p: dict[str, float]) -> float:
        w, b = self.params
        return float(np.clip(self.a_max / (1.0 + math.exp(-np.clip(w * p["clean_l1"] + b, -30, 30))), 0.0, self.a_max))

    @classmethod
    def fit(cls, probes_list: list[dict[str, float]], targets: np.ndarray, a_max: float = 0.55) -> "CleanOnlyRouter":
        def loss(x):
            r = cls(x, a_max=a_max)
            preds = np.array([r.predict_one(p) for p in probes_list], dtype=np.float64)
            return float(np.mean((preds - targets) ** 2))

        res = optimize.minimize(loss, [200.0, -3.0], method="L-BFGS-B", bounds=[(0.0, 1000.0), (-20.0, 10.0)])
        return cls(res.x, a_max=a_max)

    def to_dict(self) -> dict:
        return {"type": "CleanOnlyRouter", "a_max": self.a_max, "params": {"w": self.params[0], "b": self.params[1]}}


def _featurize(probes_list: list[dict[str, float]], feat_names: list[str]) -> np.ndarray:
    rows = []
    for p in probes_list:
        row = []
        for fn in feat_names:
            v = float(p[fn])
            if fn in ("hf_ratio", "mf_ratio", "noise_mad", "chroma_mad", "clean_l1", "clean_l2", "clean_p90", "clean_p99"):
                v = math.log(max(v, 1e-6))
            elif fn in ("blockiness_8", "blockiness_4"):
                v = math.log(max(v, 0.5))
            row.append(v)
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


class RidgeRouter:
    """L2-regularized linear router with clip-grouped CV lambda selection on REDS-train."""

    def __init__(self, feat_names: list[str], mean: np.ndarray, std: np.ndarray, coef: np.ndarray, intercept: float, lam: float, a_max: float = 0.55):
        self.feat_names = list(feat_names)
        self.mean = mean
        self.std = std
        self.coef = coef
        self.intercept = float(intercept)
        self.lam = float(lam)
        self.a_max = float(a_max)

    def predict_one(self, p: dict[str, float]) -> float:
        x = (_featurize([p], self.feat_names)[0] - self.mean) / self.std
        return float(np.clip(float(x @ self.coef + self.intercept), 0.0, self.a_max))

    @classmethod
    def fit(cls, probes_list: list[dict[str, float]], targets: np.ndarray, clip_ids: list[str], feat_names: list[str], a_max: float = 0.55) -> "RidgeRouter":
        X = _featurize(probes_list, feat_names)
        y = np.asarray(targets, dtype=np.float64)
        uniq_clips = sorted(set(clip_ids))
        folds = [uniq_clips[i::5] for i in range(5)]

        best_lam, best_mse = 10.0, 1e9
        for lam in (0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0):
            mses = []
            for f_clips in folds:
                val_mask = np.array([c in f_clips for c in clip_ids])
                tr_mask = ~val_mask
                mu = X[tr_mask].mean(axis=0)
                sd = X[tr_mask].std(axis=0) + 1e-6
                Xtr = (X[tr_mask] - mu) / sd
                Xva = (X[val_mask] - mu) / sd
                ytr = y[tr_mask]
                y_mu = ytr.mean()
                A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
                w = np.linalg.solve(A, Xtr.T @ (ytr - y_mu))
                pred = np.clip(Xva @ w + y_mu, 0.0, a_max)
                mses.append(float(np.mean((pred - y[val_mask]) ** 2)))
            if np.mean(mses) < best_mse:
                best_mse = float(np.mean(mses))
                best_lam = lam

        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xs = (X - mu) / sd
        y_mu = y.mean()
        w = np.linalg.solve(Xs.T @ Xs + best_lam * np.eye(Xs.shape[1]), Xs.T @ (y - y_mu))
        return cls(feat_names, mu, sd, w, y_mu, best_lam, a_max=a_max)

    def to_dict(self) -> dict:
        return {
            "type": "RidgeRouter",
            "lam": self.lam,
            "a_max": self.a_max,
            "intercept": self.intercept,
            "weights": {fn: float(c) for fn, c in zip(self.feat_names, self.coef)},
        }


class MLPRouter:
    """5-fold clip-grouped ensemble of tiny 2-layer MLPs trained strictly on REDS-train."""

    def __init__(self, feat_names: list[str], mean: np.ndarray, std: np.ndarray, nets: list[nn.Module], a_max: float = 0.55):
        self.feat_names = list(feat_names)
        self.mean = mean
        self.std = std
        self.nets = nets
        self.a_max = float(a_max)

    @torch.no_grad()
    def predict_one(self, p: dict[str, float]) -> float:
        x = (_featurize([p], self.feat_names)[0] - self.mean) / self.std
        xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
        preds = [float(torch.sigmoid(m(xt)).item()) * self.a_max for m in self.nets]
        return float(np.clip(np.mean(preds), 0.0, self.a_max))

    @classmethod
    def fit(cls, probes_list: list[dict[str, float]], targets: np.ndarray, clip_ids: list[str], feat_names: list[str], a_max: float = 0.55) -> "MLPRouter":
        torch.manual_seed(20261206)
        X = _featurize(probes_list, feat_names)
        y = np.asarray(targets, dtype=np.float32)
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xs = ((X - mu) / sd).astype(np.float32)
        uniq_clips = sorted(set(clip_ids))
        folds = [uniq_clips[i::5] for i in range(5)]

        nets = []
        for fi, f_clips in enumerate(folds):
            torch.manual_seed(20261206 + fi)
            tr_mask = np.array([c not in f_clips for c in clip_ids])
            Xtr = torch.from_numpy(Xs[tr_mask])
            ytr = torch.from_numpy(y[tr_mask]).unsqueeze(1)
            net = nn.Sequential(
                nn.Linear(Xs.shape[1], 24),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(24, 12),
                nn.SiLU(),
                nn.Linear(12, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=2e-2)
            net.train()
            for _ in range(350):
                opt.zero_grad()
                pred = torch.sigmoid(net(Xtr)) * a_max
                loss = F.smooth_l1_loss(pred, ytr, beta=0.05)
                loss.backward()
                opt.step()
            net.eval()
            nets.append(net)
        return cls(feat_names, mu, sd, nets, a_max=a_max)

    def to_dict(self) -> dict:
        return {"type": "MLPRouter", "n_ensemble": len(self.nets), "a_max": self.a_max, "feats": self.feat_names}


# --------------------------------------------------------- Unified Evaluation

def eval_router_true_inference(
    router_name: str,
    alpha_by_ds_clip: dict[str, dict[str, float]],
    arch: str,
    model_obj,
    slider: DecoupledWeightSlider,
    test_datasets: dict,
    lp: EM.LPIPS,
    dists_m: C.DistsMetric,
    musiq_m: C.MusiqMetric,
    dev: str,
) -> dict:
    """Run TRUE single-pass inference with in-place GPU DecoupledWeightSlider per clip."""
    res = {"router": router_name, "datasets": {}}
    all_alphas = []
    for ds_name, ds in test_datasets.items():
        pmap = {}
        ds_alphas = []
        for c in ds["clips"]:
            ap = float(alpha_by_ds_clip[ds_name][c])
            ds_alphas.append(ap)
            all_alphas.append(ap)
            slider.set_alphas(ap, 1.0)
            pmap[c] = infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9)
        torch.cuda.empty_cache()

        if ds["paired"]:
            agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
            print(
                f"  [{router_name:14s} | {ds_name:12s}] a={np.mean(ds_alphas):.3f}±{np.std(ds_alphas):.3f} | "
                f"PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} LPIPS={agg['lpips']:.4f} "
                f"DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                flush=True,
            )
        else:
            agg, crows = score_blind_dataset(pmap, ds["clips"], musiq_m, dev)
            print(
                f"  [{router_name:14s} | {ds_name:12s}] a={np.mean(ds_alphas):.3f}±{np.std(ds_alphas):.3f} | "
                f"MUSIQ={agg['musiq']:.3f} HR_Ew={agg['e_warp']:.3f}",
                flush=True,
            )

        res["datasets"][ds_name] = {
            "paired": ds["paired"],
            "alpha_mean": float(np.mean(ds_alphas)),
            "alpha_std": float(np.std(ds_alphas)),
            "alphas": {c: float(alpha_by_ds_clip[ds_name][c]) for c in ds["clips"]},
            "mean": agg,
            "clips": crows,
        }
    res["global_alpha_mean"] = float(np.mean(all_alphas))
    return res


def benchmark_end_to_end_latency(
    arch: str,
    model_obj,
    slider: DecoupledWeightSlider,
    sample_lq: torch.Tensor,
    router: PhysRouter,
    dev: str,
    reps: int = 15,
) -> dict:
    """Measure exact per-clip and per-frame latency: probe + weight switch + 1-pass forward."""
    x = sample_lq.to(dev)
    n_frames = x.shape[0]
    # warmup
    for _ in range(3):
        p = extract_analytic_probes(x)
        ap = router.predict_one(p)
        slider.set_alphas(ap, 1.0)
        _ = infer_clip(arch, model_obj, sample_lq, dev, chunk=9)
    torch.cuda.synchronize()

    t_probe, t_switch, t_fwd = [], [], []
    for i in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = extract_analytic_probes(x)
        ap = router.predict_one(p)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        slider.set_alphas(ap + 1e-4 * (i % 2), 1.0)  # force non-cached switch
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        _ = infer_clip(arch, model_obj, sample_lq, dev, chunk=9)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        t_probe.append((t1 - t0) * 1000.0)
        t_switch.append((t2 - t1) * 1000.0)
        t_fwd.append((t3 - t2) * 1000.0)

    probe_ms = float(np.median(t_probe))
    switch_ms = float(np.median(t_switch))
    fwd_ms = float(np.median(t_fwd))
    tot_clip_ms = probe_ms + switch_ms + fwd_ms
    return {
        "n_frames": n_frames,
        "resolution_lr": list(sample_lq.shape[2:]),
        "probe_clip_ms": probe_ms,
        "switch_clip_ms": switch_ms,
        "forward_clip_ms": fwd_ms,
        "total_clip_ms": tot_clip_ms,
        "overhead_pct": float(100.0 * (probe_ms + switch_ms) / max(fwd_ms, 1e-6)),
        "ms_per_frame": float(tot_clip_ms / n_frames),
        "fps": float(1000.0 * n_frames / tot_clip_ms),
    }


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--archs", nargs="+", default=["rbv", "rvf"], choices=["rbv", "rvf"])
    ap.add_argument("--phase0-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--alpha-cap", type=float, default=0.55)
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase1")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    train_gt = os.path.join(data_root, "train_sample_sharp")
    train_lr = os.path.join(data_root, "train_lr")
    cal_root = os.path.join(args.work_root, "assets", "cal_train_regimes")

    # 1. Prepare zero-leakage REDS-train 6-regime calibration data
    cal_specs = ensure_train_calibration_regimes(train_gt, train_lr, cal_root)
    cal_datasets = {rname: load_dataset(rname, lq_d, gt_d) for rname, (lq_d, gt_d) in cal_specs.items()}
    print("[CAL DATA] Loaded 6 REDS-train regimes:", {k: len(v["clips"]) for k, v in cal_datasets.items()}, flush=True)

    # Load test 5-regime datasets & Phase 0 probes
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

    # 2. Extract probes on REDS-train calibration set (cached)
    cal_probes_path = os.path.join(args.out_dir, "cal_train_probes.json")
    if os.path.isfile(cal_probes_path):
        cal_probes = json.load(open(cal_probes_path, encoding="utf-8"))
    else:
        print("[CAL PROBES] Extracting analytic + RBV-clean probes on 120 REDS-train clips...", flush=True)
        rbv_tmp = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
        rbv_tmp.net.eval()
        cal_probes = {}
        for rname, ds in cal_datasets.items():
            cal_probes[rname] = {}
            for c in ds["clips"]:
                t_lq = ds["lqs_t"][c].to(dev)
                p = {}
                p.update(extract_analytic_probes(t_lq))
                p.update(extract_rbv_clean_probe(rbv_tmp.net, t_lq))
                cal_probes[rname][c] = p
                del t_lq
            torch.cuda.empty_cache()
            print(
                f"  [CAL {rname:12s}] block8={np.mean([cal_probes[rname][c]['blockiness_8'] for c in ds['clips']]):.4f} "
                f"sharp={np.mean([cal_probes[rname][c]['sharp_ratio'] for c in ds['clips']]):.3f} "
                f"hf={np.mean([cal_probes[rname][c]['hf_ratio'] for c in ds['clips']]):.4f} "
                f"clean_l1={np.mean([cal_probes[rname][c]['clean_l1'] for c in ds['clips']]):.4f}",
                flush=True,
            )
        dump_json(cal_probes_path, cal_probes)
        del rbv_tmp
        torch.cuda.empty_cache()

    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)
    musiq_m = C.MusiqMetric(device=dev)
    musiq_m.net.to("cpu")

    for arch in args.archs:
        print(f"\n==================== PHASE 1: {arch.upper()} ====================", flush=True)
        if arch == "rbv":
            rbv_base = os.path.join(ckpt_root, "RealBasicVSR_x4.pth")
            b1_ckpt = os.path.join(ckpt_root, "B1_uniform_last.pth")
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base)
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            load_ckpt(b1_ckpt, model_obj)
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

        # 3. Run 1D ridge on the 120 REDS-train calibration clips (cached)
        cal_metrics_path = os.path.join(args.out_dir, f"cal_train_metrics_{arch}.json")
        if os.path.isfile(cal_metrics_path):
            cal_metrics = json.load(open(cal_metrics_path, encoding="utf-8"))
        else:
            cal_metrics = {}
            for rname, ds in cal_datasets.items():
                print(f"[CAL SCAN {arch.upper()} | {rname}]", flush=True)
                cal_metrics[rname] = {"variants": {}}
                for vname, (ap, ah) in [("base", (0.0, 0.0))] + [(f"p{int(round(a*100)):03d}_h100", (a, 1.0)) for a in CAL_ALPHAS]:
                    slider.set_alphas(ap, ah)
                    pmap = {c: infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9) for c in ds["clips"]}
                    torch.cuda.empty_cache()
                    agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                    cal_metrics[rname]["variants"][vname] = {"mean": agg, "clips": crows}
                    print(f"  {vname:10s} PSNR={agg['psnr']:.3f} LPIPS={agg['lpips']:.4f} DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}", flush=True)
            dump_json(cal_metrics_path, cal_metrics)

        # 4. Fit routers STRICTLY on REDS-train (zero test leakage!)
        oracle_recs = compute_train_oracle_targets(cal_metrics, alpha_cap=args.alpha_cap)
        for rname in cal_datasets.keys():
            sub = [r for r in oracle_recs if r["regime"] == rname]
            print(
                f"[TRAIN ORACLE {arch.upper()} | {rname:12s}] "
                f"mean_hard={np.mean([r['alpha_hard'] for r in sub]):.3f} "
                f"mean_soft={np.mean([r['alpha_soft'] for r in sub]):.3f}",
                flush=True,
            )

        tr_probes = [cal_probes[r["regime"]][r["clip"]] for r in oracle_recs]
        tr_targets = np.array([r["alpha_soft"] for r in oracle_recs], dtype=np.float64)
        tr_clips = [r["clip"] for r in oracle_recs]

        r_phys = PhysRouter.fit(tr_probes, tr_targets, a_max=args.alpha_cap)
        r_ridge = RidgeRouter.fit(tr_probes, tr_targets, tr_clips, ANALYTIC_FEATS, a_max=args.alpha_cap)
        r_mlp = MLPRouter.fit(tr_probes, tr_targets, tr_clips, ANALYTIC_FEATS, a_max=args.alpha_cap)
        r_clean_only = CleanOnlyRouter.fit(tr_probes, tr_targets, a_max=args.alpha_cap)

        routers = {
            "adawsi_phys": r_phys,
            "adawsi_ridge": r_ridge,
            "adawsi_mlp": r_mlp,
            "ctrl_clean_only": r_clean_only,
        }
        if arch == "rbv":
            r_clean_plus = RidgeRouter.fit(tr_probes, tr_targets, tr_clips, ANALYTIC_FEATS + CLEAN_FEATS, a_max=args.alpha_cap)
            routers["adawsi_clean_plus"] = r_clean_plus

        print(f"\n[{arch.upper()} FITTED ROUTER PARAMS (REDS-train only)]", flush=True)
        for rn, r in routers.items():
            print(f"  {rn:18s}: {r.to_dict()}", flush=True)

        # 5. Predict per-clip alpha on the 5 UNSEEN test regimes & run TRUE 1-pass inference
        eval_results = {
            "arch": arch,
            "gpu": torch.cuda.get_device_name(0),
            "alpha_cap": args.alpha_cap,
            "train_oracle_summary": {
                rname: {
                    "mean_hard": float(np.mean([r["alpha_hard"] for r in oracle_recs if r["regime"] == rname])),
                    "mean_soft": float(np.mean([r["alpha_soft"] for r in oracle_recs if r["regime"] == rname])),
                }
                for rname in cal_datasets.keys()
            },
            "router_specs": {rn: r.to_dict() for rn, r in routers.items()},
            "results": {},
        }

        for rn, router in routers.items():
            alpha_map = {
                ds_name: {c: router.predict_one(test_probes[ds_name][c]) for c in ds["clips"]}
                for ds_name, ds in test_datasets.items()
            }
            eval_results["results"][rn] = eval_router_true_inference(
                rn, alpha_map, arch, model_obj, slider, test_datasets, lp, dists_m, musiq_m, dev
            )

        # 6. Honest-Attribution Controls for the primary router (adawsi_phys):
        #    (a) Global Mean-Matched Constant control
        phys_mean_a = eval_results["results"]["adawsi_phys"]["global_alpha_mean"]
        const_map = {
            ds_name: {c: phys_mean_a for c in ds["clips"]}
            for ds_name, ds in test_datasets.items()
        }
        eval_results["results"]["ctrl_const_mean"] = eval_router_true_inference(
            "ctrl_const_mean", const_map, arch, model_obj, slider, test_datasets, lp, dists_m, musiq_m, dev
        )

        #    (b) Shuffled-alpha control (deterministic seed, global permutation of adawsi_phys alphas)
        all_keys = [(ds_name, c) for ds_name, ds in test_datasets.items() for c in ds["clips"]]
        phys_vals = [eval_results["results"]["adawsi_phys"]["datasets"][ds_name]["alphas"][c] for ds_name, c in all_keys]
        rng_shuf = random.Random(20261206)
        shuf_vals = list(phys_vals)
        rng_shuf.shuffle(shuf_vals)
        shuf_map: dict[str, dict[str, float]] = {ds_name: {} for ds_name in test_datasets}
        for (ds_name, c), val in zip(all_keys, shuf_vals):
            shuf_map[ds_name][c] = val
        eval_results["results"]["ctrl_shuffled"] = eval_router_true_inference(
            "ctrl_shuffled", shuf_map, arch, model_obj, slider, test_datasets, lp, dists_m, musiq_m, dev
        )

        # 7. End-to-end 720p latency benchmark (probe + weight switch + 1-pass forward)
        sample_lq = test_datasets["reds_real"]["lqs_t"]["000"]  # [9, 3, 180, 320] -> 720p HR
        eval_results["latency_720p"] = benchmark_end_to_end_latency(
            arch, model_obj, slider, sample_lq, r_phys, dev, reps=15
        )
        print(f"[{arch.upper()} E2E LATENCY @ 720p] {eval_results['latency_720p']}", flush=True)

        out_path = os.path.join(args.out_dir, f"phase1_{arch}_eval.json")
        dump_json(out_path, eval_results)
        print(f"[SAVED] {out_path}", flush=True)

        del model_obj, slider
        torch.cuda.empty_cache()

    print("\n[PHASE 1 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
