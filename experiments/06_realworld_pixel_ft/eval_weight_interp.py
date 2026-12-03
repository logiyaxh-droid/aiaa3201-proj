# -*- coding: utf-8 -*-
"""Weight-space interpolation (WiSE-FT / DNI) vs. output-space interpolation on REDS-Real.

Directly resolves Limitation (4) in the paper:
  Output-space interpolation Y = (1 - a) Y_RBV + a Y_B1 requires two full forward
  passes (and 3 passes for spatial sqrt(U1)). Because RealBasicVSR contains no
  BatchNorm layers and Stage-1 fine-tuning freezes image_cleaning + SpyNet while
  updating 3.37M propagation/upsampling weights from theta_RBV under lr=3e-5,
  weight-space interpolation:

      theta(a) = (1 - a) * theta_RBV + a * theta_B1

  collapses Stage 2 into a single 6.29M checkpoint with zero inference overhead.

This script runs a strictly controlled, same-data, same-checkpoint audit on
REDS-Real c9 (30 clips x 9 frames = 270 frames):
  1. Weight-delta audit (verifies frozen modules have exact 0 diff, logs L2 norms).
  2. Full Pareto sweep for a in {0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0}
     comparing weight-space theta(a) against output-space (1-a)Y_RBV + aY_B1
     on all 6 metrics (PSNR, SSIM, LPIPS, DISTS, formal tLP + d_SR/d_GT, E_warp).
  3. Linearity / discrepancy audit: |Y_{theta(a)} - Y_out(a)| in [0, 255] +
     per-clip win counts of WSI vs. output-space blending.
  4. Component-wise interpolation ablation (propagation vs. upsampling head).
  5. Flat vs. textured regional decomposition (u <= 0.25 vs. u >= 0.75) for
     RBV, B1, out_a050, and wsi_a050.
  6. Visual comparison crop sheet saved for paper inspection.
"""
from __future__ import annotations

import argparse
import copy
import json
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
    os.path.join(REPO_ROOT, "experiments", "04_uncertainty_and_ft", "quality_metrics"),
    os.path.join(REPO_ROOT, "experiments", "05_generative_priors"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evalkit import metrics as EM
from evalkit import temporal as ET
from models import warp as W
from models.ua_realbasicvsr import TRAINABLE_PREFIXES, UARBVSR
from score_reds_real import _e_warp_pair
from train_rbv_ft import load_ckpt
import common as C

PROP_PREFIXES = ("basicvsr.forward_resblocks", "basicvsr.backward_resblocks")
HEAD_PREFIXES = (
    "basicvsr.fusion",
    "basicvsr.upsample1",
    "basicvsr.upsample2",
    "basicvsr.conv_hr",
    "basicvsr.conv_last",
)


def dump_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_rgb(p: str) -> np.ndarray:
    a = cv2.imread(p)
    if a is None:
        raise RuntimeError("unreadable %s" % p)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def tensor_to_u8_list(y: torch.Tensor) -> list[np.ndarray]:
    """[N, 3, H, W] float in [0, 1] -> list of uint8 RGB [H, W, 3]."""
    arr = (y.clamp(0, 1).float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0 + 0.5)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return [arr[i] for i in range(arr.shape[0])]


def interpolate_state_dict(
    sd_rbv: dict[str, torch.Tensor],
    sd_b1: dict[str, torch.Tensor],
    alpha_prop: float,
    alpha_head: float,
) -> dict[str, torch.Tensor]:
    """Linearly interpolate propagation and upsampling-head parameters."""
    out = {}
    for k, v0 in sd_rbv.items():
        v1 = sd_b1[k]
        if any(k.startswith(p) for p in PROP_PREFIXES):
            a = alpha_prop
        elif any(k.startswith(p) for p in HEAD_PREFIXES):
            a = alpha_head
        else:
            a = 0.0
        if a == 0.0:
            out[k] = v0.clone()
        elif a == 1.0:
            out[k] = v1.clone()
        else:
            out[k] = ((1.0 - a) * v0.float() + a * v1.float()).to(v0.dtype)
    return out


def audit_weight_deltas(sd_rbv: dict[str, torch.Tensor], sd_b1: dict[str, torch.Tensor]) -> dict:
    """Verify frozen modules are untouched and quantify L2 movement per group."""
    groups: dict[str, dict[str, float]] = {}
    frozen_max = 0.0
    for k, v0 in sd_rbv.items():
        v1 = sd_b1[k]
        diff = (v1.float() - v0.float())
        dmax = float(diff.abs().max().item())
        d2 = float((diff * diff).sum().item())
        n2 = float((v0.float() * v0.float()).sum().item())
        is_tr = any(k.startswith(p) for p in TRAINABLE_PREFIXES)
        if not is_tr:
            frozen_max = max(frozen_max, dmax)
        grp = k.split(".")[0] if not k.startswith("basicvsr.") else ".".join(k.split(".")[:2])
        g = groups.setdefault(grp, {"d2": 0.0, "n2": 0.0, "max_abs": 0.0, "numel": 0, "trainable": is_tr})
        g["d2"] += d2
        g["n2"] += n2
        g["max_abs"] = max(g["max_abs"], dmax)
        g["numel"] += int(v0.numel())

    report = {"frozen_max_abs_diff": frozen_max, "groups": {}}
    tot_d2 = 0.0
    tot_n2 = 0.0
    for grp, g in sorted(groups.items()):
        l2 = float(np.sqrt(g["d2"]))
        base_l2 = float(np.sqrt(g["n2"]))
        if g["trainable"]:
            tot_d2 += g["d2"]
            tot_n2 += g["n2"]
        report["groups"][grp] = {
            "numel": g["numel"],
            "trainable": g["trainable"],
            "delta_l2": l2,
            "base_l2": base_l2,
            "rel_l2": l2 / max(base_l2, 1e-12),
            "max_abs": g["max_abs"],
        }
    report["trainable_total_delta_l2"] = float(np.sqrt(tot_d2))
    report["trainable_total_rel_l2"] = float(np.sqrt(tot_d2) / max(np.sqrt(tot_n2), 1e-12))
    return report


def score_clip(
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    ids: list[int],
    lp: EM.LPIPS,
    dists: C.DistsMetric,
    dev: str,
    gt_cache: dict | None = None,
) -> dict:
    """Exact same metric stack as score_reds_real.py."""
    pY = np.stack([EM.luma(x) for x in preds])
    gY = np.stack([EM.luma(x) for x in gts])
    row = {
        "psnr": float(EM.psnr_mean(pY, gY)),
        "ssim": float(EM.ssim_gpu(pY, gY, device=dev).mean()),
        "lpips": float(lp.pair(np.stack(preds), np.stack(gts), bs=3).mean()),
        "dists": float(dists.per_frame(preds, gts, bs=1).mean()),
        "n_frames": len(preds),
    }

    pairs = ET.pairs_of(ids, 0)
    sr_prev = np.stack([preds[a] for a, _ in pairs])
    sr_cur = np.stack([preds[b] for _, b in pairs])
    d_sr = lp.pair(sr_prev, sr_cur, bs=3)

    if gt_cache is not None and "d_gt" in gt_cache:
        d_gt = gt_cache["d_gt"]
        eg = gt_cache["e_warp_gt_list"]
    else:
        gt_prev = np.stack([gts[a] for a, _ in pairs])
        gt_cur = np.stack([gts[b] for _, b in pairs])
        d_gt = lp.pair(gt_prev, gt_cur, bs=3)
        eg = []
        for a, b in pairs:
            e_g, _, _ = _e_warp_pair(gts[a], gts[b], 3.0)
            if e_g is not None:
                eg.append(e_g)
        if gt_cache is not None:
            gt_cache["d_gt"] = d_gt
            gt_cache["e_warp_gt_list"] = eg

    es, ratios = [], []
    for a, b in pairs:
        e_s, r_s, _ = _e_warp_pair(preds[a], preds[b], 3.0)
        if e_s is not None:
            es.append(e_s)
            ratios.append(r_s)

    row["tlp"] = float(np.abs(d_sr - d_gt).mean())
    row["d_sr"] = float(d_sr.mean())
    row["d_gt"] = float(d_gt.mean())
    row["d_sr_minus_d_gt"] = float((d_sr - d_gt).mean())
    row["e_warp_sr"] = float(np.mean(es)) if es else None
    row["e_warp_gt"] = float(np.mean(eg)) if eg else None
    row["e_warp_gap"] = (row["e_warp_sr"] - row["e_warp_gt"]) if (es and eg) else None
    row["valid_ratio"] = float(np.mean(ratios)) if ratios else None
    return row


def aggregate_clip_rows(rows: dict[str, dict]) -> dict:
    keys = (
        "psnr", "ssim", "lpips", "dists", "tlp",
        "d_sr", "d_gt", "d_sr_minus_d_gt",
        "e_warp_sr", "e_warp_gt", "e_warp_gap", "valid_ratio",
    )
    mean = {}
    for k in keys:
        vals = [r[k] for r in rows.values() if r.get(k) is not None]
        mean[k] = float(np.mean(vals)) if vals else None
    mean["n_clips"] = len(rows)
    mean["n_frames"] = int(sum(r["n_frames"] for r in rows.values()))
    return mean


def laplacian_energy(rgb_u8: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return np.abs(lap)


def compute_region_stats(
    preds_by_clip: dict[str, list[np.ndarray]],
    gts_by_clip: dict[str, list[np.ndarray]],
    u1_by_clip: dict[str, list[np.ndarray]],
) -> dict:
    """Flat (u <= 0.25) vs textured (u >= 0.75) PSNR and HF energy decomposition."""
    out = {}
    for region, pred_fn in (("flat", lambda u: u <= 0.25), ("textured", lambda u: u >= 0.75)):
        psnrs, hf_s, hf_g = [], [], []
        for clip in sorted(preds_by_clip):
            for p, g, u in zip(preds_by_clip[clip], gts_by_clip[clip], u1_by_clip[clip]):
                m = pred_fn(u)
                if not m.any():
                    continue
                py = EM.luma(p).astype(np.float64)
                gy = EM.luma(g).astype(np.float64)
                mse = float(np.mean((py[m] - gy[m]) ** 2))
                psnrs.append(float(10.0 * np.log10(255.0 ** 2 / max(mse, 1e-12))))
                hf_s.append(float(laplacian_energy(p)[m].mean()))
                hf_g.append(float(laplacian_energy(g)[m].mean()))
        out[region] = {
            "psnr": float(np.mean(psnrs)),
            "hf_energy": float(np.mean(hf_s)),
            "gt_hf_energy": float(np.mean(hf_g)),
        }
    return out


def save_visual_compare(
    save_path: str,
    gts_by_clip: dict[str, list[np.ndarray]],
    preds_map: dict[str, dict[str, list[np.ndarray]]],
    clips: list[str],
) -> None:
    """Build a crisp 3-row visual comparison sheet: GT | RBV | B1 | Out(0.5) | WSI(0.5) | 10x|Diff|."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cols = ["Ground Truth", "RealBasicVSR", "Stage-1 B1", "Out Blend (a=0.5)", "WSI (a=0.5)", "10x |WSI - Out|"]
    tile = 320
    header = 26
    rows_img = []
    for clip in clips:
        if clip not in gts_by_clip:
            continue
        fidx = len(gts_by_clip[clip]) // 2
        gt = gts_by_clip[clip][fidx]
        # pick highest-gradient 320x320 patch in GT
        gray = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        h, w = gray.shape
        best_s, best_yx = -1.0, (0, 0)
        for y in range(0, h - tile + 1, 64):
            for x in range(0, w - tile + 1, 64):
                s = float(mag[y:y + tile, x:x + tile].mean())
                if s > best_s:
                    best_s = s
                    best_yx = (y, x)
        y0, x0 = best_yx

        def crop(img):
            return img[y0:y0 + tile, x0:x0 + tile]

        p_gt = crop(gt)
        p_rbv = crop(preds_map["rbv"][clip][fidx])
        p_b1 = crop(preds_map["b1"][clip][fidx])
        p_out = crop(preds_map["out_a500"][clip][fidx])
        p_wsi = crop(preds_map["wsi_a500"][clip][fidx])
        diff = np.clip(np.abs(p_wsi.astype(np.float32) - p_out.astype(np.float32)) * 10.0, 0, 255).astype(np.uint8)
        patches = [p_gt, p_rbv, p_b1, p_out, p_wsi, diff]
        cells = []
        for title, im in zip(cols, patches):
            canvas = np.zeros((tile + header, tile, 3), dtype=np.uint8)
            canvas[header:, :, :] = im
            cv2.putText(canvas, f"{title} ({clip})", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(canvas)
        rows_img.append(np.concatenate(cells, axis=1))
    if rows_img:
        sheet = np.concatenate(rows_img, axis=0)
        cv2.imwrite(save_path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print("[vis] wrote", save_path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="REDS-Real c9 directory (contains GT/ and LQ/)")
    ap.add_argument("--b1-ckpt", required=True, help="Path to Stage-1 B1_uniform last.pth")
    ap.add_argument("--rbv-ckpt", default=None, help="Path to official RealBasicVSR_x4.pth")
    ap.add_argument("--out-dir", required=True, help="Directory to write audited metrics JSONs")
    ap.add_argument("--vis-out", default=None, help="Optional PNG path for visual comparison sheet")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--chunk", type=int, default=9)
    args = ap.parse_args()

    # Keep cuDNN deterministic and avoid float64 ssim_gpu autotune stalls
    torch.backends.cudnn.benchmark = False
    dev = "cuda"
    t0 = time.time()

    clips = args.clips or sorted(
        d for d in os.listdir(os.path.join(args.data, "GT"))
        if os.path.isdir(os.path.join(args.data, "GT", d))
    )
    print(f"[init] REDS-Real clips={len(clips)} alphas={args.alphas}", flush=True)

    # Load baseline theta_RBV and fine-tuned theta_B1
    model = UARBVSR(dev, freeze_ref=True, ckpt_path=args.rbv_ckpt)
    model.net.eval()
    sd_rbv = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
    step, _ = load_ckpt(args.b1_ckpt, model)
    model.net.eval()
    sd_b1 = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
    print(f"[load] loaded B1 ckpt step={step}", flush=True)

    weight_audit = audit_weight_deltas(sd_rbv, sd_b1)
    print(
        f"[audit] frozen_max_abs_diff={weight_audit['frozen_max_abs_diff']:.3e} "
        f"trainable_delta_l2={weight_audit['trainable_total_delta_l2']:.4f} "
        f"(rel={weight_audit['trainable_total_rel_l2']:.4%})",
        flush=True,
    )
    assert weight_audit["frozen_max_abs_diff"] == 0.0, "Frozen weights changed!"

    # Load all clips into memory (270 frames ~ 750 MB RAM, fast & exact)
    lqs_by_clip: dict[str, torch.Tensor] = {}
    gts_by_clip: dict[str, list[np.ndarray]] = {}
    ids_by_clip: dict[str, list[int]] = {}
    for clip in clips:
        lq_dir = os.path.join(args.data, "LQ", clip)
        gt_dir = os.path.join(args.data, "GT", clip)
        ids = sorted(int(os.path.splitext(f)[0]) for f in os.listdir(gt_dir) if f.lower().endswith(".png"))
        ids_by_clip[clip] = ids
        lqs = np.stack([read_rgb(os.path.join(lq_dir, "%08d.png" % i)) for i in ids])
        lqs_by_clip[clip] = torch.from_numpy(lqs).permute(0, 3, 1, 2).float() / 255.0
        gts_by_clip[clip] = [read_rgb(os.path.join(gt_dir, "%08d.png" % i)) for i in ids]
    print(f"[data] loaded {sum(len(v) for v in ids_by_clip.values())} frames in {time.time() - t0:.1f}s", flush=True)

    # Metrics stack
    lp = EM.LPIPS(device=dev, torch_home=os.environ.get("TORCH_HOME"))
    dists = C.DistsMetric(device=dev)
    gt_caches: dict[str, dict] = {c: {} for c in clips}

    def infer_all_clips(sd: dict[str, torch.Tensor]) -> dict[str, list[np.ndarray]]:
        model.net.load_state_dict(sd, strict=True)
        model.net.eval()
        preds_all = {}
        with torch.no_grad():
            for clip in clips:
                t = lqs_by_clip[clip].to(dev)
                y = model.infer_sequence(t, chunk=args.chunk)
                preds_all[clip] = tensor_to_u8_list(y)
        return preds_all

    def eval_preds(tag: str, preds_all: dict[str, list[np.ndarray]]) -> dict:
        t1 = time.time()
        clip_rows = {}
        for clip in clips:
            clip_rows[clip] = score_clip(
                preds_all[clip], gts_by_clip[clip], ids_by_clip[clip],
                lp, dists, dev, gt_cache=gt_caches[clip],
            )
        mean = aggregate_clip_rows(clip_rows)
        print(
            f"[{tag:18s}] PSNR {mean['psnr']:.4f}  SSIM {mean['ssim']:.4f}  "
            f"LPIPS {mean['lpips']:.5f}  DISTS {mean['dists']:.5f}  "
            f"tLP {mean['tlp']:.5f}  E_warp {mean['e_warp_sr']:.3f} "
            f"(GT {mean['e_warp_gt']:.3f})  [{time.time() - t1:.1f}s]",
            flush=True,
        )
        res = {"name": tag, "mean": mean, "clip_means": clip_rows}
        dump_json(os.path.join(args.out_dir, f"{tag}.json"), res)
        return res

    # 1. Endpoints: RBV (alpha=0) and B1 (alpha=1) + U1 map for regional stats & blend_sqrt
    preds_rbv = infer_all_clips(sd_rbv)
    res_rbv = eval_preds("rbv", preds_rbv)

    preds_b1 = infer_all_clips(sd_b1)
    res_b1 = eval_preds("b1", preds_b1)

    # Compute U1 maps once (for regional decomposition + spatial sqrt(U1) reference)
    u1_by_clip: dict[str, list[np.ndarray]] = {}
    with torch.no_grad():
        for clip in clips:
            t = lqs_by_clip[clip].to(dev)
            b, bf = model.reference_forward(t)
            u = W.uncertainty_u1(b, bf)  # [N, 1, H, W]
            u_np = u.squeeze(1).float().cpu().numpy()
            u1_by_clip[clip] = [u_np[i] for i in range(u_np.shape[0])]

    all_results: dict[str, dict] = {"rbv": res_rbv, "b1": res_b1}
    discrepancy: dict[str, dict] = {}
    saved_for_vis: dict[str, dict[str, list[np.ndarray]]] = {"rbv": preds_rbv, "b1": preds_b1}

    # 2. Output-space vs. Weight-space sweep over alphas
    for a in args.alphas:
        code = int(round(a * 1000))
        # Output-space blend: Y = (1 - a) * Y_RBV + a * Y_B1
        preds_out = {}
        for clip in clips:
            preds_out[clip] = [
                np.clip((1.0 - a) * r.astype(np.float32) + a * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
                for r, b in zip(preds_rbv[clip], preds_b1[clip])
            ]
        out_tag = f"out_a{code:03d}"
        res_out = eval_preds(out_tag, preds_out)
        all_results[out_tag] = res_out

        # Weight-space interpolation: theta(a) = (1 - a) * theta_RBV + a * theta_B1
        sd_a = interpolate_state_dict(sd_rbv, sd_b1, alpha_prop=a, alpha_head=a)
        preds_wsi = infer_all_clips(sd_a)
        wsi_tag = f"wsi_a{code:03d}"
        res_wsi = eval_preds(wsi_tag, preds_wsi)
        all_results[wsi_tag] = res_wsi

        # Linearity discrepancy & per-clip win rate (WSI vs Output-space)
        maes, rmses, p95s = [], [], []
        wins = {k: 0 for k in ("psnr", "ssim", "lpips", "dists", "tlp", "e_warp_sr")}
        for clip in clips:
            for pw, po in zip(preds_wsi[clip], preds_out[clip]):
                d = np.abs(pw.astype(np.float32) - po.astype(np.float32))
                maes.append(float(d.mean()))
                rmses.append(float(np.sqrt(np.mean(d * d))))
                p95s.append(float(np.percentile(d, 95)))
            cw = res_wsi["clip_means"][clip]
            co = res_out["clip_means"][clip]
            if cw["psnr"] > co["psnr"]:
                wins["psnr"] += 1
            if cw["ssim"] > co["ssim"]:
                wins["ssim"] += 1
            if cw["lpips"] < co["lpips"]:
                wins["lpips"] += 1
            if cw["dists"] < co["dists"]:
                wins["dists"] += 1
            if cw["tlp"] < co["tlp"]:
                wins["tlp"] += 1
            if cw["e_warp_sr"] < co["e_warp_sr"]:
                wins["e_warp_sr"] += 1

        discrepancy[f"a{code:03d}"] = {
            "alpha": a,
            "pixel_mae_255": float(np.mean(maes)),
            "pixel_rmse_255": float(np.mean(rmses)),
            "pixel_p95_255": float(np.mean(p95s)),
            "wsi_wins_over_out": wins,
            "n_clips": len(clips),
        }
        print(
            f"  [diff a={a:.1f}] |Y_wsi - Y_out| MAE={np.mean(maes):.2f}/255 "
            f"RMSE={np.mean(rmses):.2f}/255 p95={np.mean(p95s):.2f}/255 | "
            f"WSI wins/30: PSNR {wins['psnr']} LPIPS {wins['lpips']} "
            f"DISTS {wins['dists']} E_warp {wins['e_warp_sr']}",
            flush=True,
        )

        if code == 500:
            saved_for_vis["out_a500"] = preds_out
            saved_for_vis["wsi_a500"] = preds_wsi

    # 3. Spatial sqrt(U1) reference blend (same data/ckpt check)
    preds_sqrt = {}
    for clip in clips:
        preds_sqrt[clip] = [
            np.clip(
                (1.0 - np.sqrt(u)[..., None]) * r.astype(np.float32)
                + np.sqrt(u)[..., None] * b.astype(np.float32) + 0.5,
                0, 255,
            ).astype(np.uint8)
            for r, b, u in zip(preds_rbv[clip], preds_b1[clip], u1_by_clip[clip])
        ]
    all_results["blend_sqrt"] = eval_preds("blend_sqrt", preds_sqrt)

    # 4. Component-wise weight interpolation ablation (propagation vs. upsampling head)
    component_configs = [
        ("wsi_prop05_head00", 0.5, 0.0),
        ("wsi_prop00_head05", 0.0, 0.5),
        ("wsi_prop10_head00", 1.0, 0.0),
        ("wsi_prop00_head10", 0.0, 1.0),
        ("wsi_prop10_head05", 1.0, 0.5),
        ("wsi_prop05_head10", 0.5, 1.0),
    ]
    for tag, ap_val, ah_val in component_configs:
        sd_c = interpolate_state_dict(sd_rbv, sd_b1, alpha_prop=ap_val, alpha_head=ah_val)
        preds_c = infer_all_clips(sd_c)
        all_results[tag] = eval_preds(tag, preds_c)

    # 5. Regional decomposition (flat vs. textured)
    regions = {}
    for tag in ("rbv", "b1", "out_a500", "wsi_a500"):
        if tag in saved_for_vis:
            regions[tag] = compute_region_stats(saved_for_vis[tag], gts_by_clip, u1_by_clip)
    print("[regions]", json.dumps(regions, indent=2), flush=True)

    # 6. Visual comparison sheet
    if args.vis_out and "wsi_a500" in saved_for_vis:
        save_visual_compare(args.vis_out, gts_by_clip, saved_for_vis, clips=["000", "011", "015"])

    # Summary JSON
    summary = {
        "dataset": args.data,
        "b1_ckpt": args.b1_ckpt,
        "b1_step": step,
        "n_clips": len(clips),
        "elapsed_sec": time.time() - t0,
        "weight_audit": weight_audit,
        "means": {k: v["mean"] for k, v in all_results.items()},
        "discrepancy": discrepancy,
        "regions": regions,
    }
    dump_json(os.path.join(args.out_dir, "summary.json"), summary)
    print(f"[done] wrote {os.path.join(args.out_dir, 'summary.json')} in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
