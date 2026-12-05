# -*- coding: utf-8 -*-
"""Cross-domain evaluation (MVSR4x + VideoLQ) for Architecture 2 (RealViformer).

Evaluates zero-shot RealViformer (0,0), Stage-1 FT (1,1), 2-pass Out(0.5),
1-pass Uniform WSI (0.5,0.5), and 1-pass Decoupled WSI variants on:
  - Unseen dual-camera MVSR4x (15 clips, 5 frames each; PSNR/LPIPS/DISTS/E_warp)
  - Blind real-world VideoLQ (50 clips, 5 frames each; MUSIQ/E_warp)
plus paired Wilcoxon signed-rank tests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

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
from eval_weight_interp import dump_json, read_rgb, tensor_to_u8_list
from run_s11_realviformer_wsi import infer_rvf, interpolate_rvf, load_realviformer, paired_wilcoxon
from score_reds_real import _e_warp_pair


def eval_mvsr4x(net, sd_base, sd_ft, mvsr_root, variants, lp, dists_m, dev):
    lq_root = os.path.join(mvsr_root, "LQ4x")
    gt_root = os.path.join(mvsr_root, "GT")
    clips = sorted(d for d in os.listdir(lq_root) if os.path.isdir(os.path.join(lq_root, d)))
    lqs, gts = {}, {}
    for c in clips:
        fns = sorted(f for f in os.listdir(os.path.join(lq_root, c)) if f.endswith(".png"))
        lqs[c] = torch.from_numpy(np.stack([read_rgb(os.path.join(lq_root, c, f)) for f in fns])).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0
        gts[c] = [read_rgb(os.path.join(gt_root, c, f)) for f in fns]

    def run_sd(sd):
        net.load_state_dict(sd, strict=True)
        net.eval()
        out = {}
        with torch.no_grad():
            for c in clips:
                y = infer_rvf(net, lqs[c].to(dev))
                out[c] = tensor_to_u8_list(y.squeeze(0))
        return out

    def score_map(pmap):
        clip_rows = {}
        for c in clips:
            preds, gt_c = pmap[c], gts[c]
            # crop to min shared h,w in case of odd sizes
            h = min(preds[0].shape[0], gt_c[0].shape[0])
            w = min(preds[0].shape[1], gt_c[0].shape[1])
            preds = [p[:h, :w] for p in preds]
            gt_c = [g[:h, :w] for g in gt_c]
            pY = np.stack([EM.luma(x) for x in preds])
            gY = np.stack([EM.luma(x) for x in gt_c])
            ew = []
            for a, b in zip(preds[:-1], preds[1:]):
                e, _, _ = _e_warp_pair(a, b, 3.0)
                if e is not None:
                    ew.append(e)
            clip_rows[c] = {
                "psnr": float(EM.psnr_mean(pY, gY)),
                "lpips": float(lp.pair(np.stack(preds), np.stack(gt_c), bs=3).mean()),
                "dists": float(dists_m.per_frame(preds, gt_c, bs=1).mean()),
                "e_warp": float(np.mean(ew)) if ew else None,
            }
        agg = {
            m: float(np.mean([clip_rows[c][m] for c in clips if clip_rows[c][m] is not None]))
            for m in ("psnr", "lpips", "dists", "e_warp")
        }
        return agg, clip_rows

    out_variants = {}
    p_base = run_sd(sd_base)
    p_ft = run_sd(sd_ft)
    for name, spec in variants.items():
        if spec == "out50":
            pmap = {
                c: [
                    np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
                    for a, b in zip(p_base[c], p_ft[c])
                ]
                for c in clips
            }
        elif spec == (0.0, 0.0):
            pmap = p_base
        elif spec == (1.0, 1.0):
            pmap = p_ft
        else:
            pmap = run_sd(interpolate_rvf(sd_base, sd_ft, spec[0], spec[1]))
        agg, rows = score_map(pmap)
        out_variants[name] = {"mean": agg, "clips": rows}
        print(f"[MVSR4x] {name:14s} PSNR={agg['psnr']:.3f} LPIPS={agg['lpips']:.4f} DISTS={agg['dists']:.4f} E_warp={agg['e_warp']:.3f}", flush=True)

    wstats = {}
    for k in out_variants:
        if k == "base":
            continue
        wstats[f"{k}_vs_base"] = {
            m: paired_wilcoxon(
                [out_variants[k]["clips"][c][m] for c in clips],
                [out_variants["base"]["clips"][c][m] for c in clips],
                lower_is_better=(m != "psnr"),
            )
            for m in ("psnr", "lpips", "dists", "e_warp")
        }
    return {"n_clips": len(clips), "variants": out_variants, "wilcoxon": wstats}


def eval_videolq(net, sd_base, sd_ft, vlq_root, variants, dev):
    from concurrent.futures import ThreadPoolExecutor
    musiq = C.MusiqMetric(device=dev)
    clips = sorted(d for d in os.listdir(vlq_root) if os.path.isdir(os.path.join(vlq_root, d)))
    lqs = {}
    for c in clips:
        fns = sorted(f for f in os.listdir(os.path.join(vlq_root, c)) if f.endswith(".png"))
        lqs[c] = torch.from_numpy(np.stack([read_rgb(os.path.join(vlq_root, c, f)) for f in fns])).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0

    def run_sd(sd):
        musiq.net.to("cpu")
        torch.cuda.empty_cache()
        net.to(dev)
        net.load_state_dict(sd, strict=True)
        net.eval()
        out = {}
        with torch.no_grad():
            for c in clips:
                x = lqs[c].to(dev)
                y = infer_rvf(net, x)
                out[c] = tensor_to_u8_list(y.squeeze(0))
                del x, y
                torch.cuda.empty_cache()
        return out

    def _ew_clip(item):
        c, preds = item
        ew = []
        for a, b in zip(preds[:-1], preds[1:]):
            e, _, _ = _e_warp_pair(a, b, 3.0)
            if e is not None:
                ew.append(e)
        return c, (float(np.mean(ew)) if ew else None)

    def score_map(pmap):
        net.to("cpu")
        torch.cuda.empty_cache()
        with ThreadPoolExecutor(max_workers=8) as ex:
            ew_map = dict(ex.map(_ew_clip, [(c, pmap[c]) for c in clips]))
        musiq.net.to(dev)
        clip_rows = {}
        for c in clips:
            preds = pmap[c]
            ms = musiq.per_frame(preds[:6], bs=1)
            clip_rows[c] = {"musiq": float(np.mean(ms)), "e_warp": ew_map[c]}
        torch.cuda.empty_cache()
        agg = {
            m: float(np.mean([clip_rows[c][m] for c in clips if clip_rows[c][m] is not None]))
            for m in ("musiq", "e_warp")
        }
        return agg, clip_rows

    out_variants = {}
    p_base = run_sd(sd_base)
    p_ft = run_sd(sd_ft)
    for name, spec in variants.items():
        if spec == "out50":
            pmap = {
                c: [
                    np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
                    for a, b in zip(p_base[c], p_ft[c])
                ]
                for c in clips
            }
        elif spec == (0.0, 0.0):
            pmap = p_base
        elif spec == (1.0, 1.0):
            pmap = p_ft
        else:
            pmap = run_sd(interpolate_rvf(sd_base, sd_ft, spec[0], spec[1]))
        agg, rows = score_map(pmap)
        out_variants[name] = {"mean": agg, "clips": rows}
        print(f"[VideoLQ] {name:14s} MUSIQ={agg['musiq']:.3f} E_warp={agg['e_warp']:.3f}", flush=True)

    wstats = {}
    for k in out_variants:
        for ref in ("base", "out50"):
            if k == ref:
                continue
            wstats[f"{k}_vs_{ref}"] = {
                m: paired_wilcoxon(
                    [out_variants[k]["clips"][c][m] for c in clips],
                    [out_variants[ref]["clips"][c][m] for c in clips],
                    lower_is_better=(m == "e_warp"),
                )
                for m in ("musiq", "e_warp")
            }
    return {"n_clips": len(clips), "variants": out_variants, "wilcoxon": wstats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rvf-repo", default=r"E:\aiaa3201_wsi_tmp\vendor\RealViformer")
    ap.add_argument("--base-ckpt", default=r"E:\aiaa3201_wsi_tmp\ckpts\realviformer\weights.pth")
    ap.add_argument("--ft-ckpt", required=True)
    ap.add_argument("--mvsr-root", default=r"E:\aiaa3201_wsi_tmp\data\mvsr4x")
    ap.add_argument("--vlq-root", default=r"E:\aiaa3201_wsi_tmp\data\data\vlq_eval")
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp", "realviformer_cross.json"))
    args = ap.parse_args()

    dev = "cuda"
    net = load_realviformer(args.rvf_repo, args.base_ckpt, dev)
    sd_base = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ck_ft = torch.load(args.ft_ckpt, map_location="cpu", weights_only=False)
    sd_ft = {k: v.clone() for k, v in sd_base.items()}
    for k, v in ck_ft["trainable_params"].items():
        sd_ft[k] = v.clone()

    variants = {
        "base": (0.0, 0.0),
        "ft": (1.0, 1.0),
        "out50": "out50",
        "wsi_p05_h05": (0.5, 0.5),
        "wsi_p03_h10": (0.3, 1.0),
        "wsi_p04_h10": (0.4, 1.0),
        "wsi_p05_h10": (0.5, 1.0),
        "wsi_p00_h10": (0.0, 1.0),
        "wsi_p10_h00": (1.0, 0.0),
    }

    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)
    mvsr_res = eval_mvsr4x(net, sd_base, sd_ft, args.mvsr_root, variants, lp, dists_m, dev)
    del lp, dists_m
    torch.cuda.empty_cache()
    vlq_res = eval_videolq(net, sd_base, sd_ft, args.vlq_root, variants, dev)

    dump_json(args.out_json, {"architecture": "RealViformer (ECCV 2024)", "mvsr4x": mvsr_res, "videolq": vlq_res})
    print(f"[DONE] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
