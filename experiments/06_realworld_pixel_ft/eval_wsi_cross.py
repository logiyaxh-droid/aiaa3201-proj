# -*- coding: utf-8 -*-
"""Cross-domain evaluation of weight-space interpolation on MVSR4x and VideoLQ.

Evaluates baseline RealBasicVSR (a=0), Stage-1 B1 (a=1), uniform output-space
blend (a=0.5), and weight-space interpolated checkpoints theta(a) for
a in {0.3, 0.4, 0.5, 0.6, 0.7} under the exact same protocol as eval_cross.py
and eval_mvsr_blend.py.
"""
from __future__ import annotations

import argparse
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
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_cross import e_warp_sequence, list_frames, psnr as psnr_gray, rd
from eval_weight_interp import dump_json, interpolate_state_dict, tensor_to_u8_list
from evalkit import metrics as EM
from models.ua_realbasicvsr import UARBVSR
from train_rbv_ft import load_ckpt
import common as C


def infer_padded(model: UARBVSR, t: torch.Tensor, chunk: int = 9) -> list[np.ndarray]:
    _, _, h, w = t.shape
    ph, pw = (-h) % 4, (-w) % 4
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode="replicate")
    y = model.infer_sequence(t, chunk=chunk)
    y = y[:, :, :h * 4, :w * 4]
    return tensor_to_u8_list(y)


def eval_mvsr4x(
    data_root: str,
    model: UARBVSR,
    sd_rbv: dict,
    sd_b1: dict,
    alphas: list[float],
    out_path: str,
    chunk: int = 9,
) -> dict:
    src_root = os.path.join(data_root, "LQ4x")
    gt_root = os.path.join(data_root, "GT")
    clips = sorted(d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d)))
    dev = "cuda"
    lp = EM.LPIPS(device=dev, torch_home=os.environ.get("TORCH_HOME"))
    dists = C.DistsMetric(device=dev)

    lqs_t, gts_map = {}, {}
    for clip in clips:
        files = list_frames(os.path.join(src_root, clip))
        lqs = np.stack([rd(os.path.join(src_root, clip, f)) for f in files])
        lqs_t[clip] = torch.from_numpy(lqs).permute(0, 3, 1, 2).float() / 255.0
        gfiles = list_frames(os.path.join(gt_root, clip))
        gts_map[clip] = [rd(os.path.join(gt_root, clip, f)) for f in gfiles][:len(files)]

    def run_sd(sd):
        model.net.load_state_dict(sd, strict=True)
        model.net.eval()
        out = {}
        with torch.no_grad():
            for clip in clips:
                out[clip] = infer_padded(model, lqs_t[clip].to(dev), chunk=chunk)
        return out

    def score_preds(tag, preds_map):
        rows = []
        for clip in clips:
            pr = preds_map[clip]
            gt = gts_map[clip]
            pp, gg = np.stack(pr), np.stack(gt)
            pY = np.stack([EM.luma(x) for x in pr])
            gY = np.stack([EM.luma(x) for x in gt])
            rows.append({
                "clip": clip,
                "n_frames": len(pr),
                "psnr": float(np.mean([psnr_gray(p, g) for p, g in zip(pr, gt)])),
                "psnr_y": float(EM.psnr_mean(pY, gY)),
                "ssim": float(EM.ssim_gpu(pY, gY, device=dev).mean()),
                "lpips": float(lp.pair(pp, gg, bs=2).mean()),
                "dists": float(dists.per_frame(pr, gt, bs=1).mean()),
                "e_warp": e_warp_sequence(pr),
            })
        mean = {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                for k in ("psnr", "psnr_y", "ssim", "lpips", "dists", "e_warp")}
        print(
            f"[MVSR4x {tag:10s}] PSNR {mean['psnr']:.4f}  SSIM {mean['ssim']:.4f}  "
            f"LPIPS {mean['lpips']:.5f}  DISTS {mean['dists']:.5f}  E_warp {mean['e_warp']:.4f}",
            flush=True,
        )
        return {"mean": mean, "clips": rows}

    preds_rbv = run_sd(sd_rbv)
    preds_b1 = run_sd(sd_b1)
    variants = {
        "rbv": score_preds("rbv", preds_rbv),
        "b1": score_preds("b1", preds_b1),
    }

    # Output-space uniform blend a=0.5 (control)
    preds_out05 = {
        clip: [
            np.clip(0.5 * r.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
            for r, b in zip(preds_rbv[clip], preds_b1[clip])
        ]
        for clip in clips
    }
    variants["out_a500"] = score_preds("out_a500", preds_out05)

    for a in alphas:
        code = int(round(a * 1000))
        sd_a = interpolate_state_dict(sd_rbv, sd_b1, a, a)
        preds_a = run_sd(sd_a)
        variants[f"wsi_a{code:03d}"] = score_preds(f"wsi_a{code:03d}", preds_a)

    for tag, ap_v, ah_v in (("wsi_p04_h10", 0.4, 1.0), ("wsi_p05_h10", 0.5, 1.0)):
        sd_c = interpolate_state_dict(sd_rbv, sd_b1, ap_v, ah_v)
        variants[tag] = score_preds(tag, run_sd(sd_c))

    res = {"dataset": "mvsr4x", "n_clips": len(clips), "variants": variants}
    dump_json(out_path, res)
    return res


def eval_vlq(
    data_root: str,
    model: UARBVSR,
    sd_rbv: dict,
    sd_b1: dict,
    alphas: list[float],
    out_path: str,
    chunk: int = 9,
) -> dict:
    clips = sorted(d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)))
    dev = "cuda"
    musiq = C.MusiqMetric(device=dev)

    lqs_u8, lqs_t = {}, {}
    for clip in clips:
        files = list_frames(os.path.join(data_root, clip))
        if not files:
            continue
        frames = [rd(os.path.join(data_root, clip, f)) for f in files]
        lqs_u8[clip] = frames
        lqs_t[clip] = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
    clips = sorted(lqs_t.keys())

    # Score raw LR input once
    musiq_in_map = {clip: float(np.mean(musiq.per_frame(lqs_u8[clip][:6], bs=1))) for clip in clips}
    print(f"[VideoLQ] loaded {len(clips)} clips, input MUSIQ={np.mean(list(musiq_in_map.values())):.3f}", flush=True)

    def run_sd(sd):
        musiq.net.to("cpu")
        torch.cuda.empty_cache()
        model.net.load_state_dict(sd, strict=True)
        model.net.eval()
        out = {}
        with torch.no_grad():
            for clip in clips:
                t = lqs_t[clip].to(dev)
                try:
                    out[clip] = infer_padded(model, t, chunk=chunk)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    out[clip] = infer_padded(model, t, chunk=2)
                del t
                torch.cuda.empty_cache()
        return out

    def score_preds(tag, preds_map):
        from concurrent.futures import ThreadPoolExecutor

        def _ew(clip):
            return clip, e_warp_sequence(preds_map[clip])

        with ThreadPoolExecutor(max_workers=8) as ex:
            ew_map = dict(ex.map(_ew, clips))

        musiq.net.to(dev)
        rows = []
        for clip in clips:
            pr = preds_map[clip]
            rows.append({
                "clip": clip,
                "n_frames": len(pr),
                "musiq": float(np.mean(musiq.per_frame(pr[:6], bs=1))),
                "musiq_in": musiq_in_map[clip],
                "e_warp": ew_map[clip],
            })
        torch.cuda.empty_cache()
        mean = {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                for k in ("musiq", "musiq_in", "e_warp")}
        print(
            f"[VideoLQ {tag:10s}] MUSIQ {mean['musiq']:.3f} (in {mean['musiq_in']:.3f})  "
            f"HR E_warp {mean['e_warp']:.3f}",
            flush=True,
        )
        return {"mean": mean, "clips": rows}

    preds_rbv = run_sd(sd_rbv)
    preds_b1 = run_sd(sd_b1)
    variants = {
        "rbv": score_preds("rbv", preds_rbv),
        "b1": score_preds("b1", preds_b1),
    }

    preds_out05 = {
        clip: [
            np.clip(0.5 * r.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
            for r, b in zip(preds_rbv[clip], preds_b1[clip])
        ]
        for clip in clips
    }
    variants["out_a500"] = score_preds("out_a500", preds_out05)

    for a in alphas:
        code = int(round(a * 1000))
        sd_a = interpolate_state_dict(sd_rbv, sd_b1, a, a)
        preds_a = run_sd(sd_a)
        variants[f"wsi_a{code:03d}"] = score_preds(f"wsi_a{code:03d}", preds_a)

    for tag, ap_v, ah_v in (("wsi_p04_h10", 0.4, 1.0), ("wsi_p05_h10", 0.5, 1.0)):
        sd_c = interpolate_state_dict(sd_rbv, sd_b1, ap_v, ah_v)
        variants[tag] = score_preds(tag, run_sd(sd_c))

    res = {"dataset": "vlq", "n_clips": len(clips), "variants": variants}
    dump_json(out_path, res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-ckpt", required=True)
    ap.add_argument("--rbv-ckpt", default=None)
    ap.add_argument("--mvsr-dir", default=None)
    ap.add_argument("--vlq-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    t0 = time.time()
    model = UARBVSR("cuda", freeze_ref=False, ckpt_path=args.rbv_ckpt)
    model.net.eval()
    sd_rbv = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
    load_ckpt(args.b1_ckpt, model)
    model.net.eval()
    sd_b1 = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}

    if args.mvsr_dir and os.path.isdir(args.mvsr_dir):
        eval_mvsr4x(
            args.mvsr_dir, model, sd_rbv, sd_b1, args.alphas,
            os.path.join(args.out_dir, "cross_mvsr4x.json"),
        )
    if args.vlq_dir and os.path.isdir(args.vlq_dir):
        eval_vlq(
            args.vlq_dir, model, sd_rbv, sd_b1, args.alphas,
            os.path.join(args.out_dir, "cross_vlq.json"),
        )
    print(f"[done] cross-domain WSI eval finished in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
