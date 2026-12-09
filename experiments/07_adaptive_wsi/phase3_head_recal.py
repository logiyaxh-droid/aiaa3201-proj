# -*- coding: utf-8 -*-
"""Phase 3: Post-WSI Lightweight Head Re-Calibration (200 steps, 0.32-0.34M params).

Tests whether brief head-only re-calibration after linear propagation
interpolation eliminates minor feature-distribution mismatch between
theta_prop(alpha_prop) and theta_head(1.0), pushing the 1-pass zero-overhead
Pareto frontier beyond pure linear WSI.

Evaluates on BOTH RealBasicVSR (CNN) and RealViformer (Transformer):
  - Pure linear Decoupled WSI (0.4, 1.0) & (0.5, 1.0)
  - Post-WSI Head Re-Cal (200 steps, Charb + DISTS + occ-L_temp, NO GAN)
  - Post-WSI Head Re-Cal + AdaWSI-Phys across ALL 5 unseen test regimes!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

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
from eval_weight_interp import dump_json
from models import warp as W
from models.ua_realbasicvsr import UARBVSR
from phase0_five_regime_probe import (
    ensure_synthetic_regimes,
    infer_clip,
    load_dataset,
    score_blind_dataset,
    score_paired_dataset,
)
from phase1_calibrate_and_eval import PhysRouter, eval_router_true_inference
from run_s11_realviformer_wsi import infer_rvf, load_realviformer
from train_rbv_ft import DistsLoss, MID, TEMP_PAIRS, Window5, charbonnier, collate, load_ckpt, lr_at
from weight_slider import DecoupledWeightSlider, RBV_HEAD_PREFIXES, RVF_HEAD_PREFIXES
import common as C


def recalibrate_head(
    arch: str,
    model_obj,
    net_core: torch.nn.Module,
    slider: DecoupledWeightSlider,
    anchor_alpha: float,
    train_lr_root: str,
    train_gt_root: str,
    steps: int,
    lr: float,
    w_pix: float,
    w_dists: float,
    w_temp: float,
    dev: str,
) -> dict[str, torch.Tensor]:
    """Freeze entire model except pixel-shuffle head; run short recalibration."""
    slider.set_alphas(anchor_alpha, 1.0)
    head_pfx = RBV_HEAD_PREFIXES if arch == "rbv" else RVF_HEAD_PREFIXES

    for name, p in net_core.named_parameters():
        p.requires_grad_(any(name.startswith(h) for h in head_pfx))

    head_params = [p for p in net_core.parameters() if p.requires_grad]
    n_head = sum(p.numel() for p in head_params)
    print(f"[RECAL {arch.upper()}] anchor_ap={anchor_alpha} head_params={n_head/1e6:.3f}M steps={steps}", flush=True)

    # Keep frozen modules in eval mode
    net_core.eval()
    opt = torch.optim.Adam(head_params, lr=lr, betas=(0.9, 0.99))
    dists_loss = DistsLoss(dev)
    ds = Window5(tiers=("v0", "v1", "v2"), length=100000, seed=20261206, lr_root=train_lr_root, gt_root=train_gt_root)
    sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
    spynet = net_core.basicvsr.spynet if arch == "rbv" else net_core.spynet

    torch.manual_seed(20261206)
    np.random.seed(20261206)
    random.seed(20261206)

    t0 = time.time()
    mb, accum = 2, 2
    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1, steps, warmup=20, base=lr, floor=lr * 0.15)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0

        for off in range(accum):
            idx = [(step * accum + off) * mb + i for i in range(mb)]
            batch = collate([ds[i] for i in idx])
            lr_b, gt_b = batch["lr5"].to(dev), batch["gt5"].to(dev)  # [B, 5, 3, 96, 96], [B, 5, 3, 384, 384]

            if arch == "rbv":
                ys = [net_core(lr_b[b]) for b in range(mb)]
                y_all = torch.stack(ys, dim=0)  # [B, 5, 3, 384, 384]
            else:
                y_all = net_core(lr_b)  # [B, 5, 3, 384, 384]

            y_mid = y_all[:, MID, :, sl, sl].reshape(-1, 3, W.HR_OUT, W.HR_OUT)
            g_mid = gt_b[:, MID, :, sl, sl].reshape(-1, 3, W.HR_OUT, W.HR_OUT)

            l_pix = charbonnier(y_mid, g_mid).mean()
            l_di = dists_loss(y_mid.clamp(0, 1), g_mid.clamp(0, 1))

            # Occlusion-masked temporal consistency over middle pairs (exact run_s11_realviformer_wsi path)
            l_tmp = y_mid.new_zeros(())
            for cur_i, prev_i in TEMP_PAIRS:
                with torch.no_grad():
                    flow_lr, occ_lr = W.flow_and_occ(spynet, lr_b[:, cur_i], lr_b[:, prev_i], device=dev)
                    occ_hr = F.interpolate(occ_lr, size=(W.HR_OUT, W.HR_OUT), mode="nearest")
                    w_gt = W.warp_hr(gt_b[:, prev_i, :, sl, sl], flow_lr)
                w_pr = W.warp_hr(y_all[:, prev_i, :, sl, sl], flow_lr)
                diff_p = y_all[:, cur_i, :, sl, sl] - w_pr
                diff_g = gt_b[:, cur_i, :, sl, sl] - w_gt
                l_tmp = l_tmp + (occ_hr * (diff_p - diff_g).abs()).sum() / occ_hr.sum().clamp_min(1.0)
            l_tmp = l_tmp / len(TEMP_PAIRS)

            loss = (w_pix * l_pix + w_dists * l_di + w_temp * l_tmp) / accum
            loss.backward()
            tot_loss_val += float(loss.item())

        torch.nn.utils.clip_grad_norm_(head_params, 2.0)
        opt.step()
        if step in (1, 50, 100, 150, steps):
            print(f"  [step {step:3d}/{steps}] lr={cur_lr:.2e} loss={tot_loss_val:.4f} ({time.time()-t0:.1f}s)", flush=True)

    for p in net_core.parameters():
        p.requires_grad_(False)
    net_core.eval()
    return {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--phase0-dir", default=None)
    ap.add_argument("--phase1-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--anchor-alpha", type=float, default=0.4)
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.phase1_dir is None:
        args.phase1_dir = os.path.join(args.work_root, "runs", "phase1")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase3")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    train_gt = os.path.join(data_root, "train_sample_sharp")
    train_lr = os.path.join(data_root, "train_lr")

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

    for arch in ("rbv", "rvf"):
        print(f"\n==================== PHASE 3 HEAD RE-CALIBRATION: {arch.upper()} ====================", flush=True)
        if arch == "rbv":
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            load_ckpt(os.path.join(ckpt_root, "B1_uniform_last.pth"), model_obj)
            sd_ft = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            net_core = model_obj.net
            head_pfx = RBV_HEAD_PREFIXES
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
            net_core = model_obj
            head_pfx = RVF_HEAD_PREFIXES

        slider_orig = DecoupledWeightSlider(net_core, sd_base, sd_ft, arch=arch, device=dev)
        sd_recal_anchor = recalibrate_head(
            arch, model_obj, net_core, slider_orig, args.anchor_alpha,
            train_lr, train_gt, steps=args.steps, lr=2.5e-5,
            w_pix=0.50, w_dists=0.15, w_temp=0.30, dev=dev,
        )

        # Build sd_ft_recal: original prop weights + recalibrated head weights
        sd_ft_recal = {k: v.clone() for k, v in sd_ft.items()}
        for k in sd_ft_recal:
            if any(k.startswith(h) for h in head_pfx):
                sd_ft_recal[k] = sd_recal_anchor[k].clone()

        # Save compact head-only checkpoint
        torch.save(
            {k: v for k, v in sd_ft_recal.items() if any(k.startswith(h) for h in head_pfx)},
            os.path.join(args.out_dir, f"head_recal_{arch}.pth"),
        )

        slider_recal = DecoupledWeightSlider(net_core, sd_base, sd_ft_recal, arch=arch, device=dev)

        # Load Phase 1 TrainCal PhysRouter & First-Principles Zero Router
        p1 = json.load(open(os.path.join(args.phase1_dir, f"phase1_{arch}_eval.json"), encoding="utf-8"))
        ps = p1["router_specs"]["adawsi_phys"]
        r_phys = PhysRouter([ps["params"][k] for k in ("a_opt", "q0", "tq", "a_comp", "b0", "tc")], a_max=ps["a_max"])
        r_zero = PhysRouter([0.22, 1.45, 0.12, 0.32, 1.015, 0.05], a_max=0.52)

        out = {"arch": arch, "steps": args.steps, "anchor_alpha": args.anchor_alpha, "results": {}}
        eval_specs = {
            "recal_p040": {ds: {c: 0.4 for c in test_datasets[ds]["clips"]} for ds in test_datasets},
            "recal_p050": {ds: {c: 0.5 for c in test_datasets[ds]["clips"]} for ds in test_datasets},
            "recal_adawsi_phys": {ds: {c: r_phys.predict_one(test_probes[ds][c]) for c in test_datasets[ds]["clips"]} for ds in test_datasets},
            "recal_adawsi_zero": {ds: {c: r_zero.predict_one(test_probes[ds][c]) for c in test_datasets[ds]["clips"]} for ds in test_datasets},
        }
        for ename, amap in eval_specs.items():
            out["results"][ename] = eval_router_true_inference(
                ename, amap, arch, model_obj, slider_recal, test_datasets, lp, dists_m, musiq_m, dev
            )

        out_path = os.path.join(args.out_dir, f"phase3_head_recal_{arch}.json")
        dump_json(out_path, out)
        print(f"[SAVED] {out_path}", flush=True)
        del model_obj, slider_orig, slider_recal
        torch.cuda.empty_cache()

    print("\n[PHASE 3 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
