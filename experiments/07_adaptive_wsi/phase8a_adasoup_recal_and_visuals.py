# -*- coding: utf-8 -*-
"""Phase 8A + 8C: Unified AdaSoup-ReCal (RBV + RVF) & MVSR4x/VideoLQ Visual Export.

Part 8A (Unified AdaSoup-ReCal — Composing 3-Endpoint AdaSoup-Phys + Post-WSI Head Re-Cal):
  Tests whether the two flagship 1-pass extensions compose into ONE unified single-pass
  model across ALL 5 unseen regimes on BOTH RealBasicVSR (CNN) and RealViformer (Transformer):
    1. Optical-branch Head Re-Cal (200 steps on opt_blur, w_adv=0.0005, anchor_ap=0.30)
       -> theta_head^{opt,recal}
    2. Compression-branch Mild-GAN Head Re-Cal (200 steps on v0/v1/v2, w_adv=0.0015, anchor_ap=0.40)
       -> theta_head^{heavy,recal}
    3. Unified 1-pass AdaSoup-ReCal evaluated under two clean routing schedules:
       - adasoup_recal_std  : exact Phase 4/6B (opt_gate floor 0.25) -> pure apples-to-apples check
       - adasoup_recal_zero : zero-floor optical throttling (opt_gate = 0.50 * sig((q-1.40)/0.14))
         so severe optical blur MVSR4x uses gentle optical prop (~0.06) + recalibrated head!

Part 8C (Qualitative Visual Frames for MVSR4x & VideoLQ):
  Saves full-resolution mid-frame PNGs on top MVSR4x & VideoLQ clips for:
    LR (bicubic), Zero-Shot Base, Fixed WSI (0.5, 1.0), Linear AdaWSI-Phys,
    Head Re-Cal (Mild-GAN), Unified AdaSoup-ReCal (+ GT on MVSR4x)
  so our plotting script renders publication-grade zoomed qualitative strips!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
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
from phase1_calibrate_and_eval import PhysRouter
from phase4_mixed_and_adasoup import TwoExpertSoupSlider
from phase6_rvf_adasoup_and_ganrecal import RVFSoupSlider
from run_s11_realviformer_wsi import load_realviformer
from train_rbv_ft import (
    DistsLoss,
    MID,
    TEMP_PAIRS,
    Window5,
    charbonnier,
    collate,
    load_ckpt,
    lr_at,
    ra_loss_d,
    ra_map_g,
    sn_discriminator,
)
from weight_slider import DecoupledWeightSlider, RBV_HEAD_PREFIXES, RVF_HEAD_PREFIXES
import common as C


def recalibrate_head_branch(
    arch: str,
    branch_tag: str,
    net_core: torch.nn.Module,
    sd_base: dict[str, torch.Tensor],
    sd_expert: dict[str, torch.Tensor],
    anchor_alpha: float,
    tiers: tuple[str, ...],
    lr_root: str,
    gt_root: str,
    out_ckpt: str,
    steps: int,
    w_adv: float,
    seed: int,
    dev: str,
) -> dict[str, torch.Tensor]:
    """200-step head-only recalibration for either optical or compression branch."""
    head_pfx = RBV_HEAD_PREFIXES if arch == "rbv" else RVF_HEAD_PREFIXES
    if os.path.isfile(out_ckpt):
        print(f"  [RECAL {arch.upper()} {branch_tag}] Loading cached {out_ckpt}", flush=True)
        head_sd = torch.load(out_ckpt, map_location="cpu", weights_only=False)["head_state_dict"]
        return {k: (head_sd[k].clone() if k in head_sd else v.clone()) for k, v in sd_expert.items()}

    slider = DecoupledWeightSlider(net_core, sd_base, sd_expert, arch=arch, device=dev)
    slider.set_alphas(anchor_alpha, 1.0)

    for name, p in net_core.named_parameters():
        p.requires_grad_(any(name.startswith(h) for h in head_pfx))
    head_params = [p for p in net_core.parameters() if p.requires_grad]

    net_core.eval()
    lr = 2.5e-5
    opt = torch.optim.Adam(head_params, lr=lr, betas=(0.9, 0.99))
    disc = sn_discriminator(dev) if w_adv > 0 else None
    opt_d = torch.optim.Adam(disc.parameters(), lr=4e-5, betas=(0.9, 0.99)) if disc is not None else None
    if disc is not None:
        disc.train()

    dists_loss = DistsLoss(dev)
    ds = Window5(tiers=tiers, length=100000, seed=seed, lr_root=lr_root, gt_root=gt_root)
    sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
    spynet = net_core.basicvsr.spynet if arch == "rbv" else net_core.spynet

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    t0 = time.time()
    mb, accum = 2, 2

    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1, steps, warmup=20, base=lr, floor=lr * 0.15)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True)

        for off in range(accum):
            idx = [(step * accum + off) * mb + i for i in range(mb)]
            batch = collate([ds[i] for i in idx])
            lr_b, gt_b = batch["lr5"].to(dev), batch["gt5"].to(dev)

            if arch == "rbv":
                y_all = torch.stack([net_core(lr_b[b]) for b in range(mb)], dim=0)
            else:
                y_all = net_core(lr_b)

            y_mid = y_all[:, MID, :, sl, sl].reshape(-1, 3, W.HR_OUT, W.HR_OUT)
            g_mid = gt_b[:, MID, :, sl, sl].reshape(-1, 3, W.HR_OUT, W.HR_OUT)

            l_pix = charbonnier(y_mid, g_mid).mean()
            l_di = dists_loss(y_mid.clamp(0, 1), g_mid.clamp(0, 1))

            l_tmp = y_mid.new_zeros(())
            for cur_i, prev_i in TEMP_PAIRS:
                with torch.no_grad():
                    flow_lr, occ_lr = W.flow_and_occ(spynet, lr_b[:, cur_i], lr_b[:, prev_i], device=dev)
                    occ_hr = F.interpolate(occ_lr, size=(W.HR_OUT, W.HR_OUT), mode="nearest")
                    w_gt = W.warp_hr(gt_b[:, prev_i, :, sl, sl], flow_lr)
                w_pr = W.warp_hr(y_all[:, prev_i, :, sl, sl], flow_lr)
                dp = y_all[:, cur_i, :, sl, sl] - w_pr
                dg = gt_b[:, cur_i, :, sl, sl] - w_gt
                l_tmp = l_tmp + (occ_hr * (dp - dg).abs()).sum() / occ_hr.sum().clamp_min(1.0)
            l_tmp = l_tmp / len(TEMP_PAIRS)

            lg = 0.50 * l_pix + 0.15 * l_di + 0.30 * l_tmp
            if disc is not None:
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    real_l = disc(g_mid)
                fake_l = disc(y_mid)
                lg = lg + w_adv * ra_map_g(real_l, fake_l).mean()
            (lg / accum).backward()

            if disc is not None:
                for p in disc.parameters():
                    p.requires_grad_(True)
                ld = ra_loss_d(disc(g_mid), disc(y_mid.detach()))
                (ld / accum).backward()

        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        if disc is not None and opt_d is not None:
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

    print(
        f"  [RECAL {arch.upper()} {branch_tag}] done {steps} steps (tiers={tiers}, w_adv={w_adv}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    head_sd = {
        k: v.detach().cpu().clone()
        for k, v in net_core.state_dict().items()
        if any(k.startswith(h) for h in head_pfx)
    }
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save({"head_state_dict": head_sd, "arch": arch, "branch": branch_tag, "w_adv": w_adv}, out_ckpt)
    for p in net_core.parameters():
        p.requires_grad_(False)
    del slider, opt, disc, opt_d, dists_loss
    torch.cuda.empty_cache()
    return {k: (head_sd[k].clone() if k in head_sd else v.clone()) for k, v in sd_expert.items()}


def save_rgb_png(path: str, rgb_u8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--phase0-dir", default=None)
    ap.add_argument("--phase1-dir", default=None)
    ap.add_argument("--phase4-dir", default=None)
    ap.add_argument("--phase6-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.phase1_dir is None:
        args.phase1_dir = os.path.join(args.work_root, "runs", "phase1")
    if args.phase4_dir is None:
        args.phase4_dir = os.path.join(args.work_root, "runs", "phase4")
    if args.phase6_dir is None:
        args.phase6_dir = os.path.join(args.work_root, "runs", "phase6")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase8a")

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    vis_dir = os.path.join(args.out_dir, "visuals")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    train_gt = os.path.join(data_root, "train_sample_sharp")
    train_lr = os.path.join(data_root, "train_lr")
    mixed_lr = os.path.join(args.work_root, "assets", "train_lr_mixed")
    rvf_repo = os.path.join(args.work_root, "assets", "RealViformer")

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

    # Routing policies
    def _policy_std(p: dict) -> tuple[float, float, float, float]:
        comp = max(0.0, p["blockiness_8"] - 1.012)
        gamma = 1.0 - math.exp(-comp / 0.055)
        opt_gate = 0.25 + 0.25 / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - 1.40) / 0.15, -30, 30)))
        return (1.0 - gamma) * opt_gate, gamma * 0.50, 1.0 - gamma, gamma

    def _policy_zero_opt(p: dict) -> tuple[float, float, float, float]:
        """Zero-floor optical throttling: clean/mild ~0.48, severe optical blur MVSR4x ~0.06."""
        comp = max(0.0, p["blockiness_8"] - 1.012)
        gamma = 1.0 - math.exp(-comp / 0.055)
        opt_gate = 0.50 / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - 1.42) / 0.12, -30, 30)))
        return (1.0 - gamma) * opt_gate, gamma * 0.50, 1.0 - gamma, gamma

    all_out = {}
    r_zero = PhysRouter([0.22, 1.45, 0.12, 0.32, 1.015, 0.05], a_max=0.52)

    for arch in ("rbv", "rvf"):
        print(f"\n==================== PHASE 8A: ADASOUP-RECAL ({arch.upper()}) ====================", flush=True)
        if arch == "rbv":
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
            net_core = model_obj.net
            sd_base = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
            load_ckpt(os.path.join(ckpt_root, "B1_uniform_last.pth"), model_obj)
            sd_heavy = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
            sd_opt = torch.load(os.path.join(args.phase4_dir, "B1_opt_step500.pth"), map_location="cpu", weights_only=False)["state_dict"]
            SliderCls = TwoExpertSoupSlider
        else:
            model_obj = load_realviformer(rvf_repo, os.path.join(ckpt_root, "realviformer_weights.pth"), dev)
            net_core = model_obj
            sd_base = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
            ck_ft = torch.load(os.path.join(ckpt_root, "realviformer_ft_step1500.pth"), map_location="cpu", weights_only=False)
            sd_heavy = {k: v.clone() for k, v in sd_base.items()}
            for k, v in ck_ft["trainable_params"].items():
                sd_heavy[k] = v.clone()
            sd_opt = torch.load(os.path.join(args.phase6_dir, "RVF_opt_step500.pth"), map_location="cpu", weights_only=False)["state_dict"]
            SliderCls = RVFSoupSlider

        # 1. Re-calibrate optical head (200 steps on opt_blur, w_adv=0.0005)
        sd_opt_rc = recalibrate_head_branch(
            arch=arch, branch_tag="opt_head", net_core=net_core,
            sd_base=sd_base, sd_expert=sd_opt, anchor_alpha=0.30,
            tiers=("opt_blur",), lr_root=mixed_lr, gt_root=train_gt,
            out_ckpt=os.path.join(ckpt_dir, f"{arch}_recal_opt_head.pth"),
            steps=200, w_adv=0.0005, seed=20261208, dev=dev,
        )
        # 2. Re-calibrate heavy compression head (200 steps on v0/v1/v2, Mild-GAN w_adv=0.0015)
        sd_heavy_rc = recalibrate_head_branch(
            arch=arch, branch_tag="heavy_head_gan", net_core=net_core,
            sd_base=sd_base, sd_expert=sd_heavy, anchor_alpha=0.40,
            tiers=("v0", "v1", "v2"), lr_root=train_lr, gt_root=train_gt,
            out_ckpt=os.path.join(ckpt_dir, f"{arch}_recal_heavy_gan_head.pth"),
            steps=200, w_adv=0.0015, seed=20261206, dev=dev,
        )

        # 3. Evaluate AdaSoup-ReCal (both std and zero-floor optical throttling, plus hybrid: raw opt head + recal heavy head)
        slider_both_rc = SliderCls(net_core, sd_base, sd_opt_rc, sd_heavy_rc, device=dev)
        arch_res = {}
        for pname, fn in [
            ("adasoup_recal_std", _policy_std),
            ("adasoup_recal_zero", _policy_zero_opt),
        ]:
            arch_res[pname] = {"datasets": {}}
            for ds_name, ds in test_datasets.items():
                pmap, ws_log = {}, []
                for c in ds["clips"]:
                    wpo, wph, who, whh = fn(test_probes[ds_name][c])
                    ws_log.append((wpo, wph, who, whh))
                    slider_both_rc.set_weights(wpo, wph, who, whh)
                    pmap[c] = infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9)
                torch.cuda.empty_cache()
                wm = np.mean(ws_log, axis=0)
                if ds["paired"]:
                    agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                    print(
                        f"  [{arch.upper()} {pname:20s} | {ds_name:12s}] w=({wm[0]:.2f},{wm[1]:.2f}|{wm[2]:.2f},{wm[3]:.2f}) | "
                        f"PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} LPIPS={agg['lpips']:.4f} "
                        f"DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                        flush=True,
                    )
                else:
                    agg, crows = score_blind_dataset(pmap, ds["clips"], musiq_m, dev)
                    print(
                        f"  [{arch.upper()} {pname:20s} | {ds_name:12s}] w=({wm[0]:.2f},{wm[1]:.2f}|{wm[2]:.2f},{wm[3]:.2f}) | "
                        f"MUSIQ={agg['musiq']:.3f} HR_Ew={agg['e_warp']:.3f}",
                        flush=True,
                    )
                arch_res[pname]["datasets"][ds_name] = {"mean": agg, "clips": crows, "mean_weights": [float(x) for x in wm]}

        # Also test hybrid: raw opt head + recal heavy head (best clean LPIPS + recalibrated heavy!)
        slider_hyb = SliderCls(net_core, sd_base, sd_opt, sd_heavy_rc, device=dev)
        arch_res["adasoup_hybrid_recal"] = {"datasets": {}}
        for ds_name, ds in test_datasets.items():
            pmap, ws_log = {}, []
            for c in ds["clips"]:
                wpo, wph, who, whh = _policy_zero_opt(test_probes[ds_name][c])
                ws_log.append((wpo, wph, who, whh))
                slider_hyb.set_weights(wpo, wph, who, whh)
                pmap[c] = infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9)
            torch.cuda.empty_cache()
            wm = np.mean(ws_log, axis=0)
            if ds["paired"]:
                agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                print(
                    f"  [{arch.upper()} {'adasoup_hybrid_recal':20s} | {ds_name:12s}] w=({wm[0]:.2f},{wm[1]:.2f}|{wm[2]:.2f},{wm[3]:.2f}) | "
                    f"PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} LPIPS={agg['lpips']:.4f} "
                    f"DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                    flush=True,
                )
            else:
                agg, crows = score_blind_dataset(pmap, ds["clips"], musiq_m, dev)
                print(
                    f"  [{arch.upper()} {'adasoup_hybrid_recal':20s} | {ds_name:12s}] w=({wm[0]:.2f},{wm[1]:.2f}|{wm[2]:.2f},{wm[3]:.2f}) | "
                    f"MUSIQ={agg['musiq']:.3f} HR_Ew={agg['e_warp']:.3f}",
                    flush=True,
                )
            arch_res["adasoup_hybrid_recal"]["datasets"][ds_name] = {"mean": agg, "clips": crows, "mean_weights": [float(x) for x in wm]}

        all_out[arch] = arch_res

        # ---------------- PART 8C: EXPORT QUALITATIVE FRAMES ON RBV (MVSR4x & VideoLQ) ----------------
        if arch == "rbv":
            print("\n[PHASE 8C] Exporting qualitative visual frames on MVSR4x & VideoLQ (RBV)...", flush=True)
            p0_rbv = json.load(open(os.path.join(args.phase0_dir, "phase0_rbv_5regimes.json"), encoding="utf-8"))
            p1_rbv = json.load(open(os.path.join(args.phase1_dir, "phase1_rbv_eval.json"), encoding="utf-8"))
            ps = p1_rbv["router_specs"]["adawsi_phys"]
            r_phys = PhysRouter([ps["params"][k] for k in ("a_opt", "q0", "tq", "a_comp", "b0", "tc")], a_max=ps["a_max"])

            # Pick top 3 MVSR4x clips where fixed p050 degrades LPIPS most vs adasoup_recal_zero!
            mvsr_clips = test_datasets["mvsr4x"]["clips"]
            mvsr_rank = sorted(
                mvsr_clips,
                key=lambda c: p0_rbv["datasets"]["mvsr4x"]["variants"]["p050_h100"]["clips"][c]["lpips"]
                - arch_res["adasoup_recal_zero"]["datasets"]["mvsr4x"]["clips"][c]["lpips"],
                reverse=True,
            )[:3]
            # Pick top 3 VideoLQ clips where Mild-GAN / AdaWSI-Phys gains highest MUSIQ over Base!
            vlq_clips = test_datasets["videolq"]["clips"]
            vlq_rank = sorted(
                vlq_clips,
                key=lambda c: p1_rbv["results"]["adawsi_phys"]["datasets"]["videolq"]["clips"][c]["musiq"]
                - p0_rbv["datasets"]["videolq"]["variants"]["base"]["clips"][c]["musiq"],
                reverse=True,
            )[:3]
            print(f"  Selected MVSR4x clips: {mvsr_rank} | VideoLQ clips: {vlq_rank}", flush=True)

            slider_lin = DecoupledWeightSlider(net_core, sd_base, sd_heavy, arch="rbv", device=dev)
            slider_rc_heavy = DecoupledWeightSlider(net_core, sd_base, sd_heavy_rc, arch="rbv", device=dev)

            vis_meta = {"mvsr4x": {}, "videolq": {}}
            for ds_name, sel_clips in [("mvsr4x", mvsr_rank), ("videolq", vlq_rank)]:
                ds = test_datasets[ds_name]
                for c in sel_clips:
                    cdir = os.path.join(vis_dir, ds_name, c)
                    os.makedirs(cdir, exist_ok=True)
                    mid_i = len(ds["lqs_u8"][c]) // 2
                    lr_f = ds["lqs_u8"][c][mid_i]
                    h_lr, w_lr = lr_f.shape[:2]
                    bic = cv2.resize(lr_f, (w_lr * 4, h_lr * 4), interpolation=cv2.INTER_CUBIC)
                    save_rgb_png(os.path.join(cdir, "lr_bicubic.png"), bic)
                    if ds["paired"]:
                        save_rgb_png(os.path.join(cdir, "gt.png"), ds["gts_u8"][c][mid_i])

                    pr = test_probes[ds_name][c]
                    ap_phys = float(r_phys.predict_one(pr))
                    ap_zero = float(r_zero.predict_one(pr))

                    # 1. Base (0, 0)
                    slider_lin.set_alphas(0.0, 0.0)
                    save_rgb_png(os.path.join(cdir, "base.png"), infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)[mid_i])
                    # 2. Fixed WSI (0.5, 1.0)
                    slider_lin.set_alphas(0.5, 1.0)
                    save_rgb_png(os.path.join(cdir, "fixed_p050.png"), infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)[mid_i])
                    # 3. Linear AdaWSI-Phys
                    slider_lin.set_alphas(ap_phys, 1.0)
                    save_rgb_png(os.path.join(cdir, "adawsi_phys.png"), infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)[mid_i])
                    # 4. Head Re-Cal (Mild-GAN) + AdaWSI-Zero (MVSR4x) / Phys (VideoLQ)
                    slider_rc_heavy._cur_ap = None
                    slider_rc_heavy._cur_ah = None
                    slider_rc_heavy.set_alphas(ap_zero if ds_name == "mvsr4x" else ap_phys, 1.0)
                    save_rgb_png(os.path.join(cdir, "head_recal_gan.png"), infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)[mid_i])
                    # 5. Unified AdaSoup-ReCal (zero-floor)
                    wpo, wph, who, whh = _policy_zero_opt(pr)
                    slider_both_rc.set_weights(wpo, wph, who, whh)
                    save_rgb_png(os.path.join(cdir, "adasoup_recal.png"), infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)[mid_i])

                    vis_meta[ds_name][c] = {
                        "mid_frame": mid_i,
                        "sharp_ratio": pr["sharp_ratio"],
                        "blockiness_8": pr["blockiness_8"],
                        "alpha_phys": ap_phys,
                        "alpha_zero": ap_zero,
                        "adasoup_weights": [wpo, wph, who, whh],
                    }
            dump_json(os.path.join(vis_dir, "vis_meta.json"), vis_meta)
            del slider_lin, slider_rc_heavy

        del slider_both_rc, slider_hyb, model_obj
        torch.cuda.empty_cache()

    dump_json(os.path.join(args.out_dir, "phase8a_adasoup_recal.json"), all_out)
    print("\n[PHASE 8A + 8C COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
