# -*- coding: utf-8 -*-
"""Phase 6: Cross-Architecture AdaSoup-Phys (RealViformer) & Mild-GAN Head Re-Calibration Sweep.

Two targeted upgrades on RTX 4090:
  Part A (Mild-GAN Head Re-Calibration Sweep, ~6 min total):
    Phase 3 proved 200-step GAN-free Head Re-Cal solves the 1-pass MVSR4x LPIPS
    barrier on BOTH RBV & RVF and beats 2-pass Out(0.5) on REDS-Real, while
    slightly softening blind VideoLQ MUSIQ. We sweep w_adv in {0.0005, 0.0015}
    during 200-step head-only recalibration (0.32-0.34M params) on BOTH RBV and
    RVF to find the Pareto sweet spot preserving MVSR4x + REDS-Real dominance
    while recovering VideoLQ MUSIQ & clean LPIPS!

  Part B (Cross-Architecture 3-Endpoint AdaSoup-Phys on RealViformer, ~16 min):
    Trains a 500-step optical-deconvolution specialist RVF_opt on uncompressed
    1st-order optical blur (opt_blur) and evaluates 3-Endpoint AdaSoup-Phys on
    RealViformer across all 5 unseen test regimes, establishing cross-architecture
    (CNN + Transformer) validity of AdaSoup-Phys!
"""
from __future__ import annotations

import argparse
import json
import math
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
from run_s11_realviformer_wsi import load_realviformer, param_group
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
from weight_slider import DecoupledWeightSlider, RBV_HEAD_PREFIXES, RVF_FROZEN_PREFIXES, RVF_HEAD_PREFIXES
import common as C


def recalibrate_head_with_gan(
    arch: str,
    net_core: torch.nn.Module,
    slider: DecoupledWeightSlider,
    anchor_alpha: float,
    train_lr_root: str,
    train_gt_root: str,
    steps: int,
    w_adv: float,
    dev: str,
) -> dict[str, torch.Tensor]:
    """200-step head-only recalibration with controllable mild RaGAN weight."""
    slider.set_alphas(anchor_alpha, 1.0)
    head_pfx = RBV_HEAD_PREFIXES if arch == "rbv" else RVF_HEAD_PREFIXES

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
                ld = ra_loss_d(disc(g_mid), disc(y_mid.detach())) / accum
                ld.backward()

        torch.nn.utils.clip_grad_norm_(head_params, 2.0)
        opt.step()
        if opt_d is not None:
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()

    print(f"  [RECAL {arch.upper()} w_adv={w_adv}] done {steps} steps in {time.time()-t0:.1f}s", flush=True)
    for p in net_core.parameters():
        p.requires_grad_(False)
    net_core.eval()
    sd_out = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
    del disc, opt, opt_d, dists_loss
    torch.cuda.empty_cache()
    return sd_out


def train_rvf_opt(
    rvf_repo: str,
    rvf_base_ckpt: str,
    mixed_lr_root: str,
    gt_root: str,
    out_ckpt: str,
    steps: int = 500,
    dev: str = "cuda",
) -> dict[str, torch.Tensor]:
    if os.path.isfile(out_ckpt):
        print(f"[TRAIN RVF_opt] Loading cached {out_ckpt}", flush=True)
        return torch.load(out_ckpt, map_location="cpu", weights_only=False)["state_dict"]

    print(f"[TRAIN RVF_opt] steps={steps} tier=opt_blur w_adv=0.001 lr=3e-5", flush=True)
    torch.manual_seed(20261208)
    np.random.seed(20261208)
    random.seed(20261208)

    net = load_realviformer(rvf_repo, rvf_base_ckpt, dev)
    tr_params = []
    for name, p in net.named_parameters():
        if param_group(name) == "frozen":
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            tr_params.append(p)
    net.spynet.eval()

    opt = torch.optim.Adam(tr_params, lr=3e-5, betas=(0.9, 0.99))
    disc = sn_discriminator(dev)
    disc.train()
    opt_d = torch.optim.Adam(disc.parameters(), lr=5e-5, betas=(0.9, 0.99))
    dists_loss = DistsLoss(dev)
    ds = Window5(tiers=("opt_blur",), length=100000, seed=20261208, lr_root=mixed_lr_root, gt_root=gt_root)
    sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
    mb, accum = 2, 4
    t0 = time.time()

    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1, steps, warmup=50, base=3e-5, floor=5e-6)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_d.param_groups:
            pg["lr"] = cur_lr * (5.0 / 3.0)
        opt.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        acc_pix = acc_ds = 0.0
        for off in range(accum):
            idx = [(step * accum + off) * mb + i for i in range(mb)]
            batch = collate([ds[i] for i in idx])
            lr5, gt5 = batch["lr5"].to(dev), batch["gt5"].to(dev)
            with torch.no_grad():
                flows = {
                    (cur_i, prev_i): W.flow_and_occ(net.spynet, lr5[:, cur_i], lr5[:, prev_i], dev)
                    for cur_i, prev_i in TEMP_PAIRS
                }
            pred5 = net(lr5)
            pred_c = pred5[:, :, :, sl, sl]
            gt_c = gt5[:, :, :, sl, sl]
            pm = pred_c[:, MID].reshape(-1, 3, W.HR_OUT, W.HR_OUT)
            gm = gt_c[:, MID].reshape(-1, 3, W.HR_OUT, W.HR_OUT)

            lpix = charbonnier(pm, gm).mean()
            lds = dists_loss(pm.clamp(0, 1), gm.clamp(0, 1))
            ltmp = pred5.new_tensor(0.0)
            for cur_i, prev_i in TEMP_PAIRS:
                fl, occ = flows[(cur_i, prev_i)]
                occ_hr = F.interpolate(occ, size=(W.HR_OUT, W.HR_OUT), mode="nearest")
                dp = pred_c[:, cur_i] - W.warp_hr(pred_c[:, prev_i], fl)
                dg = gt_c[:, cur_i] - W.warp_hr(gt_c[:, prev_i], fl)
                ltmp = ltmp + (occ_hr * (dp - dg).abs()).sum() / occ_hr.sum().clamp_min(1.0)
            ltmp = ltmp / len(TEMP_PAIRS)

            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                real_l = disc(gm)
            fake_l = disc(pm)
            ladv = ra_map_g(real_l, fake_l).mean()
            ((0.50 * lpix + 0.15 * lds + 0.30 * ltmp + 0.001 * ladv) / accum).backward()

            for p in disc.parameters():
                p.requires_grad_(True)
            (ra_loss_d(disc(gm), disc(pm.detach())) / accum).backward()

            acc_pix += float(lpix.item()) / accum
            acc_ds += float(lds.item()) / accum

        torch.nn.utils.clip_grad_norm_(tr_params, 5.0)
        opt.step()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
        opt_d.step()

        if step in (1, 100, 250, 500) or step == steps:
            print(f"  [RVF_opt step {step:3d}/{steps}] lr={cur_lr:.2e} pix={acc_pix:.4f} dists={acc_ds:.4f} ({time.time()-t0:.1f}s)", flush=True)

    sd_out = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save({"tag": "RVF_opt", "steps": steps, "state_dict": sd_out}, out_ckpt)
    del net, disc, opt, opt_d, dists_loss
    torch.cuda.empty_cache()
    return sd_out


class RVFSoupSlider:
    """In-place GPU 3-endpoint weight slider for RealViformer."""

    def __init__(self, net: torch.nn.Module, sd_base: dict, sd_opt: dict, sd_heavy: dict, device: str = "cuda"):
        self.net = net
        net.load_state_dict(sd_base, strict=True)
        net.to(device).eval()
        self._prop = []
        self._head = []
        for name, p in net.named_parameters():
            if any(name.startswith(pf) for pf in RVF_FROZEN_PREFIXES):
                continue
            b = sd_base[name].to(device=device, dtype=p.dtype).detach().clone()
            d1 = (sd_opt[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
            d2 = (sd_heavy[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
            if any(name.startswith(pf) for pf in RVF_HEAD_PREFIXES):
                self._head.append((p.data, b, d1, d2))
            else:
                self._prop.append((p.data, b, d1, d2))

    @torch.no_grad()
    def set_weights(self, w_prop_opt: float, w_prop_heavy: float, w_head_opt: float, w_head_heavy: float) -> None:
        for p_data, b, d1, d2 in self._prop:
            p_data.copy_(b)
            if w_prop_opt != 0.0:
                p_data.add_(d1, alpha=float(w_prop_opt))
            if w_prop_heavy != 0.0:
                p_data.add_(d2, alpha=float(w_prop_heavy))
        for p_data, b, d1, d2 in self._head:
            p_data.copy_(b)
            if w_head_opt != 0.0:
                p_data.add_(d1, alpha=float(w_head_opt))
            if w_head_heavy != 0.0:
                p_data.add_(d2, alpha=float(w_head_heavy))


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--phase0-dir", default=None)
    ap.add_argument("--phase1-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.phase1_dir is None:
        args.phase1_dir = os.path.join(args.work_root, "runs", "phase1")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase6")

    os.makedirs(args.out_dir, exist_ok=True)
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

    # ---------------- PART A: Mild-GAN Head Re-Cal Sweep (RBV + RVF) ----------------
    recal_gan_out = {}
    r_zero = PhysRouter([0.22, 1.45, 0.12, 0.32, 1.015, 0.05], a_max=0.52)

    for arch in ("rbv", "rvf"):
        print(f"\n================ PART A: MILD-GAN HEAD RE-CAL ({arch.upper()}) ================", flush=True)
        if arch == "rbv":
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            load_ckpt(os.path.join(ckpt_root, "B1_uniform_last.pth"), model_obj)
            sd_ft = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            net_core = model_obj.net
            head_pfx = RBV_HEAD_PREFIXES
        else:
            model_obj = load_realviformer(rvf_repo, os.path.join(ckpt_root, "realviformer_weights.pth"), dev)
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.state_dict().items()}
            ck_ft = torch.load(os.path.join(ckpt_root, "realviformer_ft_step1500.pth"), map_location="cpu", weights_only=False)
            sd_ft = {k: v.clone() for k, v in sd_base.items()}
            for k, v in ck_ft["trainable_params"].items():
                sd_ft[k] = v.clone()
            net_core = model_obj
            head_pfx = RVF_HEAD_PREFIXES

        p1 = json.load(open(os.path.join(args.phase1_dir, f"phase1_{arch}_eval.json"), encoding="utf-8"))
        ps = p1["router_specs"]["adawsi_phys"]
        r_phys = PhysRouter([ps["params"][k] for k in ("a_opt", "q0", "tq", "a_comp", "b0", "tc")], a_max=ps["a_max"])

        recal_gan_out[arch] = {}
        for w_adv in (0.0005, 0.0015):
            slider_orig = DecoupledWeightSlider(net_core, sd_base, sd_ft, arch=arch, device=dev)
            sd_rc = recalibrate_head_with_gan(arch, net_core, slider_orig, 0.4, train_lr, train_gt, 200, w_adv, dev)
            sd_ft_rc = {k: (sd_rc[k].clone() if any(k.startswith(h) for h in head_pfx) else v.clone()) for k, v in sd_ft.items()}
            slider_rc = DecoupledWeightSlider(net_core, sd_base, sd_ft_rc, arch=arch, device=dev)

            tag = f"gan_{str(w_adv).replace('.', '')}"
            recal_gan_out[arch][tag] = {}
            for rname, router in (("adawsi_phys", r_phys), ("adawsi_zero", r_zero)):
                amap = {ds: {c: router.predict_one(test_probes[ds][c]) for c in test_datasets[ds]["clips"]} for ds in test_datasets}
                recal_gan_out[arch][tag][rname] = eval_router_true_inference(
                    f"{arch}_{tag}_{rname}", amap, arch, model_obj, slider_rc, test_datasets, lp, dists_m, musiq_m, dev
                )
            del slider_orig, slider_rc
            torch.cuda.empty_cache()

        del model_obj
        torch.cuda.empty_cache()

    dump_json(os.path.join(args.out_dir, "phase6a_mild_gan_head_recal.json"), recal_gan_out)

    # ---------------- PART B: Cross-Arch 3-Endpoint AdaSoup-Phys on RealViformer ----------------
    print("\n================ PART B: RVF 3-ENDPOINT ADASOUP-PHYS ================", flush=True)
    rvf_base = os.path.join(ckpt_root, "realviformer_weights.pth")
    sd_rvf_opt = train_rvf_opt(
        rvf_repo, rvf_base, mixed_lr, train_gt,
        os.path.join(args.out_dir, "RVF_opt_step500.pth"), steps=500, dev=dev
    )

    rvf_net = load_realviformer(rvf_repo, rvf_base, dev)
    sd_rvf_base = {k: v.detach().cpu().clone() for k, v in rvf_net.state_dict().items()}
    ck_ft = torch.load(os.path.join(ckpt_root, "realviformer_ft_step1500.pth"), map_location="cpu", weights_only=False)
    sd_rvf_heavy = {k: v.clone() for k, v in sd_rvf_base.items()}
    for k, v in ck_ft["trainable_params"].items():
        sd_rvf_heavy[k] = v.clone()

    soup_slider = RVFSoupSlider(rvf_net, sd_rvf_base, sd_rvf_opt, sd_rvf_heavy, device=dev)

    def _adasoup_rvf(p: dict) -> tuple[float, float, float, float]:
        comp = max(0.0, p["blockiness_8"] - 1.012)
        gamma = 1.0 - math.exp(-comp / 0.055)
        opt_gate = 0.25 + 0.25 / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - 1.40) / 0.15, -30, 30)))
        return (1.0 - gamma) * opt_gate, gamma * 0.50, 1.0 - gamma, gamma

    soup_policies = {
        "rvf_opt_p030": lambda p: (0.30, 0.0, 1.0, 0.0),
        "rvf_opt_p050": lambda p: (0.50, 0.0, 1.0, 0.0),
        "rvf_soup_fixed_50_50": lambda p: (0.20, 0.25, 0.50, 0.50),
        "rvf_adasoup_phys": _adasoup_rvf,
    }
    rvf_soup_out = {}
    for pname, fn in soup_policies.items():
        rvf_soup_out[pname] = {"datasets": {}}
        for ds_name, ds in test_datasets.items():
            pmap, ws_log = {}, []
            for c in ds["clips"]:
                wpo, wph, who, whh = fn(test_probes[ds_name][c])
                ws_log.append((wpo, wph, who, whh))
                soup_slider.set_weights(wpo, wph, who, whh)
                pmap[c] = infer_clip("rvf", rvf_net, ds["lqs_t"][c], dev, chunk=9)
            torch.cuda.empty_cache()
            wm = np.mean(ws_log, axis=0)
            if ds["paired"]:
                agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                print(
                    f"  [{pname:22s} | {ds_name:12s}] w=({wm[0]:.2f},{wm[1]:.2f}|{wm[2]:.2f},{wm[3]:.2f}) | "
                    f"PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} LPIPS={agg['lpips']:.4f} "
                    f"DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                    flush=True,
                )
            else:
                agg, crows = score_blind_dataset(pmap, ds["clips"], musiq_m, dev)
                print(
                    f"  [{pname:22s} | {ds_name:12s}] w=({wm[0]:.2f},{wm[1]:.2f}|{wm[2]:.2f},{wm[3]:.2f}) | "
                    f"MUSIQ={agg['musiq']:.3f} HR_Ew={agg['e_warp']:.3f}",
                    flush=True,
                )
            rvf_soup_out[pname]["datasets"][ds_name] = {"mean": agg, "clips": crows, "mean_weights": [float(x) for x in wm]}

    dump_json(os.path.join(args.out_dir, "phase6b_rvf_adasoup.json"), rvf_soup_out)
    print("\n[PHASE 6 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
