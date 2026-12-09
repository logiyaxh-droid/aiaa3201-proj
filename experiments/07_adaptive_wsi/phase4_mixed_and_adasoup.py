# -*- coding: utf-8 -*-
"""Phase 4: Mixed-Severity Stage-1 & 3-Endpoint Adaptive Decoupled Weight Soup (AdaSoup-Phys).

Explores two ways to push beyond a single 2nd-order-trained Stage-1 checkpoint
under 1-pass zero-overhead inference across all 5 degradation regimes:
  1. B1_mixed (1,500 steps): single Stage-1 model trained on 75% 2nd-order
     compressed (v0/v1/v2) + 25% uncompressed 1st-order optical PSF blur.
  2. B1_opt (800 steps): lightweight optical-deconvolution specialist trained
     on uncompressed 1st-order optical blur (mild -> strong Gaussian PSF),
     paired with the existing compression specialist B1_uniform into a
     3-Endpoint Adaptive Decoupled Weight Soup (AdaSoup-Phys):
       theta(q, b8) = theta_0
                    + w_opt(q, b8)  * Delta_prop_opt
                    + w_comp(q, b8) * Delta_prop_heavy
                    + (1 - g) * Delta_head_opt + g * Delta_head_heavy
     routed purely by the 2 dimensionless physical probes (sharp_ratio, blockiness_8)
     and synthesized in-place on GPU in ~1 ms (strictly 1-pass inference!).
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
from concurrent.futures import ProcessPoolExecutor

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
from models import warp as W
from models.ua_realbasicvsr import UARBVSR
from phase0_five_regime_probe import (
    ensure_synthetic_regimes,
    infer_clip,
    load_dataset,
    score_blind_dataset,
    score_paired_dataset,
)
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
from weight_slider import DecoupledWeightSlider, RBV_HEAD_PREFIXES, RBV_PROP_PREFIXES
import common as C


def _build_opt_clip(args):
    gt_root, out_tier_dir, clip = args
    src_c = os.path.join(gt_root, clip)
    dst_c = os.path.join(out_tier_dir, clip)
    fnames = sorted(f for f in os.listdir(src_c) if f.endswith(".png"))
    if os.path.isdir(dst_c) and len([f for f in os.listdir(dst_c) if f.endswith(".png")]) == len(fnames):
        return (clip, True)
    os.makedirs(dst_c, exist_ok=True)
    h_int = int(hashlib.sha256(f"train_opt_blur_v1|{clip}".encode()).hexdigest()[:16], 16)
    rng = random.Random(h_int)
    np_rng = np.random.default_rng(h_int)
    # Per-clip optical blur spanning mild to real dual-camera PSF (1.0 .. 3.4)
    sb = rng.uniform(1.0, 3.4)
    sn = rng.uniform(0.4, 2.2) / 255.0
    ksize = int(2 * math.ceil(3 * sb) + 1)
    for fn in fnames:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(src_c, fn)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blurred = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sb, sigmaY=sb, borderType=cv2.BORDER_REFLECT_101)
        h, w = blurred.shape[:2]
        lr = cv2.resize(blurred, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        lr = lr + np_rng.normal(0.0, sn, lr.shape).astype(np.float32)
        u8 = np.clip(lr * 255.0 + 0.5, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(dst_c, fn), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    return (clip, False)


def ensure_mixed_train_lr(train_gt: str, orig_train_lr: str, mixed_lr_root: str):
    """Create mixed_lr_root symlinking v0/v1/v2 and building opt_blur (20 clips x 100f)."""
    os.makedirs(mixed_lr_root, exist_ok=True)
    for tier in ("v0", "v1", "v2"):
        dst = os.path.join(mixed_lr_root, tier)
        if not os.path.exists(dst):
            os.symlink(os.path.join(orig_train_lr, tier), dst)
    opt_dir = os.path.join(mixed_lr_root, "opt_blur")
    clips = sorted(d for d in os.listdir(train_gt) if os.path.isdir(os.path.join(train_gt, d)))
    jobs = [(train_gt, opt_dir, c) for c in clips]
    t0 = time.time()
    n_skip = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for _, sk in ex.map(_build_opt_clip, jobs):
            if sk:
                n_skip += 1
    print(f"[MIXED LR] opt_blur ready ({len(clips)} clips x 100f, skipped={n_skip}) in {time.time()-t0:.1f}s", flush=True)


def train_rbv_expert(
    tag: str,
    rbv_base_ckpt: str,
    tiers: tuple[str, ...],
    lr_root: str,
    gt_root: str,
    out_ckpt: str,
    steps: int,
    lr: float = 3e-5,
    w_pix: float = 0.50,
    w_dists: float = 0.15,
    w_temp: float = 0.30,
    w_adv: float = 0.003,
    seed: int = 20261206,
    dev: str = "cuda",
) -> dict[str, torch.Tensor]:
    if os.path.isfile(out_ckpt):
        print(f"[TRAIN {tag}] Loading cached checkpoint {out_ckpt}", flush=True)
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        return ck["state_dict"]

    print(f"[TRAIN {tag}] steps={steps} tiers={tiers} w_adv={w_adv} lr={lr}", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base_ckpt)
    net = model.net
    opt = torch.optim.Adam(model.trainable_parameters(), lr=lr, betas=(0.9, 0.99))
    disc = sn_discriminator(dev) if w_adv > 0 else None
    opt_d = torch.optim.Adam(disc.parameters(), lr=5e-5, betas=(0.9, 0.99)) if disc is not None else None
    if disc is not None:
        disc.train()

    ds = Window5(tiers=tiers, length=100000, seed=seed, lr_root=lr_root, gt_root=gt_root)
    dists_loss = DistsLoss(dev)
    sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
    mb, accum = 2, 4
    t0 = time.time()

    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1, steps, warmup=min(100, steps // 10), base=lr, floor=5e-6)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if opt_d is not None:
            for pg in opt_d.param_groups:
                pg["lr"] = cur_lr * (5.0 / 3.0)

        opt.zero_grad(set_to_none=True)
        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True)

        acc_pix = acc_ds = acc_tmp = acc_adv = 0.0
        for off in range(accum):
            idx = [(step * accum + off) * mb + i for i in range(mb)]
            batch = collate([ds[i] for i in idx])
            lr5 = batch["lr5"].to(dev)
            gt5 = batch["gt5"].to(dev)

            with torch.no_grad():
                flows = {
                    (cur_i, prev_i): W.flow_and_occ(net.basicvsr.spynet, lr5[:, cur_i], lr5[:, prev_i], dev)
                    for cur_i, prev_i in TEMP_PAIRS
                }

            pred5 = torch.stack([net(lr5[b]) for b in range(mb)], dim=0)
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

            lg = w_pix * lpix + w_dists * lds + w_temp * ltmp
            if disc is not None:
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    real_l = disc(gm)
                fake_l = disc(pm)
                ladv = ra_map_g(real_l, fake_l).mean()
                lg = lg + w_adv * ladv
                acc_adv += float(ladv.item()) / accum
            (lg / accum).backward()

            if disc is not None:
                for p in disc.parameters():
                    p.requires_grad_(True)
                ld = ra_loss_d(disc(gm), disc(pm.detach())) / accum
                ld.backward()

            acc_pix += float(lpix.item()) / accum
            acc_ds += float(lds.item()) / accum
            acc_tmp += float(ltmp.item()) / accum

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 5.0)
        opt.step()
        if opt_d is not None:
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()

        if step in (1, 100, 250, 500, 800, 1000, 1500) or step == steps:
            print(
                f"  [{tag} step {step:4d}/{steps}] lr={cur_lr:.2e} pix={acc_pix:.4f} "
                f"dists={acc_ds:.4f} tmp={acc_tmp:.4f} adv={acc_adv:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    sd_out = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save({"tag": tag, "steps": steps, "tiers": tiers, "state_dict": sd_out}, out_ckpt)
    del model, disc, opt, opt_d, dists_loss
    torch.cuda.empty_cache()
    return sd_out


class TwoExpertSoupSlider:
    """In-place GPU 3-endpoint weight slider: base + w_opt*Delta_opt + w_heavy*Delta_heavy."""

    def __init__(self, net: torch.nn.Module, sd_base: dict, sd_opt: dict, sd_heavy: dict, device: str = "cuda"):
        self.net = net
        net.load_state_dict(sd_base, strict=True)
        net.to(device).eval()
        self._prop = []
        self._head = []
        for name, p in net.named_parameters():
            if any(name.startswith(pf) for pf in RBV_PROP_PREFIXES):
                b = sd_base[name].to(device=device, dtype=p.dtype).detach().clone()
                d1 = (sd_opt[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
                d2 = (sd_heavy[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
                self._prop.append((p.data, b, d1, d2))
            elif any(name.startswith(pf) for pf in RBV_HEAD_PREFIXES):
                b = sd_base[name].to(device=device, dtype=p.dtype).detach().clone()
                d1 = (sd_opt[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
                d2 = (sd_heavy[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
                self._head.append((p.data, b, d1, d2))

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
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steps-mixed", type=int, default=1000)
    ap.add_argument("--steps-opt", type=int, default=500)
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase4")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    rbv_base = os.path.join(ckpt_root, "RealBasicVSR_x4.pth")
    b1_heavy_ckpt = os.path.join(ckpt_root, "B1_uniform_last.pth")
    train_gt = os.path.join(data_root, "train_sample_sharp")
    train_lr = os.path.join(data_root, "train_lr")
    mixed_lr = os.path.join(args.work_root, "assets", "train_lr_mixed")

    ensure_mixed_train_lr(train_gt, train_lr, mixed_lr)

    # 1. Train B1_mixed (75% compressed + 25% optical blur)
    sd_mixed = train_rbv_expert(
        tag="B1_mixed",
        rbv_base_ckpt=rbv_base,
        tiers=("v0", "v1", "v2", "opt_blur"),
        lr_root=mixed_lr,
        gt_root=train_gt,
        out_ckpt=os.path.join(args.out_dir, f"B1_mixed_step{args.steps_mixed}.pth"),
        steps=args.steps_mixed,
        w_adv=0.003,
        seed=20261206,
        dev=dev,
    )

    # 2. Train B1_opt (pure uncompressed optical-blur specialist, gentle GAN=0.001)
    sd_opt = train_rbv_expert(
        tag="B1_opt",
        rbv_base_ckpt=rbv_base,
        tiers=("opt_blur",),
        lr_root=mixed_lr,
        gt_root=train_gt,
        out_ckpt=os.path.join(args.out_dir, f"B1_opt_step{args.steps_opt}.pth"),
        steps=args.steps_opt,
        w_adv=0.001,
        seed=20261207,
        dev=dev,
    )

    # Load base + existing heavy expert B1_uniform
    model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base)
    sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
    load_ckpt(b1_heavy_ckpt, model_obj)
    sd_heavy = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}

    # Load all 5 unseen test regimes + Phase 0 probes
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

    def eval_single_expert_policies(name_prefix: str, sd_exp: dict, policies: dict):
        slider = DecoupledWeightSlider(model_obj.net, sd_base, sd_exp, arch="rbv", device=dev)
        out_p = {}
        for pname, fn in policies.items():
            full_name = f"{name_prefix}_{pname}"
            out_p[full_name] = {"datasets": {}}
            for ds_name, ds in test_datasets.items():
                pmap = {}
                alphas = []
                for c in ds["clips"]:
                    ap, ah = fn(test_probes[ds_name][c])
                    alphas.append(ap)
                    slider.set_alphas(ap, ah)
                    pmap[c] = infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)
                torch.cuda.empty_cache()
                if ds["paired"]:
                    agg, crows = score_paired_dataset(pmap, ds["gts_u8"], ds["clips"], lp, dists_m, dev)
                    print(
                        f"  [{full_name:22s} | {ds_name:12s}] a={np.mean(alphas):.2f} | "
                        f"PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} LPIPS={agg['lpips']:.4f} "
                        f"DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                        flush=True,
                    )
                else:
                    agg, crows = score_blind_dataset(pmap, ds["clips"], musiq_m, dev)
                    print(
                        f"  [{full_name:22s} | {ds_name:12s}] a={np.mean(alphas):.2f} | "
                        f"MUSIQ={agg['musiq']:.3f} HR_Ew={agg['e_warp']:.3f}",
                        flush=True,
                    )
                out_p[full_name]["datasets"][ds_name] = {"mean": agg, "clips": crows, "alpha_mean": float(np.mean(alphas))}
        return out_p

    # Evaluate B1_mixed and B1_opt standalone decoupled ridges
    def _phys_zero(p):
        comp = max(0.0, p["blockiness_8"] - 1.015)
        opt = 0.22 / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - 1.45) / 0.12, -30, 30)))
        boost = 0.32 * (1.0 - math.exp(-comp / 0.05))
        return float(np.clip(opt + boost, 0.0, 0.52)), 1.0

    print("\n================ EVAL B1_MIXED (1,500 steps) ================", flush=True)
    res_mixed = eval_single_expert_policies(
        "mixed", sd_mixed,
        {
            "p000_h100": lambda p: (0.0, 1.0),
            "p030_h100": lambda p: (0.3, 1.0),
            "p050_h100": lambda p: (0.5, 1.0),
            "adawsi_zero": _phys_zero,
        },
    )

    print("\n================ EVAL B1_OPT (800 steps) ================", flush=True)
    res_opt = eval_single_expert_policies(
        "opt", sd_opt,
        {
            "p000_h100": lambda p: (0.0, 1.0),
            "p030_h100": lambda p: (0.3, 1.0),
            "p050_h100": lambda p: (0.5, 1.0),
        },
    )

    # 3. Evaluate 3-Endpoint Adaptive Decoupled Model Soup (AdaSoup-Phys)
    #    Routes smoothly between Optical Specialist (B1_opt) and Heavy Compression Specialist (B1_uniform)
    #    purely from dimensionless (blockiness_8, sharp_ratio) in 1 single pass!
    print("\n================ EVAL 3-ENDPOINT ADASOUP-PHYS (1-PASS) ================", flush=True)
    soup_slider = TwoExpertSoupSlider(model_obj.net, sd_base, sd_opt, sd_heavy, device=dev)

    def _adasoup_weights(p: dict) -> tuple[float, float, float, float]:
        # Compression probability gamma in [0, 1] from blockiness_8
        comp = max(0.0, p["blockiness_8"] - 1.012)
        gamma = 1.0 - math.exp(-comp / 0.055)  # ~0 on bicubic/mild/mvsr4x, ~0.65 on videolq, ~1.0 on reds_real
        # On uncompressed optical inputs (gamma ~ 0): use optical specialist prop (gentle if heavy blur, moderate if sharp)
        opt_gate = 0.25 + 0.25 / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - 1.40) / 0.15, -30, 30)))
        w_prop_opt = (1.0 - gamma) * opt_gate
        w_prop_heavy = gamma * 0.50
        # Full head interpolation between the two experts (always sums to 1.0!)
        w_head_opt = 1.0 - gamma
        w_head_heavy = gamma
        return w_prop_opt, w_prop_heavy, w_head_opt, w_head_heavy

    def _adasoup_conservative(p: dict) -> tuple[float, float, float, float]:
        # Conservative variant: throttles optical prop more strongly on extreme blur (sharp_ratio < 1.3)
        comp = max(0.0, p["blockiness_8"] - 1.012)
        gamma = 1.0 - math.exp(-comp / 0.055)
        opt_gate = 0.40 / (1.0 + math.exp(-np.clip((p["sharp_ratio"] - 1.35) / 0.12, -30, 30)))
        w_prop_opt = (1.0 - gamma) * opt_gate
        w_prop_heavy = gamma * 0.50
        w_head_opt = 1.0 - gamma
        w_head_heavy = gamma
        return w_prop_opt, w_prop_heavy, w_head_opt, w_head_heavy

    soup_policies = {
        "soup_fixed_50_50": lambda p: (0.20, 0.25, 0.50, 0.50),
        "adasoup_phys": _adasoup_weights,
        "adasoup_phys_cons": _adasoup_conservative,
    }
    res_soup = {}
    for pname, fn in soup_policies.items():
        res_soup[pname] = {"datasets": {}}
        for ds_name, ds in test_datasets.items():
            pmap = {}
            ws_log = []
            for c in ds["clips"]:
                wpo, wph, who, whh = fn(test_probes[ds_name][c])
                ws_log.append((wpo, wph, who, whh))
                soup_slider.set_weights(wpo, wph, who, whh)
                pmap[c] = infer_clip("rbv", model_obj, ds["lqs_t"][c], dev, chunk=9)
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
            res_soup[pname]["datasets"][ds_name] = {"mean": agg, "clips": crows, "mean_weights": [float(x) for x in wm]}

    out_all = {"mixed": res_mixed, "opt": res_opt, "soup": res_soup}
    out_path = os.path.join(args.out_dir, "phase4_mixed_and_adasoup_rbv.json")
    dump_json(out_path, out_all)
    print(f"\n[PHASE 4 COMPLETE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
