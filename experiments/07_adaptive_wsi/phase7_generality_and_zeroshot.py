# -*- coding: utf-8 -*-
"""Phase 7: Loss-Agnostic Generality (VGG-19 5x5) & 100% Zero-Shot Cross-Source Proof.

Preempts the two strongest mechanistic/fairness objections to Decoupled WSI:

Part A (Loss-Agnostic Proof — Zero DISTS in Training Loss):
  Train RealBasicVSR Stage-1 (1,000 steps) replacing DISTS entirely with
  multi-layer VGG-19 feature L1 perceptual loss (relu1_2..relu5_4), so that
  BOTH AlexNet LPIPS and DISTS are 100% independent of the training objective.
  Scan the complete 5x5 (alpha_prop, alpha_head) grid on REDS-Real (30x9f)
  plus key checkpoints on MVSR4x (15x5f) and VideoLQ (50x5f) to prove that
  the asymmetric decoupling law (alpha_head > alpha_prop) is an intrinsic
  architectural property rather than a DISTS-loss artifact.

Part B (100% Zero-Shot Cross-Source Fairness Proof — Zero REDS Training Frames):
  Construct 2nd-order degraded training pairs (v0/v1/v2) strictly from the
  5 unseen handheld smartphone videos (wild_100f_gt: A_traffic..E_night_sign,
  500 frames total, ZERO REDS scenes). Fine-tune RealBasicVSR for 1,000 steps
  (plus optional 200-step head re-calibration) strictly on smartphone Wild
  videos, and evaluate 100% zero-shot on REDS-Real (head-to-head against
  zero-shot 5B DOVE and 1.3B OSEDiff), MVSR4x, and VideoLQ.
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
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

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
    infer_clip,
    load_dataset,
    score_blind_dataset,
    score_paired_dataset,
)
from phase1_calibrate_and_eval import PhysRouter
from run_s11_realviformer_wsi import ensure_train_lr
from train_rbv_ft import (
    DistsLoss,
    MID,
    TEMP_PAIRS,
    Window5,
    charbonnier,
    collate,
    lr_at,
    ra_loss_d,
    ra_map_g,
    sn_discriminator,
)
from weight_slider import DecoupledWeightSlider, RBV_HEAD_PREFIXES, RBV_PROP_PREFIXES
import common as C


class VGG19PerceptualLoss(nn.Module):
    """Standard Real-ESRGAN / BasicSR multi-layer VGG-19 L1 perceptual loss.

    Uses cached torchvision VGG-19 weights (zero DISTS, zero AlexNet LPIPS).
    Feature layers (before activation, matching BasicSR default):
      conv1_2 (idx 2), conv2_2 (idx 7), conv3_4 (idx 16), conv4_4 (idx 25), conv5_4 (idx 34)
    """

    def __init__(self, device: str = "cuda"):
        super().__init__()
        vgg = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg
        self.layer_weights = {2: 0.1, 7: 0.1, 16: 1.0, 25: 1.0, 34: 1.0}
        self.max_idx = max(self.layer_weights.keys())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _extract(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        h = (x.float() - self.mean) / self.std
        feats = {}
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            if i in self.layer_weights:
                feats[i] = h
            if i == self.max_idx:
                break
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pf = self._extract(pred.clamp(0.0, 1.0))
        with torch.no_grad():
            tf = self._extract(target.clamp(0.0, 1.0))
        loss = pred.new_tensor(0.0)
        for idx, w in self.layer_weights.items():
            loss = loss + w * F.l1_loss(pf[idx], tf[idx])
        return loss


def make_adawsi_zero() -> PhysRouter:
    """First-principles zero-fit physical controller (identical to Phase 1b/3/6)."""
    return PhysRouter([0.22, 1.45, 0.12, 0.32, 1.015, 0.05], a_max=0.52)


def train_rbv_stage1(
    tag: str,
    rbv_base_ckpt: str,
    lr_root: str,
    gt_root: str,
    out_ckpt: str,
    steps: int = 1000,
    perceptual_mode: str = "dists",
    lr: float = 3e-5,
    w_pix: float = 0.50,
    w_perc: float = 0.15,
    w_temp: float = 0.30,
    w_adv: float = 0.003,
    seed: int = 20261207,
    dev: str = "cuda",
) -> dict[str, torch.Tensor]:
    if os.path.isfile(out_ckpt):
        print(f"[TRAIN {tag}] Loading cached checkpoint {out_ckpt}", flush=True)
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        return ck["state_dict"]

    print(
        f"[TRAIN {tag}] steps={steps} perc={perceptual_mode}(w={w_perc}) "
        f"w_pix={w_pix} w_temp={w_temp} w_adv={w_adv} lr_root={lr_root}",
        flush=True,
    )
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

    ds = Window5(tiers=("v0", "v1", "v2"), length=100000, seed=seed, lr_root=lr_root, gt_root=gt_root)
    print(f"[TRAIN {tag}] Dataset clips={ds.clips} nframes={ds.nframes}", flush=True)
    perc_loss = VGG19PerceptualLoss(dev) if perceptual_mode == "vgg19" else DistsLoss(dev)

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

        acc_pix = acc_perc = acc_tmp = acc_adv = 0.0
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
            lperc = perc_loss(pm.clamp(0, 1), gm.clamp(0, 1))

            ltmp = pred5.new_tensor(0.0)
            for cur_i, prev_i in TEMP_PAIRS:
                fl, occ = flows[(cur_i, prev_i)]
                occ_hr = F.interpolate(occ, size=(W.HR_OUT, W.HR_OUT), mode="nearest")
                dp = pred_c[:, cur_i] - W.warp_hr(pred_c[:, prev_i], fl)
                dg = gt_c[:, cur_i] - W.warp_hr(gt_c[:, prev_i], fl)
                ltmp = ltmp + (occ_hr * (dp - dg).abs()).sum() / occ_hr.sum().clamp_min(1.0)
            ltmp = ltmp / len(TEMP_PAIRS)

            lg = w_pix * lpix + w_perc * lperc + w_temp * ltmp
            ladv_val = 0.0
            if disc is not None:
                for p in disc.parameters():
                    p.requires_grad_(False)
                rl = disc(gm)
                fl_d = disc(pm)
                ladv = ra_map_g(rl, fl_d).mean()
                lg = lg + w_adv * ladv
                ladv_val = float(ladv.item())

            (lg / accum).backward()

            if disc is not None:
                for p in disc.parameters():
                    p.requires_grad_(True)
                ld = ra_loss_d(disc(gm), disc(pm.detach()))
                (ld / accum).backward()

            acc_pix += float(lpix.item()) / accum
            acc_perc += float(lperc.item()) / accum
            acc_tmp += float(ltmp.item()) / accum
            acc_adv += ladv_val / accum

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        if disc is not None and opt_d is not None:
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

        if step in (1, 100, 250, 500, 750, steps):
            print(
                f"  [{tag} step {step:4d}/{steps}] lr={cur_lr:.2e} "
                f"pix={acc_pix:.4f} {perceptual_mode}={acc_perc:.4f} tmp={acc_tmp:.4f} "
                f"adv={acc_adv:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save({"state_dict": sd, "tag": tag, "steps": steps, "perceptual_mode": perceptual_mode}, out_ckpt)
    del model, opt, disc, opt_d, perc_loss
    torch.cuda.empty_cache()
    return sd


def recal_rbv_head(
    tag: str,
    rbv_base_ckpt: str,
    ft_sd: dict[str, torch.Tensor],
    lr_root: str,
    gt_root: str,
    out_ckpt: str,
    steps: int = 200,
    seed: int = 20261207,
    dev: str = "cuda",
) -> dict[str, torch.Tensor]:
    """200-step GAN-free Post-WSI head re-calibration strictly on given lr_root/gt_root."""
    if os.path.isfile(out_ckpt):
        print(f"[RECAL {tag}] Loading cached {out_ckpt}", flush=True)
        return torch.load(out_ckpt, map_location="cpu", weights_only=False)["head_state_dict"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base_ckpt)
    net = model.net
    base_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    slider = DecoupledWeightSlider(net, base_sd, ft_sd, arch="rbv", device=dev)
    slider.set_alphas(0.35, 1.0)

    head_params = []
    for name, p in net.named_parameters():
        is_head = any(name.startswith(pref) for pref in RBV_HEAD_PREFIXES)
        p.requires_grad_(is_head)
        if is_head:
            head_params.append(p)
    print(f"[RECAL {tag}] anchor_ap=0.35 trainable head params={sum(p.numel() for p in head_params):,}", flush=True)

    net.eval()
    opt = torch.optim.Adam(head_params, lr=5e-5, betas=(0.9, 0.99))
    dists_loss = DistsLoss(dev)
    ds = Window5(tiers=("v0", "v1", "v2"), length=50000, seed=seed + 31, lr_root=lr_root, gt_root=gt_root)
    sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
    mb, accum = 2, 4
    t0 = time.time()

    for step in range(1, steps + 1):
        cur_lr = lr_at(step - 1, steps, warmup=20, base=5e-5, floor=5e-6)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        acc_pix = acc_ds = acc_tmp = 0.0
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

            loss = 0.50 * lpix + 0.15 * lds + 0.30 * ltmp
            (loss / accum).backward()
            acc_pix += float(lpix.item()) / accum
            acc_ds += float(lds.item()) / accum
            acc_tmp += float(ltmp.item()) / accum

        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        if step in (1, 50, 100, 150, steps):
            print(
                f"  [{tag} step {step:3d}/{steps}] pix={acc_pix:.4f} dists={acc_ds:.4f} "
                f"tmp={acc_tmp:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    head_sd = {
        k: v.detach().cpu().clone()
        for k, v in net.state_dict().items()
        if any(k.startswith(pref) for pref in RBV_HEAD_PREFIXES)
    }
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save({"head_state_dict": head_sd, "tag": tag, "steps": steps}, out_ckpt)
    del model, opt, dists_loss, slider
    torch.cuda.empty_cache()
    return head_sd


def eval_config(
    model_obj,
    slider: DecoupledWeightSlider,
    ds_name: str,
    ds: dict,
    alpha_fn,
    lpips_net: EM.LPIPS,
    dists_m: C.DistsMetric,
    musiq_m: C.MusiqMetric,
    dev: str,
) -> dict:
    preds = {}
    alphas = {}
    for clip in ds["clips"]:
        ap, ah = alpha_fn(ds_name, clip)
        slider.set_alphas(ap, ah)
        preds[clip] = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=9)
        alphas[clip] = [float(ap), float(ah)]
    torch.cuda.empty_cache()
    if ds["paired"]:
        agg, clip_rows = score_paired_dataset(preds, ds["gts_u8"], ds["clips"], lpips_net, dists_m, dev)
    else:
        agg, clip_rows = score_blind_dataset(preds, ds["clips"], musiq_m, dev)
    return {
        "mean": agg,
        "clips": clip_rows,
        "mean_alpha_prop": float(np.mean([v[0] for v in alphas.values()])),
        "mean_alpha_head": float(np.mean([v[1] for v in alphas.values()])),
    }


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--phase0-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steps-vgg", type=int, default=1000)
    ap.add_argument("--steps-wild", type=int, default=1000)
    ap.add_argument("--recal-steps", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.phase0_dir is None:
        args.phase0_dir = os.path.join(args.work_root, "runs", "phase0")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase7")

    torch.backends.cudnn.benchmark = False
    dev = args.device
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)

    assets = os.path.join(args.work_root, "assets")
    data_root = os.path.join(assets, "data")
    rbv_base_ckpt = os.path.join(assets, "ckpts", "RealBasicVSR_x4.pth")
    reds_train_gt = os.path.join(data_root, "train_sample_sharp")
    reds_train_lr = os.path.join(data_root, "train_lr")
    wild_gt = os.path.join(data_root, "wild_100f_gt")
    wild_lr = os.path.join(args.work_root, "data_cache", "wild_train_lr")

    # Load physical probes from Phase 0
    probes_all = json.load(open(os.path.join(args.phase0_dir, "probes_5regimes.json"), "r", encoding="utf-8"))
    r_zero = make_adawsi_zero()

    # Load evaluation datasets (REDS-Real, MVSR4x, VideoLQ)
    vlq_root = os.path.join(data_root, "vlq_eval")
    if not os.path.isdir(vlq_root) and os.path.isdir(os.path.join(data_root, "data", "vlq_eval")):
        vlq_root = os.path.join(data_root, "data", "vlq_eval")
    datasets = {
        "reds_real": load_dataset(
            "reds_real",
            os.path.join(data_root, "reds_real_c9", "LQ"),
            os.path.join(data_root, "reds_real_c9", "GT"),
        ),
        "mvsr4x": load_dataset(
            "mvsr4x",
            os.path.join(data_root, "mvsr4x", "LQ4x"),
            os.path.join(data_root, "mvsr4x", "GT"),
        ),
        "videolq": load_dataset(
            "videolq",
            vlq_root,
            None,
            max_frames=5,
        ),
    }

    lpips_net = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)
    musiq_m = C.MusiqMetric(device=dev)
    musiq_m.net.to("cpu")

    # =====================================================================
    # PART A: LOSS-AGNOSTIC PROOF (VGG-19 Stage-1 + 5x5 Grid on REDS-Real)
    # =====================================================================
    print("\n" + "=" * 72, flush=True)
    print("PART A: LOSS-AGNOSTIC PROOF (VGG-19 PERCEPTUAL LOSS, ZERO DISTS)", flush=True)
    print("=" * 72, flush=True)

    vgg_ckpt = os.path.join(ckpt_dir, f"B1_vgg19_{args.steps_vgg}.pth")
    vgg_sd = train_rbv_stage1(
        tag="B1_vgg19",
        rbv_base_ckpt=rbv_base_ckpt,
        lr_root=reds_train_lr,
        gt_root=reds_train_gt,
        out_ckpt=vgg_ckpt,
        steps=args.steps_vgg,
        perceptual_mode="vgg19",
        w_pix=0.50,
        w_perc=0.10,
        w_temp=0.30,
        w_adv=0.003,
        seed=20261207,
        dev=dev,
    )

    model = UARBVSR(device=dev, freeze_ref=False, ckpt_path=rbv_base_ckpt)
    net = model.net.eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    slider_vgg = DecoupledWeightSlider(net, base_sd, vgg_sd, arch="rbv", device=dev)

    alphas_5 = [0.0, 0.25, 0.5, 0.75, 1.0]
    grid_5x5 = {}
    t_grid = time.time()
    for ap in alphas_5:
        for ah in alphas_5:
            key = f"p{int(round(ap*100)):03d}_h{int(round(ah*100)):03d}"
            res = eval_config(
                model, slider_vgg, "reds_real", datasets["reds_real"],
                lambda _d, _c, _ap=ap, _ah=ah: (_ap, _ah),
                lpips_net, dists_m, musiq_m, dev,
            )
            grid_5x5[key] = {
                "alpha_prop": ap,
                "alpha_head": ah,
                "mean": res["mean"],
                "clips": res["clips"],
            }
            m = res["mean"]
            print(
                f"  [VGG19 5x5] {key}: PSNR={m['psnr']:.3f} LPIPS={m['lpips']:.4f} "
                f"DISTS={m['dists']:.4f} tLP={m['tlp']:.4f} Ew={m['e_warp']:.3f}",
                flush=True,
            )

    # Also check MVSR4x & VideoLQ for key points of VGG-19 model
    vgg_cross = {}
    for ds_name in ("mvsr4x", "videolq"):
        vgg_cross[ds_name] = {}
        for tag, (ap, ah) in [
            ("base", (0.0, 0.0)),
            ("p000_h100", (0.0, 1.0)),
            ("p050_h050", (0.5, 0.5)),
            ("p050_h100", (0.5, 1.0)),
            ("p100_h100", (1.0, 1.0)),
        ]:
            res = eval_config(
                model, slider_vgg, ds_name, datasets[ds_name],
                lambda _d, _c, _ap=ap, _ah=ah: (_ap, _ah),
                lpips_net, dists_m, musiq_m, dev,
            )
            vgg_cross[ds_name][tag] = res["mean"]
            print(f"  [VGG19 {ds_name}] {tag}: {res['mean']}", flush=True)

    # Compute exact off-diagonal vs diagonal win stats on REDS-Real
    base_m = grid_5x5["p000_h000"]["mean"]
    diag_50 = grid_5x5["p050_h050"]["mean"]
    dec_50_100 = grid_5x5["p050_h100"]["mean"]
    dec_25_100 = grid_5x5["p025_h100"]["mean"]
    part_a_summary = {
        "training": {
            "steps": args.steps_vgg,
            "perceptual_loss": "VGG-19 (relu1_2..relu5_4, zero DISTS, zero LPIPS)",
            "w_pix": 0.50,
            "w_vgg19": 0.10,
            "w_temp": 0.30,
            "w_adv": 0.003,
        },
        "reds_real_5x5": {k: {"alpha_prop": v["alpha_prop"], "alpha_head": v["alpha_head"], "mean": v["mean"]} for k, v in grid_5x5.items()},
        "cross_regime": vgg_cross,
        "key_comparison_reds_real": {
            "base": base_m,
            "diag_050_050": diag_50,
            "dec_025_100": dec_25_100,
            "dec_050_100": dec_50_100,
            "full_100_100": grid_5x5["p100_h100"]["mean"],
            "dec050_beats_diag050_on": {
                "psnr": dec_50_100["psnr"] > diag_50["psnr"],
                "lpips_independent": dec_50_100["lpips"] < diag_50["lpips"],
                "dists_independent": dec_50_100["dists"] < diag_50["dists"],
                "tlp": dec_50_100["tlp"] < diag_50["tlp"],
                "e_warp": dec_50_100["e_warp"] < diag_50["e_warp"],
            },
        },
        "elapsed_grid_sec": round(time.time() - t_grid, 1),
    }
    dump_json(os.path.join(args.out_dir, "part_a_vgg19_5x5.json"), part_a_summary)
    del slider_vgg

    # =====================================================================
    # PART B: 100% ZERO-SHOT CROSS-SOURCE PROOF (TRAINED ONLY ON WILD 5 CLIPS)
    # =====================================================================
    print("\n" + "=" * 72, flush=True)
    print("PART B: 100% ZERO-SHOT CROSS-SOURCE PROOF (WILD SMARTPHONE ONLY)", flush=True)
    print("=" * 72, flush=True)

    ensure_train_lr(wild_gt, wild_lr, seed=20261207, workers=8)
    wild_ckpt = os.path.join(ckpt_dir, f"B1_wild_zs_{args.steps_wild}.pth")
    wild_sd = train_rbv_stage1(
        tag="B1_wild_zs",
        rbv_base_ckpt=rbv_base_ckpt,
        lr_root=wild_lr,
        gt_root=wild_gt,
        out_ckpt=wild_ckpt,
        steps=args.steps_wild,
        perceptual_mode="dists",
        w_pix=0.50,
        w_perc=0.15,
        w_temp=0.30,
        w_adv=0.003,
        seed=20261207,
        dev=dev,
    )

    wild_recal_ckpt = os.path.join(ckpt_dir, f"B1_wild_zs_recal_{args.recal_steps}.pth")
    wild_recal_head_sd = recal_rbv_head(
        tag="B1_wild_recal",
        rbv_base_ckpt=rbv_base_ckpt,
        ft_sd=wild_sd,
        lr_root=wild_lr,
        gt_root=wild_gt,
        out_ckpt=wild_recal_ckpt,
        steps=args.recal_steps,
        seed=20261207,
        dev=dev,
    )

    # Evaluate zero-shot models (without and with wild-only head recal)
    wild_recal_full_sd = {k: v.clone() for k, v in wild_sd.items()}
    for k, v in wild_recal_head_sd.items():
        wild_recal_full_sd[k] = v.clone()

    slider_wild = DecoupledWeightSlider(net, base_sd, wild_sd, arch="rbv", device=dev)
    slider_wild_recal = DecoupledWeightSlider(net, base_sd, wild_recal_full_sd, arch="rbv", device=dev)

    def _adawsi_zero_fn(ds_name: str, clip: str) -> tuple[float, float]:
        pr = probes_all[ds_name][clip]
        return float(r_zero.predict_one(pr)), 1.0

    part_b_results = {
        "training_data": "5 handheld smartphone clips (wild_100f_gt, 500 frames, ZERO REDS frames)",
        "steps_stage1": args.steps_wild,
        "steps_recal": args.recal_steps,
        "regimes": {},
    }

    for ds_name in ("reds_real", "mvsr4x", "videolq"):
        part_b_results["regimes"][ds_name] = {}
        configs = [
            ("base", slider_wild, lambda _d, _c: (0.0, 0.0)),
            ("p000_h100", slider_wild, lambda _d, _c: (0.0, 1.0)),
            ("p025_h100", slider_wild, lambda _d, _c: (0.25, 1.0)),
            ("p050_h050", slider_wild, lambda _d, _c: (0.5, 0.5)),
            ("p050_h100", slider_wild, lambda _d, _c: (0.5, 1.0)),
            ("p100_h100", slider_wild, lambda _d, _c: (1.0, 1.0)),
            ("adawsi_zero", slider_wild, _adawsi_zero_fn),
            ("recal_p000_h100", slider_wild_recal, lambda _d, _c: (0.0, 1.0)),
            ("recal_p050_h100", slider_wild_recal, lambda _d, _c: (0.5, 1.0)),
            ("recal_adawsi_zero", slider_wild_recal, _adawsi_zero_fn),
        ]
        for cfg_name, sl_obj, fn in configs:
            res = eval_config(
                model, sl_obj, ds_name, datasets[ds_name], fn,
                lpips_net, dists_m, musiq_m, dev,
            )
            part_b_results["regimes"][ds_name][cfg_name] = {
                "mean": res["mean"],
                "mean_alpha_prop": res["mean_alpha_prop"],
                "mean_alpha_head": res["mean_alpha_head"],
            }
            print(
                f"  [WILD-ZS {ds_name:9s}] {cfg_name:18s} "
                f"(ap={res['mean_alpha_prop']:.3f}, ah={res['mean_alpha_head']:.2f}): {res['mean']}",
                flush=True,
            )

    dump_json(os.path.join(args.out_dir, "part_b_wild_zeroshot.json"), part_b_results)
    print("\n[PHASE 7 COMPLETE] All outputs saved to", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
