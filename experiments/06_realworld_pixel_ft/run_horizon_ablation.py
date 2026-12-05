# -*- coding: utf-8 -*-
"""Controlled training-horizon ablation (500 / 1500 / 3000 / 5000 steps).

Tests how extending Stage-1 pixel-space fine-tuning affects:
  1. Parameter drift ||Delta theta|| / ||theta_RBV|| (prop vs head)
  2. In-domain REDS-Real c9 (B1, 2-pass Out(0.5), 1-pass Decoupled WSI(0.5, 1.0))
  3. Cross-domain MVSR4x (B1, 2-pass Out(0.5), 1-pass Decoupled WSI(0.4, 1.0))

Uses constant batch-mean weights (w_pix=0.80, w_adv=0.435 matching B1_uniform's
empirical u_mean ~ 0.335) to eliminate redundant reference_forward passes (~2x faster)
while preserving identical loss scaling, optimizer, and dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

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
from eval_weight_interp import (
    aggregate_clip_rows,
    audit_weight_deltas,
    dump_json,
    interpolate_state_dict,
    read_rgb,
    score_clip,
    tensor_to_u8_list,
)
from models import warp as W
from models.ua_realbasicvsr import UARBVSR
from score_reds_real import _e_warp_pair
from train_rbv_ft import (
    DistsLoss,
    TEMP_PAIRS,
    Window5,
    charbonnier,
    collate,
    lr_at,
    ra_loss_d,
    ra_map_g,
    save_ckpt,
    sn_discriminator,
)


def eval_checkpoint_on_reds_and_mvsr(
    model: UARBVSR,
    sd_rbv: dict[str, torch.Tensor],
    sd_ck: dict[str, torch.Tensor],
    reds_lqs: dict[str, torch.Tensor],
    reds_gts: dict[str, list[np.ndarray]],
    reds_ids: dict[str, list[int]],
    reds_gt_caches: dict[str, dict],
    mvsr_lqs: dict[str, torch.Tensor],
    mvsr_gts: dict[str, list[np.ndarray]],
    lp: EM.LPIPS,
    dists: C.DistsMetric,
    dev: str,
) -> dict:
    audit = audit_weight_deltas(sd_rbv, sd_ck)

    def infer_reds(sd):
        model.net.load_state_dict(sd, strict=True)
        model.net.eval()
        out = {}
        with torch.no_grad():
            for c in sorted(reds_lqs):
                y = model.infer_sequence(reds_lqs[c].to(dev), chunk=9)
                out[c] = tensor_to_u8_list(y)
        return out

    def infer_mvsr(sd):
        model.net.load_state_dict(sd, strict=True)
        model.net.eval()
        out = {}
        with torch.no_grad():
            for c in sorted(mvsr_lqs):
                y = model.infer_sequence(mvsr_lqs[c].to(dev), chunk=5)
                out[c] = tensor_to_u8_list(y)
        return out

    def score_reds_all(pmap):
        rows = {
            c: score_clip(pmap[c], reds_gts[c], reds_ids[c], lp, dists, dev, reds_gt_caches[c])
            for c in sorted(pmap)
        }
        return aggregate_clip_rows(rows)

    def score_mvsr_all(pmap):
        psnrs, lps, dss, ews = [], [], [], []
        for c in sorted(pmap):
            preds, gts = pmap[c], mvsr_gts[c]
            pY = np.stack([EM.luma(x) for x in preds])
            gY = np.stack([EM.luma(x) for x in gts])
            psnrs.append(float(EM.psnr_mean(pY, gY)))
            lps.append(float(lp.pair(np.stack(preds), np.stack(gts), bs=3).mean()))
            dss.append(float(dists.per_frame(preds, gts, bs=1).mean()))
            ew_c = []
            for a, b in zip(preds[:-1], preds[1:]):
                e, _, _ = _e_warp_pair(a, b, 3.0)
                if e is not None:
                    ew_c.append(e)
            if ew_c:
                ews.append(float(np.mean(ew_c)))
        return {
            "psnr": float(np.mean(psnrs)),
            "lpips": float(np.mean(lps)),
            "dists": float(np.mean(dss)),
            "e_warp": float(np.mean(ews)) if ews else None,
        }

    # REDS-Real
    r_rbv = infer_reds(sd_rbv)
    r_b1 = infer_reds(sd_ck)
    r_out = {
        c: [np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
            for a, b in zip(r_rbv[c], r_b1[c])]
        for c in r_rbv
    }
    r_wsi = infer_reds(interpolate_state_dict(sd_rbv, sd_ck, 0.5, 1.0))

    # MVSR4x
    m_rbv = infer_mvsr(sd_rbv)
    m_b1 = infer_mvsr(sd_ck)
    m_out = {
        c: [np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
            for a, b in zip(m_rbv[c], m_b1[c])]
        for c in m_rbv
    }
    m_wsi = infer_mvsr(interpolate_state_dict(sd_rbv, sd_ck, 0.4, 1.0))

    # Restore ckpt weights into model before continuing training
    model.net.load_state_dict(sd_ck, strict=True)

    return {
        "rel_l2_total": audit["trainable_total_rel_l2"],
        "rel_l2_conv_last": audit["groups"]["basicvsr.conv_last"]["rel_l2"],
        "rel_l2_fwd": audit["groups"]["basicvsr.forward_resblocks"]["rel_l2"],
        "reds_real": {
            "b1": score_reds_all(r_b1),
            "out_a500": score_reds_all(r_out),
            "wsi_p05_h10": score_reds_all(r_wsi),
        },
        "mvsr4x": {
            "b1": score_mvsr_all(m_b1),
            "out_a500": score_mvsr_all(m_out),
            "wsi_p04_h10": score_mvsr_all(m_wsi),
        },
    }


def plot_horizon(data: dict, out_pdf: str, out_png: str) -> None:
    steps = [0] + sorted(int(k) for k in data["checkpoints"])
    rbv_r = data["rbv_reds"]
    rbv_m = data["rbv_mvsr"]

    def series(branch: str, ds: str, metric: str):
        vals = [rbv_r[metric] if ds == "reds_real" else rbv_m[metric]]
        for s in steps[1:]:
            vals.append(data["checkpoints"][str(s)][ds][branch][metric])
        return vals

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5})
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0), constrained_layout=True)

    # (a) REDS-Real LPIPS vs steps
    ax = axes[0]
    ax.plot(steps, series("b1", "reds_real", "lpips"), "o:", color="#ef4444", label="Stage-1 B1 (1x)")
    ax.plot(steps, series("out_a500", "reds_real", "lpips"), "s-", color="#2563eb", label="Out blend 0.5 (2x)")
    ax.plot(steps, series("wsi_p05_h10", "reds_real", "lpips"), "^-", color="#16a34a", lw=2.0, label="Decoupled WSI (0.5,1.0)")
    ax.axhline(rbv_r["lpips"], color="#64748b", ls="--", lw=1.0, label="RBV baseline")
    ax.set_xlabel("Training steps")
    ax.set_ylabel(r"REDS-Real LPIPS $\downarrow$")
    ax.set_title("(a) In-Domain Perceptual Quality", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8)

    # (b) REDS-Real PSNR vs steps
    ax = axes[1]
    ax.plot(steps, series("b1", "reds_real", "psnr"), "o:", color="#ef4444", label="Stage-1 B1")
    ax.plot(steps, series("out_a500", "reds_real", "psnr"), "s-", color="#2563eb", label="Out blend 0.5")
    ax.plot(steps, series("wsi_p05_h10", "reds_real", "psnr"), "^-", color="#16a34a", lw=2.0, label="Decoupled WSI (0.5,1.0)")
    ax.axhline(rbv_r["psnr"], color="#64748b", ls="--", lw=1.0)
    ax.set_xlabel("Training steps")
    ax.set_ylabel(r"REDS-Real PSNR (dB) $\uparrow$")
    ax.set_title("(b) In-Domain Fidelity & WSI Drift", fontweight="bold")
    ax.grid(alpha=0.25)

    # (c) Unseen MVSR4x LPIPS vs steps
    ax = axes[2]
    ax.plot(steps, series("b1", "mvsr4x", "lpips"), "o:", color="#ef4444", label="Stage-1 B1")
    ax.plot(steps, series("out_a500", "mvsr4x", "lpips"), "s-", color="#2563eb", label="Out blend 0.5")
    ax.plot(steps, series("wsi_p04_h10", "mvsr4x", "lpips"), "^-", color="#16a34a", lw=2.0, label="Decoupled WSI (0.4,1.0)")
    ax.axhline(rbv_m["lpips"], color="#64748b", ls="--", lw=1.0, label="RBV baseline")
    ax.set_xlabel("Training steps")
    ax.set_ylabel(r"MVSR4x LPIPS $\downarrow$ (unseen)")
    ax.set_title("(c) Unseen Dual-Camera Transfer", fontweight="bold")
    ax.grid(alpha=0.25)

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--eval-steps", type=int, nargs="+", default=[500, 1500, 3000, 5000])
    ap.add_argument("--run-dir", default=r"E:\aiaa3201_wsi_tmp\runs\B1_horizon_5k")
    ap.add_argument("--reds-data", default=r"E:\aiaa3201_wsi_tmp\data\reds_real_c9")
    ap.add_argument("--mvsr-data", default=r"E:\aiaa3201_wsi_tmp\data\mvsr4x")
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp", "horizon_ablation.json"))
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Load eval datasets once
    reds_lqs, reds_gts, reds_ids = {}, {}, {}
    for c in sorted(os.listdir(os.path.join(args.reds_data, "GT"))):
        gdir = os.path.join(args.reds_data, "GT", c)
        if not os.path.isdir(gdir):
            continue
        fnames = sorted(f for f in os.listdir(gdir) if f.endswith(".png"))
        reds_ids[c] = [int(os.path.splitext(f)[0]) for f in fnames]
        reds_gts[c] = [read_rgb(os.path.join(gdir, f)) for f in fnames]
        lqs = [read_rgb(os.path.join(args.reds_data, "LQ", c, f)) for f in fnames]
        reds_lqs[c] = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0

    mvsr_lqs, mvsr_gts = {}, {}
    for c in sorted(os.listdir(os.path.join(args.mvsr_data, "GT"))):
        gdir = os.path.join(args.mvsr_data, "GT", c)
        if not os.path.isdir(gdir):
            continue
        fnames = sorted(f for f in os.listdir(gdir) if f.endswith(".png"))
        mvsr_gts[c] = [read_rgb(os.path.join(gdir, f)) for f in fnames]
        lqs = [read_rgb(os.path.join(args.mvsr_data, "LQ4x", c, f)) for f in fnames]
        mvsr_lqs[c] = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0

    model = UARBVSR(dev)
    sd_rbv = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
    lp = EM.LPIPS(device=dev)
    dists_eval = C.DistsMetric(device=dev)
    reds_gt_caches = {c: {} for c in reds_lqs}

    # Baseline RBV reference
    rbv_r_json = json.load(open(os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp", "rbv.json"), encoding="utf-8"))["mean"]
    rbv_m_json = json.load(open(os.path.join(REPO_ROOT, "results", "06_realworld_pixel_ft", "metrics", "weight_interp", "cross_mvsr4x.json"), encoding="utf-8"))["variants"]["rbv"]["mean"]

    summary = {
        "total_steps": args.steps,
        "eval_steps": args.eval_steps,
        "w_pix_const": 0.80,
        "w_adv_const": 0.435,
        "rbv_reds": rbv_r_json,
        "rbv_mvsr": rbv_m_json,
        "checkpoints": {},
    }

    opt = torch.optim.Adam(model.trainable_parameters(), lr=3e-5, betas=(0.9, 0.99))
    disc = sn_discriminator(dev)
    disc.train()
    opt_d = torch.optim.Adam(disc.parameters(), lr=5e-5, betas=(0.9, 0.99))
    dists_loss = DistsLoss(dev)

    ds = Window5(
        tiers=("v0", "v1", "v2"),
        length=10 ** 8,
        seed=args.seed,
        lr_root=r"E:\aiaa3201_wsi_tmp\data\train_lr",
        gt_root=r"E:\aiaa3201_wsi_tmp\data\project1_video_sr\train_sample_sharp",
    )
    mb, accum = 2, 4
    sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
    w_pix_c, w_adv_c = 0.80, 0.435
    eval_set = set(args.eval_steps)
    t0 = time.time()

    def batch_at(s, off):
        idx = [(s * accum + off) * mb + i for i in range(mb)]
        return collate([ds[j] for j in idx])

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        agg = {}
        for m in range(accum):
            b = batch_at(step, m)
            lr5 = b["lr5"].to(dev)
            gt5 = b["gt5"].to(dev)
            B = lr5.shape[0]
            pred = [model.forward_trainable(lr5[bi])[:, :, sl, sl] for bi in range(B)]
            pred = torch.stack(pred, 0)
            gt_c = gt5[:, :, :, sl, sl]

            p_mid = pred[:, 1:4]
            g_mid = gt_c[:, 1:4]
            l_pix = w_pix_c * charbonnier(p_mid, g_mid).mean()
            l_dists = dists_loss(p_mid.reshape(-1, 3, W.HR_OUT, W.HR_OUT),
                                 g_mid.reshape(-1, 3, W.HR_OUT, W.HR_OUT))

            acc_t = []
            for (ti, pi) in TEMP_PAIRS:
                for bi in range(B):
                    flow, occ = W.flow_and_occ(
                        model.net.basicvsr.spynet,
                        lr5[bi, ti:ti + 1], lr5[bi, pi:pi + 1], dev)
                    ph = W.warp_hr(pred[bi, pi:pi + 1], flow)
                    gh = W.warp_hr(gt_c[bi, pi:pi + 1], flow)
                    occ_hr = F.interpolate(occ.float(), size=(W.HR_OUT, W.HR_OUT), mode="nearest")
                    num = (occ_hr * ((pred[bi, ti:ti + 1] - ph) - (gt_c[bi, ti:ti + 1] - gh))).abs().sum()
                    acc_t.append(num / (occ_hr.sum() + 1e-6))
            l_temp = torch.stack(acc_t).mean()

            loss = 0.50 * l_pix + 0.15 * l_dists + 0.30 * l_temp

            for p_ in disc.parameters():
                p_.requires_grad_(False)
            pm = p_mid.reshape(-1, 3, W.HR_OUT, W.HR_OUT)
            gm = g_mid.reshape(-1, 3, W.HR_OUT, W.HR_OUT)
            real_l = disc(gm).detach()
            fake_l = disc(pm)
            l_adv_g = w_adv_c * ra_map_g(real_l, fake_l).mean()
            loss = loss + 0.003 * l_adv_g
            (loss / accum).backward()

            for p_ in disc.parameters():
                p_.requires_grad_(True)
            l_adv_d = ra_loss_d(disc(gm), disc(pm.detach()))
            (l_adv_d / accum).backward()

            agg["loss"] = agg.get("loss", 0.0) + float(loss.detach()) / accum
            agg["adv_d"] = agg.get("adv_d", 0.0) + float(l_adv_d.detach()) / accum

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.trainable_parameters() if p.grad is not None], 5.0
        )
        cur = lr_at(step, args.steps, 100, 3e-5, 5e-6)
        for g in opt.param_groups:
            g["lr"] = cur
        opt.step()
        ratio = cur / 3e-5
        for g in opt_d.param_groups:
            g["lr"] = 5e-5 * ratio
        opt_d.step()

        s_done = step + 1
        if s_done % 100 == 0 or s_done == 1:
            print(f"[step {s_done:4d}/{args.steps}] loss={agg['loss']:.4f} adv_d={agg['adv_d']:.4f} "
                  f"lr={cur:.2e} ({(time.time()-t0)/60:.1f}m)", flush=True)

        if s_done in eval_set:
            ck_path = os.path.join(args.run_dir, f"step_{s_done:04d}.pth")
            save_ckpt(ck_path, model, opt, s_done, {"steps": args.steps}, disc, opt_d)
            sd_ck = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
            ev = eval_checkpoint_on_reds_and_mvsr(
                model, sd_rbv, sd_ck,
                reds_lqs, reds_gts, reds_ids, reds_gt_caches,
                mvsr_lqs, mvsr_gts, lp, dists_eval, dev,
            )
            summary["checkpoints"][str(s_done)] = ev
            dump_json(args.out_json, summary)
            print(f"  ==> EVAL step={s_done} rel_l2={ev['rel_l2_total']:.2%} | "
                  f"REDS WSI(0.5,1): PSNR={ev['reds_real']['wsi_p05_h10']['psnr']:.3f} "
                  f"LPIPS={ev['reds_real']['wsi_p05_h10']['lpips']:.4f} "
                  f"Ewarp={ev['reds_real']['wsi_p05_h10']['e_warp_sr']:.3f} | "
                  f"MVSR Out(0.5): PSNR={ev['mvsr4x']['out_a500']['psnr']:.3f} "
                  f"LPIPS={ev['mvsr4x']['out_a500']['lpips']:.4f}", flush=True)
            model.net.train()
            model.net.image_cleaning.eval()
            model.net.basicvsr.spynet.eval()

    plot_horizon(
        summary,
        os.path.join(REPO_ROOT, "paper", "fig", "fig_horizon_ablation.pdf"),
        os.path.join(REPO_ROOT, "results", "figures", "realworld_vsr", "horizon_ablation.png"),
    )
    print(f"[done] horizon ablation complete in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
