# -*- coding: utf-8 -*-
"""Cross-architecture validation of Decoupled WSI on RealViformer (ECCV 2024).

Mirrors the exact Stage-1 pixel-space fine-tuning and Stage-2 5x5 decoupled WSI
protocol used for RealBasicVSR (CVPR 2022), testing whether functional decoupling
between temporal propagation (Channel-Attention Transformer U-Net) and the
spatial pixel-shuffle upsampling head generalizes to a completely distinct
unidirectional Transformer VSR backbone.

Architecture split (5.818M total):
  - Frozen (1.440M): spynet.*
  - Propagation / Temporal Transformer body (4.062M):
      shallow_extraction, attn_merge, encoder_level1/2, down1_2, down2_3,
      latent, up3_2, reduce_chan_level2, decoder_level2/1, up2_1,
      refinement, compress
  - Spatial PixelShuffle upsampling head (0.316M):
      upconv1, upconv2, conv_hr, conv_last
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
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

import build_reds_real as BR
import common as C
from evalkit import metrics as EM
from eval_weight_interp import (
    aggregate_clip_rows,
    dump_json,
    read_rgb,
    score_clip,
    tensor_to_u8_list,
)
from models import warp as W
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

HEAD_PREFIXES = ("upconv1.", "upconv2.", "conv_hr.", "conv_last.")
FROZEN_PREFIXES = ("spynet.",)

TIER_PARAMS = {
    "v0": {"sigma": (1.0, 6.0), "bitrate": (200000.0, 500000.0), "jpeg": (60, 95), "resize": ((0.4, 1.5), (0.5, 1.2))},
    "v1": {"sigma": (1.0, 10.0), "bitrate": (50000.0, 200000.0), "jpeg": (45, 90), "resize": ((0.25, 1.4), (0.4, 1.2))},
    "v2": {"sigma": (1.0, 12.0), "bitrate": (10000.0, 100000.0), "jpeg": (30, 95), "resize": ((0.15, 1.5), (0.3, 1.2))},
}


# ------------------------------------------------------- deterministic train_lr

def _degrade_tier_clip(args):
    gt_root, lr_root, clip, tier, seed, ffmpeg = args
    out_dir = os.path.join(lr_root, tier, clip)
    gt_dir = os.path.join(gt_root, clip)
    fnames = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(".png"))
    if os.path.isdir(out_dir) and len([f for f in os.listdir(out_dir) if f.endswith(".png")]) == len(fnames):
        return (clip, tier, len(fnames), True)

    os.makedirs(out_dir, exist_ok=True)
    frames = [cv2.cvtColor(cv2.imread(os.path.join(gt_dir, fn)), cv2.COLOR_BGR2RGB) for fn in fnames]
    h, w = frames[0].shape[:2]

    h_int = int(hashlib.sha256(f"{clip}|{tier}|{seed}".encode()).hexdigest()[:16], 16)
    rng = random.Random(h_int)
    np_rng = np.random.default_rng(h_int)
    tp = TIER_PARAMS[tier]

    cur = [f.astype(np.float32) for f in frames]
    for stage in range(2):
        k = BR._rand_kernel(rng)
        cur = [np.clip(cv2.filter2D(f, -1, k), 0, 255) for f in cur]
        rlo, rhi = tp["resize"][stage]
        s = rng.uniform(rlo, rhi)
        interp = rng.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC])
        nw, nh = max(8, int(w * s)), max(8, int(h * s))
        cur = [cv2.resize(f, (nw, nh), interpolation=interp) for f in cur]
        cur = [cv2.resize(f, (w, h), interpolation=interp) for f in cur]
        # noise
        if rng.random() < 0.5:
            sigma = rng.uniform(*tp["sigma"]) / 255.0
            gray = rng.random() < 0.4
            out_n = []
            for f in cur:
                n = np_rng.normal(0.0, sigma, f.shape).astype(np.float32)
                if gray:
                    n = np.repeat(n[..., :1], 3, axis=2)
                out_n.append(np.clip(f / 255.0 + n, 0.0, 1.0) * 255.0)
            cur = out_n
        else:
            scale = rng.uniform(0.5, 3.0)
            out_n = []
            for f in cur:
                clean = np.clip(f / 255.0, 0.0, 1.0)
                vals = 2 ** int(np.ceil(np.log2(max(len(np.unique(clean)), 2))))
                noisy = np_rng.poisson(clean * vals / scale) * scale / vals
                out_n.append(np.clip(noisy, 0.0, 1.0).astype(np.float32) * 255.0)
            cur = out_n
        # jpeg
        q = rng.randint(*tp["jpeg"])
        cur = [
            cv2.imdecode(
                cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1],
                cv2.IMREAD_COLOR,
            )[:, :, ::-1].astype(np.float32)
            for f in cur
        ]
        # video compression
        codec = rng.choice(["libx264", "mpeg4"])
        bitrate = int(rng.uniform(*tp["bitrate"]))
        tmpd = tempfile.mkdtemp()
        try:
            for i, f in enumerate(cur):
                cv2.imwrite(
                    os.path.join(tmpd, "%08d.png" % i),
                    cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                )
            out_v = os.path.join(tmpd, "c.mp4" if codec == "libx264" else "c.avi")
            cmd = [
                ffmpeg, "-y", "-loglevel", "error", "-framerate", "10",
                "-i", os.path.join(tmpd, "%08d.png"),
                "-c:v", codec, "-b:v", str(bitrate), out_v,
            ]
            if subprocess.run(cmd, capture_output=True).returncode == 0:
                back = os.path.join(tmpd, "back")
                os.makedirs(back, exist_ok=True)
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", out_v, os.path.join(back, "%08d.png")], capture_output=True)
                bfiles = sorted(os.listdir(back))
                if len(bfiles) == len(cur):
                    got = [cv2.cvtColor(cv2.imread(os.path.join(back, bf)), cv2.COLOR_BGR2RGB).astype(np.float32) for bf in bfiles]
                    if got[0].shape == cur[0].shape:
                        cur = got
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)

    for fn, f in zip(fnames, cur):
        lr = cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_dir, fn), cv2.cvtColor(np.clip(lr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    return (clip, tier, len(fnames), False)


def ensure_train_lr(gt_root: str, lr_root: str, seed: int = 20261125, workers: int = 8):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    clips = sorted(d for d in os.listdir(gt_root) if os.path.isdir(os.path.join(gt_root, d)))
    jobs = [(gt_root, lr_root, c, t, seed, ffmpeg) for t in ("v0", "v1", "v2") for c in clips]
    t0 = time.time()
    n_skip = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (c, t, nf, skipped) in enumerate(ex.map(_degrade_tier_clip, jobs), 1):
            if skipped:
                n_skip += 1
            if i % 10 == 0 or i == len(jobs):
                print(f"[train_lr] {i}/{len(jobs)} done (skipped={n_skip}) in {time.time()-t0:.1f}s", flush=True)


# -------------------------------------------------------- RealViformer wrapper

def load_realviformer(rvf_repo: str, ckpt_path: str, device: str):
    if rvf_repo not in sys.path:
        sys.path.insert(0, rvf_repo)
    from archs.realviformer_arch import RealViformer

    net = RealViformer(
        num_feat=48,
        num_blocks=[2, 3, 4, 1],
        spynet_path=None,
        heads=[1, 2, 4],
        ffn_expansion_factor=2.66,
        merge_head=2,
        bias=False,
        LayerNorm_type="BiasFree",
        ch_compress=True,
        squeeze_factor=[4, 4, 4],
        masked=True,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["params"] if "params" in ck else ck
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert len(missing) == 0, f"Unexpected missing keys in RealViformer: {missing}"
    assert set(unexpected) <= {"attn_merge.attn.masktemp"}, f"Unexpected extra keys: {unexpected}"
    net = net.to(device)
    return net


def param_group(key: str) -> str:
    if any(key.startswith(p) for p in FROZEN_PREFIXES):
        return "frozen"
    if any(key.startswith(p) for p in HEAD_PREFIXES):
        return "head"
    return "prop"


def interpolate_rvf(sd_base: dict[str, torch.Tensor], sd_ft: dict[str, torch.Tensor], alpha_prop: float, alpha_head: float) -> dict[str, torch.Tensor]:
    out = {}
    for k, v0 in sd_base.items():
        v1 = sd_ft[k]
        if not torch.is_floating_point(v0):
            out[k] = v0.clone()
            continue
        grp = param_group(k)
        if grp == "frozen":
            out[k] = v0.clone()
        elif grp == "head":
            out[k] = v0 + alpha_head * (v1 - v0)
        else:
            out[k] = v0 + alpha_prop * (v1 - v0)
    return out


def audit_rvf_deltas(sd_base: dict[str, torch.Tensor], sd_ft: dict[str, torch.Tensor]) -> dict:
    stats_g = {}
    for grp in ("frozen", "prop", "head", "trainable"):
        sq_d, sq_0, max_d, n_p = 0.0, 0.0, 0.0, 0
        for k, v0 in sd_base.items():
            if not torch.is_floating_point(v0):
                continue
            g = param_group(k)
            if grp == "trainable" and g == "frozen":
                continue
            if grp != "trainable" and g != grp:
                continue
            d = (sd_ft[k].float() - v0.float())
            sq_d += float((d * d).sum().item())
            sq_0 += float((v0.float() * v0.float()).sum().item())
            max_d = max(max_d, float(d.abs().max().item()))
            n_p += int(v0.numel())
        l2_d = sq_d ** 0.5
        l2_0 = sq_0 ** 0.5
        stats_g[grp] = {
            "n_params": n_p,
            "l2_delta": l2_d,
            "l2_base": l2_0,
            "rel_l2": l2_d / max(l2_0, 1e-12),
            "max_abs": max_d,
        }
    return stats_g


@torch.no_grad()
def infer_rvf(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """x: [1, T, 3, H, W] in [0, 1]; pads H, W to multiple of 4 as in official inference."""
    h, w = x.shape[-2:]
    padh = (4 - h % 4) % 4
    padw = (4 - w % 4) % 4
    if padh or padw:
        x_in = F.pad(x.squeeze(0), pad=(padw, 0, padh, 0), mode="reflect").unsqueeze(0)
    else:
        x_in = x
    y = net(x_in)
    if padh or padw:
        y = y[..., padh * 4 :, padw * 4 :]
    return y.clamp(0.0, 1.0)


def paired_wilcoxon(a: list[float], b: list[float], lower_is_better: bool) -> dict:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    wins = int(np.sum(diff < 0) if lower_is_better else np.sum(diff > 0))
    n = int(len(diff))
    if np.allclose(diff, 0.0):
        p = 1.0
    else:
        _, p = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
        p = float(p)
    return {
        "n": n,
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "delta": float(diff.mean()),
        "rel_pct": float(100.0 * diff.mean() / max(abs(xb.mean()), 1e-12)),
        "wins": wins,
        "p_wilcoxon": p,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rvf-repo", default=os.path.join(os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified"), 'vendor/RealViformer'))
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified"), 'ckpts/realviformer_weights.pth'))
    ap.add_argument("--train-gt", default=os.path.join(os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified"), 'data/train_sample_sharp'))
    ap.add_argument("--train-lr", default=os.path.join(os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified"), 'data/train_lr'))
    ap.add_argument("--reds-real", default=os.path.join(os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified"), 'data/reds_real_c9'))
    ap.add_argument("--out-dir", default=os.path.join(os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified"), 'outputs/realviformer_wsi'))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-d", type=float, default=5e-5)
    ap.add_argument("--lr-floor", type=float, default=5e-6)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 1. Build deterministic train_lr if missing
    if not args.skip_train:
        print("[step 1] Ensuring train_lr (20 clips x 3 tiers)...", flush=True)
        ensure_train_lr(args.train_gt, args.train_lr, seed=args.seed, workers=8)

    # 2. Load base RealViformer
    print("[step 2] Loading RealViformer base checkpoint...", flush=True)
    net = load_realviformer(args.rvf_repo, args.ckpt, dev)
    sd_base = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # Freeze spynet, train prop + head
    n_tot, n_tr, n_prop, n_head, n_frz = 0, 0, 0, 0, 0
    tr_params = []
    for name, p in net.named_parameters():
        n_tot += p.numel()
        grp = param_group(name)
        if grp == "frozen":
            p.requires_grad_(False)
            n_frz += p.numel()
        else:
            p.requires_grad_(True)
            tr_params.append(p)
            n_tr += p.numel()
            if grp == "head":
                n_head += p.numel()
            else:
                n_prop += p.numel()
    print(f"[init] total={n_tot/1e6:.3f}M  frozen(spynet)={n_frz/1e6:.3f}M  prop={n_prop/1e6:.3f}M  head={n_head/1e6:.3f}M  trainable={n_tr/1e6:.3f}M", flush=True)

    # 3. Stage-1 pixel-space fine-tuning (1,500 steps)
    final_ckpt = os.path.join(args.out_dir, f"realviformer_ft_step{args.steps}.pth")
    if not args.skip_train and not os.path.exists(final_ckpt):
        print(f"[step 3] Fine-tuning RealViformer for {args.steps} steps (micro={args.micro_batch} x accum={args.accum})...", flush=True)
        opt = torch.optim.Adam(tr_params, lr=args.lr, betas=(0.9, 0.99))
        disc = sn_discriminator(dev)
        disc.train()
        opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.9, 0.99))
        dists_loss = DistsLoss(dev)
        ds = Window5(tiers=("v0", "v1", "v2"), length=10**8, seed=args.seed, lr_root=args.train_lr, gt_root=args.train_gt)

        w_pix_mean = 0.80
        w_adv_mean = 0.435
        sl = slice(W.BR * 4, W.BR * 4 + W.HR_OUT)
        mb, accum = args.micro_batch, args.accum
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()

        for step in range(args.steps):
            lrg = lr_at(step, args.steps, args.warmup, args.lr, args.lr_floor)
            lrd = lr_at(step, args.steps, args.warmup, args.lr_d, args.lr_floor)
            for pg in opt.param_groups:
                pg["lr"] = lrg
            for pg in opt_d.param_groups:
                pg["lr"] = lrd

            net.train()
            net.spynet.eval()
            opt.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)

            acc_pix = acc_ds = acc_tmp = acc_adv = acc_d = 0.0
            for off in range(accum):
                idx = [(step * accum + off) * mb + i for i in range(mb)]
                batch = collate([ds[i] for i in idx])
                lr5 = batch["lr5"].to(dev)
                gt5 = batch["gt5"].to(dev)

                with torch.no_grad():
                    flows = {}
                    for cur_i, prev_i in TEMP_PAIRS:
                        flows[(cur_i, prev_i)] = W.flow_and_occ(net.spynet, lr5[:, cur_i], lr5[:, prev_i], dev)

                pred5 = net(lr5)
                pred_c = pred5[:, :, :, sl, sl]
                gt_c = gt5[:, :, :, sl, sl]

                pm = pred_c[:, MID].reshape(-1, 3, W.HR_OUT, W.HR_OUT)
                gm = gt_c[:, MID].reshape(-1, 3, W.HR_OUT, W.HR_OUT)

                lpix = (w_pix_mean * charbonnier(pm, gm)).mean()
                lds = dists_loss(pm, gm)

                ltmp = pred5.new_tensor(0.0)
                for cur_i, prev_i in TEMP_PAIRS:
                    fl, occ = flows[(cur_i, prev_i)]
                    occ_hr = F.interpolate(occ, size=(W.HR_OUT, W.HR_OUT), mode="nearest")
                    dp = pred_c[:, cur_i] - W.warp_hr(pred_c[:, prev_i], fl)
                    dg = gt_c[:, cur_i] - W.warp_hr(gt_c[:, prev_i], fl)
                    ltmp = ltmp + (occ_hr * (dp - dg).abs()).sum() / occ_hr.sum().clamp_min(1.0)
                ltmp = ltmp / len(TEMP_PAIRS)

                # Generator adversarial step
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    real_l = disc(gm)
                fake_l = disc(pm)
                ladv = (w_adv_mean * ra_map_g(real_l, fake_l)).mean()

                lg = (0.50 * lpix + 0.15 * lds + 0.30 * ltmp + 0.003 * ladv) / accum
                lg.backward()

                # Discriminator step
                for p in disc.parameters():
                    p.requires_grad_(True)
                ld_val = ra_loss_d(disc(gm), disc(pm.detach())) / accum
                ld_val.backward()

                acc_pix += float(lpix.item()) / accum
                acc_ds += float(lds.item()) / accum
                acc_tmp += float(ltmp.item()) / accum
                acc_adv += float(ladv.item()) / accum
                acc_d += float(ld_val.item()) * accum / accum

            torch.nn.utils.clip_grad_norm_(tr_params, 5.0)
            opt.step()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()

            s1 = step + 1
            if s1 % 100 == 0 or s1 == 1:
                dt = time.time() - t0
                print(
                    f"[step {s1:4d}/{args.steps}] lr={lrg:.2e} pix={acc_pix:.4f} dists={acc_ds:.4f} "
                    f"tmp={acc_tmp:.4f} adv={acc_adv:.4f} d={acc_d:.4f} t={dt:.1f}s ({s1/max(dt,0.1):.2f} it/s)",
                    flush=True,
                )
            if s1 in (500, 1000, args.steps):
                sd_save = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                aud = audit_rvf_deltas(sd_base, sd_save)
                print(
                    f"  [audit@{s1}] frozen_max={aud['frozen']['max_abs']:.2e} "
                    f"prop_rel={100*aud['prop']['rel_l2']:.2f}% head_rel={100*aud['head']['rel_l2']:.2f}% "
                    f"tot_rel={100*aud['trainable']['rel_l2']:.2f}%",
                    flush=True,
                )
                # Save only trainable weights (~17MB) for fast transfer
                tr_sd = {k: v for k, v in sd_save.items() if param_group(k) != "frozen"}
                torch.save({"step": s1, "trainable_params": tr_sd, "audit": aud}, os.path.join(args.out_dir, f"realviformer_ft_step{s1}.pth"))

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"[train done] peak_vram={peak_gb:.2f} GB, total_time={time.time()-t0:.1f}s", flush=True)
        del disc, opt, opt_d, dists_loss
        torch.cuda.empty_cache()

    # 4. Load final FT weights and merge with frozen base spynet
    ck_ft = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    sd_ft = {k: v.clone() for k, v in sd_base.items()}
    for k, v in ck_ft["trainable_params"].items():
        sd_ft[k] = v.clone()
    delta_audit = audit_rvf_deltas(sd_base, sd_ft)
    assert delta_audit["frozen"]["max_abs"] == 0.0, f"spynet drifted: {delta_audit['frozen']['max_abs']}"

    # 5. Latency benchmark on 720p (320x180 -> 1280x720, 9 frames)
    net.load_state_dict(sd_base, strict=True)
    net.eval()
    dummy = torch.rand(1, 9, 3, 180, 320, device=dev)
    with torch.no_grad():
        for _ in range(2):
            _ = infer_rvf(net, dummy)
        torch.cuda.synchronize()
        t_lat = time.perf_counter()
        n_rep = 5
        for _ in range(n_rep):
            _ = infer_rvf(net, dummy)
        torch.cuda.synchronize()
        ms_per_frame = 1000.0 * (time.perf_counter() - t_lat) / (n_rep * 9)
    print(f"[latency] RealViformer 720p on {torch.cuda.get_device_name(0)}: {ms_per_frame:.2f} ms/f ({1000.0/ms_per_frame:.2f} FPS)", flush=True)

    # 6. Preload REDS-Real c9 (30 clips x 9 frames)
    print("[step 4] Loading REDS-Real c9 (30x9)...", flush=True)
    lq_root = os.path.join(args.reds_real, "LQ")
    gt_root = os.path.join(args.reds_real, "GT")
    clips = sorted(d for d in os.listdir(lq_root) if os.path.isdir(os.path.join(lq_root, d)))
    reds_lqs, reds_gts, reds_ids = {}, {}, {}
    for c in clips:
        fnames = sorted(f for f in os.listdir(os.path.join(lq_root, c)) if f.endswith(".png"))
        lqs = [read_rgb(os.path.join(lq_root, c, fn)) for fn in fnames]
        gts = [read_rgb(os.path.join(gt_root, c, fn)) for fn in fnames]
        reds_lqs[c] = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0
        reds_gts[c] = gts
        reds_ids[c] = [int(os.path.splitext(fn)[0]) for fn in fnames]

    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)

    # Cache GT tLP and E_warp once
    gt_caches: dict[str, dict] = {c: {} for c in clips}
    def eval_pred_map(pmap: dict[str, list[np.ndarray]]) -> tuple[dict, dict]:
        rows = {
            c: score_clip(pmap[c], reds_gts[c], reds_ids[c], lp, dists_m, dev, gt_caches[c])
            for c in clips
        }
        return aggregate_clip_rows(rows), rows

    def run_sd(sd: dict[str, torch.Tensor]) -> dict[str, list[np.ndarray]]:
        net.load_state_dict(sd, strict=True)
        net.eval()
        pmap = {}
        with torch.no_grad():
            for c in clips:
                y = infer_rvf(net, reds_lqs[c].to(dev))
                pmap[c] = tensor_to_u8_list(y.squeeze(0))
        return pmap

    # 7. Evaluate 5x5 grid + extra operating points (0.3, 1.0), (0.4, 1.0) + 2-pass Out(0.5)
    grid_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    coords = [(p, h) for p in grid_vals for h in grid_vals] + [(0.3, 1.0), (0.4, 1.0)]
    results_agg = {}
    results_clips = {}
    preds_base = None
    preds_ft = None

    t_eval = time.time()
    for idx_c, (ap_v, ah_v) in enumerate(coords, 1):
        key = f"p{ap_v:.2f}_h{ah_v:.2f}"
        sd_i = interpolate_rvf(sd_base, sd_ft, ap_v, ah_v)
        pmap = run_sd(sd_i)
        if ap_v == 0.0 and ah_v == 0.0:
            preds_base = pmap
        if ap_v == 1.0 and ah_v == 1.0:
            preds_ft = pmap
        agg, rows = eval_pred_map(pmap)
        results_agg[key] = {"alpha_prop": ap_v, "alpha_head": ah_v, **agg}
        results_clips[key] = rows
        print(
            f"[{idx_c:2d}/{len(coords)}] ({ap_v:.2f},{ah_v:.2f}) "
            f"PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} LPIPS={agg['lpips']:.4f} "
            f"DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} E_warp={agg['e_warp_sr']:.3f} ({time.time()-t_eval:.0f}s)",
            flush=True,
        )

    # 2-pass Output blend (0.5)
    pmap_out50 = {
        c: [
            np.clip(0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
            for a, b in zip(preds_base[c], preds_ft[c])
        ]
        for c in clips
    }
    agg_out, rows_out = eval_pred_map(pmap_out50)
    results_agg["out_a500"] = {"alpha_prop": None, "alpha_head": None, **agg_out}
    results_clips["out_a500"] = rows_out
    print(
        f"[Out 0.5]      PSNR={agg_out['psnr']:.3f} SSIM={agg_out['ssim']:.4f} LPIPS={agg_out['lpips']:.4f} "
        f"DISTS={agg_out['dists']:.4f} tLP={agg_out['tlp']:.4f} E_warp={agg_out['e_warp_sr']:.3f}",
        flush=True,
    )

    # 8. Summarize 4-axis wins & Wilcoxon tests
    base = results_agg["p0.00_h0.00"]
    win4_cells = []
    diag_win4 = 0
    offdiag_win4 = 0
    for ap_v in grid_vals:
        for ah_v in grid_vals:
            k = f"p{ap_v:.2f}_h{ah_v:.2f}"
            r = results_agg[k]
            w4 = (
                r["psnr"] > base["psnr"]
                and r["lpips"] < base["lpips"]
                and r["dists"] < base["dists"]
                and r["e_warp_sr"] < base["e_warp_sr"]
            )
            results_agg[k]["win4"] = w4
            if w4:
                win4_cells.append((ap_v, ah_v))
                if ap_v == ah_v:
                    diag_win4 += 1
                else:
                    offdiag_win4 += 1
    for k in ("p0.30_h1.00", "p0.40_h1.00", "out_a500"):
        r = results_agg[k]
        r["win4"] = (
            r["psnr"] > base["psnr"]
            and r["lpips"] < base["lpips"]
            and r["dists"] < base["dists"]
            and r["e_warp_sr"] < base["e_warp_sr"]
        )

    # Paired Wilcoxon tests vs base (0,0) and vs uniform (0.5, 0.5)
    wilcoxon_stats = {}
    compare_keys = ["out_a500", "p0.50_h0.50", "p0.25_h1.00", "p0.30_h1.00", "p0.40_h1.00", "p0.50_h1.00", "p0.75_h1.00", "p0.00_h1.00", "p1.00_h0.00", "p1.00_h1.00"]
    for ka in compare_keys:
        for kb in ("p0.00_h0.00", "p0.50_h0.50"):
            if ka == kb:
                continue
            tag = f"{ka}_vs_{kb}"
            wilcoxon_stats[tag] = {}
            for m, lib in (("psnr", False), ("ssim", False), ("lpips", True), ("dists", True), ("tlp", True), ("e_warp_sr", True)):
                wilcoxon_stats[tag][m] = paired_wilcoxon(
                    [results_clips[ka][c][m] for c in clips],
                    [results_clips[kb][c][m] for c in clips],
                    lower_is_better=lib,
                )

    summary = {
        "architecture": "RealViformer (ECCV 2024)",
        "gpu": torch.cuda.get_device_name(0),
        "params": {"total": n_tot, "frozen_spynet": n_frz, "prop": n_prop, "head": n_head, "trainable": n_tr},
        "latency_720p_ms": ms_per_frame,
        "latency_720p_fps": 1000.0 / ms_per_frame,
        "delta_audit": delta_audit,
        "grid_5x5_win4_count": len(win4_cells),
        "grid_5x5_diag_win4": diag_win4,
        "grid_5x5_offdiag_win4": offdiag_win4,
        "grid_5x5_win4_cells": win4_cells,
        "variants": results_agg,
        "wilcoxon": wilcoxon_stats,
        "per_clip": results_clips,
    }
    out_json = os.path.join(args.out_dir, "realviformer_wsi_reds_real.json")
    dump_json(out_json, summary)
    print(f"\n[DONE] Saved {out_json}", flush=True)
    print(f"5x5 grid 4-axis wins: total={len(win4_cells)}, diag={diag_win4}/5, offdiag={offdiag_win4}, cells={win4_cells}", flush=True)


if __name__ == "__main__":
    main()
