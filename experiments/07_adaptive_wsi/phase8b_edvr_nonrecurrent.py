# -*- coding: utf-8 -*-
"""Phase 8B: Non-Recurrent Sliding-Window Deformable CNN (EDVR-L, 20.6M) 5x5 Decoupling Audit.

Tests whether propagation/body-vs-PixelShuffle-head functional decoupling extends
beyond recurrent VSR (RealBasicVSR bi-CNN & RealViformer uni-Transformer) to a
completely non-recurrent 5-frame sliding-window deformable architecture (EDVR-L):
  1. Downloads official EDVR_L_x4_SR_REDS_official-9f5f5039.pth (80 MB) into
     $ADAWSI_WORK_ROOT/assets/ckpts/.
  2. Fine-tunes EDVR-L for 600 steps on 5-frame clean REDS-train bicubic x4 windows
     using our exact FT-EDVR objective (Charbonnier + 0.03*DISTS + 0.001*RaGAN, lr=3e-5).
  3. Measures 25-frame hidden/output feature drift (body_only vs head_only) to verify
     ZERO temporal drift amplification in a non-recurrent window model (mechanistic
     control directly contrasting RBV +60-86% and RVF +71%!).
  4. Scans the full 5x5 (alpha_body, alpha_head) grid on REDS-Bicubic (30 clips x 9f),
     comparing off-diagonal (alpha_head > alpha_body) vs uniform diagonal and lower
     triangle across PSNR, SSIM, independent AlexNet LPIPS, DISTS, tLP, and E_warp!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import types
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# BasicSR torchvision compat shim
_mod = types.ModuleType("torchvision.transforms.functional_tensor")
from torchvision.transforms import functional as _F
for _n in dir(_F):
    setattr(_mod, _n, getattr(_F, _n))
sys.modules["torchvision.transforms.functional_tensor"] = _mod

from basicsr.archs.edvr_arch import EDVR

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
from eval_weight_interp import dump_json, read_rgb, tensor_to_u8_list
from phase0_five_regime_probe import ensure_synthetic_regimes, load_dataset, score_paired_dataset
from train_rbv_ft import DistsLoss, charbonnier, lr_at, ra_loss_d, ra_map_g, sn_discriminator
import common as C

EDVR_URL = "https://download.openmmlab.com/mmediting/restorers/edvr/edvrl_c128b40_8x8_lr2e-4_600k_reds4_20220104-4509865f.pth"
EDVR_HEAD_PREFIXES = ("upconv1.", "upconv2.", "conv_hr.", "conv_last.")


def ensure_edvr_ckpt(ckpt_path: str) -> str:
    if os.path.isfile(ckpt_path) and os.path.getsize(ckpt_path) > 50_000_000:
        return ckpt_path
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    print(f"[EDVR] Downloading official OpenMMLab EDVR-L REDS weights -> {ckpt_path}", flush=True)
    tmp = ckpt_path + ".tmp"
    urllib.request.urlretrieve(EDVR_URL, tmp)
    os.replace(tmp, ckpt_path)
    print(f"[EDVR] Downloaded {os.path.getsize(ckpt_path)/1e6:.1f} MB", flush=True)
    return ckpt_path


def load_edvr(ckpt_path: str, dev: str) -> EDVR:
    net = EDVR(
        num_in_ch=3, num_out_ch=3, num_feat=128, num_frame=5,
        deformable_groups=8, num_extract_block=5, num_reconstruct_block=40,
        center_frame_idx=2, hr_in=False, with_predeblur=False, with_tsa=True,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck.get("params", ck))
    msd = net.state_dict()
    if set(sd.keys()) == set(msd.keys()):
        net.load_state_dict(sd, strict=True)
    else:
        assert len(sd) == len(msd), f"Key count mismatch: {len(sd)} vs {len(msd)}"
        mapped = {}
        for (k_src, v_src), (k_dst, v_dst) in zip(sd.items(), msd.items()):
            assert v_src.shape == v_dst.shape, f"Shape mismatch {k_src} {v_src.shape} vs {k_dst} {v_dst.shape}"
            mapped[k_dst] = v_src
        net.load_state_dict(mapped, strict=True)
    return net.to(dev)


class CleanBicubicWindow5(torch.utils.data.Dataset):
    """5-frame clean bicubic LR (64x64) -> center HR GT (256x256) matching FT-EDVR."""

    def __init__(self, gt_root: str, length: int = 20000, crop_lr: int = 64, seed: int = 20261119):
        self.gt_root = gt_root
        self.clips = sorted(d for d in os.listdir(gt_root) if os.path.isdir(os.path.join(gt_root, d)))
        self.nframes = len([f for f in os.listdir(os.path.join(gt_root, self.clips[0])) if f.endswith(".png")])
        self.length = length
        self.crop_lr = crop_lr
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        r = np.random.default_rng(self.seed * 1000003 + index)
        clip = self.clips[int(r.integers(len(self.clips)))]
        c0 = int(r.integers(2, self.nframes - 2))
        ids = list(range(c0 - 2, c0 + 3))
        gt_dir = os.path.join(self.gt_root, clip)
        gts = np.stack([read_rgb(os.path.join(gt_dir, f"{i:08d}.png")) for i in ids])  # [5, H, W, 3]
        h, w = gts.shape[1:3]
        c_hr = self.crop_lr * 4
        y = int(r.integers(0, h - c_hr + 1))
        x = int(r.integers(0, w - c_hr + 1))
        gts = gts[:, y:y + c_hr, x:x + c_hr]
        if r.random() < 0.5:
            gts = gts[:, :, ::-1]
        if r.random() < 0.5:
            gts = np.transpose(gts, (0, 2, 1, 3))
        gt_t = torch.from_numpy(np.ascontiguousarray(gts)).permute(0, 3, 1, 2).float() / 255.0  # [5, 3, 256, 256]
        lr_t = F.interpolate(gt_t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        return lr_t, gt_t[2]  # [5, 3, 64, 64], [3, 256, 256]


class EDVRWeightSlider:
    """In-place GPU linear interpolator for EDVR (alpha_body, alpha_head)."""

    def __init__(self, net: nn.Module, sd_base: dict[str, torch.Tensor], sd_ft: dict[str, torch.Tensor], device: str):
        self.net = net
        self.body_items = []
        self.head_items = []
        net.load_state_dict(sd_base, strict=True)
        net.to(device).eval()
        for name, p in net.named_parameters():
            b = sd_base[name].to(device=device, dtype=p.dtype).detach().clone()
            d = (sd_ft[name].float() - sd_base[name].float()).to(device=device, dtype=p.dtype).detach().clone()
            if any(name.startswith(h) for h in EDVR_HEAD_PREFIXES):
                self.head_items.append((p.data, b, d))
            else:
                self.body_items.append((p.data, b, d))
        self._ap = None
        self._ah = None

    @torch.no_grad()
    def set_alphas(self, alpha_body: float, alpha_head: float) -> None:
        ab, ah = float(alpha_body), float(alpha_head)
        if self._ap != ab:
            for p_data, b, d in self.body_items:
                p_data.copy_(b)
                if ab != 0.0:
                    p_data.add_(d, alpha=ab)
            self._ap = ab
        if self._ah != ah:
            for p_data, b, d in self.head_items:
                p_data.copy_(b)
                if ah != 0.0:
                    p_data.add_(d, alpha=ah)
            self._ah = ah


@torch.no_grad()
def infer_edvr_clip(net: EDVR, lq_t: torch.Tensor, dev: str) -> list[np.ndarray]:
    """Run 5-frame sliding-window EDVR over a sequence [N, 3, H, W] with edge replication."""
    n, _, h, w = lq_t.shape
    ph, pw = (-h) % 4, (-w) % 4
    x = lq_t.to(dev)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    outs = []
    for t in range(n):
        idxs = [min(max(t + dt, 0), n - 1) for dt in (-2, -1, 0, 1, 2)]
        win = x[idxs].unsqueeze(0)  # [1, 5, 3, H', W']
        y = net(win)[:, :, :h * 4, :w * 4].clamp(0, 1)
        outs.append(tensor_to_u8_list(y)[0])
    return outs


def train_ft_edvr(base_ckpt: str, gt_root: str, out_ckpt: str, steps: int, dev: str) -> dict[str, torch.Tensor]:
    if os.path.isfile(out_ckpt):
        print(f"[FT-EDVR] Loading cached {out_ckpt}", flush=True)
        return torch.load(out_ckpt, map_location="cpu", weights_only=False)["state_dict"]

    print(f"[FT-EDVR] Fine-tuning EDVR-L for {steps} steps (Charb + 0.03*DISTS + 0.001*RaGAN, lr=3e-5)", flush=True)
    torch.manual_seed(20261119)
    np.random.seed(20261119)
    random.seed(20261119)

    net = load_edvr(base_ckpt, dev)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=3e-5, betas=(0.9, 0.99))
    disc = sn_discriminator(dev)
    disc.train()
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.9, 0.99))
    dists_loss = DistsLoss(dev)
    ds = CleanBicubicWindow5(gt_root, length=steps * 10, crop_lr=64, seed=20261119)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
    it = iter(loader)
    t0 = time.time()

    for step in range(1, steps + 1):
        lr_w, gt_c = next(it)
        lr_w, gt_c = lr_w.to(dev), gt_c.to(dev)
        cur_lr = lr_at(step - 1, steps, warmup=min(50, steps // 10), base=3e-5, floor=5e-6)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        pred = net(lr_w)
        lpix = charbonnier(pred, gt_c).mean()
        lds = dists_loss(pred.clamp(0, 1), gt_c.clamp(0, 1))
        for p in disc.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            rl = disc(gt_c)
        ladv = ra_map_g(rl, disc(pred)).mean()
        lg = lpix + 0.03 * lds + 0.001 * ladv
        lg.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        for p in disc.parameters():
            p.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        ld = ra_loss_d(disc(gt_c), disc(pred.detach()))
        ld.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()

        if step in (1, 100, 300, steps):
            print(
                f"  [FT-EDVR step {step:3d}/{steps}] pix={lpix.item():.4f} dists={lds.item():.4f} "
                f"adv={ladv.item():.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save({"state_dict": sd, "steps": steps}, out_ckpt)
    del net, opt, disc, opt_d, dists_loss
    torch.cuda.empty_cache()
    return sd


@torch.no_grad()
def measure_25f_drift(net: EDVR, slider: EDVRWeightSlider, wild_gt_root: str, dev: str) -> dict:
    """Measure 25-frame feature/output relative L2 drift on unseen handheld clip (non-recurrent control!)."""
    clips = sorted(d for d in os.listdir(wild_gt_root) if os.path.isdir(os.path.join(wild_gt_root, d)))[:3]
    body_curves, head_curves = [], []

    # Hook output of reconstruction (right before PixelShuffle upconv1)
    feat_buf = {}

    def _hook(_m, _in, out):
        feat_buf["rec"] = out.detach().float()

    h_handle = net.reconstruction.register_forward_hook(_hook)
    for c in clips:
        fnames = [f"{i:08d}.png" for i in range(25)]
        gts = np.stack([read_rgb(os.path.join(wild_gt_root, c, fn)) for fn in fnames])
        gt_t = torch.from_numpy(gts).permute(0, 3, 1, 2).float() / 255.0
        lq_t = F.interpolate(gt_t, scale_factor=0.25, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1).to(dev)
        n = lq_t.shape[0]

        base_rec, base_rgb = [], []
        slider.set_alphas(0.0, 0.0)
        for t in range(n):
            idxs = [min(max(t + dt, 0), n - 1) for dt in (-2, -1, 0, 1, 2)]
            y = net(lq_t[idxs].unsqueeze(0)).clamp(0, 1)
            base_rec.append(feat_buf["rec"].cpu())
            base_rgb.append(y.cpu())

        # Body only (1, 0)
        slider.set_alphas(1.0, 0.0)
        c_body = []
        for t in range(n):
            idxs = [min(max(t + dt, 0), n - 1) for dt in (-2, -1, 0, 1, 2)]
            _ = net(lq_t[idxs].unsqueeze(0))
            f1 = feat_buf["rec"].cpu()
            f0 = base_rec[t]
            c_body.append(float((f1 - f0).norm() / f0.norm().clamp_min(1e-6)))
        body_curves.append(c_body)

        # Head only (0, 1)
        slider.set_alphas(0.0, 1.0)
        c_head = []
        for t in range(n):
            idxs = [min(max(t + dt, 0), n - 1) for dt in (-2, -1, 0, 1, 2)]
            y1 = net(lq_t[idxs].unsqueeze(0)).clamp(0, 1).cpu()
            y0 = base_rgb[t]
            c_head.append(float((y1 - y0).norm() / y0.norm().clamp_min(1e-6)))
        head_curves.append(c_head)

    h_handle.remove()
    mb = np.mean(body_curves, axis=0).tolist()
    mh = np.mean(head_curves, axis=0).tolist()
    return {
        "body_only_rec_feat": mb,
        "head_only_rgb": mh,
        "body_t0_to_t24_ratio": float(mb[-1] / max(mb[0], 1e-6)),
        "head_t0_to_t24_ratio": float(mh[-1] / max(mh[0], 1e-6)),
    }


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase8b")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")
    train_gt = os.path.join(data_root, "train_sample_sharp")
    reds_gt = os.path.join(data_root, "reds_real_c9", "GT")
    wild_gt = os.path.join(data_root, "wild_100f_gt")
    synth_root = os.path.join(args.work_root, "assets", "synth_regimes")
    bic_lq, _ = ensure_synthetic_regimes(reds_gt, synth_root)

    base_ckpt = ensure_edvr_ckpt(os.path.join(ckpt_root, "edvrl_mmagic_reds4.pth"))
    ft_ckpt = os.path.join(args.out_dir, f"ft_edvr_step{args.steps}.pth")
    sd_ft = train_ft_edvr(base_ckpt, train_gt, ft_ckpt, steps=args.steps, dev=dev)

    net = load_edvr(base_ckpt, dev).eval()
    sd_base = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # Relative L2 drift audit (body vs head)
    b_d, b_0, h_d, h_0 = 0.0, 0.0, 0.0, 0.0
    n_body, n_head = 0, 0
    for k in sd_base:
        if not sd_base[k].is_floating_point():
            continue
        dn = float((sd_ft[k].float() - sd_base[k].float()).pow(2).sum().item())
        bn = float(sd_base[k].float().pow(2).sum().item())
        if any(k.startswith(h) for h in EDVR_HEAD_PREFIXES):
            h_d += dn; h_0 += bn; n_head += sd_base[k].numel()
        else:
            b_d += dn; b_0 += bn; n_body += sd_base[k].numel()
    drift_stats = {
        "n_body_params": n_body,
        "n_head_params": n_head,
        "rel_l2_body": math.sqrt(b_d / max(b_0, 1e-12)),
        "rel_l2_head": math.sqrt(h_d / max(h_0, 1e-12)),
        "rel_l2_total": math.sqrt((b_d + h_d) / max(b_0 + h_0, 1e-12)),
    }
    print(f"[EDVR DRIFT] {drift_stats}", flush=True)

    slider = EDVRWeightSlider(net, sd_base, sd_ft, device=dev)

    # 25-frame non-recurrent drift control
    drift_25f = measure_25f_drift(net, slider, wild_gt, dev)
    print(
        f"[EDVR 25F DRIFT] body t0={drift_25f['body_only_rec_feat'][0]:.4f} -> t24={drift_25f['body_only_rec_feat'][-1]:.4f} "
        f"(ratio={drift_25f['body_t0_to_t24_ratio']:.3f}) | head t0={drift_25f['head_only_rgb'][0]:.4f} -> t24={drift_25f['head_only_rgb'][-1]:.4f}",
        flush=True,
    )

    # Full 5x5 grid on REDS-Bicubic (30x9)
    ds_bic = load_dataset("reds_bicubic", bic_lq, reds_gt)
    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    grid = {}
    t0 = time.time()
    for ab in alphas:
        for ah in alphas:
            key = f"b{int(round(ab*100)):03d}_h{int(round(ah*100)):03d}"
            slider.set_alphas(ab, ah)
            pmap = {c: infer_edvr_clip(net, ds_bic["lqs_t"][c], dev) for c in ds_bic["clips"]}
            agg, _ = score_paired_dataset(pmap, ds_bic["gts_u8"], ds_bic["clips"], lp, dists_m, dev)
            grid[key] = {"alpha_body": ab, "alpha_head": ah, "mean": agg}
            print(
                f"  [EDVR 5x5] {key}: PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} "
                f"LPIPS={agg['lpips']:.4f} DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                flush=True,
            )

    out = {
        "arch": "EDVR-L (non-recurrent 5-frame sliding-window deformable CNN)",
        "steps": args.steps,
        "drift_stats": drift_stats,
        "drift_25f_control": drift_25f,
        "reds_bicubic_5x5": grid,
        "elapsed_grid_sec": round(time.time() - t0, 1),
    }
    dump_json(os.path.join(args.out_dir, "phase8b_edvr_nonrecurrent.json"), out)
    print("\n[PHASE 8B COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
