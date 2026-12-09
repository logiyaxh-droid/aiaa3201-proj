# -*- coding: utf-8 -*-
"""Phase 5: Deep Mechanistic Probe of Propagation-vs-Head Orthogonal Decoupling.

Directly answers WHY temporal propagation (Delta_prop) drives sharpness+jitter
while the pixel-shuffle head (Delta_head) drives fidelity+stability across both
bidirectional CNN (RealBasicVSR) and unidirectional Transformer (RealViformer):

  1. Radial Spatial PSD & Temporal Flicker PSD Decomposition:
     Compares low / mid / high spatial frequency energy ratios and frame-diff
     temporal high-frequency flicker energy for (0,0), (1,0), (0,1), (0.5,1.0),
     and GT across REDS-Real (heavy compression) vs MVSR4x (optical blur).
  2. Recurrent Feature Amplification Probe (t = 0..24):
     Measures hidden feature relative L2 drift vs frame index t on unseen
     25-frame sequences, testing whether Delta_prop accumulates across recurrent
     steps while Delta_head remains strictly single-frame bounded.
  3. Fine-Grained Sub-Module Decomposition:
     - RealBasicVSR: backward_resblocks vs forward_resblocks vs fusion vs
       upsample1/2 vs conv_hr/conv_last.
     - RealViformer: shallow+attn_merge vs encoder+latent vs decoder+refinement
       vs upconv1/2+conv_hr/conv_last.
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
from models.ua_realbasicvsr import UARBVSR
from phase0_five_regime_probe import infer_clip, load_dataset, score_paired_dataset
from run_s11_realviformer_wsi import infer_rvf, load_realviformer
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider
import common as C


def radial_psd_and_flicker(frames_u8: list[np.ndarray]) -> dict[str, float]:
    """Compute spatial low/mid/high radial PSD energy and temporal high-freq flicker."""
    arr = np.stack(frames_u8).astype(np.float32) / 255.0  # [N, H, W, 3]
    y = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]  # [N, H, W]
    n, h, w = y.shape
    y_zm = y - y.mean(axis=(1, 2), keepdims=True)
    fft = np.fft.rfft2(y_zm)
    psd = (fft.real ** 2 + fft.imag ** 2) / (h * w)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    rad = np.sqrt(fy ** 2 + fx ** 2)

    m_lo = (rad > 0.0) & (rad < 0.08)
    m_mid = (rad >= 0.08) & (rad < 0.22)
    m_hi = rad >= 0.22

    e_lo = float(psd[:, m_lo].mean())
    e_mid = float(psd[:, m_mid].mean())
    e_hi = float(psd[:, m_hi].mean())

    # 16-bin radial profile (normalized frequency 0..0.5)
    bins = np.linspace(0.0, 0.5, 17)
    profile = []
    for i in range(16):
        bm = (rad >= bins[i]) & (rad < bins[i + 1])
        profile.append(float(psd[:, bm].mean()) if bm.any() else 0.0)

    # Temporal flicker PSD: power of frame-to-frame difference in mid/high spatial bands
    if n >= 2:
        dy = y[1:] - y[:-1]
        dfft = np.fft.rfft2(dy)
        dpsd = (dfft.real ** 2 + dfft.imag ** 2) / (h * w)
        t_lo = float(dpsd[:, m_lo].mean())
        t_mid = float(dpsd[:, m_mid].mean())
        t_hi = float(dpsd[:, m_hi].mean())
    else:
        t_lo = t_mid = t_hi = 0.0

    return {
        "e_low": e_lo,
        "e_mid": e_mid,
        "e_high": e_hi,
        "t_flicker_low": t_lo,
        "t_flicker_mid": t_mid,
        "t_flicker_high": t_hi,
        "radial_bins_16": profile,
    }


@torch.no_grad()
def probe_recurrent_amplification_rbv(
    net: torch.nn.Module,
    sd_base: dict,
    sd_ft: dict,
    lq_seq: torch.Tensor,
    dev: str,
) -> dict:
    """Measure per-frame feature L2 drift after forward_resblocks, backward_resblocks,
    fusion, and final RGB output over a 25-frame sequence."""
    x = lq_seq.to(dev)  # [T, 3, H, W]

    def _capture_rbv(ap: float, ah: float):
        sd = {}
        for k, v0 in sd_base.items():
            v1 = sd_ft[k]
            if any(k.startswith(p) for p in ("basicvsr.forward_resblocks", "basicvsr.backward_resblocks")):
                sd[k] = (1 - ap) * v0.float() + ap * v1.float()
            elif any(k.startswith(p) for p in ("basicvsr.fusion", "basicvsr.upsample1", "basicvsr.upsample2", "basicvsr.conv_hr", "basicvsr.conv_last")):
                sd[k] = (1 - ah) * v0.float() + ah * v1.float()
            else:
                sd[k] = v0.clone()
        net.load_state_dict(sd, strict=True)
        net.eval()

        # Hook fusion input (concat of bwd+fwd prop features) and output
        feats_fwd, feats_bwd, feats_fus = [], [], []
        h1 = net.basicvsr.forward_resblocks.register_forward_hook(lambda m, inp, out: feats_fwd.append(out.detach().cpu()))
        h2 = net.basicvsr.backward_resblocks.register_forward_hook(lambda m, inp, out: feats_bwd.append(out.detach().cpu()))
        h3 = net.basicvsr.fusion.register_forward_hook(lambda m, inp, out: feats_fus.append(out.detach().cpu()))
        rgb = net(x).detach().cpu()
        h1.remove(); h2.remove(); h3.remove()
        # backward_resblocks runs in reverse frame order (T-1..0), reverse to align with t=0..T-1
        feats_bwd = list(reversed(feats_bwd))
        return {
            "fwd": torch.cat(feats_fwd, dim=0),
            "bwd": torch.cat(feats_bwd, dim=0),
            "fus": torch.cat(feats_fus, dim=0),
            "rgb": rgb,
        }

    ref = _capture_rbv(0.0, 0.0)
    out = {}
    for tag, (ap, ah) in [("prop_only", (1.0, 0.0)), ("head_only", (0.0, 1.0)), ("dec_05_10", (0.5, 1.0)), ("full_ft", (1.0, 1.0))]:
        cur = _capture_rbv(ap, ah)
        out[tag] = {}
        for k in ("fwd", "bwd", "fus", "rgb"):
            diff = (cur[k] - ref[k]).reshape(x.shape[0], -1)
            base_n = ref[k].reshape(x.shape[0], -1).norm(dim=1).clamp_min(1e-8)
            rel = (diff.norm(dim=1) / base_n).tolist()
            out[tag][k] = [float(v) for v in rel]
    return out


@torch.no_grad()
def probe_recurrent_amplification_rvf(
    net: torch.nn.Module,
    sd_base: dict,
    sd_ft: dict,
    lq_seq: torch.Tensor,
    dev: str,
) -> dict:
    """Measure per-frame unidirectional recurrent feature drift (t=0..T-1) on RealViformer."""
    x = lq_seq.unsqueeze(0).to(dev)  # [1, T, 3, H, W]
    head_pfx = ("upconv1.", "upconv2.", "conv_hr.", "conv_last.")

    def _capture_rvf(ap: float, ah: float):
        sd = {}
        for k, v0 in sd_base.items():
            v1 = sd_ft[k]
            if not torch.is_floating_point(v0) or k.startswith("spynet."):
                sd[k] = v0.clone()
            elif any(k.startswith(p) for p in head_pfx):
                sd[k] = v0 + ah * (v1 - v0)
            else:
                sd[k] = v0 + ap * (v1 - v0)
        net.load_state_dict(sd, strict=True)
        net.eval()

        feats_ref = []
        h1 = net.refinement.register_forward_hook(lambda m, inp, out: feats_ref.append(out.detach().cpu()))
        rgb = infer_rvf(net, x).squeeze(0).detach().cpu()
        h1.remove()
        return {"prop_out": torch.cat(feats_ref, dim=0), "rgb": rgb}

    ref = _capture_rvf(0.0, 0.0)
    out = {}
    for tag, (ap, ah) in [("prop_only", (1.0, 0.0)), ("head_only", (0.0, 1.0)), ("dec_05_10", (0.5, 1.0)), ("full_ft", (1.0, 1.0))]:
        cur = _capture_rvf(ap, ah)
        out[tag] = {}
        for k in ("prop_out", "rgb"):
            diff = (cur[k] - ref[k]).reshape(lq_seq.shape[0], -1)
            base_n = ref[k].reshape(lq_seq.shape[0], -1).norm(dim=1).clamp_min(1e-8)
            rel = (diff.norm(dim=1) / base_n).tolist()
            out[tag][k] = [float(v) for v in rel]
    return out


def apply_custom_group_sd(sd_base: dict, sd_ft: dict, active_prefixes: tuple[str, ...], exclude_prefixes: tuple[str, ...] = ()) -> dict:
    out = {}
    for k, v0 in sd_base.items():
        v1 = sd_ft[k]
        if not torch.is_floating_point(v0):
            out[k] = v0.clone()
            continue
        if any(k.startswith(p) for p in active_prefixes) and not any(k.startswith(p) for p in exclude_prefixes):
            out[k] = v1.clone()
        else:
            out[k] = v0.clone()
    return out


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", os.path.join(REPO_ROOT, "runs", "adaptive_wsi"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_root, "runs", "phase5")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"

    data_root = os.path.join(args.work_root, "assets", "data")
    ckpt_root = os.path.join(args.work_root, "assets", "ckpts")

    ds_reds = load_dataset("reds_real", os.path.join(data_root, "reds_real_c9", "LQ"), os.path.join(data_root, "reds_real_c9", "GT"))
    ds_mvsr = load_dataset("mvsr4x", os.path.join(data_root, "mvsr4x", "LQ4x"), os.path.join(data_root, "mvsr4x", "GT"))
    # Unseen 25-frame sequence from wild_100f_dyn_lq (Segment 2 H.264 frames 33..57) for recurrent drift test
    wild_lq_root = os.path.join(data_root, "wild_100f_dyn_lq")
    wild_clips = sorted(d for d in os.listdir(wild_lq_root) if os.path.isdir(os.path.join(wild_lq_root, d)))
    wild_25 = {}
    for c in wild_clips:
        fns = [f"{i:08d}.png" for i in range(33, 58)]
        frames = [read_rgb(os.path.join(wild_lq_root, c, fn)) for fn in fns]
        wild_25[c] = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0

    lp = EM.LPIPS(device=dev)
    dists_m = C.DistsMetric(device=dev)

    results = {}

    for arch in ("rbv", "rvf"):
        print(f"\n==================== PHASE 5 MECHANISTIC PROBE: {arch.upper()} ====================", flush=True)
        if arch == "rbv":
            model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
            sd_base = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            load_ckpt(os.path.join(ckpt_root, "B1_uniform_last.pth"), model_obj)
            sd_ft = {k: v.detach().cpu().clone() for k, v in model_obj.net.state_dict().items()}
            slider = DecoupledWeightSlider(model_obj.net, sd_base, sd_ft, arch="rbv", device=dev)
            net_core = model_obj.net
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
            slider = DecoupledWeightSlider(model_obj, sd_base, sd_ft, arch="rvf", device=dev)
            net_core = model_obj

        arch_out = {"psd": {}, "recurrent_drift": {}, "submodules_reds_real": {}}

        # 1. Radial Spatial PSD & Temporal Flicker PSD on REDS-Real and MVSR4x
        for ds_name, ds in (("reds_real", ds_reds), ("mvsr4x", ds_mvsr)):
            arch_out["psd"][ds_name] = {}
            # GT reference PSD
            gt_psds = [radial_psd_and_flicker(ds["gts_u8"][c]) for c in ds["clips"]]
            arch_out["psd"][ds_name]["gt"] = {
                k: (np.mean([g[k] for g in gt_psds], axis=0).tolist() if isinstance(gt_psds[0][k], list) else float(np.mean([g[k] for g in gt_psds])))
                for k in gt_psds[0]
            }
            for tag, (ap, ah) in [
                ("base_00", (0.0, 0.0)),
                ("prop_10", (1.0, 0.0)),
                ("head_01", (0.0, 1.0)),
                ("dec_05_10", (0.5, 1.0)),
                ("full_11", (1.0, 1.0)),
            ]:
                slider.set_alphas(ap, ah)
                psds = [radial_psd_and_flicker(infer_clip(arch, model_obj, ds["lqs_t"][c], dev, chunk=9)) for c in ds["clips"]]
                agg_p = {
                    k: (np.mean([g[k] for g in psds], axis=0).tolist() if isinstance(psds[0][k], list) else float(np.mean([g[k] for g in psds])))
                    for k in psds[0]
                }
                arch_out["psd"][ds_name][tag] = agg_p
                gt_p = arch_out["psd"][ds_name]["gt"]
                print(
                    f"  [PSD {arch.upper()} | {ds_name:9s} | {tag:9s}] "
                    f"E_hi/GT={agg_p['e_high']/gt_p['e_high']:.3f} "
                    f"E_mid/GT={agg_p['e_mid']/gt_p['e_mid']:.3f} "
                    f"Flicker_hi/GT={agg_p['t_flicker_high']/gt_p['t_flicker_high']:.3f}",
                    flush=True,
                )

        # 2. Recurrent Feature Amplification Probe (mean over 5 unseen 25-frame sequences)
        drifts = []
        for c in wild_clips:
            if arch == "rbv":
                drifts.append(probe_recurrent_amplification_rbv(net_core, sd_base, sd_ft, wild_25[c], dev))
            else:
                drifts.append(probe_recurrent_amplification_rvf(net_core, sd_base, sd_ft, wild_25[c], dev))
        for tag in drifts[0]:
            arch_out["recurrent_drift"][tag] = {}
            for k in drifts[0][tag]:
                mean_curve = np.mean([d[tag][k] for d in drifts], axis=0)
                arch_out["recurrent_drift"][tag][k] = [float(v) for v in mean_curve]
        if arch == "rbv":
            fwd_c = arch_out["recurrent_drift"]["prop_only"]["fwd"]
            bwd_c = arch_out["recurrent_drift"]["prop_only"]["bwd"]
            print(f"  [DRIFT RBV prop_only] fwd t=0:{fwd_c[0]:.4f} -> t=12:{fwd_c[12]:.4f} -> t=24:{fwd_c[24]:.4f} | bwd t=24:{bwd_c[24]:.4f} -> t=12:{bwd_c[12]:.4f} -> t=0:{bwd_c[0]:.4f}", flush=True)
        else:
            p_c = arch_out["recurrent_drift"]["prop_only"]["prop_out"]
            h_c = arch_out["recurrent_drift"]["head_only"]["rgb"]
            print(f"  [DRIFT RVF] prop_only feat t=0:{p_c[0]:.4f} -> t=12:{p_c[12]:.4f} -> t=24:{p_c[24]:.4f} | head_only rgb t=0:{h_c[0]:.4f} -> t=24:{h_c[24]:.4f}", flush=True)

        # 3. Fine-Grained Sub-Module Decomposition on REDS-Real (30 clips)
        if arch == "rbv":
            sub_groups = {
                "base_00": (),
                "only_bwd_prop": ("basicvsr.backward_resblocks",),
                "only_fwd_prop": ("basicvsr.forward_resblocks",),
                "both_prop": ("basicvsr.backward_resblocks", "basicvsr.forward_resblocks"),
                "only_fusion": ("basicvsr.fusion",),
                "only_upsample": ("basicvsr.upsample1", "basicvsr.upsample2"),
                "only_conv_hr_last": ("basicvsr.conv_hr", "basicvsr.conv_last"),
                "full_head": ("basicvsr.fusion", "basicvsr.upsample1", "basicvsr.upsample2", "basicvsr.conv_hr", "basicvsr.conv_last"),
            }
        else:
            sub_groups = {
                "base_00": (),
                "only_shallow_attn": ("shallow_extraction.", "attn_merge."),
                "only_enc_latent": ("encoder_level1.", "down1_2.", "encoder_level2.", "down2_3.", "latent."),
                "only_dec_refine": ("up3_2.", "reduce_chan_level2.", "decoder_level2.", "up2_1.", "decoder_level1.", "refinement.", "compress."),
                "only_upconv": ("upconv1.", "upconv2."),
                "only_conv_hr_last": ("conv_hr.", "conv_last."),
                "full_head": ("upconv1.", "upconv2.", "conv_hr.", "conv_last."),
            }

        for gname, pfxs in sub_groups.items():
            sd_g = apply_custom_group_sd(sd_base, sd_ft, pfxs)
            net_core.load_state_dict(sd_g, strict=True)
            net_core.eval()
            pmap = {c: infer_clip(arch, model_obj, ds_reds["lqs_t"][c], dev, chunk=9) for c in ds_reds["clips"]}
            agg, _ = score_paired_dataset(pmap, ds_reds["gts_u8"], ds_reds["clips"], lp, dists_m, dev)
            arch_out["submodules_reds_real"][gname] = agg
            print(
                f"  [SUBMOD {arch.upper()} | {gname:18s}] PSNR={agg['psnr']:.3f} SSIM={agg['ssim']:.4f} "
                f"LPIPS={agg['lpips']:.4f} DISTS={agg['dists']:.4f} tLP={agg['tlp']:.4f} Ew={agg['e_warp']:.3f}",
                flush=True,
            )

        results[arch] = arch_out
        del model_obj, slider
        torch.cuda.empty_cache()

    out_path = os.path.join(args.out_dir, "phase5_mechanistic_probe.json")
    dump_json(out_path, results)
    print(f"\n[PHASE 5 COMPLETE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
