# -*- coding: utf-8 -*-
"""Input degradation and content probes for Input-Adaptive Decoupled WSI.

Provides four families of per-clip / per-chunk probes extracted strictly from LR
input sequences (no GT access):
  S1 (RBV-native, 0 extra FLOPs): image_cleaning residual statistics.
  S2 (Architecture-agnostic analytic, <1 ms): Haar HH noise MAD, Laplacian
     sharpness, Sobel gradient energy, radial FFT high-frequency energy ratio,
     8x8 JPEG/H.264 blockiness ratio, chroma noise, and temporal frame diff.
  S3 (Shared frozen-SpyNet motion, 0 extra FLOPs): mean flow magnitude and
     forward-backward occlusion fraction.
  S4 (Blind IQA, optional): LR MUSIQ and NIQE via pyiqa.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _rgb_to_ycbcr(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x: [N, 3, H, W] in [0, 1] -> Y, Cb, Cr each [N, 1, H, W]."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


@torch.no_grad()
def extract_analytic_probes(lqs: torch.Tensor) -> dict[str, float]:
    """Extract architecture-agnostic analytic degradation/content probes.

    Args:
        lqs: [N, 3, H, W] float tensor in [0, 1] on CPU or GPU.
    Returns:
        Dictionary of scalar float probes averaged across frames.
    """
    x = lqs.float()
    if x.ndim == 5:
        x = x.squeeze(0)
    n, _, h, w = x.shape
    y, cb, cr = _rgb_to_ycbcr(x)

    # 1. Laplacian variance & absolute mean (sharpness / inverse optical blur)
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(y, lap_k, padding=1)
    lap_var = float(lap.var(dim=(2, 3)).mean().item())
    lap_abs = float(lap.abs().mean().item())

    # 2. Sobel gradient magnitude (edge / texture energy)
    sx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 8.0
    sy = sx.transpose(2, 3)
    gx = F.conv2d(y, sx, padding=1)
    gy = F.conv2d(y, sy, padding=1)
    grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    grad_mean = float(grad_mag.mean().item())
    grad_p90 = float(torch.quantile(grad_mag.reshape(n, -1), 0.90, dim=1).mean().item())

    # 3. Haar HH-wavelet MAD noise estimator (Donoho 1995)
    hh_k = torch.tensor(
        [[0.5, -0.5], [-0.5, 0.5]],
        device=x.device,
        dtype=torch.float32,
    ).view(1, 1, 2, 2)
    hh_y = F.conv2d(y, hh_k, stride=2).abs().reshape(n, -1)
    noise_mad = float((hh_y.median(dim=1).values / 0.6745).mean().item())
    noise_mean = float(hh_y.mean().item())

    # Chroma HH noise (compression / sensor color noise)
    hh_cb = F.conv2d(cb, hh_k, stride=2).abs().reshape(n, -1)
    hh_cr = F.conv2d(cr, hh_k, stride=2).abs().reshape(n, -1)
    chroma_mad = float(
        0.5 * ((hh_cb.median(dim=1).values + hh_cr.median(dim=1).values) / 0.6745).mean().item()
    )

    # 4. Radial FFT high-frequency energy ratio (scale/contrast invariant blur metric)
    # Remove DC per frame so brightness doesn't dominate total power
    y_zm = y - y.mean(dim=(2, 3), keepdim=True)
    fft = torch.fft.rfft2(y_zm[:, 0])  # [N, H, W//2 + 1]
    psd = (fft.real * fft.real + fft.imag * fft.imag)
    fy = torch.fft.fftfreq(h, device=x.device).view(1, h, 1)
    fx = torch.fft.rfftfreq(w, device=x.device).view(1, 1, -1)
    rad = torch.sqrt(fy * fy + fx * fx)  # [0, ~0.707]
    tot_p = psd.sum(dim=(1, 2)).clamp_min(1e-12)
    mid_mask = (rad >= 0.12) & (rad < 0.28)
    hi_mask = rad >= 0.28
    hf_ratio = float((psd[:, hi_mask[0]].sum(dim=1) / tot_p).mean().item())
    mf_ratio = float((psd[:, mid_mask[0]].sum(dim=1) / tot_p).mean().item())
    # Spectral centroid (higher = sharper or noisier; lower = blurrier)
    spec_centroid = float(((psd * rad).sum(dim=(1, 2)) / tot_p).mean().item())

    # 5. 8x8 JPEG / H.264 blockiness index (boundary vs interior gradients)
    # Compute |Y(i, 8k) - Y(i, 8k-1)| vs non-boundary horizontal & vertical diffs
    dh = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()  # width w-1, index j corresponds to edge (j, j+1)
    dv = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs()
    h_idx = torch.arange(w - 1, device=x.device)
    v_idx = torch.arange(h - 1, device=x.device)
    h_blk = (h_idx % 8 == 7)
    v_blk = (v_idx % 8 == 7)
    # Also check 4x4 (H.264/HEVC 4x4 transform block boundaries)
    h_blk4 = (h_idx % 4 == 3)
    v_blk4 = (v_idx % 4 == 3)

    if h_blk.any() and (~h_blk).any() and v_blk.any() and (~v_blk).any():
        bh = dh[:, :, :, h_blk].mean()
        ih = dh[:, :, :, ~h_blk].mean().clamp_min(1e-8)
        bv = dv[:, :, v_blk, :].mean()
        iv = dv[:, :, ~v_blk, :].mean().clamp_min(1e-8)
        blockiness_8 = float(0.5 * (bh / ih + bv / iv).item())
        blockiness_8_diff = float(0.5 * ((bh - ih) + (bv - iv)).item())
    else:
        blockiness_8 = 1.0
        blockiness_8_diff = 0.0

    if h_blk4.any() and (~h_blk4).any() and v_blk4.any() and (~v_blk4).any():
        bh4 = dh[:, :, :, h_blk4].mean()
        ih4 = dh[:, :, :, ~h_blk4].mean().clamp_min(1e-8)
        bv4 = dv[:, :, v_blk4, :].mean()
        iv4 = dv[:, :, ~v_blk4, :].mean().clamp_min(1e-8)
        blockiness_4 = float(0.5 * (bh4 / ih4 + bv4 / iv4).item())
    else:
        blockiness_4 = 1.0

    # 6. Blur-vs-Edge sharpness (ratio of Laplacian energy to Sobel energy)
    # Sharp edges have high Lap/Grad; smooth blurred edges have low Lap/Grad.
    sharp_ratio = float(lap_abs / max(grad_mean, 1e-8))

    # 7. Noise-to-signal ratio (HH noise MAD normalized by edge energy)
    nsr = float(noise_mad / max(grad_mean, 1e-8))

    # 8. Temporal frame difference (motion / temporal noise)
    if n >= 2:
        tdiff = (y[1:] - y[:-1]).abs()
        temp_diff_mean = float(tdiff.mean().item())
        temp_diff_p90 = float(torch.quantile(tdiff.reshape(n - 1, -1), 0.90, dim=1).mean().item())
        # Temporal high-frequency jitter (difference of Haar HH between frames)
        hh_seq = F.conv2d(y, hh_k, stride=2)
        temp_hf_diff = float((hh_seq[1:] - hh_seq[:-1]).abs().mean().item())
    else:
        temp_diff_mean = 0.0
        temp_diff_p90 = 0.0
        temp_hf_diff = 0.0

    # 9. Flat-pixel fraction (fraction of pixels with very small gradient)
    flat_frac = float((grad_mag < 0.015).float().mean().item())
    # 10. Intensity contrast (std of Y)
    luma_std = float(y.std(dim=(2, 3)).mean().item())

    return {
        "lap_var": lap_var,
        "lap_abs": lap_abs,
        "grad_mean": grad_mean,
        "grad_p90": grad_p90,
        "sharp_ratio": sharp_ratio,
        "noise_mad": noise_mad,
        "noise_mean": noise_mean,
        "chroma_mad": chroma_mad,
        "nsr": nsr,
        "hf_ratio": hf_ratio,
        "mf_ratio": mf_ratio,
        "spec_centroid": spec_centroid,
        "blockiness_8": blockiness_8,
        "blockiness_8_diff": blockiness_8_diff,
        "blockiness_4": blockiness_4,
        "temp_diff_mean": temp_diff_mean,
        "temp_diff_p90": temp_diff_p90,
        "temp_hf_diff": temp_hf_diff,
        "flat_frac": flat_frac,
        "luma_std": luma_std,
        "log_lap_var": float(math.log(max(lap_var, 1e-12))),
        "log_noise_mad": float(math.log(max(noise_mad, 1e-12))),
        "resolution_area": float(h * w),
    }


@torch.no_grad()
def extract_rbv_clean_probe(net: torch.nn.Module, lqs: torch.Tensor) -> dict[str, float]:
    """Extract zero-extra-FLOP internal degradation probe from RealBasicVSR.image_cleaning.

    Args:
        net: RealBasicVSR module (frozen image_cleaning in eval mode).
        lqs: [N, 3, H, W] float tensor in [0, 1] on same device as net.
    """
    x = lqs.float()
    if x.ndim == 5:
        x = x.squeeze(0)
    n = x.shape[0]
    res_list = [net.image_cleaning(x[i:i + 1]) for i in range(n)]
    res = torch.cat(res_list, dim=0)  # [N, 3, H, W]
    abs_res = res.abs()

    clean_l1 = float(abs_res.mean().item())
    clean_l2 = float(torch.sqrt((res * res).mean()).item())
    clean_p90 = float(torch.quantile(abs_res.reshape(n, -1), 0.90, dim=1).mean().item())
    clean_p99 = float(torch.quantile(abs_res.reshape(n, -1), 0.99, dim=1).mean().item())
    clean_std = float(res.std(dim=(1, 2, 3)).mean().item())

    # Ratio of cleaning energy to input gradient energy (normalizes for busy scenes)
    y, _, _ = _rgb_to_ycbcr(x)
    sx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 8.0
    gx = F.conv2d(y, sx, padding=1)
    gy = F.conv2d(y, sx.transpose(2, 3), padding=1)
    grad_mean = float(torch.sqrt(gx * gx + gy * gy + 1e-12).mean().item())

    # High-frequency content of the cleaning residual itself
    hh_k = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], device=x.device).view(1, 1, 2, 2)
    res_y = 0.299 * res[:, 0:1] + 0.587 * res[:, 1:2] + 0.114 * res[:, 2:3]
    clean_hf = float(F.conv2d(res_y, hh_k, stride=2).abs().mean().item())

    # How much image_cleaning changed sharpness (positive = sharpened, negative = denoised/smoothed)
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
    ).view(1, 1, 3, 3)
    y_cl, _, _ = _rgb_to_ycbcr((x + res).clamp(0, 1))
    lap_in = float(F.conv2d(y, lap_k, padding=1).abs().mean().item())
    lap_cl = float(F.conv2d(y_cl, lap_k, padding=1).abs().mean().item())
    clean_sharp_ratio = float(lap_cl / max(lap_in, 1e-8))

    return {
        "clean_l1": clean_l1,
        "clean_l2": clean_l2,
        "clean_p90": clean_p90,
        "clean_p99": clean_p99,
        "clean_std": clean_std,
        "clean_rel_grad": float(clean_l1 / max(grad_mean, 1e-8)),
        "clean_hf": clean_hf,
        "clean_sharp_ratio": clean_sharp_ratio,
    }


@torch.no_grad()
def extract_spynet_probe(spynet: torch.nn.Module, lqs: torch.Tensor) -> dict[str, float]:
    """Extract optical-flow motion and forward-backward consistency from frozen SpyNet.

    Works on both RealBasicVSR (net.basicvsr.spynet) and RealViformer (net.spynet).
    """
    x = lqs.float()
    if x.ndim == 5:
        x = x.squeeze(0)
    n, _, h, w = x.shape
    if n < 2:
        return {"flow_mag": 0.0, "flow_p90": 0.0, "flow_fb_err": 0.0}

    # Subsample up to 4 adjacent pairs for speed
    step = max(1, (n - 1) // 4)
    pairs = list(range(0, n - 1, step))[:4]
    f_mags, f_p90s, fb_errs = [], [], []

    # RealViformer's SpyNet expects (ref, supp) in [0,1]; RBV's SPyNet too.
    gy, gx = torch.meshgrid(
        torch.arange(h, device=x.device),
        torch.arange(w, device=x.device),
        indexing="ij",
    )
    base_grid = torch.stack((gx, gy), 0).float().unsqueeze(0)

    def _warp_flow(f: torch.Tensor, fl: torch.Tensor) -> torch.Tensor:
        g = base_grid + fl
        g[:, 0] = 2.0 * g[:, 0] / max(w - 1, 1) - 1.0
        g[:, 1] = 2.0 * g[:, 1] / max(h - 1, 1) - 1.0
        return F.grid_sample(f, g.permute(0, 2, 3, 1), align_corners=True, mode="bilinear", padding_mode="border")

    for i in pairs:
        f_fwd = spynet(x[i:i + 1], x[i + 1:i + 2])  # flow from i to i+1
        f_bwd = spynet(x[i + 1:i + 2], x[i:i + 1])
        mag = torch.sqrt(f_fwd[:, 0] ** 2 + f_fwd[:, 1] ** 2 + 1e-12)
        f_mags.append(float(mag.mean().item()))
        f_p90s.append(float(torch.quantile(mag.reshape(-1), 0.90).item()))
        fb = f_fwd + _warp_flow(f_bwd, f_fwd)
        fb_err = torch.sqrt(fb[:, 0] ** 2 + fb[:, 1] ** 2 + 1e-12)
        fb_errs.append(float(fb_err.mean().item()))

    return {
        "flow_mag": float(np.mean(f_mags)),
        "flow_p90": float(np.mean(f_p90s)),
        "flow_fb_err": float(np.mean(fb_errs)),
    }


@torch.no_grad()
def extract_iqa_probes(
    frames_u8: list[np.ndarray],
    musiq_metric: Any | None = None,
    niqe_metric: Any | None = None,
    max_frames: int = 5,
) -> dict[str, float]:
    """Extract zero-shot blind IQA probes on LR frames (MUSIQ / NIQE)."""
    out: dict[str, float] = {}
    sub = frames_u8[:max_frames]
    if musiq_metric is not None:
        out["lr_musiq"] = float(np.mean(musiq_metric.per_frame(sub, bs=1)))
    if niqe_metric is not None:
        vals = []
        for f in sub:
            t = torch.from_numpy(f).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            try:
                v = float(niqe_metric(t.to(next(niqe_metric.parameters()).device if any(True for _ in niqe_metric.parameters()) else "cpu")).item())
            except Exception:
                v = float(niqe_metric(t).item())
            if math.isfinite(v):
                vals.append(v)
        out["lr_niqe"] = float(np.mean(vals)) if vals else float("nan")
    return out
