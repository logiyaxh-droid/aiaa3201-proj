# -*- coding: utf-8 -*-
"""Generate 1080p presentation-ready comparison demos for AdaWSI-Phys & AdaSoup-ReCal.

Produces curated 1920x1080 H.264 (yuv420p, CRF 18, +faststart) comparison videos
with crisp PIL typography, 2x magnified loupe / side-by-side ROI views, and a live
bottom telemetry HUD showing physical LR probes (q, b8), active degradation regime,
and single-pass GPU weights:

  1. dyn100_B_indoor_rbv_demo2x2.mp4     : 100f dynamic 3-regime stream (CNN RealBasicVSR)
  2. dyn100_E_night_sign_rbv_demo2x2.mp4 : 100f low-light dynamic stream (CNN RealBasicVSR)
  3. dyn100_E_night_sign_rvf_demo2x2.mp4 : 100f low-light dynamic stream (Transformer RealViformer)
  4. mvsr4x_optical_demo2x2.mp4          : Unseen real dual-camera optical blur (#263, #139, #115)
  5. videolq_blind_demo2x2.mp4           : Blind internet video (#037, #031, #010)
  6. adawsi_showcase_1080p.mp4           : Unified ~48s presentation showcase reel with title cards

Usage (on GPU host with ADAWSI_WORK_ROOT configured):
  python experiments/demo_generation/build_adawsi_demos.py \
      --work-root /mnt/data/aiaa3201_adaptive_wsi \
      --out-dir /mnt/data/aiaa3201_adaptive_wsi/demos_adaptive_wsi
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "07_adaptive_wsi"),
    os.path.join(REPO_ROOT, "experiments", "06_realworld_pixel_ft"),
    os.path.join(REPO_ROOT, "experiments", "04_uncertainty_and_ft", "quality_metrics"),
    os.path.join(REPO_ROOT, "experiments", "05_generative_priors"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evalkit import metrics as EM
from eval_weight_interp import dump_json, read_rgb
from models.ua_realbasicvsr import UARBVSR
from phase0_five_regime_probe import infer_clip, load_dataset
from phase1_calibrate_and_eval import PhysRouter
from phase2_dynamic_stream import SEG_BOUNDS, ensure_dynamic_wild_dataset
from phase4_mixed_and_adasoup import TwoExpertSoupSlider
from phase6_rvf_adasoup_and_ganrecal import RVFSoupSlider
from probes import extract_analytic_probes
from run_s11_realviformer_wsi import load_realviformer
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider

W_OUT, H_OUT = 1920, 1080
HUD_H = 60
PW, PH = 960, (H_OUT - HUD_H) // 2  # 960 x 510 per quadrant
HDR_H = 34


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        cands = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        cands = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for p in cands:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONTS = {
    "hdr": load_font(18, bold=True),
    "badge": load_font(15, bold=False, mono=True),
    "hud_bold": load_font(17, bold=True),
    "hud_mono": load_font(16, bold=True, mono=True),
    "hud_small": load_font(14, bold=False),
    "title": load_font(44, bold=True),
    "subtitle": load_font(24, bold=False),
    "chapter": load_font(36, bold=True),
    "body": load_font(21, bold=False),
    "body_bold": load_font(21, bold=True),
    "mono_lg": load_font(19, bold=True, mono=True),
}


def policy_zero_opt(p: dict) -> tuple[float, float, float, float]:
    """Exact Phase 8A AdaSoup-ReCal (zero-floor) routing policy."""
    comp = max(0.0, p["blockiness_8"] - 1.012)
    gamma = 1.0 - math.exp(-comp / 0.055)
    opt_gate = 0.50 / (1.0 + math.exp(-float(np.clip((p["sharp_ratio"] - 1.42) / 0.12, -30, 30))))
    return (1.0 - gamma) * opt_gate, gamma * 0.50, 1.0 - gamma, gamma


def open_ffmpeg_writer(out_path: str, fps: int = 24, crf: int = 18) -> subprocess.Popen:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_OUT}x{H_OUT}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def close_ffmpeg_writer(proc: subprocess.Popen, out_path: str) -> None:
    assert proc.stdin is not None and proc.stderr is not None
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace")
    rc = proc.wait()
    if rc != 0:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise RuntimeError(f"ffmpeg failed (rc={rc}) for {out_path}:\n{err[-1500:]}")
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  [OK] Wrote {out_path} ({mb:.2f} MB)", flush=True)


def fit_16x9_fullbleed(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Scale to cover (tw, th) preserving aspect ratio, then center-crop."""
    h, w = rgb.shape[:2]
    scale = max(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    y0 = max(0, (nh - th) // 2)
    x0 = max(0, (nw - tw) // 2)
    return resized[y0:y0 + th, x0:x0 + tw].copy()


def fit_letterbox(rgb: np.ndarray, tw: int, th: int, bg: tuple[int, int, int] = (14, 17, 23)) -> tuple[np.ndarray, float, int, int]:
    """Aspect-preserving resize into (tw, th) with dark letterbox; returns (canvas, scale, ox, oy)."""
    h, w = rgb.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), bg, dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas, scale, ox, oy


def select_dyn_loupe_box(
    frames_a: list[np.ndarray],
    frames_b: list[np.ndarray],
    cw: int = 160,
    ch: int = 90,
) -> tuple[int, int]:
    """Select (x, y) in fullbleed (PW, PH - HDR_H) space with high edge + contrast, avoiding loupe corner."""
    img_h = PH - HDR_H
    acc = np.zeros((img_h, PW), dtype=np.float32)
    for idx in (16, 48, 82):
        fa = fit_16x9_fullbleed(frames_a[idx], PW, img_h)
        fb = fit_16x9_fullbleed(frames_b[idx], PW, img_h)
        gray = cv2.cvtColor(fb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.sqrt(gx * gx + gy * gy)
        diff = np.abs(fa.astype(np.float32) - fb.astype(np.float32)).mean(axis=2) / 255.0
        acc += (edge ** 0.65) * (diff + 0.025)

    # Loupe sits at bottom-right (PW - 2*cw - 12 .. PW, img_h - 2*ch - 12 .. img_h)
    lx0, ly0 = PW - cw * 2 - 20, img_h - ch * 2 - 20
    best_sc, best_xy = -1.0, (40, 40)
    for y in range(24, img_h - ch - 24, 16):
        for x in range(24, PW - cw - 24, 16):
            # Avoid overlapping the loupe overlay
            if x + cw > lx0 and y + ch > ly0:
                continue
            sc = float(acc[y:y + ch, x:x + cw].mean())
            if sc > best_sc:
                best_sc = sc
                best_xy = (x, y)
    return best_xy


def select_square_crop(ref_a: np.ndarray, ref_b: np.ndarray, guide: np.ndarray, crop: int = 220) -> tuple[int, int, int]:
    """Select square ROI (y, x, size) in native HR coordinates."""
    h, w = guide.shape[:2]
    c = max(96, min(crop, h // 2, w // 2))
    g_gray = cv2.cvtColor(guide, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(g_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    diff = np.abs(ref_a.astype(np.float32) - ref_b.astype(np.float32)).mean(axis=2) / 255.0
    score_map = (edge ** 0.7) * (diff + 0.015)

    by, bx = max(16, int(0.06 * h)), max(16, int(0.06 * w))
    best_sc, best_yx = -1.0, (by, bx)
    stride = max(16, c // 6)
    for y in range(by, max(by + 1, h - by - c), stride):
        for x in range(bx, max(bx + 1, w - bx - c), stride):
            sc = float(score_map[y:y + c, x:x + c].mean())
            if sc > best_sc:
                best_sc = sc
                best_yx = (y, x)
    return best_yx[0], best_yx[1], c


def draw_panel_header(
    title: str,
    badge: str,
    accent: tuple[int, int, int],
    highlight: bool = False,
) -> np.ndarray:
    """Render a crisp 960 x HDR_H RGB header bar via PIL."""
    bg = (22, 34, 28) if highlight else (20, 24, 32)
    im = Image.new("RGB", (PW, HDR_H), bg)
    dr = ImageDraw.Draw(im)
    # Left color accent bar
    dr.rectangle([0, 0, 6, HDR_H], fill=accent)
    # Bottom hairline
    dr.line([(0, HDR_H - 1), (PW, HDR_H - 1)], fill=(55, 62, 74), width=1)
    dr.text((16, 7), title, font=FONTS["hdr"], fill=accent if highlight else (240, 244, 248))
    if badge:
        bbox = dr.textbbox((0, 0), badge, font=FONTS["badge"])
        bw = bbox[2] - bbox[0]
        bx = PW - bw - 16
        dr.rounded_rectangle([bx - 8, 5, PW - 8, HDR_H - 5], radius=4, fill=(32, 38, 48), outline=accent if highlight else (70, 78, 92), width=1)
        dr.text((bx, 8), badge, font=FONTS["badge"], fill=(235, 242, 248))
    return np.asarray(im)


def render_dyn100_panel(
    rgb: np.ndarray,
    title: str,
    badge: str,
    accent: tuple[int, int, int],
    loupe_xy: tuple[int, int],
    cw: int = 160,
    ch: int = 90,
    highlight: bool = False,
) -> np.ndarray:
    img_h = PH - HDR_H
    body = fit_16x9_fullbleed(rgb, PW, img_h)
    x, y = loupe_xy
    crop = body[y:y + ch, x:x + cw]
    zoom = cv2.resize(crop, (cw * 2, ch * 2), interpolation=cv2.INTER_NEAREST)

    # Place 2x loupe at bottom-right
    lx = PW - cw * 2 - 12
    ly = img_h - ch * 2 - 12
    # Draw connector line from ROI box to loupe
    cv2.rectangle(body, (x, y), (x + cw, y + ch), accent, 2, cv2.LINE_AA)
    body[ly:ly + ch * 2, lx:lx + cw * 2] = zoom
    cv2.rectangle(body, (lx - 2, ly - 2), (lx + cw * 2 + 1, ly + ch * 2 + 1), accent, 2)

    hdr = draw_panel_header(title, badge, accent, highlight=highlight)
    panel = np.vstack([hdr, body])
    if highlight:
        cv2.rectangle(panel, (1, 1), (PW - 2, PH - 2), accent, 2)
    return panel


def render_split_roi_panel(
    rgb: np.ndarray,
    title: str,
    badge: str,
    accent: tuple[int, int, int],
    roi_yxs: tuple[int, int, int],
    highlight: bool = False,
) -> np.ndarray:
    """Render side-by-side full frame (left) + huge crisp ROI zoom (right) inside 960x510."""
    img_h = PH - HDR_H  # 476
    half_w = PW // 2 - 2  # 478
    ry, rx, rs = roi_yxs
    h, w = rgb.shape[:2]
    ry = max(0, min(ry, h - rs))
    rx = max(0, min(rx, w - rs))

    # Left half: full frame with ROI box
    left, scale, ox, oy = fit_letterbox(rgb, half_w, img_h)
    bx1 = int(round(ox + rx * scale))
    by1 = int(round(oy + ry * scale))
    bx2 = int(round(ox + (rx + rs) * scale))
    by2 = int(round(oy + (ry + rs) * scale))
    cv2.rectangle(left, (bx1, by1), (bx2, by2), (255, 65, 65), 2, cv2.LINE_AA)

    # Right half: crisp zoom of ROI patch
    patch = rgb[ry:ry + rs, rx:rx + rs]
    right, _, _, _ = fit_letterbox(
        cv2.resize(patch, (img_h, img_h), interpolation=cv2.INTER_NEAREST if rs < img_h else cv2.INTER_AREA),
        PW - half_w - 4,
        img_h,
    )
    cv2.rectangle(right, (0, 0), (right.shape[1] - 1, right.shape[0] - 1), accent if highlight else (85, 95, 110), 2)

    div = np.full((img_h, 4, 3), (18, 22, 28), dtype=np.uint8)
    body = np.hstack([left, div, right])
    hdr = draw_panel_header(title, badge, accent, highlight=highlight)
    panel = np.vstack([hdr, body])
    if highlight:
        cv2.rectangle(panel, (1, 1), (PW - 2, PH - 2), accent, 2)
    return panel


def render_dyn100_hud(
    frame_idx: int,
    total_frames: int,
    arch_label: str,
    clip_name: str,
    probe: dict,
    ap_phys: float,
    soup_w: tuple[float, float, float, float],
) -> np.ndarray:
    """Render sleek 1920 x HUD_H live telemetry bar for 100-frame dynamic switching."""
    im = Image.new("RGB", (W_OUT, HUD_H), (13, 17, 23))
    dr = ImageDraw.Draw(im)
    dr.line([(0, 0), (W_OUT, 0)], fill=(55, 65, 80), width=2)

    if frame_idx < 33:
        seg_text, seg_col = "SEG 1: Clean / Mild", (64, 158, 255)
    elif frame_idx < 66:
        seg_text, seg_col = "SEG 2: Heavy H.264", (245, 130, 48)
    else:
        seg_text, seg_col = "SEG 3: Optical Defocus", (175, 115, 255)

    # Col 1 (16..316): Regime pill
    dr.rounded_rectangle([16, 12, 316, 48], radius=6, fill=(28, 34, 46), outline=seg_col, width=2)
    dr.ellipse([28, 24, 40, 36], fill=seg_col)
    dr.text((48, 20), seg_text, font=FONTS["hud_bold"], fill=(242, 246, 250))

    # Col 2 (336..880): Backbone + LR probes
    dr.text((336, 10), f"{arch_label}  ·  {clip_name}", font=FONTS["hud_bold"], fill=(215, 224, 236))
    dr.text(
        (336, 35),
        f"LR Probes: q = {probe['sharp_ratio']:.2f},  b8 = {probe['blockiness_8']:.3f}  (in-place GPU slide ~1 ms)",
        font=FONTS["hud_small"],
        fill=(155, 168, 185),
    )

    # Col 3 (900..1580): Live single-pass weights on two crisp lines
    wpo, wph, who, whh = soup_w
    dr.text((905, 10), f"AdaWSI-Phys:   a_prop = {ap_phys:.2f}  |  a_head = 1.00", font=FONTS["hud_mono"], fill=(85, 195, 250))
    dr.text((905, 34), f"AdaSoup-ReCal: prop=({wpo:.2f}, {wph:.2f})  |  head=({who:.2f}, {whh:.2f})", font=FONTS["hud_mono"], fill=(115, 238, 165))

    # Col 4 (1605..1900): Timeline bar
    tx0, tx1, ty0, ty1 = 1605, 1898, 29, 45
    tw = tx1 - tx0
    s1 = tx0 + int(tw * 0.33)
    s2 = tx0 + int(tw * 0.66)
    dr.rectangle([tx0, ty0, s1, ty1], fill=(35, 85, 145))
    dr.rectangle([s1, ty0, s2, ty1], fill=(165, 82, 26))
    dr.rectangle([s2, ty0, tx1, ty1], fill=(102, 62, 160))
    cx = tx0 + int(tw * frame_idx / max(1, total_frames - 1))
    dr.rectangle([cx - 3, ty0 - 4, cx + 3, ty1 + 4], fill=(255, 255, 255))
    dr.text((tx0, 8), f"Frame {frame_idx + 1:03d} / {total_frames:03d}  (chunk=11)", font=FONTS["hud_small"], fill=(215, 224, 235))

    return np.asarray(im)


def render_static_hud(
    dataset_pill: str,
    pill_col: tuple[int, int, int],
    clip_info: str,
    probe_info: str,
    right_info: str,
) -> np.ndarray:
    im = Image.new("RGB", (W_OUT, HUD_H), (13, 17, 23))
    dr = ImageDraw.Draw(im)
    dr.line([(0, 0), (W_OUT, 0)], fill=(55, 65, 80), width=2)

    dr.rounded_rectangle([16, 12, 340, 48], radius=6, fill=(28, 34, 46), outline=pill_col, width=2)
    dr.ellipse([28, 24, 40, 36], fill=pill_col)
    dr.text((48, 20), dataset_pill, font=FONTS["hud_bold"], fill=(242, 246, 250))

    dr.text((360, 11), clip_info, font=FONTS["hud_bold"], fill=(225, 232, 240))
    dr.text((360, 35), probe_info, font=FONTS["hud_small"], fill=(158, 172, 190))

    bbox = dr.textbbox((0, 0), right_info, font=FONTS["hud_mono"])
    rw = bbox[2] - bbox[0]
    dr.text((W_OUT - rw - 24, 20), right_info, font=FONTS["hud_mono"], fill=(115, 238, 165))
    return np.asarray(im)


def compose_2x2_frame(tl: np.ndarray, tr: np.ndarray, bl: np.ndarray, br: np.ndarray, hud: np.ndarray) -> np.ndarray:
    grid = np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])
    cv2.line(grid, (PW, 0), (PW, PH * 2), (10, 13, 18), 3)
    cv2.line(grid, (0, PH), (W_OUT, PH), (10, 13, 18), 3)
    frame = np.vstack([grid, hud])
    assert frame.shape == (H_OUT, W_OUT, 3), frame.shape
    return frame


def make_title_card(
    tag: str,
    title: str,
    lines: list[str],
    accent: tuple[int, int, int] = (76, 195, 138),
    footer: str = "AIAA 3201 · Introduction to Computer Vision · Project 1: Video Super-Resolution",
) -> np.ndarray:
    im = Image.new("RGB", (W_OUT, H_OUT), (12, 16, 24))
    dr = ImageDraw.Draw(im)

    # Subtle decorative top & bottom accent bars
    dr.rectangle([0, 0, W_OUT, 8], fill=accent)
    dr.rectangle([120, 210, 130, 820], fill=accent)

    # Tag pill
    dr.rounded_rectangle([160, 210, 160 + len(tag) * 14 + 44, 256], radius=8, fill=(24, 34, 48), outline=accent, width=2)
    dr.text((182, 221), tag, font=FONTS["mono_lg"], fill=accent)

    # Main title (multi-line safe)
    y = 295
    for tline in title.split("\n"):
        dr.text((160, y), tline, font=FONTS["title"], fill=(244, 248, 252))
        y += 62

    y += 28
    for ln in lines:
        if ln.startswith("**"):
            dr.text((160, y), ln[2:], font=FONTS["body_bold"], fill=(130, 232, 178))
        else:
            dr.text((160, y), ln, font=FONTS["body"], fill=(195, 206, 220))
        y += 40

    dr.line([(120, H_OUT - 96), (W_OUT - 120, H_OUT - 96)], fill=(45, 55, 70), width=2)
    dr.text((120, H_OUT - 72), footer, font=FONTS["subtitle"], fill=(135, 150, 170))
    return np.asarray(im)


def load_arch_bundle(arch: str, work_root: str, dev: str) -> dict:
    ckpt_root = os.path.join(work_root, "assets", "ckpts")
    phase1_dir = os.path.join(work_root, "runs", "phase1")
    phase4_dir = os.path.join(work_root, "runs", "phase4")
    phase6_dir = os.path.join(work_root, "runs", "phase6")
    phase8a_ckpts = os.path.join(work_root, "runs", "phase8a", "ckpts")
    rvf_repo = os.path.join(work_root, "assets", "RealViformer")

    p1 = json.load(open(os.path.join(phase1_dir, f"phase1_{arch}_eval.json"), encoding="utf-8"))
    ps = p1["router_specs"]["adawsi_phys"]
    r_phys = PhysRouter([ps["params"][k] for k in ("a_opt", "q0", "tq", "a_comp", "b0", "tc")], a_max=ps["a_max"])

    if arch == "rbv":
        model_obj = UARBVSR(device=dev, freeze_ref=False, ckpt_path=os.path.join(ckpt_root, "RealBasicVSR_x4.pth"))
        net_core = model_obj.net
        sd_base = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
        load_ckpt(os.path.join(ckpt_root, "B1_uniform_last.pth"), model_obj)
        sd_heavy = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
        sd_opt = torch.load(os.path.join(phase4_dir, "B1_opt_step500.pth"), map_location="cpu", weights_only=False)["state_dict"]
        SliderSoup = TwoExpertSoupSlider
    else:
        model_obj = load_realviformer(rvf_repo, os.path.join(ckpt_root, "realviformer_weights.pth"), dev)
        net_core = model_obj
        sd_base = {k: v.detach().cpu().clone() for k, v in net_core.state_dict().items()}
        ck_ft = torch.load(os.path.join(ckpt_root, "realviformer_ft_step1500.pth"), map_location="cpu", weights_only=False)
        sd_heavy = {k: v.clone() for k, v in sd_base.items()}
        for k, v in ck_ft["trainable_params"].items():
            sd_heavy[k] = v.clone()
        sd_opt = torch.load(os.path.join(phase6_dir, "RVF_opt_step500.pth"), map_location="cpu", weights_only=False)["state_dict"]
        SliderSoup = RVFSoupSlider

    opt_head = torch.load(os.path.join(phase8a_ckpts, f"{arch}_recal_opt_head.pth"), map_location="cpu", weights_only=False)["head_state_dict"]
    hvy_head = torch.load(os.path.join(phase8a_ckpts, f"{arch}_recal_heavy_gan_head.pth"), map_location="cpu", weights_only=False)["head_state_dict"]
    sd_opt_rc = {k: (opt_head[k].clone() if k in opt_head else v.clone()) for k, v in sd_opt.items()}
    sd_heavy_rc = {k: (hvy_head[k].clone() if k in hvy_head else v.clone()) for k, v in sd_heavy.items()}

    slider_lin = DecoupledWeightSlider(net_core, sd_base, sd_heavy, arch=arch, device=dev)
    slider_soup = SliderSoup(net_core, sd_base, sd_opt_rc, sd_heavy_rc, device=dev)

    return {
        "arch": arch,
        "model_obj": model_obj,
        "r_phys": r_phys,
        "slider_lin": slider_lin,
        "slider_soup": slider_soup,
    }


def score_quick_psnr_lpips(preds: list[np.ndarray], gts: list[np.ndarray], lp: EM.LPIPS) -> tuple[float, float]:
    pY = np.stack([EM.luma(x) for x in preds])
    gY = np.stack([EM.luma(x) for x in gts])
    psnr = float(EM.psnr_mean(pY, gY))
    lpips_v = float(np.mean(lp.pair(np.stack(preds), np.stack(gts), bs=5)))
    return psnr, lpips_v


def run_dyn100_demo(
    bundle: dict,
    clip_name: str,
    lqs: list[np.ndarray],
    gts: list[np.ndarray],
    out_mp4: str,
    lp: EM.LPIPS,
    dev: str,
    chunk_size: int = 11,
    fps: int = 20,
) -> dict:
    arch = bundle["arch"]
    arch_label = "RealBasicVSR (CNN, 36.4 FPS)" if arch == "rbv" else "RealViformer (TFM, 44.6 FPS)"
    model_obj = bundle["model_obj"]
    r_phys = bundle["r_phys"]
    slider_lin = bundle["slider_lin"]
    slider_soup = bundle["slider_soup"]

    lq_t = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0
    n = lq_t.shape[0]
    print(f"\n[DYN100] Generating {clip_name} ({arch.upper()}, {n} frames)...", flush=True)

    # Pre-compute chunk probes once
    frame_probes: list[dict] = [None] * n  # type: ignore
    frame_ap: list[float] = [0.0] * n
    frame_sw: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * n
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        pr = extract_analytic_probes(lq_t[s:e].to(dev))
        ap = float(r_phys.predict_one(pr))
        sw = policy_zero_opt(pr)
        for i in range(s, e):
            frame_probes[i] = pr
            frame_ap[i] = ap
            frame_sw[i] = sw

    # 1. Base (0, 0)
    slider_lin._cur_ap = None
    slider_lin._cur_ah = None
    slider_lin.set_alphas(0.0, 0.0)
    preds_base = []
    for s in range(0, n, chunk_size):
        preds_base.extend(infer_clip(arch, model_obj, lq_t[s:min(n, s + chunk_size)], dev, chunk=chunk_size))

    # 2. Fixed WSI (0.5, 1.0)
    slider_lin.set_alphas(0.5, 1.0)
    preds_fix = []
    for s in range(0, n, chunk_size):
        preds_fix.extend(infer_clip(arch, model_obj, lq_t[s:min(n, s + chunk_size)], dev, chunk=chunk_size))

    # 3. AdaWSI-Phys (dynamic per chunk)
    preds_ada = []
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        slider_lin.set_alphas(frame_ap[s], 1.0)
        preds_ada.extend(infer_clip(arch, model_obj, lq_t[s:e], dev, chunk=e - s))

    # 4. AdaSoup-ReCal (zero) (dynamic per chunk)
    preds_soup = []
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        slider_soup.set_weights(*frame_sw[s])
        preds_soup.extend(infer_clip(arch, model_obj, lq_t[s:e], dev, chunk=e - s))

    torch.cuda.empty_cache()

    # Compute exact metrics over all 100 frames
    metrics = {}
    for k, pr_list in [("base", preds_base), ("fixed_p050", preds_fix), ("adawsi_phys", preds_ada), ("adasoup_recal", preds_soup)]:
        ps, lpv = score_quick_psnr_lpips(pr_list, gts, lp)
        metrics[k] = {"psnr": ps, "lpips": lpv}
        print(f"  [{arch.upper()} {clip_name} | {k:14s}] PSNR={ps:.3f} dB  LPIPS={lpv:.4f}", flush=True)

    loupe_xy = select_dyn_loupe_box(preds_fix, preds_soup, cw=160, ch=90)
    print(f"  Selected 2x loupe ROI: {loupe_xy}", flush=True)

    proc = open_ffmpeg_writer(out_mp4, fps=fps, crf=18)
    assert proc.stdin is not None
    rendered_frames = []
    for i in range(n):
        tl = render_dyn100_panel(
            preds_base[i],
            "Zero-Shot Base (0, 0) [1x]",
            f"{metrics['base']['psnr']:.2f} dB · LPIPS {metrics['base']['lpips']:.3f}",
            (150, 175, 210),
            loupe_xy,
        )
        tr = render_dyn100_panel(
            preds_fix[i],
            "Fixed WSI (0.5, 1.0) [1x]",
            f"{metrics['fixed_p050']['psnr']:.2f} dB · LPIPS {metrics['fixed_p050']['lpips']:.3f}",
            (245, 145, 75),
            loupe_xy,
        )
        bl = render_dyn100_panel(
            preds_ada[i],
            f"AdaWSI-Phys [1x]  (a_p={frame_ap[i]:.2f})",
            f"{metrics['adawsi_phys']['psnr']:.2f} dB · LPIPS {metrics['adawsi_phys']['lpips']:.3f}",
            (85, 195, 250),
            loupe_xy,
        )
        br = render_dyn100_panel(
            preds_soup[i],
            "AdaSoup-ReCal (zero) [1x — Ours]",
            f"{metrics['adasoup_recal']['psnr']:.2f} dB · LPIPS {metrics['adasoup_recal']['lpips']:.3f}",
            (80, 230, 145),
            loupe_xy,
            highlight=True,
        )
        hud = render_dyn100_hud(i, n, arch_label, clip_name, frame_probes[i], frame_ap[i], frame_sw[i])
        frame = compose_2x2_frame(tl, tr, bl, br, hud)
        proc.stdin.write(frame.tobytes())
        rendered_frames.append(frame)

    close_ffmpeg_writer(proc, out_mp4)
    return {"clip": clip_name, "arch": arch, "metrics": metrics, "loupe_xy": loupe_xy, "frames": rendered_frames}


def run_mvsr4x_demo(
    bundle: dict,
    work_root: str,
    out_mp4: str,
    dev: str,
    fps: int = 24,
) -> dict:
    """Render unseen real dual-camera MVSR4x showcase (#263, #139, #115) with side-by-side ROI zoom."""
    print("\n[MVSR4x] Generating unseen dual-camera optical blur showcase (#263, #139, #115)...", flush=True)
    data_root = os.path.join(work_root, "assets", "data")
    ds = load_dataset("mvsr4x", os.path.join(data_root, "mvsr4x", "LQ4x"), os.path.join(data_root, "mvsr4x", "GT"))
    p0 = json.load(open(os.path.join(work_root, "runs", "phase0", "phase0_rbv_5regimes.json"), encoding="utf-8"))
    p1 = json.load(open(os.path.join(work_root, "runs", "phase1", "phase1_rbv_eval.json"), encoding="utf-8"))
    p8a = json.load(open(os.path.join(work_root, "runs", "phase8a", "phase8a_adasoup_recal.json"), encoding="utf-8"))
    probes_all = json.load(open(os.path.join(work_root, "runs", "phase0", "probes_5regimes.json"), encoding="utf-8"))["mvsr4x"]

    sel_clips = ["263", "139", "115"]
    manual_crops = {
        "263": (50, 410, 240),   # Smooth wall + windows: Fixed WSI rings badly, AdaSoup-ReCal clean!
        "139": (300, 670, 220),  # Gewu Building signage on facade
    }
    model_obj = bundle["model_obj"]
    r_phys = bundle["r_phys"]
    slider_lin = bundle["slider_lin"]
    slider_soup = bundle["slider_soup"]

    proc = open_ffmpeg_writer(out_mp4, fps=fps, crf=18)
    assert proc.stdin is not None
    showcase_frames = []
    meta_out = {}

    # 5-frame smooth ping-pong sequence (24 steps * 4 repeats = 96 frames = 4.0s per clip @ 24fps)
    ping_pong = [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]

    for clip in sel_clips:
        pr = probes_all[clip]
        ap_phys = float(r_phys.predict_one(pr))
        sw = policy_zero_opt(pr)

        slider_lin._cur_ap = None
        slider_lin._cur_ah = None
        slider_lin.set_alphas(0.0, 0.0)
        p_base = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=9)

        slider_lin.set_alphas(0.5, 1.0)
        p_fix = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=9)

        slider_lin.set_alphas(ap_phys, 1.0)
        p_ada = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=9)

        slider_soup.set_weights(*sw)
        p_soup = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=9)
        torch.cuda.empty_cache()

        roi = manual_crops[clip] if clip in manual_crops else select_square_crop(p_fix[2], p_soup[2], ds["gts_u8"][clip][2], crop=220)

        m_base = p0["datasets"]["mvsr4x"]["variants"]["base"]["clips"][clip]
        m_fix = p0["datasets"]["mvsr4x"]["variants"]["p050_h100"]["clips"][clip]
        m_ada = p1["results"]["adawsi_phys"]["datasets"]["mvsr4x"]["clips"][clip]
        m_soup = p8a["rbv"]["adasoup_recal_zero"]["datasets"]["mvsr4x"]["clips"][clip]
        meta_out[clip] = {"roi": roi, "base": m_base, "fixed_p050": m_fix, "adawsi_phys": m_ada, "adasoup_recal": m_soup}

        hud = render_static_hud(
            "UNSEEN OPTICAL: MVSR4x",
            (175, 115, 255),
            f"MVSR4x Clip #{clip} (Real Dual-Camera x4)  ·  Full Context (Left) + Magnified ROI (Right)",
            f"LR Probes: q = {pr['sharp_ratio']:.2f} (HF-starved optical blur),  b8 = {pr['blockiness_8']:.3f} (uncompressed)",
            f"AdaWSI a_p={ap_phys:.2f} | AdaSoup w_opt={sw[0]:.2f}, w_hvy={sw[1]:.2f}",
        )

        # Render 5 unique composite frames and stream them in smooth ping-pong
        comp_frames = []
        for fi in range(len(p_base)):
            tl = render_split_roi_panel(
                p_base[fi], "Zero-Shot Base (0, 0) [1x]",
                f"{m_base['psnr']:.2f} dB · LPIPS {m_base['lpips']:.3f}", (150, 175, 210), roi
            )
            tr = render_split_roi_panel(
                p_fix[fi], "Fixed WSI (0.5, 1.0) [1x — Overshoots/Rings]",
                f"{m_fix['psnr']:.2f} dB · LPIPS {m_fix['lpips']:.3f}", (245, 110, 75), roi
            )
            bl = render_split_roi_panel(
                p_ada[fi], f"AdaWSI-Phys [1x]  (a_p={ap_phys:.2f})",
                f"{m_ada['psnr']:.2f} dB · LPIPS {m_ada['lpips']:.3f}", (85, 195, 250), roi
            )
            br = render_split_roi_panel(
                p_soup[fi], "AdaSoup-ReCal (zero) [1x — Ringing Removed]",
                f"{m_soup['psnr']:.2f} dB · LPIPS {m_soup['lpips']:.3f}", (80, 230, 145), roi, highlight=True
            )
            comp_frames.append(compose_2x2_frame(tl, tr, bl, br, hud))

        for fi in ping_pong:
            for _ in range(4):
                proc.stdin.write(comp_frames[fi].tobytes())
                if clip in ("263", "139"):
                    showcase_frames.append(comp_frames[fi])

    close_ffmpeg_writer(proc, out_mp4)
    return {"meta": meta_out, "showcase_frames": showcase_frames}


def run_videolq_demo(
    bundle: dict,
    work_root: str,
    out_mp4: str,
    dev: str,
    fps: int = 24,
) -> dict:
    """Render blind real-world VideoLQ showcase (#037, #031, #010) with side-by-side ROI zoom."""
    print("\n[VideoLQ] Generating blind internet video showcase (#037, #031, #010)...", flush=True)
    data_root = os.path.join(work_root, "assets", "data")
    vlq_root = os.path.join(data_root, "vlq_eval")
    if not os.path.isdir(vlq_root):
        vlq_root = os.path.join(data_root, "data", "vlq_eval")
    ds = load_dataset("videolq", vlq_root, None, max_frames=5)
    p0 = json.load(open(os.path.join(work_root, "runs", "phase0", "phase0_rbv_5regimes.json"), encoding="utf-8"))
    p1 = json.load(open(os.path.join(work_root, "runs", "phase1", "phase1_rbv_eval.json"), encoding="utf-8"))
    p8a = json.load(open(os.path.join(work_root, "runs", "phase8a", "phase8a_adasoup_recal.json"), encoding="utf-8"))
    probes_all = json.load(open(os.path.join(work_root, "runs", "phase0", "probes_5regimes.json"), encoding="utf-8"))["videolq"]

    sel_clips = ["037", "031", "010"]
    clip_tags = {
        "037": "Heavy Compression (b8=1.15 -> Full Heavy Branch)",
        "031": "Uncompressed Sharp (b8=1.00 -> Optical Branch)",
        "010": "Mixed Real-World (b8=1.03 -> Blended Soup)",
    }
    model_obj = bundle["model_obj"]
    r_phys = bundle["r_phys"]
    slider_lin = bundle["slider_lin"]
    slider_soup = bundle["slider_soup"]

    proc = open_ffmpeg_writer(out_mp4, fps=fps, crf=18)
    assert proc.stdin is not None
    showcase_frames = []
    meta_out = {}
    ping_pong = [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]

    for clip in sel_clips:
        pr = probes_all[clip]
        ap_phys = float(r_phys.predict_one(pr))
        sw = policy_zero_opt(pr)

        p_bic = [
            cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
            for f in ds["lqs_u8"][clip]
        ]

        slider_lin._cur_ap = None
        slider_lin._cur_ah = None
        slider_lin.set_alphas(0.0, 0.0)
        p_base = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=5)

        slider_lin.set_alphas(ap_phys, 1.0)
        p_ada = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=5)

        slider_soup.set_weights(*sw)
        p_soup = infer_clip("rbv", model_obj, ds["lqs_t"][clip], dev, chunk=5)
        torch.cuda.empty_cache()

        h_hr, w_hr = p_base[2].shape[:2]
        roi = select_square_crop(p_base[2], p_ada[2], p_ada[2], crop=min(240, min(h_hr, w_hr) // 3))

        mb = p0["datasets"]["videolq"]["variants"]["base"]["clips"][clip]["musiq"]
        ma = p1["results"]["adawsi_phys"]["datasets"]["videolq"]["clips"][clip]["musiq"]
        ms = p8a["rbv"]["adasoup_recal_zero"]["datasets"]["videolq"]["clips"][clip]["musiq"]
        meta_out[clip] = {"roi": roi, "base_musiq": mb, "adawsi_phys_musiq": ma, "adasoup_recal_musiq": ms}

        hud = render_static_hud(
            "BLIND WILD: VideoLQ",
            (245, 160, 55),
            f"VideoLQ Clip #{clip}  ·  {clip_tags[clip]}",
            f"LR Probes: q = {pr['sharp_ratio']:.2f},  b8 = {pr['blockiness_8']:.3f}  |  Full Context (Left) + Zoom ROI (Right)",
            f"AdaWSI a_p={ap_phys:.2f} | AdaSoup w=({sw[0]:.2f},{sw[1]:.2f}|{sw[2]:.2f},{sw[3]:.2f})",
        )

        comp_frames = []
        for fi in range(len(p_base)):
            tl = render_split_roi_panel(p_bic[fi], "LR Input (Bicubic x4)", "Input Reference", (140, 150, 165), roi)
            tr = render_split_roi_panel(p_base[fi], "Zero-Shot Base (0, 0) [1x]", f"MUSIQ {mb:.1f}", (150, 175, 210), roi)
            bl = render_split_roi_panel(
                p_ada[fi], f"AdaWSI-Phys [1x]  (a_p={ap_phys:.2f})",
                f"MUSIQ {ma:.1f} (+{ma - mb:.1f})", (85, 195, 250), roi, highlight=True
            )
            br = render_split_roi_panel(
                p_soup[fi], "AdaSoup-ReCal (zero) [1x]",
                f"MUSIQ {ms:.1f}", (80, 230, 145), roi
            )
            comp_frames.append(compose_2x2_frame(tl, tr, bl, br, hud))

        for fi in ping_pong:
            for _ in range(4):
                proc.stdin.write(comp_frames[fi].tobytes())
                if clip in ("037", "031"):
                    showcase_frames.append(comp_frames[fi])

    close_ffmpeg_writer(proc, out_mp4)
    return {"meta": meta_out, "showcase_frames": showcase_frames}


def write_master_showcase(
    out_mp4: str,
    dyn_b_rbv: dict,
    dyn_e_rvf: dict,
    mvsr_res: dict,
    vlq_res: dict,
    fps: int = 24,
) -> None:
    """Assemble a ~45s unified CVPR-style presentation demo reel."""
    print(f"\n[SHOWCASE] Assembling master highlight reel -> {out_mp4}...", flush=True)
    proc = open_ffmpeg_writer(out_mp4, fps=fps, crf=18)
    assert proc.stdin is not None

    def write_card(card: np.ndarray, seconds: float) -> None:
        raw = card.tobytes()
        for _ in range(int(round(seconds * fps))):
            proc.stdin.write(raw)  # type: ignore

    # 1. Opening Title Card (3.5s)
    write_card(
        make_title_card(
            "AIAA 3201 FINAL PROJECT DEMO",
            "Physics-Guided Adaptive Decoupled WSI\nfor Real-World Video Super-Resolution",
            [
                "Guance He & Liuhang Zhang",
                "",
                "**Single-Pass Physical Routing (AdaWSI-Phys) + Post-WSI Head Re-Calibration + AdaSoup-ReCal",
                "  • Cross-architecture proof: CNN RealBasicVSR (6.29M, 36.4 FPS) & Transformer RealViformer (5.82M, 44.6 FPS)",
                "  • Two dimensionless LR probes (q, b8, ~2 ms) slide decoupled weights in-place on GPU (~1 ms)",
                "  • Evaluated across 5 degradation regimes (155 clip-degradation pairs) + 100-frame dynamic switching",
            ],
            accent=(80, 230, 145),
        ),
        3.5,
    )

    # 2. Chapter 1: Dynamic 100f Switching (CNN RealBasicVSR)
    write_card(
        make_title_card(
            "SCENE 1 / 4  ·  DYNAMIC STREAMING",
            "100-Frame Mid-Video Regime Switching\n(CNN RealBasicVSR · Unseen Handheld B_indoor)",
            [
                "Degradation switches live mid-video without oracle labels:",
                "  • Frames 001–033: Clean / mild optical capture",
                "  • Frames 034–066: Sudden H.264 bitrate collapse (heavy 8x8 blockiness)",
                "  • Frames 067–100: Sudden optical defocus blur",
                "**Watch Fixed WSI (0.5, 1.0) overshoot/ring vs. single-pass AdaWSI-Phys & AdaSoup-ReCal!",
            ],
            accent=(85, 195, 250),
        ),
        2.0,
    )
    # 100 frames at 20fps -> repeat every 5th frame once for 24fps smooth ~5.0s playback
    for idx, f in enumerate(dyn_b_rbv["frames"]):
        proc.stdin.write(f.tobytes())
        if idx % 5 == 0:
            proc.stdin.write(f.tobytes())

    # 3. Chapter 2: Cross-Architecture Transfer (Transformer RealViformer)
    write_card(
        make_title_card(
            "SCENE 2 / 4  ·  CROSS-ARCHITECTURE TRANSFER",
            "Transformer RealViformer (44.6 FPS)\nLow-Light Handheld Night Signage (E_night_sign)",
            [
                "Identical physics-guided decoupling transfers zero-shot from bidirectional CNN to unidirectional Transformer:",
                "  • RealViformer (5.82M) adapts propagation vs. PixelShuffle head in-place per 11-frame chunk",
                "**Simultaneously improves fidelity, perception, and temporal stability across all 3 segments!",
            ],
            accent=(110, 225, 180),
        ),
        2.0,
    )
    for idx, f in enumerate(dyn_e_rvf["frames"]):
        proc.stdin.write(f.tobytes())
        if idx % 5 == 0:
            proc.stdin.write(f.tobytes())

    # 4. Chapter 3: Unseen Dual-Camera Optical Blur (MVSR4x #263 & #139)
    write_card(
        make_title_card(
            "SCENE 3 / 4  ·  UNSEEN OPTICAL BLUR (MVSR4x)",
            "Breaking the Linear WSI Frontier\non Real Dual-Camera Optical Blur (#263 & #139)",
            [
                "MVSR4x is completely unseen during training (optical PSF blur, zero compression):",
                "  • Fixed WSI (0.5, 1.0) injects severe high-frequency ringing on smooth walls & signage",
                "**AdaSoup-ReCal (zero) throttles propagation & applies 200-step Head Re-Cal in ONE forward pass!",
                "  • Beats even 2-pass output blending on CNN (LPIPS 0.3861 < 0.3926) at 1x speed",
            ],
            accent=(175, 115, 255),
        ),
        2.0,
    )
    for f in mvsr_res["showcase_frames"]:
        proc.stdin.write(f.tobytes())

    # 5. Chapter 4: Blind Internet Video (VideoLQ #037 & #031)
    d037 = vlq_res["meta"]["037"]["adawsi_phys_musiq"] - vlq_res["meta"]["037"]["base_musiq"]
    write_card(
        make_title_card(
            "SCENE 4 / 4  ·  BLIND REAL-WORLD (VideoLQ)",
            "Zero-Shot Adaptation on Blind Internet Video\n(#037 Compressed vs. #031 Uncompressed)",
            [
                "No Ground Truth, unknown codecs, variable resolution & artifacts:",
                f"  • Clip #037 (b8=1.15): Probes detect compression -> boost heavy branch ({d037:+.1f} MUSIQ)",
                "  • Clip #031 (b8=1.00): Probes detect sharp clean frames -> preserve natural texture without halos",
            ],
            accent=(245, 160, 55),
        ),
        2.0,
    )
    for f in vlq_res["showcase_frames"]:
        proc.stdin.write(f.tobytes())

    # 6. Closing Summary Card (4.0s)
    write_card(
        make_title_card(
            "SUMMARY & CODE RELEASE",
            "Single-Pass Real-Time Real-World VSR\nAcross 5 Degradation Regimes & 2 Architectures",
            [
                "**Key Audited 5-Regime Highlights (155 Clip–Degradation Pairs, RTX 4090, 36.4–44.6 FPS):",
                "  • AdaWSI-Phys [1x]: Top pooled 5-regime utility on both CNN (+1.765) & Transformer (+2.097)",
                "  • AdaSoup-ReCal (zero) [1x]: +1.03–1.11 dB clean/mild & best 1-pass MVSR4x LPIPS (0.3861 RBV / 0.3684 RVF)",
                "  • Overhead: ~2 ms probes + ~1 ms GPU in-place weight slide (1.14%–1.28% of 720p inference)",
                "",
                "**Public Code, Paper & Full 35-Video Gallery:  https://github.com/logiyaxh-droid/aiaa3201-proj",
            ],
            accent=(80, 230, 145),
        ),
        4.0,
    )

    close_ffmpeg_writer(proc, out_mp4)


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", "/mnt/data/aiaa3201_adaptive_wsi")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--out-dir", default=os.path.join(default_work, "demos_adaptive_wsi"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"
    t0 = time.time()

    lp = EM.LPIPS(device=dev)
    gt_root = os.path.join(args.work_root, "assets", "data", "wild_100f_gt")
    lq_root = os.path.join(args.work_root, "assets", "data", "wild_100f_dyn_lq")
    dyn_data = ensure_dynamic_wild_dataset(gt_root, lq_root)

    manifest = {}

    # 1. RealBasicVSR (CNN) demos: dyn100 B_indoor, dyn100 E_night_sign, MVSR4x, VideoLQ
    rbv_bundle = load_arch_bundle("rbv", args.work_root, dev)
    dyn_b_rbv = run_dyn100_demo(
        rbv_bundle, "B_indoor", *dyn_data["B_indoor"],
        os.path.join(args.out_dir, "dyn100_B_indoor_rbv_demo2x2.mp4"), lp, dev,
    )
    dyn_e_rbv = run_dyn100_demo(
        rbv_bundle, "E_night_sign", *dyn_data["E_night_sign"],
        os.path.join(args.out_dir, "dyn100_E_night_sign_rbv_demo2x2.mp4"), lp, dev,
    )
    mvsr_res = run_mvsr4x_demo(
        rbv_bundle, args.work_root,
        os.path.join(args.out_dir, "mvsr4x_optical_demo2x2.mp4"), dev,
    )
    vlq_res = run_videolq_demo(
        rbv_bundle, args.work_root,
        os.path.join(args.out_dir, "videolq_blind_demo2x2.mp4"), dev,
    )
    manifest["dyn100_B_indoor_rbv"] = dyn_b_rbv["metrics"]
    manifest["dyn100_E_night_sign_rbv"] = dyn_e_rbv["metrics"]
    manifest["mvsr4x"] = mvsr_res["meta"]
    manifest["videolq"] = vlq_res["meta"]

    # Free RBV VRAM before loading RVF
    del rbv_bundle
    torch.cuda.empty_cache()

    # 2. RealViformer (Transformer) demo: dyn100 E_night_sign
    rvf_bundle = load_arch_bundle("rvf", args.work_root, dev)
    dyn_e_rvf = run_dyn100_demo(
        rvf_bundle, "E_night_sign", *dyn_data["E_night_sign"],
        os.path.join(args.out_dir, "dyn100_E_night_sign_rvf_demo2x2.mp4"), lp, dev,
    )
    manifest["dyn100_E_night_sign_rvf"] = dyn_e_rvf["metrics"]
    del rvf_bundle
    torch.cuda.empty_cache()

    # 3. Master unified presentation showcase reel
    write_master_showcase(
        os.path.join(args.out_dir, "adawsi_showcase_1080p.mp4"),
        dyn_b_rbv,
        dyn_e_rvf,
        mvsr_res,
        vlq_res,
    )

    dump_json(os.path.join(args.out_dir, "demo_metrics.json"), manifest)
    print(f"\n[ALL DONE] Generated 6 1080p demo videos in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
