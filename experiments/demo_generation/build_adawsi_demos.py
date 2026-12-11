# -*- coding: utf-8 -*-
"""Generate high-contrast 1080p flagship demos for AdaWSI-Phys & AdaSoup-ReCal.

Designed for immediate, unmistakable visual readability in presentations and grading:
  - Animated Before <-> After sliding curtain wipes at 4x-5x magnification
  - Amplified 4x |Pred - GT| error heatmaps (INFERNO) exposing ringing vs. clean restoration
  - Always anchored against LR Bicubic x4 / 5B DOVE / 1.3B OSEDiff / Fixed WSI failure cases
  - Crisp PIL typography + live bottom telemetry HUD (probes q, b8 & single-pass GPU weights)

Outputs (all 1920x1080, H.264 yuv420p, CRF 18, +faststart):
  1. 01_reds_real_vs_diffusion_1080p.mp4 : Compressed REDS-Real (#000 bricks/pipes, #016 foliage)
                                           vs. 5B DOVE (1 FPS) & 1.3B OSEDiff (2.3 FPS)
  2. 02_mvsr4x_optical_deringing_1080p.mp4: Unseen optical MVSR4x (#263, #139) Fixed WSI ringing
                                           vs. AdaSoup-ReCal wipe + 4x |Error| heatmaps
  3. 03_dyn100_and_videolq_1080p.mp4     : 100f dynamic switching (LR | Fixed WSI | AdaSoup-ReCal)
                                           + blind VideoLQ (#031 skyscraper grid, #037 foliage) wipe
  4. 00_adawsi_showcase_master_1080p.mp4 : Unified ~44s CVPR-style showcase reel with title cards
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
from phase2_dynamic_stream import ensure_dynamic_wild_dataset
from phase4_mixed_and_adasoup import TwoExpertSoupSlider
from phase6_rvf_adasoup_and_ganrecal import RVFSoupSlider
from probes import extract_analytic_probes
from run_s11_realviformer_wsi import load_realviformer
from train_rbv_ft import load_ckpt
from weight_slider import DecoupledWeightSlider

W_OUT, H_OUT = 1920, 1080
HUD_H = 60
MAIN_H = H_OUT - HUD_H  # 1020
BG_DARK = (14, 18, 25)


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    else:
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    if os.path.isfile(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F = {
    "hdr": load_font(19, bold=True),
    "hdr_sm": load_font(16, bold=True),
    "badge": load_font(15, bold=True, mono=True),
    "wipe": load_font(20, bold=True),
    "hud_b": load_font(17, bold=True),
    "hud_m": load_font(15, bold=True, mono=True),
    "hud_s": load_font(14, bold=False),
    "title": load_font(44, bold=True),
    "sub": load_font(23, bold=False),
    "body": load_font(21, bold=False),
    "body_b": load_font(21, bold=True),
    "mono_lg": load_font(19, bold=True, mono=True),
}


def policy_zero_opt(p: dict) -> tuple[float, float, float, float]:
    comp = max(0.0, p["blockiness_8"] - 1.012)
    gamma = 1.0 - math.exp(-comp / 0.055)
    opt_gate = 0.50 / (1.0 + math.exp(-float(np.clip((p["sharp_ratio"] - 1.42) / 0.12, -30, 30))))
    return (1.0 - gamma) * opt_gate, gamma * 0.50, 1.0 - gamma, gamma


def open_writer(out_path: str, fps: int = 24, crf: int = 18) -> subprocess.Popen:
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


def close_writer(proc: subprocess.Popen, out_path: str) -> None:
    assert proc.stdin is not None and proc.stderr is not None
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace")
    rc = proc.wait()
    if rc != 0:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}:\n{err[-1200:]}")
    print(f"  [OK] {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MB)", flush=True)


def fit_cover(rgb: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    sc = max(tw / w, th / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)
    y0, x0 = max(0, (nh - th) // 2), max(0, (nw - tw) // 2)
    return r[y0:y0 + th, x0:x0 + tw].copy()


def fit_letterbox(rgb: np.ndarray, tw: int, th: int, bg=BG_DARK) -> tuple[np.ndarray, float, int, int]:
    h, w = rgb.shape[:2]
    sc = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)
    out = np.full((th, tw, 3), bg, dtype=np.uint8)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = r
    return out, sc, ox, oy


def crop_zoom(rgb: np.ndarray, y: int, x: int, s: int, tw: int, th: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    y = max(0, min(y, h - s))
    x = max(0, min(x, w - s))
    patch = rgb[y:y + s, x:x + s]
    return cv2.resize(patch, (tw, th), interpolation=cv2.INTER_NEAREST)


def make_header(w: int, h: int, title: str, badge: str, accent: tuple[int, int, int], highlight: bool = False) -> np.ndarray:
    bg = (20, 36, 28) if highlight else (20, 25, 34)
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 6, h], fill=accent)
    dr.line([(0, h - 1), (w, h - 1)], fill=(58, 66, 80), width=1)
    font_t = F["hdr"] if w >= 560 else F["hdr_sm"]
    dr.text((14, (h - 20) // 2), title, font=font_t, fill=accent if highlight else (240, 245, 250))
    if badge:
        bb = dr.textbbox((0, 0), badge, font=F["badge"])
        bw = bb[2] - bb[0]
        bx = w - bw - 14
        dr.rounded_rectangle([bx - 8, 5, w - 6, h - 5], radius=4, fill=(32, 40, 52), outline=accent if highlight else (75, 84, 98), width=1)
        dr.text((bx, (h - 17) // 2), badge, font=F["badge"], fill=(238, 244, 250))
    return np.asarray(im)


def render_wipe_panel(
    left_img: np.ndarray,
    right_img: np.ndarray,
    frac: float,
    left_label: str,
    right_label: str,
    left_col: tuple[int, int, int],
    right_col: tuple[int, int, int],
    header_title: str,
    header_badge: str,
) -> np.ndarray:
    """Render a huge Before <-> After sliding split-screen wipe panel with floating labels."""
    hdr_h = 38
    th, tw = left_img.shape[:2]
    split_x = int(round(np.clip(frac, 0.08, 0.92) * tw))
    comp = right_img.copy()
    comp[:, :split_x] = left_img[:, :split_x]

    # Crisp glowing white divider line + handle circle
    cv2.line(comp, (split_x, 0), (split_x, th - 1), (255, 255, 255), 3)
    cy = th // 2
    cv2.circle(comp, (split_x, cy), 18, (20, 25, 34), -1, cv2.LINE_AA)
    cv2.circle(comp, (split_x, cy), 18, (255, 255, 255), 2, cv2.LINE_AA)
    # Left/right arrows inside handle
    cv2.polylines(comp, [np.array([[split_x - 4, cy - 6], [split_x - 10, cy], [split_x - 4, cy + 6]])], False, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.polylines(comp, [np.array([[split_x + 4, cy - 6], [split_x + 10, cy], [split_x + 4, cy + 6]])], False, (255, 255, 255), 2, cv2.LINE_AA)

    # Floating high-contrast corner pills via PIL
    im = Image.fromarray(comp)
    dr = ImageDraw.Draw(im)

    # Top-left pill (Left method)
    lb = dr.textbbox((0, 0), left_label, font=F["wipe"])
    lw = lb[2] - lb[0]
    dr.rounded_rectangle([14, 14, 14 + lw + 24, 54], radius=7, fill=(18, 22, 30), outline=left_col, width=2)
    dr.text((26, 22), left_label, font=F["wipe"], fill=left_col)

    # Top-right pill (Right method = Ours)
    rb = dr.textbbox((0, 0), right_label, font=F["wipe"])
    rw = rb[2] - rb[0]
    dr.rounded_rectangle([tw - rw - 38, 14, tw - 14, 54], radius=7, fill=(16, 32, 24), outline=right_col, width=2)
    dr.text((tw - rw - 26, 22), right_label, font=F["wipe"], fill=right_col)

    hdr = make_header(tw, hdr_h, header_title, header_badge, right_col, highlight=True)
    return np.vstack([hdr, np.asarray(im)])


def error_heatmap(pred: np.ndarray, gt: np.ndarray, gain: float = 4.5) -> np.ndarray:
    """Amplified |pred - gt| luma/RGB residual mapped to INFERNO (bright yellow = strong artifact)."""
    diff = np.abs(pred.astype(np.float32) - gt.astype(np.float32)).mean(axis=2)
    scaled = np.clip(diff * gain, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_hud(pill: str, pill_col: tuple[int, int, int], line1: str, line2: str, right_txt: str) -> np.ndarray:
    im = Image.new("RGB", (W_OUT, HUD_H), (12, 16, 22))
    dr = ImageDraw.Draw(im)
    dr.line([(0, 0), (W_OUT, 0)], fill=(55, 65, 80), width=2)
    dr.rounded_rectangle([16, 12, 332, 48], radius=6, fill=(26, 32, 44), outline=pill_col, width=2)
    dr.ellipse([28, 24, 40, 36], fill=pill_col)
    dr.text((48, 20), pill, font=F["hud_b"], fill=(244, 248, 252))

    dr.text((352, 10), line1, font=F["hud_b"], fill=(224, 232, 242))
    dr.text((352, 35), line2, font=F["hud_s"], fill=(155, 168, 186))

    bb = dr.textbbox((0, 0), right_txt, font=F["hud_m"])
    rw = bb[2] - bb[0]
    dr.text((W_OUT - rw - 20, 21), right_txt, font=F["hud_m"], fill=(115, 238, 165))
    return np.asarray(im)


def make_dyn_hud(fi: int, n: int, pr: dict, ap: float, sw: tuple[float, float, float, float]) -> np.ndarray:
    im = Image.new("RGB", (W_OUT, HUD_H), (12, 16, 22))
    dr = ImageDraw.Draw(im)
    dr.line([(0, 0), (W_OUT, 0)], fill=(55, 65, 80), width=2)
    if fi < 33:
        st, sc = "SEG 1: Clean / Mild", (64, 158, 255)
    elif fi < 66:
        st, sc = "SEG 2: Heavy H.264", (245, 130, 48)
    else:
        st, sc = "SEG 3: Optical Defocus", (175, 115, 255)

    dr.rounded_rectangle([16, 12, 316, 48], radius=6, fill=(26, 32, 44), outline=sc, width=2)
    dr.ellipse([28, 24, 40, 36], fill=sc)
    dr.text((48, 20), st, font=F["hud_b"], fill=(244, 248, 252))

    dr.text((336, 10), "Dynamic 100f Stream · RealBasicVSR (CNN, 36.4 FPS) · B_indoor", font=F["hud_b"], fill=(224, 232, 242))
    dr.text((336, 35), f"Live LR Probes: q = {pr['sharp_ratio']:.2f},  b8 = {pr['blockiness_8']:.3f}   (1-pass in-place GPU slide ~1 ms)", font=F["hud_s"], fill=(155, 168, 186))

    wpo, wph, who, whh = sw
    dr.text((980, 10), f"AdaWSI-Phys:   a_p = {ap:.2f}  |  a_h = 1.00", font=F["hud_m"], fill=(85, 195, 250))
    dr.text((980, 34), f"AdaSoup-ReCal: prop=({wpo:.2f},{wph:.2f}) | head=({who:.2f},{whh:.2f})", font=F["hud_m"], fill=(115, 238, 165))

    tx0, tx1, ty0, ty1 = 1605, 1898, 29, 45
    tw = tx1 - tx0
    s1, s2 = tx0 + int(tw * 0.33), tx0 + int(tw * 0.66)
    dr.rectangle([tx0, ty0, s1, ty1], fill=(35, 85, 145))
    dr.rectangle([s1, ty0, s2, ty1], fill=(165, 82, 26))
    dr.rectangle([s2, ty0, tx1, ty1], fill=(102, 62, 160))
    cx = tx0 + int(tw * fi / max(1, n - 1))
    dr.rectangle([cx - 3, ty0 - 4, cx + 3, ty1 + 4], fill=(255, 255, 255))
    dr.text((tx0, 8), f"Frame {fi + 1:03d} / {n:03d}  (chunk=11)", font=F["hud_s"], fill=(215, 224, 235))
    return np.asarray(im)


def make_card(tag: str, title: str, lines: list[str], accent=(80, 230, 145)) -> np.ndarray:
    im = Image.new("RGB", (W_OUT, H_OUT), (11, 15, 23))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W_OUT, 8], fill=accent)
    dr.rectangle([120, 200, 130, 820], fill=accent)
    dr.rounded_rectangle([160, 200, 160 + len(tag) * 13 + 46, 246], radius=8, fill=(24, 34, 48), outline=accent, width=2)
    dr.text((182, 211), tag, font=F["mono_lg"], fill=accent)

    y = 285
    for tl in title.split("\n"):
        dr.text((160, y), tl, font=F["title"], fill=(244, 248, 252))
        y += 62
    y += 26
    for ln in lines:
        if ln.startswith("**"):
            dr.text((160, y), ln[2:], font=F["body_b"], fill=(125, 236, 175))
        else:
            dr.text((160, y), ln, font=F["body"], fill=(195, 208, 224))
        y += 40

    dr.line([(120, H_OUT - 94), (W_OUT - 120, H_OUT - 94)], fill=(46, 56, 72), width=2)
    dr.text((120, H_OUT - 70), "AIAA 3201 · Project 1: Video Super-Resolution · https://github.com/logiyaxh-droid/aiaa3201-proj", font=F["sub"], fill=(138, 154, 174))
    return np.asarray(im)


def wipe_curve(t: float) -> float:
    """Smooth cosine back-and-forth sweep in [0.14, 0.86]."""
    return 0.50 - 0.36 * math.cos(2.0 * math.pi * t)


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

    return {
        "arch": arch,
        "model_obj": model_obj,
        "r_phys": r_phys,
        "slider_lin": DecoupledWeightSlider(net_core, sd_base, sd_heavy, arch=arch, device=dev),
        "slider_soup": SliderSoup(net_core, sd_base, sd_opt_rc, sd_heavy_rc, device=dev),
    }


def build_demo1_reds_vs_diffusion(
    rbv: dict,
    rvf: dict,
    work_root: str,
    out_mp4: str,
    dev: str,
    fps: int = 24,
) -> list[np.ndarray]:
    """Demo 1: Compressed REDS-Real (#000 bricks & pipes, #016 foliage) vs 5B DOVE & 1.3B OSEDiff."""
    print("\n[DEMO 1] REDS-Real vs. 5B DOVE & 1.3B OSEDiff (4.5x Sliding Wipe)...", flush=True)
    reds_lq = os.path.join(work_root, "assets", "data", "reds_real_c9", "LQ")
    reds_gt = os.path.join(work_root, "assets", "data", "reds_real_c9", "GT")
    dove_root = "/home/ub/aiaa3201_unified/outputs/infer/dove"
    ose_root = "/home/ub/aiaa3201_unified/outputs/infer/osediff"
    probes_all = json.load(open(os.path.join(work_root, "runs", "phase0", "probes_5regimes.json"), encoding="utf-8"))["reds_real"]

    ds = load_dataset("reds_real", reds_lq, reds_gt)
    scenes = [
        # (clip, y, x, size, cmp_name, cmp_root, cmp_tag, desc)
        ("000", 20, 196, 180, "DOVE (CogVideoX-5B, 1.0 FPS)", dove_root, "5B Diffusion (Oversmoothed)", "Brick Wall & Pipes"),
        ("000", 20, 196, 180, "OSEDiff (SD 2.1-1.3B, 2.3 FPS)", ose_root, "1.3B Diffusion (Flicker / Jitter)", "Brick Wall & Pipes"),
        ("016", 116, 932, 180, "DOVE (CogVideoX-5B, 1.0 FPS)", dove_root, "5B Diffusion (Oversmoothed)", "Fine Foliage Texture"),
    ]

    # Cache RVF AdaSoup-ReCal predictions (44.6 FPS, sharpest REDS-Real LPIPS 0.411!) & LR Bicubic
    ours_cache, bic_cache, dove_cache, ose_cache, gt_cache = {}, {}, {}, {}, {}
    for clip in ("000", "016"):
        pr = probes_all[clip]
        rvf["slider_soup"].set_weights(*policy_zero_opt(pr))
        ours_cache[clip] = infer_clip("rvf", rvf["model_obj"], ds["lqs_t"][clip], dev, chunk=9)
        bic_cache[clip] = [cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC) for f in ds["lqs_u8"][clip]]
        gt_cache[clip] = ds["gts_u8"][clip]
        fnames = sorted(f for f in os.listdir(os.path.join(reds_lq, clip)) if f.endswith(".png"))
        dove_cache[clip] = [read_rgb(os.path.join(dove_root, clip, fn)) for fn in fnames]
        ose_cache[clip] = [read_rgb(os.path.join(ose_root, clip, fn)) for fn in fnames]
    torch.cuda.empty_cache()

    proc = open_writer(out_mp4, fps=fps)
    assert proc.stdin is not None
    showcase_frames = []

    LW, RW = 982, W_OUT - 982 - 4  # Left huge square wipe (982x982 + 38 hdr = 1020), Right 934x1020
    sub_w = (RW - 4) // 2  # 465
    sub_h = (MAIN_H - 4) // 2  # 508

    # 9-frame smooth loop over 112 frames (~4.7s per scene -> ~14s total)
    n_steps = 112
    seq = [0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1]

    for sc_i, (clip, ry, rx, rs, cmp_name, _, cmp_short, desc) in enumerate(scenes):
        pr = probes_all[clip]
        cmp_frames = dove_cache[clip] if "DOVE" in cmp_name else ose_cache[clip]
        cmp_col = (245, 130, 75) if "DOVE" in cmp_name else (245, 95, 120)
        ours_col = (80, 232, 148)

        hud = make_hud(
            "REDS-REAL vs. DIFFUSION",
            (245, 130, 48),
            f"REDS-Real #{clip} ({desc})  ·  {cmp_short} vs. Ours (RVF 5.82M, 36.4 FPS e2e)",
            f"LR Probes: q = {pr['sharp_ratio']:.2f}, b8 = {pr['blockiness_8']:.3f}  |  1-Pass AdaSoup-ReCal: ~36x faster than 5B DOVE, ~16x vs. 1.3B OSEDiff",
            "LPIPS 0.412 vs. DOVE 0.498 / OSEDiff 0.459",
        )

        for k in range(n_steps):
            fi = seq[(k // 3) % len(seq)]
            frac = wipe_curve(k / n_steps)

            # Left: HUGE 982x982 4.5x sliding wipe
            z_cmp = crop_zoom(cmp_frames[fi], ry, rx, rs, LW, MAIN_H - 38)
            z_ours = crop_zoom(ours_cache[clip][fi], ry, rx, rs, LW, MAIN_H - 38)
            left_pane = render_wipe_panel(
                z_cmp, z_ours, frac,
                cmp_short, "Ours: AdaSoup-ReCal (5.8M, 36.4 FPS)",
                cmp_col, ours_col,
                f"5.4x Magnified Wipe — REDS-Real #{clip} ({desc})",
                "~36x Faster than 5B DOVE" if "DOVE" in cmp_name else "~16x Faster than 1.3B OSEDiff",
            )

            # Right: 2x2 simultaneous comparison (LR Bicubic | DOVE 5B / OSEDiff 1.3B | Full Context + ROI)
            def mini_tile(img, title, col, is_full=False):
                h_hdr = 30
                if is_full:
                    body, sc, ox, oy = fit_letterbox(img, sub_w, sub_h - h_hdr)
                    cv2.rectangle(body, (int(ox + rx * sc), int(oy + ry * sc)), (int(ox + (rx + rs) * sc), int(oy + (ry + rs) * sc)), (255, 65, 65), 2)
                else:
                    body = crop_zoom(img, ry, rx, rs, sub_w, sub_h - h_hdr)
                return np.vstack([make_header(sub_w, h_hdr, title, "", col, highlight=(col == ours_col)), body])

            t_tl = mini_tile(bic_cache[clip][fi], "LR Input (Bicubic x4)", (145, 155, 170))
            t_tr = mini_tile(gt_cache[clip][fi], "Full Scene + ROI (GT Ref.)", (110, 185, 250), is_full=True)
            t_bl = mini_tile(dove_cache[clip][fi] if "OSEDiff" in cmp_name else ose_cache[clip][fi],
                             "DOVE (5B, 1 FPS)" if "OSEDiff" in cmp_name else "OSEDiff (1.3B, 2.3 FPS)", (235, 145, 95))
            t_br = mini_tile(ours_cache[clip][fi], "Ours: AdaSoup-ReCal [1x]", ours_col)

            vdiv = np.full((sub_h, 4, 3), BG_DARK, dtype=np.uint8)
            hdiv = np.full((4, sub_w * 2 + 4, 3), BG_DARK, dtype=np.uint8)
            right_pane = np.vstack([np.hstack([t_tl, vdiv, t_tr]), hdiv, np.hstack([t_bl, vdiv, t_br])])
            # Pad 0..2px if rounding differs
            if right_pane.shape[1] < RW:
                right_pane = np.hstack([right_pane, np.full((right_pane.shape[0], RW - right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])
            if right_pane.shape[0] < MAIN_H:
                right_pane = np.vstack([right_pane, np.full((MAIN_H - right_pane.shape[0], right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])

            mid_div = np.full((MAIN_H, 4, 3), (10, 13, 18), dtype=np.uint8)
            frame = np.vstack([np.hstack([left_pane, mid_div, right_pane[:, :RW]]), hud])
            proc.stdin.write(frame.tobytes())
            if sc_i in (0, 1):
                showcase_frames.append(frame)

    close_writer(proc, out_mp4)
    return showcase_frames


def build_demo2_mvsr4x_deringing(
    rbv: dict,
    work_root: str,
    out_mp4: str,
    dev: str,
    fps: int = 24,
) -> list[np.ndarray]:
    """Demo 2: Unseen Optical MVSR4x (#263 & #139) 4.5x Wipe + 4.5x |Error| Ringing Heatmaps."""
    print("\n[DEMO 2] MVSR4x Unseen Optical De-Ringing Wipe + Amplified Error Maps...", flush=True)
    data_root = os.path.join(work_root, "assets", "data")
    ds = load_dataset("mvsr4x", os.path.join(data_root, "mvsr4x", "LQ4x"), os.path.join(data_root, "mvsr4x", "GT"))
    p0 = json.load(open(os.path.join(work_root, "runs", "phase0", "phase0_rbv_5regimes.json"), encoding="utf-8"))
    p8a = json.load(open(os.path.join(work_root, "runs", "phase8a", "phase8a_adasoup_recal.json"), encoding="utf-8"))
    probes_all = json.load(open(os.path.join(work_root, "runs", "phase0", "probes_5regimes.json"), encoding="utf-8"))["mvsr4x"]

    clips = [
        ("263", 50, 410, 220, "Windows & Smooth Facade"),
        ("139", 300, 670, 200, "Gewu Building Concrete Wall"),
    ]

    proc = open_writer(out_mp4, fps=fps)
    assert proc.stdin is not None
    showcase_frames = []

    LW, RW = 982, W_OUT - 982 - 4
    sub_w = (RW - 4) // 2
    sub_h = (MAIN_H - 4) // 2
    n_steps = 132  # 5.5s per clip -> 11s total
    seq = [0, 1, 2, 3, 4, 3, 2, 1]

    for clip, ry, rx, rs, desc in clips:
        pr = probes_all[clip]
        sw = policy_zero_opt(pr)
        rbv["slider_lin"]._cur_ap = None
        rbv["slider_lin"]._cur_ah = None
        rbv["slider_lin"].set_alphas(0.5, 1.0)
        p_fix = infer_clip("rbv", rbv["model_obj"], ds["lqs_t"][clip], dev, chunk=9)

        rbv["slider_soup"].set_weights(*sw)
        p_ours = infer_clip("rbv", rbv["model_obj"], ds["lqs_t"][clip], dev, chunk=9)
        gts = ds["gts_u8"][clip]
        torch.cuda.empty_cache()

        m_fix = p0["datasets"]["mvsr4x"]["variants"]["p050_h100"]["clips"][clip]
        m_ours = p8a["rbv"]["adasoup_recal_zero"]["datasets"]["mvsr4x"]["clips"][clip]

        hud = make_hud(
            "UNSEEN OPTICAL: MVSR4x",
            (175, 115, 255),
            f"MVSR4x #{clip} ({desc})  ·  Fixed WSI Rings on Smooth Walls vs. Single-Pass AdaSoup-ReCal",
            f"LR Probes: q = {pr['sharp_ratio']:.2f} (optical blur), b8 = {pr['blockiness_8']:.3f}  |  Top-Right: 4.5x |Pred - GT| Error Heatmap (Bright = Ringing)",
            f"LPIPS: {m_fix['lpips']:.3f} -> {m_ours['lpips']:.3f}  |  PSNR: +{m_ours['psnr'] - m_fix['psnr']:.2f} dB",
        )

        for k in range(n_steps):
            fi = seq[(k // 5) % len(seq)]
            frac = wipe_curve(k / n_steps)

            z_fix = crop_zoom(p_fix[fi], ry, rx, rs, LW, MAIN_H - 38)
            z_ours = crop_zoom(p_ours[fi], ry, rx, rs, LW, MAIN_H - 38)
            left_pane = render_wipe_panel(
                z_fix, z_ours, frac,
                f"Fixed WSI — Rings (LP {m_fix['lpips']:.3f})",
                f"Ours: AdaSoup-ReCal (LP {m_ours['lpips']:.3f})",
                (255, 105, 85), (80, 232, 148),
                f"4.5x Magnified Wipe — MVSR4x #{clip} ({desc})",
                f"LPIPS {m_fix['lpips']:.3f} -> {m_ours['lpips']:.3f}",
            )

            # Right top: 4.5x |Error| heatmaps side-by-side!
            h_hdr = 30
            eh = sub_h - h_hdr
            err_fix = error_heatmap(p_fix[fi][ry:ry + rs, rx:rx + rs], gts[fi][ry:ry + rs, rx:rx + rs], gain=4.5)
            err_ours = error_heatmap(p_ours[fi][ry:ry + rs, rx:rx + rs], gts[fi][ry:ry + rs, rx:rx + rs], gain=4.5)
            t_tl = np.vstack([
                make_header(sub_w, h_hdr, "|Fixed WSI - GT| x4.5 (Hot = Ringing)", "", (255, 105, 85)),
                cv2.resize(err_fix, (sub_w, eh), interpolation=cv2.INTER_NEAREST),
            ])
            t_tr = np.vstack([
                make_header(sub_w, h_hdr, "|AdaSoup-ReCal - GT| x4.5 (Cooler)", "", (80, 232, 148), highlight=True),
                cv2.resize(err_ours, (sub_w, eh), interpolation=cv2.INTER_NEAREST),
            ])

            # Right bottom: Full Context + ROI box | Ground Truth zoomed patch
            ctx, sc, ox, oy = fit_letterbox(gts[fi], sub_w, eh)
            cv2.rectangle(ctx, (int(ox + rx * sc), int(oy + ry * sc)), (int(ox + (rx + rs) * sc), int(oy + (ry + rs) * sc)), (255, 65, 65), 2)
            t_bl = np.vstack([make_header(sub_w, h_hdr, f"Full Frame MVSR4x #{clip} (1024x1024)", "", (145, 175, 220)), ctx])
            t_br = np.vstack([
                make_header(sub_w, h_hdr, "Ground Truth (Same ROI)", "", (110, 195, 255)),
                crop_zoom(gts[fi], ry, rx, rs, sub_w, eh),
            ])

            vdiv = np.full((sub_h, 4, 3), BG_DARK, dtype=np.uint8)
            hdiv = np.full((4, sub_w * 2 + 4, 3), BG_DARK, dtype=np.uint8)
            right_pane = np.vstack([np.hstack([t_tl, vdiv, t_tr]), hdiv, np.hstack([t_bl, vdiv, t_br])])
            if right_pane.shape[1] < RW:
                right_pane = np.hstack([right_pane, np.full((right_pane.shape[0], RW - right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])
            if right_pane.shape[0] < MAIN_H:
                right_pane = np.vstack([right_pane, np.full((MAIN_H - right_pane.shape[0], right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])

            mid_div = np.full((MAIN_H, 4, 3), (10, 13, 18), dtype=np.uint8)
            frame = np.vstack([np.hstack([left_pane, mid_div, right_pane[:, :RW]]), hud])
            proc.stdin.write(frame.tobytes())
            showcase_frames.append(frame)

    close_writer(proc, out_mp4)
    return showcase_frames


def build_demo3_dyn100_and_videolq(
    rbv: dict,
    work_root: str,
    out_mp4: str,
    lp: EM.LPIPS,
    dev: str,
    fps: int = 24,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Demo 3: Part A (100f Dynamic B_indoor: LR | Fixed WSI | Ours 3-col + 3.5x wall/shelf zoom)
               Part B (Blind VideoLQ #031 skyscraper grid & #037 foliage: 5x Wipe vs Base/LR)."""
    print("\n[DEMO 3] Dynamic 100f B_indoor (3-Col) + Blind VideoLQ (#031 & #037 Wipe)...", flush=True)
    gt_root = os.path.join(work_root, "assets", "data", "wild_100f_gt")
    lq_root = os.path.join(work_root, "assets", "data", "wild_100f_dyn_lq")
    dyn_data = ensure_dynamic_wild_dataset(gt_root, lq_root)
    lqs, gts = dyn_data["B_indoor"]
    lq_t = torch.from_numpy(np.stack(lqs)).permute(0, 3, 1, 2).float() / 255.0
    n = lq_t.shape[0]
    chunk = 11

    probes_f, ap_f, sw_f = [None] * n, [0.0] * n, [(0.0, 0.0, 0.0, 0.0)] * n
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pr = extract_analytic_probes(lq_t[s:e].to(dev))
        ap = float(rbv["r_phys"].predict_one(pr))
        sw = policy_zero_opt(pr)
        for i in range(s, e):
            probes_f[i], ap_f[i], sw_f[i] = pr, ap, sw

    p_bic = [cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC) for f in lqs]

    rbv["slider_lin"]._cur_ap = None
    rbv["slider_lin"]._cur_ah = None
    rbv["slider_lin"].set_alphas(0.5, 1.0)
    p_fix = []
    for s in range(0, n, chunk):
        p_fix.extend(infer_clip("rbv", rbv["model_obj"], lq_t[s:min(n, s + chunk)], dev, chunk=chunk))

    p_ours = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        rbv["slider_soup"].set_weights(*sw_f[s])
        p_ours.extend(infer_clip("rbv", rbv["model_obj"], lq_t[s:e], dev, chunk=e - s))
    torch.cuda.empty_cache()

    def quick_sc(pr_list):
        pY = np.stack([EM.luma(x) for x in pr_list])
        gY = np.stack([EM.luma(x) for x in gts])
        return float(EM.psnr_mean(pY, gY)), float(np.mean(lp.pair(np.stack(pr_list), np.stack(gts), bs=5)))

    ps_bic, lp_bic = quick_sc(p_bic)
    ps_fix, lp_fix = quick_sc(p_fix)
    ps_ours, lp_ours = quick_sc(p_ours)
    print(f"  [B_indoor] LR={ps_bic:.2f}/{lp_bic:.3f} | Fix50={ps_fix:.2f}/{lp_fix:.3f} | Ours={ps_ours:.2f}/{lp_ours:.3f}", flush=True)

    proc = open_writer(out_mp4, fps=fps)
    assert proc.stdin is not None
    dyn_showcase, vlq_showcase = [], []

    # ---- PART A: 3 HUGE columns (each 638x1020): Top = Full 16:9 Scene, Bottom = HUGE 3x Zoom of bright wall + shelf edge! ----
    col_w = 638
    hdr_h = 36
    top_h = 360  # 638x360 is exact 16:9!
    bot_h = MAIN_H - hdr_h - top_h - 4  # 620px tall HUGE zoom!
    # ROI in 1280x720 HR locked onto the wooden cabinet / bookshelf, books & coffee can text (frames 28..99)
    ry_b, rx_b, rs_b = 140, 950, 260

    def render_col(img, title, badge, accent, highlight=False):
        full = cv2.resize(img, (col_w, top_h), interpolation=cv2.INTER_AREA)
        sx, sy = col_w / img.shape[1], top_h / img.shape[0]
        cv2.rectangle(full, (int(rx_b * sx), int(ry_b * sy)), (int((rx_b + rs_b) * sx), int((ry_b + rs_b) * sy)), accent, 2)
        zoom = crop_zoom(img, ry_b, rx_b, rs_b, col_w, bot_h)
        # Label pill on zoom
        cv2.rectangle(zoom, (10, 10), (295, 38), (16, 20, 28), -1)
        cv2.putText(zoom, "2.5x Zoom: Cabinet & Bookshelf", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 248), 1, cv2.LINE_AA)
        div = np.full((4, col_w, 3), accent if highlight else (48, 56, 70), dtype=np.uint8)
        col = np.vstack([make_header(col_w, hdr_h, title, badge, accent, highlight=highlight), full, div, zoom])
        if highlight:
            cv2.rectangle(col, (1, 1), (col_w - 2, MAIN_H - 2), accent, 2)
        return col

    vsep = np.full((MAIN_H, 3, 3), (10, 13, 18), dtype=np.uint8)
    # Focus playback on frames 28..99 (72 frames) where the camera pans onto the cabinet/bookshelf
    # across Seg 1 (tail) -> Seg 2 (Heavy H.264) -> Seg 3 (Optical Defocus)
    for i in range(28, n):
        c1 = render_col(p_bic[i], "LR Input (Bicubic x4)", f"{ps_bic:.2f} dB · LP {lp_bic:.3f}", (150, 165, 185))
        c2 = render_col(p_fix[i], "Fixed WSI (0.5, 1.0) [Noise/Ring]", f"{ps_fix:.2f} dB · LP {lp_fix:.3f}", (255, 110, 80))
        c3 = render_col(p_ours[i], "AdaSoup-ReCal (Ours, 1x)", f"{ps_ours:.2f} dB · LP {lp_ours:.3f}", (80, 232, 148), highlight=True)
        hud = make_dyn_hud(i, n, probes_f[i], ap_f[i], sw_f[i])  # type: ignore
        frame = np.vstack([np.hstack([c1, vsep, c2, vsep, c3]), hud])
        proc.stdin.write(frame.tobytes())
        dyn_showcase.append(frame)
        # Repeat every frame once so 72 frames play at smooth 6.0s @ 24fps (12fps effective pan)
        proc.stdin.write(frame.tobytes())
        dyn_showcase.append(frame)

    # ---- PART B: Blind VideoLQ (#031 skyscraper grid & #037 foliage) — HUGE 5x Wipe vs Base + LR! ----
    data_root = os.path.join(work_root, "assets", "data")
    vlq_root = os.path.join(data_root, "vlq_eval")
    if not os.path.isdir(vlq_root):
        vlq_root = os.path.join(data_root, "data", "vlq_eval")
    ds_vlq = load_dataset("videolq", vlq_root, None, max_frames=5)
    p0 = json.load(open(os.path.join(work_root, "runs", "phase0", "phase0_rbv_5regimes.json"), encoding="utf-8"))
    p1 = json.load(open(os.path.join(work_root, "runs", "phase1", "phase1_rbv_eval.json"), encoding="utf-8"))
    probes_vlq = json.load(open(os.path.join(work_root, "runs", "phase0", "probes_5regimes.json"), encoding="utf-8"))["videolq"]

    vlq_scenes = [
        ("031", 1308, 1884, 160, "Skyscraper Window Grid (Uncompressed)"),
        ("037", 83, 76, 160, "Foliage & Car Edge (Heavy Compression)"),
    ]
    LW, RW = 982, W_OUT - 982 - 4
    sub_w = (RW - 4) // 2
    sub_h = (MAIN_H - 4) // 2
    n_steps = 120  # 5.0s per clip
    seq = [0, 1, 2, 3, 4, 3, 2, 1]

    for clip, ry, rx, rs, desc in vlq_scenes:
        pr = probes_vlq[clip]
        ap = float(rbv["r_phys"].predict_one(pr))
        p_v_bic = [cv2.resize(f, (f.shape[1] * 4, f.shape[0] * 4), interpolation=cv2.INTER_CUBIC) for f in ds_vlq["lqs_u8"][clip]]
        rbv["slider_lin"]._cur_ap = None
        rbv["slider_lin"]._cur_ah = None
        rbv["slider_lin"].set_alphas(0.0, 0.0)
        p_v_base = infer_clip("rbv", rbv["model_obj"], ds_vlq["lqs_t"][clip], dev, chunk=5)
        rbv["slider_lin"].set_alphas(ap, 1.0)
        p_v_ada = infer_clip("rbv", rbv["model_obj"], ds_vlq["lqs_t"][clip], dev, chunk=5)
        torch.cuda.empty_cache()

        mb = p0["datasets"]["videolq"]["variants"]["base"]["clips"][clip]["musiq"]
        ma = p1["results"]["adawsi_phys"]["datasets"]["videolq"]["clips"][clip]["musiq"]

        hud = make_hud(
            "BLIND WILD: VideoLQ",
            (245, 160, 55),
            f"VideoLQ #{clip} ({desc})  ·  Zero-Shot Adaptive Single-Pass Restoration",
            f"LR Probes: q = {pr['sharp_ratio']:.2f}, b8 = {pr['blockiness_8']:.3f}  |  AdaWSI-Phys boosts MUSIQ by +{ma - mb:.1f} with zero ground truth",
            f"MUSIQ: Base {mb:.1f} -> AdaWSI-Phys {ma:.1f} (+{ma - mb:.1f})",
        )

        for k in range(n_steps):
            fi = seq[(k // 5) % len(seq)]
            frac = wipe_curve(k / n_steps)
            z_base = crop_zoom(p_v_base[fi], ry, rx, rs, LW, MAIN_H - 38)
            z_ada = crop_zoom(p_v_ada[fi], ry, rx, rs, LW, MAIN_H - 38)
            left_pane = render_wipe_panel(
                z_base, z_ada, frac,
                f"Zero-Shot Base (MUSIQ {mb:.1f})",
                f"AdaWSI-Phys (Ours, 1x · MUSIQ {ma:.1f})",
                (245, 145, 80), (80, 232, 148),
                f"6x Magnified Wipe — VideoLQ #{clip} ({desc})",
                f"MUSIQ +{ma - mb:.1f}",
            )

            h_hdr = 30
            eh = sub_h - h_hdr
            t_tl = np.vstack([make_header(sub_w, h_hdr, "LR Input (Bicubic x4)", "", (145, 155, 170)), crop_zoom(p_v_bic[fi], ry, rx, rs, sub_w, eh)])
            t_tr = np.vstack([make_header(sub_w, h_hdr, f"Zero-Shot Base (MUSIQ {mb:.1f})", "", (245, 145, 80)), crop_zoom(p_v_base[fi], ry, rx, rs, sub_w, eh)])
            ctx, sc, ox, oy = fit_letterbox(p_v_ada[fi], sub_w, eh)
            cv2.rectangle(ctx, (int(ox + rx * sc), int(oy + ry * sc)), (int(ox + (rx + rs) * sc), int(oy + (ry + rs) * sc)), (255, 65, 65), 2)
            t_bl = np.vstack([make_header(sub_w, h_hdr, f"Full Frame VideoLQ #{clip} + ROI", "", (110, 185, 250)), ctx])
            t_br = np.vstack([make_header(sub_w, h_hdr, f"AdaWSI-Phys (Ours · {ma:.1f})", "", (80, 232, 148), highlight=True), crop_zoom(p_v_ada[fi], ry, rx, rs, sub_w, eh)])

            vdiv = np.full((sub_h, 4, 3), BG_DARK, dtype=np.uint8)
            hdiv = np.full((4, sub_w * 2 + 4, 3), BG_DARK, dtype=np.uint8)
            right_pane = np.vstack([np.hstack([t_tl, vdiv, t_tr]), hdiv, np.hstack([t_bl, vdiv, t_br])])
            if right_pane.shape[1] < RW:
                right_pane = np.hstack([right_pane, np.full((right_pane.shape[0], RW - right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])
            if right_pane.shape[0] < MAIN_H:
                right_pane = np.vstack([right_pane, np.full((MAIN_H - right_pane.shape[0], right_pane.shape[1], 3), BG_DARK, dtype=np.uint8)])

            mid_div = np.full((MAIN_H, 4, 3), (10, 13, 18), dtype=np.uint8)
            frame = np.vstack([np.hstack([left_pane, mid_div, right_pane[:, :RW]]), hud])
            proc.stdin.write(frame.tobytes())
            vlq_showcase.append(frame)

    close_writer(proc, out_mp4)
    return dyn_showcase, vlq_showcase


def build_master_showcase(
    out_mp4: str,
    reds_frames: list[np.ndarray],
    mvsr_frames: list[np.ndarray],
    dyn_frames: list[np.ndarray],
    vlq_frames: list[np.ndarray],
    fps: int = 24,
) -> None:
    print(f"\n[MASTER] Assembling unified high-contrast showcase -> {out_mp4}...", flush=True)
    proc = open_writer(out_mp4, fps=fps)
    assert proc.stdin is not None

    def put_card(card: np.ndarray, sec: float) -> None:
        raw = card.tobytes()
        for _ in range(int(round(sec * fps))):
            proc.stdin.write(raw)  # type: ignore

    put_card(
        make_card(
            "AIAA 3201 FINAL PROJECT DEMO",
            "Physics-Guided Adaptive Decoupled WSI\nfor Real-World Video Super-Resolution",
            [
                "Guance He & Liuhang Zhang",
                "",
                "**Single-Pass Physical Routing (AdaWSI-Phys) + Head Re-Cal + AdaSoup-ReCal",
                "  • Compact 6M models (36.4 FPS e2e @ 720p; 44.6 FPS standalone RVF) vs. 5B DOVE (1.0 FPS) & 1.3B OSEDiff (2.3 FPS)",
                "  • Two dimensionless LR probes (q, b8, ~2 ms) slide decoupled weights in-place (~1 ms)",
                "  • Watch magnified Before <-> After wipes & 4.5x |Error| heatmaps across 4 real regimes",
            ],
            accent=(80, 232, 148),
        ),
        3.2,
    )

    put_card(
        make_card(
            "SCENE 1 / 4  ·  COMPRESSED REDS-REAL vs. DIFFUSION",
            "6M Single-Pass Model vs. 5B DOVE & 1.3B OSEDiff\n(~36x Faster vs. DOVE, ~16x vs. OSEDiff — Zero Jitter)",
            [
                "**Watch the 5.4x wipe sweep across the brick wall & orange pipes:",
                "  • DOVE (CogVideoX-5B, 1.0 FPS): smears brickwork into blurry watercolor (LPIPS 0.498)",
                "  • OSEDiff (SD 2.1-1.3B, 2.3 FPS): severe frame-to-frame flicker (E_warp 10.78)",
                "  • Ours (RVF 5.8M, 36.4 FPS e2e): recovers crisp red mortar & pipes in one pass (LPIPS 0.412)",
            ],
            accent=(245, 130, 48),
        ),
        1.8,
    )
    for f in reds_frames:
        proc.stdin.write(f.tobytes())

    put_card(
        make_card(
            "SCENE 2 / 4  ·  UNSEEN OPTICAL BLUR (MVSR4x)",
            "Breaking the Linear WSI Frontier:\nRemoving Fixed-WSI Ringing on Unseen Dual-Camera Video",
            [
                "**Watch the 4.5x wipe + 4.5x |Pred - GT| Error Heatmaps (bright orange = ringing):",
                "  • Fixed WSI (0.5, 1.0) overshoots smooth walls & concrete signage (LPIPS 0.447)",
                "  • AdaSoup-ReCal (Ours, 1x) throttles propagation & re-calibrates the PixelShuffle head",
                "  • Eliminates ringing in ONE forward pass (LPIPS 0.385, beating even 2-pass blending!)",
            ],
            accent=(175, 115, 255),
        ),
        1.8,
    )
    for f in mvsr_frames:
        proc.stdin.write(f.tobytes())

    put_card(
        make_card(
            "SCENE 3 / 4  ·  100-FRAME DYNAMIC STREAMING",
            "Live Mid-Video Degradation Switching (B_indoor)\nClean/Mild -> Heavy H.264 -> Optical Defocus",
            [
                "**3-Column Comparison: LR Input  |  Fixed WSI (0.5, 1.0)  |  AdaSoup-ReCal (Ours, 1x)",
                "  • Bottom 2.5x zoom tracks the wooden cabinet, book spines, and coffee-can text (frames 28–99):",
                "  • Fixed WSI injects harsh grain/ringing across cabinet surfaces (29.94 dB / LPIPS 0.365)",
                "  • AdaSoup-ReCal adapts per 11-frame chunk (~1 ms): +1.66 dB & -0.141 LPIPS (31.595 vs. 29.937 dB)",
            ],
            accent=(85, 195, 250),
        ),
        1.8,
    )
    for f in dyn_frames:
        proc.stdin.write(f.tobytes())

    put_card(
        make_card(
            "SCENE 4 / 4  ·  BLIND INTERNET VIDEO (VideoLQ)",
            "Zero-Shot Restoration on Wild Internet Footage\n(Skyscraper Window Grid #031 & Foliage #037)",
            [
                "**Watch the 6x wipe compare Zero-Shot Base vs. Single-Pass AdaWSI-Phys:",
                "  • Clip #031 (Skyscraper Grid): recovers razor-sharp mullions (MUSIQ 51.2 -> 63.1, +11.9)",
                "  • Clip #037 (Heavy Compression): removes mushy blocks & restores foliage (35.9 -> 47.8, +11.9)",
            ],
            accent=(245, 160, 55),
        ),
        1.8,
    )
    for f in vlq_frames:
        proc.stdin.write(f.tobytes())

    put_card(
        make_card(
            "SUMMARY & REPOSITORY",
            "Real-Time, Single-Pass Adaptive Real-World VSR\nAcross 5 Degradation Regimes & 2 Architectures",
            [
                "**Audited 5-Regime Results (155 Clip–Degradation Pairs, RTX 4090, 36.4 FPS e2e @ 720p):",
                "  • AdaWSI-Phys [1x]: Top 5-regime utility on CNN (+1.765) & Transformer (+2.097)",
                "  • AdaSoup-ReCal [1x]: +1.03–1.11 dB clean/mild & best 1-pass MVSR4x LPIPS (0.386 / 0.368)",
                "  • Overhead: ~2 ms LR probes + ~1 ms GPU in-place weight slide (1.14%–1.28%)",
                "",
                "**Code, CVPR Paper & Full Gallery:  https://github.com/logiyaxh-droid/aiaa3201-proj",
            ],
            accent=(80, 232, 148),
        ),
        3.5,
    )

    close_writer(proc, out_mp4)


def main():
    default_work = os.environ.get("ADAWSI_WORK_ROOT", "/mnt/data/aiaa3201_adaptive_wsi")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=default_work)
    ap.add_argument("--out-dir", default=os.path.join(default_work, "demos_adaptive_wsi_v2"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = "cuda"
    t0 = time.time()

    lp = EM.LPIPS(device=dev)
    rbv = load_arch_bundle("rbv", args.work_root, dev)
    rvf = load_arch_bundle("rvf", args.work_root, dev)

    reds_frames = build_demo1_reds_vs_diffusion(
        rbv, rvf, args.work_root, os.path.join(args.out_dir, "01_reds_real_vs_diffusion_1080p.mp4"), dev
    )
    del rvf
    torch.cuda.empty_cache()
    mvsr_frames = build_demo2_mvsr4x_deringing(
        rbv, args.work_root, os.path.join(args.out_dir, "02_mvsr4x_optical_deringing_1080p.mp4"), dev
    )
    dyn_frames, vlq_frames = build_demo3_dyn100_and_videolq(
        rbv, args.work_root, os.path.join(args.out_dir, "03_dyn100_and_videolq_1080p.mp4"), lp, dev
    )
    build_master_showcase(
        os.path.join(args.out_dir, "00_adawsi_showcase_master_1080p.mp4"),
        reds_frames, mvsr_frames, dyn_frames, vlq_frames,
    )

    print(f"\n[ALL DONE] Generated 4 high-contrast 1080p flagship demos in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
