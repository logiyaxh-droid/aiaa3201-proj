# -*- coding: utf-8 -*-
"""Generate unified single-build 6-column CVPR Teaser (Figure 1).

All 6 columns come from the EXACT same local reds_real_c9 build (same inputs as
Table 3 and Figure 3), directly comparing:
  Ground Truth | RealBasicVSR | DOVE (5B) | OSEDiff (1.3B) |
  RBV Decoupled WSI (1x) | RVF Decoupled WSI (1x)
at the exact foliage (clip 016, frame 22) and brick/pipes (clip 000, frame 24)
160x160 crop coordinates.
"""
from __future__ import annotations

import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

os.environ["RBVSR_CKPT"] = r"E:\aiaa3201_wsi_tmp\ckpts\RealBasicVSR_x4.pth"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (REPO_ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_weight_interp import interpolate_state_dict, read_rgb, tensor_to_u8_list
from models.ua_realbasicvsr import UARBVSR
from run_s11_realviformer_wsi import infer_rvf, interpolate_rvf, load_realviformer
from train_rbv_ft import load_ckpt

REDS_ROOT = r"E:\aiaa3201_wsi_tmp\data\reds_real_c9"
S11_INFER = r"E:\aiaa3201_wsi_tmp\s11_infer"
RBV_B1_CKPT = r"E:\aiaa3201_wsi_tmp\runs\B1_uniform\last.pth"
RVF_REPO = r"E:\aiaa3201_wsi_tmp\vendor\RealViformer"
RVF_BASE_CKPT = r"E:\aiaa3201_wsi_tmp\ckpts\realviformer\weights.pth"
RVF_FT_CKPT = r"E:\aiaa3201_wsi_tmp\runs\realviformer_wsi\realviformer_ft_step1500.pth"
OUT_PDF = os.path.join(REPO_ROOT, "paper", "fig", "fig_teaser_2row.pdf")
OUT_PNG = os.path.join(REPO_ROOT, "paper", "fig", "fig_teaser_2row.png")

PICKS = [
    ("016", 22, 932, 116),  # foliage: fine leaf texture
    ("000", 24, 196, 20),   # brick wall & pipes
]
CROP = 160


def load_clip_lq(clip: str) -> tuple[torch.Tensor, list[int]]:
    lq_dir = os.path.join(REDS_ROOT, "LQ", clip)
    fns = sorted(f for f in os.listdir(lq_dir) if f.endswith(".png"))
    ids = [int(os.path.splitext(f)[0]) for f in fns]
    arr = np.stack([read_rgb(os.path.join(lq_dir, f)) for f in fns])
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0
    return t, ids


def crop_patch(img: np.ndarray, x: int, y: int) -> np.ndarray:
    h, w = img.shape[:2]
    x = max(0, min(x, w - CROP))
    y = max(0, min(y, h - CROP))
    return img[y : y + CROP, x : x + CROP]


def main():
    dev = "cuda"
    os.environ.setdefault("RBVSR_CKPT", r"E:\aiaa3201_wsi_tmp\ckpts\RealBasicVSR_x4.pth")

    # 1. Run RealBasicVSR base + Decoupled WSI (0.5, 1.0)
    rbv = UARBVSR(dev)
    sd_rbv = {k: v.detach().cpu().clone() for k, v in rbv.net.state_dict().items()}
    load_ckpt(RBV_B1_CKPT, rbv)
    sd_b1 = {k: v.detach().cpu().clone() for k, v in rbv.net.state_dict().items()}
    sd_rbv_wsi = interpolate_state_dict(sd_rbv, sd_b1, 0.5, 1.0)

    rbv_base_out, rbv_wsi_out = {}, {}
    for clip, fid, _, _ in PICKS:
        lq_t, ids = load_clip_lq(clip)
        idx = ids.index(fid)
        with torch.no_grad():
            rbv.net.load_state_dict(sd_rbv, strict=True)
            rbv.net.eval()
            rbv_base_out[clip] = tensor_to_u8_list(rbv.infer_sequence(lq_t.squeeze(0).to(dev), chunk=9))[idx]

            rbv.net.load_state_dict(sd_rbv_wsi, strict=True)
            rbv.net.eval()
            rbv_wsi_out[clip] = tensor_to_u8_list(rbv.infer_sequence(lq_t.squeeze(0).to(dev), chunk=9))[idx]

    del rbv
    torch.cuda.empty_cache()

    # 2. Run RealViformer Decoupled WSI (0.5, 1.0)
    rvf = load_realviformer(RVF_REPO, RVF_BASE_CKPT, dev)
    sd_rvf = {k: v.detach().cpu().clone() for k, v in rvf.state_dict().items()}
    ck_ft = torch.load(RVF_FT_CKPT, map_location="cpu", weights_only=False)
    sd_rvf_ft = {k: v.clone() for k, v in sd_rvf.items()}
    for k, v in ck_ft["trainable_params"].items():
        sd_rvf_ft[k] = v.clone()
    sd_rvf_wsi = interpolate_rvf(sd_rvf, sd_rvf_ft, 0.5, 1.0)
    rvf.load_state_dict(sd_rvf_wsi, strict=True)
    rvf.eval()

    rvf_wsi_out = {}
    for clip, fid, _, _ in PICKS:
        lq_t, ids = load_clip_lq(clip)
        idx = ids.index(fid)
        with torch.no_grad():
            rvf_wsi_out[clip] = tensor_to_u8_list(infer_rvf(rvf, lq_t.to(dev)).squeeze(0))[idx]

    # 3. Assemble crisp zero-gap 2-row x 6-col CVPR Teaser
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    col_titles = [
        "Ground Truth",
        "RealBasicVSR",
        "DOVE (5B)",
        "OSEDiff (1.3B)",
        "RBV WSI (1×)",
        "RVF WSI (1×)",
    ]

    mm = 1.0 / 25.4
    w_mm = 174.0
    tile_mm = w_mm / 6.0
    row_gap_mm = 1.5
    title_mm = 4.8
    h_mm = 2.0 * tile_mm + row_gap_mm + title_mm

    fig = plt.figure(figsize=(w_mm * mm, h_mm * mm))
    tile_w = 1.0 / 6.0
    tile_h = tile_mm / h_mm
    row_ys = [(tile_mm + row_gap_mm) / h_mm, 0.0]

    for r_i, (clip, fid, x, y) in enumerate(PICKS):
        fn = f"{fid:08d}.png"
        gt = read_rgb(os.path.join(REDS_ROOT, "GT", clip, fn))
        dove = read_rgb(os.path.join(S11_INFER, "dove", clip, fn))
        ose = read_rgb(os.path.join(S11_INFER, "osediff", clip, fn))

        tiles = [
            crop_patch(gt, x, y),
            crop_patch(rbv_base_out[clip], x, y),
            crop_patch(dove, x, y),
            crop_patch(ose, x, y),
            crop_patch(rbv_wsi_out[clip], x, y),
            crop_patch(rvf_wsi_out[clip], x, y),
        ]

        for c_i, tile in enumerate(tiles):
            ax = fig.add_axes([c_i * tile_w, row_ys[r_i], tile_w, tile_h])
            ax.imshow(tile, interpolation="nearest", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                if c_i in (4, 5):
                    sp.set_edgecolor("#15803D" if c_i == 5 else "#1B3B5C")
                    sp.set_linewidth(1.1)
                else:
                    sp.set_visible(False)
            if r_i == 0:
                ax.set_title(
                    col_titles[c_i],
                    fontsize=7.9,
                    pad=3.0,
                    fontweight="bold" if c_i in (4, 5) else "normal",
                    color="#15803D" if c_i == 5 else ("#1B3B5C" if c_i == 4 else "#111827"),
                )

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"Saved unified Teaser: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
