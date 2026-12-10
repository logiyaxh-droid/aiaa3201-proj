# -*- coding: utf-8 -*-
"""Run external baselines on the exact local REDS-Real c9 build on s11 (RTX 4090).

Unifies Table 3 and Table 6 onto a single controlled 30-clip x 9-frame REDS-Real
dataset using the exact metric stack of eval_weight_interp.py (Y-PSNR, SSIM,
AlexNet LPIPS, DISTS, formal tLP, occlusion-aware E_warp).

Supported methods (--methods):
  - bicubic
  - rbv           (verification: must match local RTX 5070 within 0.001 dB)
  - edvr          (EDVR-L x4 REDS official weights, 5-frame sliding window)
  - osediff       (OSEDiff SD 2.1 + wavelet color fix, official pipeline)
  - rbv_osediff   (zero-shot chaining: RBV -> OSEDiff)
  - dove          (DOVE CogVideoX-5B, official 9-frame inference_script.py)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import types
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = os.environ.get("VSR_UNIFIED_ROOT", "./runs/unified")
REPO = os.path.join(ROOT, "repo")

# Compatibility shim for basicsr on torchvision >= 0.17
import torchvision.transforms.functional as _TVF
_mod = types.ModuleType("torchvision.transforms.functional_tensor")
for _n in dir(_TVF):
    setattr(_mod, _n, getattr(_TVF, _n))
sys.modules["torchvision.transforms.functional_tensor"] = _mod


def read_rgb(p: str) -> np.ndarray:
    a = cv2.imread(p)
    if a is None:
        raise RuntimeError(f"unreadable {p}")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def tensor_to_u8_list(y: torch.Tensor) -> list[np.ndarray]:
    arr = (y.clamp(0, 1).float().cpu().numpy().transpose(0, 2, 3, 1) * 255.0 + 0.5)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return [arr[i] for i in range(arr.shape[0])]


def write_rgb(p: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imwrite(p, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def load_lq_clips(data_dir: str):
    lq_root = os.path.join(data_dir, "LQ")
    clips = sorted(d for d in os.listdir(lq_root) if os.path.isdir(os.path.join(lq_root, d)))
    lqs, ids = {}, {}
    for c in clips:
        fnames = sorted(f for f in os.listdir(os.path.join(lq_root, c)) if f.endswith(".png"))
        ids[c] = [int(os.path.splitext(f)[0]) for f in fnames]
        lqs[c] = [read_rgb(os.path.join(lq_root, c, f)) for f in fnames]
    return clips, lqs, ids


def save_method_pngs(preds_by_clip, ids, out_dir: str) -> None:
    for c, seq in preds_by_clip.items():
        for fr, fid in zip(seq, ids[c]):
            write_rgb(os.path.join(out_dir, c, f"{fid:08d}.png"), fr)


def score_and_save(name: str, preds_by_clip, clips, gts, ids, lp, dists, dev, gt_caches, out_dir):
    rows = {}
    for c in clips:
        rows[c] = score_clip(preds_by_clip[c], gts[c], ids[c], lp, dists, dev, gt_caches[c])
    mean = aggregate_clip_rows(rows)
    res = {"method": name, "mean": mean, "clips": rows}
    dump_json(os.path.join(out_dir, f"{name}.json"), res)
    print(f"[{name:12s}] PSNR={mean['psnr']:.3f} SSIM={mean['ssim']:.4f} "
          f"LPIPS={mean['lpips']:.4f} DISTS={mean['dists']:.4f} "
          f"tLP={mean['tlp']:.4f} E_warp={mean['e_warp_sr']:.3f} (GT={mean['e_warp_gt']:.3f})",
          flush=True)
    return mean


def run_bicubic(clips, lqs, gts):
    out = {}
    for c in clips:
        h, w = gts[c][0].shape[:2]
        out[c] = [cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC) for lr in lqs[c]]
    return out


def run_rbv(clips, lqs, rbv_ckpt, dev, cache_dir):
    os.environ["RBVSR_CKPT"] = rbv_ckpt
    for k in list(sys.modules):
        if k == "models" or k.startswith("models."):
            sys.modules.pop(k, None)
    if REPO in sys.path:
        sys.path.remove(REPO)
    sys.path.insert(0, REPO)
    from models.ua_realbasicvsr import UARBVSR
    model = UARBVSR(dev)
    model.net.eval()
    out = {}
    with torch.no_grad():
        for c in clips:
            x = torch.from_numpy(np.stack(lqs[c])).permute(0, 3, 1, 2).float().to(dev) / 255.0
            y = model.infer_sequence(x, chunk=9)
            seq = tensor_to_u8_list(y)
            out[c] = seq
            if cache_dir:
                for i, fr in enumerate(seq):
                    write_rgb(os.path.join(cache_dir, c, f"{i:04d}.png"), fr)
    del model
    torch.cuda.empty_cache()
    return out


def run_edvr(clips, lqs, edvr_ckpt, dev):
    from basicsr.archs.edvr_arch import EDVR
    net = EDVR(
        num_in_ch=3, num_out_ch=3, num_feat=128, num_frame=5,
        deformable_groups=8, num_extract_block=5, num_reconstruct_block=40,
        center_frame_idx=2, hr_in=False, with_predeblur=False, with_tsa=True,
    )
    ck = torch.load(edvr_ckpt, map_location="cpu", weights_only=False)
    state = ck.get("params", ck)
    net.load_state_dict(state, strict=True)
    net = net.to(dev).eval()
    out = {}
    with torch.no_grad():
        for c in clips:
            seq_lr = lqs[c]
            n = len(seq_lr)
            h, w = seq_lr[0].shape[0] * 4, seq_lr[0].shape[1] * 4
            preds = []
            for i in range(n):
                win = [seq_lr[max(0, min(n - 1, i + d - 2))] for d in range(5)]
                x = torch.stack([
                    torch.from_numpy(a).permute(2, 0, 1).float() / 255.0 for a in win
                ]).unsqueeze(0).to(dev)
                y = net(x)[0].clamp(0, 1).mul(255.0).add(0.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                if y.shape[:2] != (h, w):
                    y = cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC)
                preds.append(y)
            out[c] = preds
    del net
    torch.cuda.empty_cache()
    return out


def run_osediff_common(clips, inputs_by_clip, sd21_dir, osediff_pkl, vendor_dir, dev, is_already_hr=False):
    for k in list(sys.modules):
        if k == "models" or k.startswith("models."):
            sys.modules.pop(k, None)
    if vendor_dir in sys.path:
        sys.path.remove(vendor_dir)
    sys.path.insert(0, vendor_dir)
    import diffusers.loaders as _dl
    if not hasattr(_dl, "FromOriginalVAEMixin"):
        _dl.FromOriginalVAEMixin = getattr(_dl, "FromOriginalModelMixin", object)
    from my_utils.wavelet_color_fix import wavelet_color_fix

    ck = torch.load(osediff_pkl, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "rank_unet" in ck:
        from osediff import OSEDiff_test
        ns = SimpleNamespace(
            pretrained_model_name_or_path=sd21_dir,
            osediff_path=osediff_pkl,
            mixed_precision="fp16",
            merge_and_unload_lora=False,
            vae_decoder_tiled_size=224,
            vae_encoder_tiled_size=1024,
            latent_tiled_size=96,
            latent_tiled_overlap=32,
        )
        model = OSEDiff_test(ns)
        model.eval()
        def infer_fn(x_half):
            return model(x_half, prompt="")
    elif isinstance(ck, dict) and "vae" in ck and "unet" in ck:
        # Merged OSEDiff weights (exact official OSEDiff VAE + UNet merged state dicts)
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import AutoTokenizer, CLIPTextModel

        tokenizer = AutoTokenizer.from_pretrained(sd21_dir, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(sd21_dir, subfolder="text_encoder").to(dev, dtype=torch.float16).eval()
        sched = DDPMScheduler.from_pretrained(sd21_dir, subfolder="scheduler")
        sched.set_timesteps(1, device=dev)
        sched.alphas_cumprod = sched.alphas_cumprod.to(dev)
        vae = AutoencoderKL.from_pretrained(sd21_dir, subfolder="vae")
        vae.load_state_dict(ck["vae"], strict=True)
        vae = vae.to(dev, dtype=torch.float16).eval()
        vae.enable_tiling()
        unet = UNet2DConditionModel.from_pretrained(sd21_dir, subfolder="unet")
        unet.load_state_dict(ck["unet"], strict=True)
        unet = unet.to(dev, dtype=torch.float16).eval()
        timesteps = torch.tensor([999], device=dev).long()
        caption_tokens = tokenizer([""], max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            prompt_embeds = text_encoder(caption_tokens)[0].to(dtype=torch.float16)
        del ck
        def infer_fn(x_half):
            lq_lat = vae.encode(x_half).latent_dist.sample() * vae.config.scaling_factor
            model_pred = unet(lq_lat, timesteps, encoder_hidden_states=prompt_embeds).sample
            x_denoised = sched.step(model_pred, timesteps[0], lq_lat, return_dict=True).prev_sample
            return (vae.decode(x_denoised / vae.config.scaling_factor).sample).clamp(-1, 1)
    else:
        raise RuntimeError(f"Unrecognized osediff.pkl format: {list(ck.keys()) if isinstance(ck, dict) else type(ck)}")

    out = {}
    t0 = time.time()
    for ci, c in enumerate(clips):
        h0, w0 = inputs_by_clip[c][0].shape[:2]
        h, w = (h0, w0) if is_already_hr else (h0 * 4, w0 * 4)
        preds = []
        for fr in inputs_by_clip[c]:
            pil_in = Image.fromarray(fr)
            up = pil_in if is_already_hr else pil_in.resize((w, h), Image.LANCZOS)
            x = transforms.ToTensor()(up).unsqueeze(0).to(dev) * 2.0 - 1.0
            torch.manual_seed(42)
            with torch.no_grad():
                y = infer_fn(x.half())
            pil_out = transforms.ToPILImage()(y[0].float().clamp(-1, 1).cpu() * 0.5 + 0.5)
            pil_out = wavelet_color_fix(target=pil_out, source=up)
            if pil_out.size != (w, h):
                pil_out = pil_out.resize((w, h), Image.LANCZOS)
            preds.append(np.asarray(pil_out, dtype=np.uint8))
        out[c] = preds
        if (ci + 1) % 5 == 0 or ci + 1 == len(clips):
            print(f"  osediff ({'chain' if is_already_hr else 'direct'}) {ci+1}/{len(clips)} ({time.time()-t0:.1f}s)", flush=True)
    torch.cuda.empty_cache()
    return out


def run_dove(clips, data_dir, lqs, ids, vendor_dir, weights_dir, out_png_root):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    lq_root = os.path.join(data_dir, "LQ")
    work = os.path.join(out_png_root, "_dove_in")
    os.makedirs(work, exist_ok=True)
    os.makedirs(out_png_root, exist_ok=True)

    py = sys.executable
    out = {}
    t0 = time.time()
    for ci, c in enumerate(clips):
        dst = os.path.join(out_png_root, c)
        existing = sorted(glob.glob(os.path.join(dst, "*.png")))
        if len(existing) < len(ids[c]):
            for f in glob.glob(os.path.join(work, "*.mp4")):
                os.remove(f)
            cdir = os.path.join(work, c)
            shutil.rmtree(cdir, ignore_errors=True)
            os.makedirs(cdir)
            for k, fid in enumerate(ids[c]):
                shutil.copy(os.path.join(lq_root, c, f"{fid:08d}.png"),
                            os.path.join(cdir, f"{k:04d}.png"))
            vid = os.path.join(work, f"{c}.mp4")
            subprocess.run([
                ffmpeg, "-y", "-loglevel", "error", "-framerate", "8",
                "-i", os.path.join(cdir, "%04d.png"),
                "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p", vid,
            ], check=True)
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst, exist_ok=True)
            cmd = [
                py, os.path.join(vendor_dir, "inference_script.py"),
                "--input_dir", work,
                "--model_path", weights_dir,
                "--output_path", dst,
                "--png_save",
                "--is_vae_st",
                "--is_cpu_offload",
                "--tile_size_hw", "128", "128",
                "--overlap_hw", "16", "16",
                "--chunk_len", "9",
                "--overlap_t", "0",
                "--upscale", "4",
                "--dtype", "bfloat16",
            ]
            r = subprocess.run(cmd, cwd=vendor_dir, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[DOVE FAIL] clip {c} rc={r.returncode}\n{(r.stderr or '')[-800:]}", flush=True)
                raise RuntimeError(f"DOVE failed on clip {c}")
            inner = os.path.join(dst, c)
            src_pngs = sorted(glob.glob(os.path.join(inner if os.path.isdir(inner) else dst, "*.png")))
            assert len(src_pngs) >= len(ids[c]), f"DOVE produced {len(src_pngs)} pngs for {c}"
            for k, p in enumerate(src_pngs[:len(ids[c])]):
                shutil.move(p, os.path.join(dst, f"{ids[c][k]:08d}.png"))
            if os.path.isdir(inner):
                shutil.rmtree(inner, ignore_errors=True)
            os.remove(vid)
            shutil.rmtree(cdir, ignore_errors=True)
            print(f"  dove {ci+1}/{len(clips)} clip={c} ({time.time()-t0:.1f}s)", flush=True)

        h, w = lqs[c][0].shape[0] * 4, lqs[c][0].shape[1] * 4
        seq = []
        for fid in ids[c]:
            im = read_rgb(os.path.join(dst, f"{fid:08d}.png"))
            if im.shape[:2] != (h, w):
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC)
                write_rgb(os.path.join(dst, f"{fid:08d}.png"), im)
            seq.append(im)
        out[c] = seq
    shutil.rmtree(work, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["edvr", "osediff", "rbv_osediff", "dove"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "reds_real_c9"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "outputs", "infer"))
    ap.add_argument("--sd21", required=True)
    ap.add_argument("--osediff-pkl", default=os.path.join(ROOT, "ckpts", "osediff.pkl"))
    ap.add_argument("--edvr-ckpt", default=os.path.join(ROOT, "ckpts", "EDVR_L_x4_SR_REDS_official-9f5f5039.pth"))
    ap.add_argument("--rbv-ckpt", default=os.path.join(ROOT, "ckpts", "RealBasicVSR_x4.pth"))
    ap.add_argument("--dove-dir", default=os.path.join(ROOT, "ckpts", "DOVE"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda"
    clips, lqs, ids = load_lq_clips(args.data)
    print(f"[init] loaded {len(clips)} LQ clips x {len(ids[clips[0]])} frames", flush=True)

    rbv_preds = None
    for m in args.methods:
        mdir = os.path.join(args.out_dir, m)
        t0 = time.time()
        if m == "edvr":
            preds = run_edvr(clips, lqs, args.edvr_ckpt, dev)
            save_method_pngs(preds, ids, mdir)
        elif m == "osediff":
            preds = run_osediff_common(
                clips, lqs, args.sd21, args.osediff_pkl,
                os.path.join(ROOT, "vendor", "OSEDiff"), dev, is_already_hr=False,
            )
            save_method_pngs(preds, ids, mdir)
        elif m == "rbv_osediff":
            if rbv_preds is None:
                rbv_preds = run_rbv(clips, lqs, args.rbv_ckpt, dev, None)
            preds = run_osediff_common(
                clips, rbv_preds, args.sd21, args.osediff_pkl,
                os.path.join(ROOT, "vendor", "OSEDiff"), dev, is_already_hr=True,
            )
            save_method_pngs(preds, ids, mdir)
        elif m == "dove":
            run_dove(
                clips, args.data, lqs, ids,
                os.path.join(ROOT, "vendor", "DOVE"),
                args.dove_dir,
                mdir,
            )
        print(f"[DONE {m}] saved to {mdir} in {time.time()-t0:.1f}s", flush=True)
    print("[ALL INFER DONE]", flush=True)


if __name__ == "__main__":
    main()
