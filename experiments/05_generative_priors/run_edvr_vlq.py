# -*- coding: utf-8 -*-
"""Run EDVR on VideoLQ with the self-consistent x4 protocol.

VideoLQ has no GT.  For a x4 model the only well-posed comparison is:
    native frame -> /4 -> EDVR(x4) -> compare with the native frame.
If a model destroys information the native frame already had, self_psnr drops.

Small clips (320x240 -> 80x60) are kept as-is: EDVR accepts any /4 size, and
resizing would change what we are measuring.  The report must state that very
small inputs are outside EDVR's training distribution.

Output: outputs/vlq/<name>/<clip>/<frame>.png  (native size)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.join(os.environ.get("VSR_WORK_P3", "./runs/p3"), 'prior_qualification')
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(os.environ.get("VSR_WORK_P3", "./runs/p3"), 'utrd/scripts'))
sys.path.insert(0, os.environ.get("VSR_WORK_P0", "./runs/p0"))

import model as UM  # noqa: E402

SRC = os.path.join(ROOT, "data/vlq_eval")
FT_CK = (os.path.join(os.environ.get("VSR_WORK_P3", "./runs/p3"), 'quality_metrics/fine_tune/runs/adv_lr3e5_d003_a001/step_000900.pth'))


def build(finetuned):
    net = UM.FrozenEDVR("cuda")
    if finetuned:
        ck = torch.load(FT_CK, map_location="cpu", weights_only=False)
        net.net.load_state_dict(ck["model"], strict=True)
        net.net.eval()
    return net


def aa_down(im, w4, h4):
    """Anti-aliased x4 downsample.

    cv2.INTER_CUBIC does NOT widen its kernel when shrinking, so it aliases and
    costs about 1.5 dB versus an anti-aliased resampler (measured on the REDS
    val set: 25.784 dB with PIL BICUBIC vs 24.253 dB with cv2.INTER_CUBIC).
    PIL's BICUBIC applies the prefilter when shrinking, so use that here.
    """
    from PIL import Image
    return np.asarray(Image.fromarray(im).resize((w4, h4), Image.BICUBIC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="edvr")
    ap.add_argument("--finetuned", default="false")
    args = ap.parse_args()
    net = build(args.finetuned.lower() in ("1", "true", "yes"))

    out_root = os.path.join(ROOT, "outputs/vlq", args.name)
    clips = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))
    t0 = time.time()
    done = 0
    for clip in clips:
        files = sorted(glob.glob(os.path.join(SRC, clip, "*.png")))
        od = os.path.join(out_root, clip)
        os.makedirs(od, exist_ok=True)
        # EDVR consumes five consecutive frames.  These clips are 10-frame
        # samples, so build every LR frame first and then hand EDVR the real
        # neighbours, replicating only at the sequence edges.  The previous
        # version repeated a single frame five times, which p0/tasks/edvr_neighbor
        # measured to cost 2.76 dB.
        lrs = []
        for p in files:
            im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            # EDVR's deformable pyramid requires the *input* to be a multiple of
            # 4, and the output is 4x that.  Round the LR size down to a multiple
            # of 4 instead of only to an even number (the old rule left sizes like
            # 82x60 that trip `assert h % 4 == 0`).
            w4 = max(8, (w // 4) // 4 * 4)
            h4 = max(8, (h // 4) // 4 * 4)
            lrs.append((aa_down(im, w4, h4), (w, h)))
        n = len(lrs)
        for i, p in enumerate(files):
            idx = [max(0, min(n - 1, i + d - 2)) for d in range(5)]
            stack = torch.stack([
                torch.from_numpy(lrs[k][0]).permute(2, 0, 1).float().div(255)
                for k in idx])
            with torch.no_grad():
                y, _ = net(stack[None].cuda())
            out = y[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            w, h = lrs[i][1]
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(od, os.path.basename(p)),
                        cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            done += 1
        if clip in ("000", "010", "020", "030", "040", "049"):
            print("%s %d frames %.1fs" % (clip, len(files), time.time() - t0), flush=True)
    print("%s done %d frames %.1fs" % (args.name, done, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
