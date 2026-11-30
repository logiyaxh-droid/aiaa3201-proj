<div align="center">

# When Do Generative Priors Help Video Super-Resolution?

### Degradation-Spectrum Benchmarks, Pixel-Space Fine-Tuning, and Same-Domain Output Interpolation

[![Course](https://img.shields.io/badge/AIAA3201-Computer%20Vision-1f6feb.svg)](#aiaa3201-project-1-coverage)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**English**](README.md) | [**中文**](README_zh.md)

[Key Findings](#key-findings) • [Main Results](#main-results) • [Repository Structure](#repository-structure) • [Documentation](#documentation-map) • [Quickstart](#quickstart--reproducibility) • [Demos](#demo-video-gallery) • [Citation](#citation)

</div>

---

## Abstract

Video Super-Resolution (VSR) benchmarks routinely evaluate single-axis distortion under synthetic bicubic downsampling, obscuring the trade-offs among **pixel fidelity (PSNR/SSIM)**, **perceptual quality (LPIPS/DISTS/FID)**, and **temporal consistency (formal tLP, Flow-warp LPIPS, $E_{\text{warp}}$)**—and failing to predict performance under real-world degradations.

We present a systematic, audited $\times 4$ VSR investigation combining **macro-level empirical diagnostics** with a **compact real-world restoration method**:
1. **Multi-Axis Benchmarks & Audits:** Unified 12-method evaluation across REDS-val, Vimeo-90K, and handheld Wild Video, resolving temporal metric rank inversions and refuting several common hypotheses (TecoGAN degradation mismatch, EDVR motion dependence, and attention-as-uncertainty).
2. **Degradation-Intensity Law Across 5 Datasets:** Evaluating external diffusion priors (OSEDiff, SUPIR, DOVE) across REDS bicubic, RealVSR (~2×), MVSR4x (true ×4), REDS-Real (2nd-order), and VideoLQ demonstrates that **effective degradation severity**—not dataset provenance—governs whether generative priors help.
3. **Pixel-Space Multi-Frame Fine-Tuning + Same-Domain Output Interpolation (6.29M Params):** After proving that SD 2.1's 8× lossy VAE imposes a `~11.5/255` round-trip error floor that blocks latent residual grafting (M2 Stage A), we bypass the VAE and fine-tune RealBasicVSR directly in pixel space (`3.37M` trainable params), followed by **zero-training same-domain output interpolation** between the baseline and fine-tuned weights. With **1/800th the parameters of DOVE 5B**, our pipeline outperforms 1.3B OSEDiff and 5B DOVE on REDS-Real and generalizes positively across **all evaluated metrics on unseen dual-camera MVSR4x** (`const_05`: PSNR `+0.190 dB`, LPIPS `−0.48%`, DISTS `−3.45%`).

> **Note on Repository Assets:** This repository contains source code, configurations, audited quantitative metrics, publication figures, and curated 2×2 comparison videos. Datasets and pretrained weights are excluded from git; see [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) for SHA256 manifests and download instructions.

<p align="center">
  <img src="results/figures/realworld_vsr/compare_textures_m2b_blendsqrt.png" alt="Real-world VSR visual comparison on REDS-Real" width="96%"/>
  <br/>
  <em>Visual comparison on REDS-Real (2nd-order real-world degradation): Ground Truth, clean-domain EDVR-L, RealBasicVSR, OSEDiff, and our 6.29M-parameter pixel-space fine-tuned models (<code>B1_uniform</code> and <code>blend_sqrt</code>).</em>
</p>

---

## Key Findings

1. **No Single Model Wins Every Axis on Clean Bicubic VSR (30 clips × 100 frames × 12 methods):**
   EDVR-L dominates PSNR (`30.904 dB`), SSIM (`0.8789`), LPIPS (`0.2039`), and FID (`6.31`), but trails EDSR (`0.0072`) and TecoGAN (`0.0106`) on formal reference-based tLP (`0.0123`). Crucially, **formal tLP and Flow-warp LPIPS rank methods in opposite directions** because excessive smoothing minimizes warp error while diverging from ground-truth motion dynamics ($d_{\text{SR}} \ll d_{\text{GT}}$). Both metrics must be reported side by side.
2. **Controlled Audits Refute Three Common Intuitions:**
   - *Degradation mismatch* does **not** explain TecoGAN's `5.06 dB` gap to EDVR (matching Gaussian $\sigma=1.5$ shifts TecoGAN by only `−0.26 dB`; training domain accounts for `0.55 dB`).
   - *Motion magnitude* amplifies optical-flow alignment gain ($\rho = +0.738, p < 0.001$), yet **EDVR's gain over EDSR is motion-invariant** ($\rho = -0.012, p = 0.951$).
   - *Internal attention weights* (`U3_attn`) do **not** proxy predictive uncertainty ($\rho = -0.038$), whereas model disagreement (`U2`, $\rho = +0.404$) and flip-TTA spread (`U1`, $\rho = 0.36\text{–}0.46$) calibrate reliably.
3. **Degradation-Intensity Law Across 5 Datasets:**
   On clean REDS bicubic and mild ~2× RealVSR, real-world diffusion priors degrade texture LPIPS by `+152%` to `+197%` and lose `1.3–2.8 dB` PSNR (clean-domain **FT-EDVR** is the optimal clean-domain solution: LPIPS `−31.2%` on 30/30 clips, tLP `−36.6%` on 29/30 clips). Under severe real-world degradation (**MVSR4x true ×4** and **REDS-Real**), clean-domain EDVR drops **below bicubic** (`20.916` vs `21.004 dB`), while generative priors lead on perceptual axes (`LPIPS −34.4%`).
4. **8× VAE Round-Trip Bottleneck Explains Why Latent Diffusion Grafting Fails:**
   Zero-shot chaining `RealBasicVSR → OSEDiff` inflates temporal warping error $E_{\text{warp}}$ by **4.4× relative to GT**. Training a zero-initialized SD 2.1 latent residual LoRA + uncertainty gate (**M2 Stage A**, 5 pilot arms) yields **No-Go** even after auditing and fixing 7 implementation defects: SD 2.1's 8× lossy VAE round-trip error (`~11.5/255`) matches RealBasicVSR's residual error floor and induces 8×8 cyan block artifacts via `neg_raw` channel bias.
5. **Two-Stage Compact Pixel-Space Solution Outperforms 5B Diffusion Priors with 6.29M Parameters:**
   - **Stage 1 — Pixel-Space Multi-Frame Fine-Tuning (`B1_uniform`):** Freezing `image_cleaning` and `spynet` and fine-tuning RealBasicVSR's propagation/upsampling branch (`3.37M` trainable) with `Charbonnier + DISTS + SN-UNet RaGAN + Occlusion-Aware L_temp` achieves the strongest single-model perceptual quality on REDS-Real (**LPIPS `0.4573`**, **DISTS `0.1659`**), beating 1.3B OSEDiff (`E_warp −36.3%`, `PSNR +0.77 dB`) and 800× larger DOVE 5B (`LPIPS 0.5149`), while recovering **`+11.21` MUSIQ** on VideoLQ.
   - **Stage 2 — Zero-Training Same-Domain Output Interpolation ($Y = (1 - W)\odot Y_{\text{RBV}} + W\odot Y_{\text{B1}}$):** Exploiting exact architectural and phase alignment traces a continuous Pareto frontier at zero training cost. Simple uniform interpolation (**`const_05`**, $\alpha = 0.5$) simultaneously beats RealBasicVSR on **all 4 primary metrics in-domain on REDS-Real** (`PSNR +0.134 dB`, `LPIPS −6.0%`, `DISTS −17.1%`, `E_warp 5.621 < GT 5.757`) **and all 3 metrics cross-domain on unseen dual-camera MVSR4x** (`PSNR +0.190 dB`, `LPIPS −0.48%`, `DISTS −3.45%`).
6. **Honest Ablation on Direction C Uncertainty Weighting:**
   Controlled ablations decouple **blending strength** from **spatial uncertainty routing**: training-time $U_1$ weighting (`B2_uncertain`) underperforms strictly mean-aligned `B1_uniform`, and inference-time spatial blending (`blend_sqrt`, $W=\sqrt{U_1}$) achieves a zero-free-parameter 4-metric win over RBV and wins `27/30` clips on DISTS vs mean-matched `const_sqrt`, but is outperformed by uniform interpolation (`const_05`/`const_a600`) on PSNR, LPIPS, and cross-domain MVSR4x. **Same-domain output interpolation—not spatial uncertainty routing—is the primary driver of the Pareto win.**

---

## Main Results

### 1. Clean Bicubic Benchmark — REDS Official Validation (30 clips × 100 frames)

Unified evaluation under `evalkit/` (`cutfr=0`, 99 adjacent pairs/clip for tLP, all 3,000 frames for FID). Full breakdown in [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md).

| Method | Category | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Flow-warp LPIPS ↓ | Formal tLP ↓ | FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Bicubic | Interpolation | 26.403 | 0.7384 | 0.4835 | 0.0519 | 0.0270 | 41.41 |
| Lanczos | Interpolation | 26.546 | 0.7441 | 0.4861 | 0.0507 | 0.0281 | 36.33 |
| Bicubic + USM | Sharpening | 26.642 | 0.7517 | 0.4398 | 0.0642 | 0.0159 | 35.62 |
| EDSR ×4 (DIV2K) | Single-frame CNN | 28.284 | 0.8067 | 0.3087 | 0.0811 | **0.0072** | 16.56 |
| 3-Frame Avg (unaligned) | Naive Multi-frame | 23.203 | 0.6374 | 0.5595 | 0.1017 | 0.0895 | 65.26 |
| 5-Frame Avg (unaligned) | Naive Multi-frame | 21.852 | 0.5903 | 0.6052 | 0.0893 | 0.1351 | 97.15 |
| 5-Frame Avg + USM | Naive + Sharpen | 21.960 | 0.5983 | 0.5590 | 0.1006 | 0.1274 | 92.15 |
| 3-Frame Flow-Aligned | Optical-Flow Fusion | 26.132 | 0.7286 | 0.4993 | 0.0281 | 0.0387 | 46.12 |
| 5-Frame Flow-Aligned | Optical-Flow Fusion | 25.834 | 0.7195 | 0.5096 | **0.0236** | 0.0437 | 48.67 |
| 5-Frame Flow-Aligned + USM | Flow + Sharpen | 26.164 | 0.7364 | 0.4692 | 0.0276 | 0.0349 | 43.62 |
| **EDVR-L ×4 (REDS)** | **Deformable VSR** | **30.904** | **0.8789** | 0.2039 | 0.0647 | 0.0123 | **6.31** |
| TecoGAN ×4 | Recurrent GAN VSR | 25.843 | 0.7187 | 0.3337 | 0.0800 | 0.0106 | 40.65 |
| **FT-EDVR (DISTS+RaGAN)** | **Clean-Domain FT (Ours)** | 30.523 | — | **0.1402** | — | 0.0077 | — |

<p align="center">
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_tlp.png" alt="PSNR vs tLP trade-off" width="48%"/>
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_fid.png" alt="PSNR vs FID trade-off" width="48%"/>
</p>

### 2. Real-World VSR Main Results — REDS-Real Continuous 9-Frame Subset (30 clips × 270 frames)

Evaluated on 2nd-order real-world degradation (blur → resize → noise → JPEG → video compression, two passes) with paired GT. $E_{\text{warp}}$ is occlusion-aware flow reprojection error on `[0, 255]` luminance (GT self-warping = `5.757`). Full ablations in [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md).

| Method | Params | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | Beats RBV (All 4) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Bicubic ×4 | — | **21.004** | 0.5019 | 0.7271 | 0.3463 | 0.0744 | **4.994** | — |
| EDVR-L (clean) | 20.7M | 20.916 | 0.4902 | 0.6351 | 0.3577 | 0.0630 | 5.528 | No |
| FT-EDVR (clean) | 20.7M | 20.862 | 0.4840 | 0.6163 | 0.3525 | 0.0631 | 5.738 | No |
| RealBasicVSR (baseline) | 6.29M | 20.822 | 0.4989 | 0.4881 | 0.2282 | 0.0443 | 6.346 | Baseline |
| DOVE (CogVideoX) | ~5B | 20.856 | **0.5023** | 0.5149 | 0.2392 | 0.0526 | 5.866 | No |
| OSEDiff (SD 2.1) | ~1.3B | 19.812 | 0.4454 | 0.4771 | 0.2235 | 0.0479 | 10.251 | No |
| RealBasicVSR → OSEDiff (zero-shot) | ~1.3B | 19.583 | 0.4747 | 0.5057 | 0.2227 | **0.0392** | 8.352 | No |
| **`B1_uniform` (Ours, Stage 1 FT)** | **6.29M** | 20.583 | 0.4489 | 0.4573 | **0.1659** | 0.0564 | 6.535 | No (PSNR / $E_{\text{warp}}$) |
| `B2_uncertain` (train-time $U_1$ ablation) | 6.29M | 20.546 | 0.4479 | 0.4614 | 0.1660 | 0.0558 | 6.596 | No |
| **`const_05` (Ours, Stage 2 $\alpha=0.5$)** | **6.29M** | **20.956** | 0.4913 | 0.4590 | 0.1893 | 0.0588 | **5.621** | **Yes (Recommended Pareto)** |
| **`const_a600` (Ours, Stage 2 $\alpha=0.6$)** | **6.29M** | 20.912 | 0.4845 | **0.4562** | 0.1805 | 0.0595 | 5.685 | **Yes (Perceptual Pareto)** |
| **`blend_sqrt` (Ours, Stage 2 $W=\sqrt{U_1}$)** | **6.29M** | 20.835 | 0.4897 | 0.4644 | 0.1806 | 0.0567 | 5.663 | **Yes (Zero-Free-Param)** |
| *`const_sqrt` (mean-matched control)* | *6.29M* | *20.943* | *0.4903* | *0.4594* | *0.1879* | *0.0586* | *5.641* | *Yes* |

*(All 4 primary axes = PSNR, LPIPS, DISTS, and occlusion-aware $E_{\text{warp}}$; bold in the lower half highlights the best operating point among our compact 6.29M variants.)*

### 3. Degradation-Spectrum Law & Cross-Domain Generalization

| Dataset | Effective Degradation | Best Fidelity (PSNR ↑) | Best Perceptual (LPIPS ↓ / MUSIQ ↑) | Key Takeaway |
|---|---|---|---|---|
| **REDS-val** (30 clips) | Clean ×4 bicubic | EDVR (`30.904`) | **FT-EDVR (`0.1402`)** | Diffusion priors fail (`+152–197%` worse texture LPIPS) |
| **RealVSR** (50 clips) | Real ~2× (adapted to ×4) | EDVR (`23.036`) | **FT-EDVR (`0.1979`)** | Mild degradation favors regression; DOVE (`0.2215`) approaches EDVR |
| **MVSR4x** (15 clips, unseen real dual-cam) | True ×4 optical | **`const_05` (`22.263`)** vs RBV (`22.074`) | **`const_05` (`0.3929`)** vs RBV (`0.3948`) / DOVE (`0.3670`) | Standalone `B1` generalizes on PSNR (`+0.096`) but oversharpens LPIPS (`+10.7%`); Stage 2 **`const_05` improves all 3 metrics simultaneously** (`PSNR +0.190 dB`, `LPIPS −0.48%`, `DISTS −3.45%`) |
| **REDS-Real** (30 clips) | 2nd-order real degradation | Bicubic (`21.004`) / **`const_05` (`20.956`)** | **`const_a600` (`0.4562`)** / **`B1` (`0.4573`)** | Clean EDVR drops below bicubic; 6.29M pixel FT + interpolation beats 5B diffusion |
| **VideoLQ** (50 clips, no GT) | Wild internet videos | *(No GT)* | MUSIQ: OSEDiff (`66.85`), **`B1` (`59.35`) vs RBV (`48.13`)** | Pixel-space FT recovers `+11.21` MUSIQ over baseline RBV while reducing HR $E_{\text{warp}}$ by `3.2%` |

---

## AIAA3201 Project 1 Coverage

| Course Requirement (`Project1_VideoSuperResolution.pdf`) | Delivered Scope & Location |
|---|---|
| **Part 1 — Hand-Crafted Baselines (§5.1)** | Bicubic, Lanczos, EDSR ×4, 3/5-frame avg (+ USM), plus optical-flow alignment (+ FB occlusion mask) & speed/VRAM profiling → `experiments/01_baselines/`, [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) |
| **Part 2 — SOTA Reproduction (§5.2)** | EDVR-L (PCD + TSA, REDS & Vimeo architectures, neighbor ablation) + Official TF1 TecoGAN (`--shift 0.375` grid fix, degradation-mismatch refutation) → `experiments/02_sota_benchmarks/` |
| **Part 3 — Exploration / Direction C (§5.3)** | Uncertainty calibration (`U1–U4`), clean-domain `FT-EDVR` (`−31.2%` LPIPS), 5-dataset degradation spectrum, 8× VAE bottleneck proof, and 6.29M pixel-space FT + same-domain output interpolation → `models/`, `experiments/04_*`–`06_*`, [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) |
| **Datasets (§6.1)** | Mandatory Wild Video (`demos/wild_source/`, 20 clips) + REDS-val (30×100) + Vimeo-90K (7,824) + **3 additional real datasets** (RealVSR, MVSR4x, VideoLQ) + REDS-Real → [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) |
| **Metrics & Processed Videos (§6.2)** | PSNR, SSIM, LPIPS, DISTS, FID (3,000 frames), formal tLP, Flow-warp LPIPS, $E_{\text{warp}}$, NIQE, MUSIQ, DOVER + 28 curated 1080p/24fps 2×2 demo videos → `evalkit/`, `demos/` |

---

## Repository Structure

```text
aiaa3201-proj/
├── README.md                          # English paper-grade overview (this file)
├── README_zh.md                       # Chinese paper-grade overview
├── LICENSE                            # MIT License + third-party notices
├── pyproject.toml                     # Installable package (`evalkit`, `models`)
├── requirements.txt                   # Core & optional dependency list
├── configs/                           # Evaluation & training YAML/JSON specs
│   ├── eval_reds_val.yaml
│   ├── realworld_rbvsr_ft.yaml
│   ├── edvr_perceptual_ft.json
│   └── iqa_protocol.json
├── evalkit/                           # Unified audited evaluation toolkit (PSNR/SSIM/LPIPS/tLP/Flow-warp)
├── models/                            # Standalone RealBasicVSR, UA-RealBasicVSR, occlusion-aware warp
├── experiments/                       # Reproducible experiment suites by research stage
│   ├── 01_baselines/                  # Part 1: Hand-crafted interpolation, EDSR, flow calibration
│   ├── 02_sota_benchmarks/            # Part 2 + P0: 12-method REDS-val, Vimeo-90K, diagnostics
│   ├── 03_wild_video/                 # Handheld real-world video benchmark (5 sources × 20 clips)
│   ├── 04_uncertainty_and_ft/         # U1–U4 uncertainty calibration, TTA, IQA suite, EDVR FT
│   ├── 05_generative_priors/          # Cross-domain OSEDiff / SUPIR / DOVE / RBVSR qualification
│   ├── 06_realworld_pixel_ft/         # Final M2-B pixel-space FT, output interpolation, cross-domain eval
│   └── demo_generation/               # 1080p / 24 fps 2×2 comparison video builders
├── results/                           # All audited JSON metrics, summary tables, self-checks & figures
│   ├── figures/                       # Curated figures grouped by study
│   ├── 01_baselines/ ... 06_realworld_pixel_ft/
├── demos/                             # Deliverable 2×2 comparison videos (1920×1080, 24 fps H.264)
│   ├── reds_sota/                     # 6 REDS clips (normal + 2× loupe inset)
│   ├── wild/                          # 5 handheld Wild clips (normal + inset)
│   ├── wild_source/                   # 5 original un-transcoded mobile source recordings
│   └── realworld_vsr/                 # 3 REDS-Real clips (EDVR / RBV / OSEDiff / Ours)
├── docs/                              # Consolidated academic documentation suite
└── archive/                           # Terminated explorations preserved for provenance (U-TRD, StableSR, Stage A)
```

---

## Documentation Map

| Document | Scope |
|---|---|
| [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) | Formal definitions of PSNR, SSIM, LPIPS, DISTS, formal tLP vs Flow-warp LPIPS, occlusion-aware $E_{\text{warp}}$, FID, NIQE/MUSIQ/DOVER; metric audits and known pitfalls. |
| [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) | Full 12-method REDS-val benchmark, Vimeo-90K cross-weight study, motion stratification, alignment diagnostics (FB consistency mask), degradation-mismatch refutation, EDVR neighbor ablation, and speed/VRAM profiling. |
| [`docs/WILD_VIDEO_STUDY.md`](docs/WILD_VIDEO_STUDY.md) | Handheld Wild Video benchmark (5 sources × 20 clips × 12 methods), inverted-U multi-frame gain, and synthesis protocol caveats. |
| [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) | Complete Direction C & real-world method narrative: uncertainty calibration (`U1–U4`), clean-domain EDVR perceptual FT, 5-dataset degradation spectrum, `UA-RealBasicVSR` pixel-space FT, zero-training same-domain output interpolation, spatial-vs-constant ablation, and cross-domain generalization. |
| [`docs/NEGATIVE_RESULTS_AND_ABLATIONS.md`](docs/NEGATIVE_RESULTS_AND_ABLATIONS.md) | Dedicated record of all controlled negative/No-Go results (`U3` attention, bicubic routing, U-TRD, StableSR fusion, M2 Stage A 8× VAE bottleneck & cyan bias, training-time $U_1$ weighting, spatial vs constant blend attribution). |
| [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) | Dataset specifications, SHA256 checkpoint manifest, REDS split-overlap audit, environment installation, and end-to-end reproduction commands. |
| [`archive/README.md`](archive/README.md) | Index of archived superseded explorations (`utrd/`, `stablesr_fusion/`, `m2_stageA_latent_lora/`). |

---

## Quickstart & Reproducibility

### 1. Environment Installation

```bash
git clone https://github.com/logiyaxh-droid/aiaa3201-proj.git
cd aiaa3201-proj
pip install -e .
# Optional: perceptual IQA (DISTS, MUSIQ, NIQE) and diffusion priors
pip install -e ".[iqa,priors]"
```

### 2. Configure Data & Checkpoint Paths

All core modules resolve paths from environment variables (no hardcoded user directories):

```bash
export VSR_DATA_ROOT=/path/to/project1_video_sr
export VSR_CKPT_ROOT=/path/to/checkpoints
export RBVSR_CKPT=$VSR_CKPT_ROOT/RealBasicVSR_x4.pth
export RBVSR_DATA=/path/to/reds_real_c9
export TORCH_HOME=~/.cache/torch
```

### 3. Run Unified Benchmarks & Real-World Fine-Tuning

```bash
# Unified 12-method REDS-val evaluation (resumable; smoke-test with --clips 000)
python experiments/02_sota_benchmarks/full_eval.py --out outputs/full --clips 000 --methods bicubic --verify-clip 000
python experiments/02_sota_benchmarks/fid_full.py outputs/full
python experiments/02_sota_benchmarks/aggregate_full.py outputs/full

# Stage 1: Real-world pixel-space multi-frame fine-tuning (B1_uniform: 1,500 steps, ~5.8 GB VRAM)
python experiments/06_realworld_pixel_ft/selfcheck_rbv.py
python experiments/06_realworld_pixel_ft/train_rbv_ft.py --name B1_uniform --uniform

# Stage 2: Whole-clip inference & same-domain output interpolation (const_05 / const_a600 / blend_sqrt)
python experiments/06_realworld_pixel_ft/eval_rbv_ft.py --run runs/realworld_pixel_ft/B1_uniform/last.pth --name full_b1
python experiments/06_realworld_pixel_ft/blend_sweep.py
```

Full step-by-step reproduction commands for every table and figure are provided in [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md).

---

## Demo Video Gallery

All deliverable comparison videos share a unified specification: **1920×1080 / 24 fps / H.264 `yuv420p` / CRF 18 / `+faststart`**, provided in both full-frame and **2× magnified loupe inset** (`_inset`) variants.

| Suite | Layout (2×2) | Clips Included | Location |
|---|---|---|---|
| **Real-World VSR (Final)** | EDVR \| RealBasicVSR / OSEDiff \| Ours (`blend_sqrt`) | `000` (brick wall), `005` (scaffolding), `016` (foliage) — 100 frames | [`demos/realworld_vsr/`](demos/realworld_vsr/) |
| **REDS Clean SOTA** | GT \| Bicubic / EDVR-L \| TecoGAN | `002`, `011`, `013`, `015`, `016`, `018` + [`picks_sheet.png`](demos/reds_sota/picks_sheet.png) | [`demos/reds_sota/`](demos/reds_sota/) |
| **Wild Video (Handheld)** | GT \| Bicubic / EDVR-L \| TecoGAN | `A02`, `B01`, `C03`, `D00`, `E00` (+ raw sources in [`demos/wild_source/`](demos/wild_source/)) | [`demos/wild/`](demos/wild/) |

---

## Citation

If you find this benchmark, audited evaluation toolkit, or empirical findings useful in your research or coursework, please cite:

```bibtex
@misc{aiaa3201_vsr_2026,
  title  = {When Do Generative Priors Help Video Super-Resolution? Degradation-Spectrum Benchmarks, Pixel-Space Fine-Tuning, and Same-Domain Output Interpolation},
  author = {AIAA3201 Project Contributors},
  year   = {2026},
  howpublished = {\url{https://github.com/logiyaxh-droid/aiaa3201-proj}}
}
```

## Acknowledgments

We gratefully acknowledge the authors of the upstream architectures, toolkits, and datasets used in our evaluations:
[BasicSR](https://github.com/XPixelGroup/BasicSR) (EDSR, EDVR, BasicVSR++), [TecoGAN](https://github.com/thunil/TecoGAN), [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR), OSEDiff, SUPIR, DOVE, REDS (Nah et al., CVPRW 2019), Vimeo-90K (Xue et al., IJCV 2019), RealVSR (Yang et al., ICCV 2021), MVSR4x (CVPRW 2023), and VideoLQ (Chan et al., CVPR 2022).

## License

This project is released under the [MIT License](LICENSE). Third-party weights and datasets remain subject to their original licenses.
