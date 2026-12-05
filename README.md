<div align="center">

# Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution

### Separating Propagation and Upsampling Across CNN and Transformer Backbones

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
3. **Pixel-Space Multi-Frame Fine-Tuning + Zero-Training Interpolation (6.29M Params):** After proving that SD 2.1's 8× lossy VAE imposes a `~11.5/255` round-trip error floor that blocks latent residual grafting (M2 Stage A), we bypass the VAE and fine-tune RealBasicVSR directly in pixel space (`3.37M` trainable params), followed by **zero-training output-space and decoupled weight-space interpolation** between the baseline and fine-tuned weights. With **1/800th the parameters of DOVE 5B**, our 2-pass uniform output blend (`const_05`, $\alpha=0.5$) improves independent LPIPS (`−6.0%`), PSNR (`+0.134 dB`), $E_{\text{warp}}$ (`5.621 < GT 5.757`), and in-loss DISTS (`−17.1%`) on REDS-Real and generalizes positively across **all evaluated metrics on unseen dual-camera MVSR4x** (`PSNR +0.190 dB`, `LPIPS −0.48%`, `DISTS −3.45%`).
4. **Cross-Architecture Decoupled Weight-Space Interpolation (Zero Inference Overhead):** Sweeping full $5\times 5$ $(\alpha_{\text{prop}}, \alpha_{\text{head}})$ grids on **both** bidirectional CNN **RealBasicVSR** (`6.29M`) and unidirectional Channel-Attention Transformer **RealViformer** (`5.82M`, ECCV 2024) exposes an identical functional decoupling: temporal propagation drives perceptual sharpness (`LPIPS −6.8% to −9.9%`) at the expense of PSNR (`−0.50 dB`) and temporal jitter, whereas the spatial upsampling head (`0.32–0.34M`) restores fidelity and temporal coherence. Winning single-pass configurations strongly concentrate in the head-heavy decoupled region ($\alpha_{\text{head}} > \alpha_{\text{prop}}$): under $E_{\text{warp}}$, uniform diagonal mixing scores **0/5** on both backbones; under formal tLP on RealViformer, **7/8** winning cells assign higher head weight (with the lone diagonal cell `(0.25, 0.25)` cutting tLP by only `1.0%` vs `10.2%` for decoupled `(0.3, 1.0)`). At zero extra passes, **decoupled WSI** ($\alpha_{\text{prop}} \in [0.3, 0.5], \alpha_{\text{head}} = 1.0$) delivers multi-axis wins on both RealBasicVSR (`19.1 FPS` @ 720p RTX 5070) and RealViformer (`44.6 FPS` @ 720p RTX 4090; `+0.052 dB` PSNR, `−4.4%` LPIPS, `−25.8%` DISTS, `−10.2%` tLP, all $p \le 0.016$; LPIPS `0.4099` at `(0.5, 1.0)`), surpassing 5B DOVE and 1.3B OSEDiff and beating 2-pass blending on blind **VideoLQ** ($p < 10^{-7}$ on both backbones), while 2-pass output averaging remains more reliable under OOD real capture shift (unseen **MVSR4x**).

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
   Controlled ablations decouple **blending strength** from **spatial uncertainty routing**: training-time $U_1$ weighting (`B2_uncertain`) underperforms strictly mean-aligned `B1_uniform`, and inference-time spatial blending (`blend_sqrt`, $W=\sqrt{U_1}$) achieves a zero-free-parameter 4-metric win over RBV and wins `27/30` clips on DISTS vs mean-matched `const_sqrt`, but is outperformed by uniform interpolation (`const_05`/`const_a600`) on PSNR, LPIPS, and cross-domain MVSR4x. **Same-domain interpolation—not spatial uncertainty routing—is the primary driver of the Pareto win.**
7. **Functional Decoupling Unlocks Single-Pass Weight-Space Interpolation (2.00× Faster):**
   Because RealBasicVSR is BatchNorm-free and Stage-1 weight displacement is small (`2.33%` relative $\ell_2$, exact `0.0` drift on frozen cleaning/SPyNet), merging weights linearly in a single checkpoint ($\theta(\alpha_{\text{prop}}, \alpha_{\text{head}}) = \theta_{\text{RBV}} + \alpha_{\text{prop}}\Delta\theta_{\text{prop}} + \alpha_{\text{head}}\Delta\theta_{\text{head}}$) eliminates the $2\times$ pass overhead. Keeping the fine-tuned upsampling head (`0.34M`, fidelity/stability) at $\alpha_{\text{head}}=1.0$ while dialing propagation (`3.04M`, texture synthesis) to $\alpha_{\text{prop}} \in [0.3, 0.6]$ yields a **single-pass 4-axis Pareto win** at `19.1 FPS` (720p, RTX 5070, `1.29 GB` VRAM) and strictly beats 2-pass output blending on blind VideoLQ, while 2-pass output averaging remains preferable when mild-blur LPIPS damping (MVSR4x) is prioritized.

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

*(Note: `FT-EDVR` was evaluated under the clean-domain perceptual FT suite tracking PSNR, independent LPIPS, in-loss DISTS `0.0433` vs EDVR `0.0870` across 30/30 clips, and formal tLP; `—` denotes metrics outside that suite.)*

<p align="center">
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_tlp.png" alt="PSNR vs tLP trade-off" width="48%"/>
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_fid.png" alt="PSNR vs FID trade-off" width="48%"/>
</p>

### 2. Unified Single-Build Real-World VSR Main Results — REDS-Real (30 clips × 9 frames)

All real-world models evaluated head-to-head on the **exact same 270 frames** (`reds_real_c9`, 2nd-order real-world degradation; GT self-warping $E_{\text{warp}} = 5.757$) under identical `evalkit` scoring. Latency measured at 720p on RTX 5070 (ours/RBV) and $^\dagger$RTX 4090 (DOVE/OSEDiff). Full paired Wilcoxon tests & ablations in [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md).

| Method | Params | Latency (FPS) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS\* ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 4-Axis Win |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| *Bicubic ×4 (analytic ref.)* | *—* | *—* | *21.461* | *0.5120* | *0.7186* | *0.3376* | *0.0622* | *4.781* | *—* |
| RealBasicVSR `(0, 0)` (baseline) | 6.29M | 52.5 ms/f (19.1) | 21.305 | 0.5111 | 0.4674 | 0.2167 | 0.0338 | 6.056 | Baseline |
| DOVE (CogVideoX-5B) | ~5B | 978$^\dagger$ ms/f (1.02) | 21.328 | **0.5155** | 0.4977 | 0.2321 | 0.0423 | 5.688 | No |
| OSEDiff (SD 2.1) | ~1.3B | 439$^\dagger$ ms/f (2.28) | 20.036 | 0.4409 | 0.4587 | 0.2074 | 0.0472 | 10.782 | No |
| RealBasicVSR → OSEDiff (chain) | ~1.3B | 491$^\dagger$ ms/f (2.04) | 19.915 | 0.4814 | 0.4814 | 0.2082 | **0.0329** | 8.289 | No |
| Stage-1 `B1_uniform` `(1, 1)` | 6.29M | 52.5 ms/f (19.1) | 21.109 | 0.4670 | 0.4359 | **0.1573** | 0.0461 | 6.074 | No |
| **Output blend ($\alpha=0.5$, 2-pass)** | **6.29M** | 104.9 ms/f (9.5) | **21.473** | 0.5066 | 0.4394 | 0.1801 | 0.0456 | **5.248** | **Yes (30/30, $p<10^{-8}$)** |
| Spatial `blend_sqrt` (3-pass) | 6.29M | 157.7 ms/f (6.3) | 21.357 | 0.5057 | 0.4442 | 0.1720 | 0.0442 | 5.268 | Yes |
| Uniform WSI `(0.5, 0.5)` (1-pass) | 6.29M | 52.5 ms/f (19.1) | 21.252 | 0.4918 | **0.4252** | 0.1793 | 0.0394 | 6.002 | No |
| Prop only `(1.0, 0.0)` (1-pass) | 6.29M | 52.5 ms/f (19.1) | 20.797 | 0.4573 | 0.4209 | 0.1695 | 0.0471 | 6.636 | No |
| Head only `(0.0, 1.0)` (1-pass) | 6.29M | 52.5 ms/f (19.1) | 21.505 | 0.5159 | 0.4794 | 0.2105 | 0.0351 | 5.612 | No |
| **RBV Decoupled WSI `(0.3, 1.0)` (1-pass)** | **6.29M** | **52.5 ms/f (19.1)** | 21.431 | 0.5038 | 0.4477 | 0.1838 | 0.0355 | 5.723 (<GT) | **Yes (1-pass)** |
| **RBV Decoupled WSI `(0.5, 1.0)` (1-pass)** | **6.29M** | **52.5 ms/f (19.1)** | 21.359 | 0.4937 | 0.4354 | 0.1710 | 0.0387 | 5.812 | **Yes (1-pass)** |
| RealViformer `(0, 0)` (Uni-Trans. base) | 5.82M | 22.4$^\dagger$ ms/f (44.6) | 21.391 | 0.5089 | 0.4365 | 0.2271 | 0.0405 | 5.279 | Base (Arch 2) |
| RVF Output blend ($\alpha=0.5$, 2-pass) | 5.82M | 44.9$^\dagger$ ms/f (22.3) | **21.512** | 0.5097 | 0.4280 | 0.1829 | 0.0516 | **4.666** | $E_{\text{warp}}$ only |
| RVF Uniform WSI `(0.5, 0.5)` (1-pass) | 5.82M | 22.4$^\dagger$ ms/f (44.6) | 21.406 | 0.5005 | **0.4049** | 0.1656 | 0.0422 | 5.283 | No |
| **RVF Decoupled WSI `(0.3, 1.0)` (1-pass)** | **5.82M** | **22.4$^\dagger$ ms/f (44.6)** | 21.444 | 0.5000 | 0.4174 | 0.1685 | 0.0364 | 5.456 | **Yes (1-pass, tLP)** |
| **RVF Decoupled WSI `(0.5, 1.0)` (1-pass)** | **5.82M** | **22.4$^\dagger$ ms/f (44.6)** | 21.404 | 0.4958 | 0.4099 | **0.1540** | 0.0390 | 5.411 | **Yes (1-pass, tLP)** |

*(Analytic Bicubic is italicized as a blurry low-pass reference. Across **both** architectures, winning 1-pass mixtures strongly favor higher upsampling-head weight ($\alpha_{\text{head}} > \alpha_{\text{prop}}$): under $E_{\text{warp}}$, uniform diagonal WSI achieves `0/5` on both backbones; under formal tLP on RealViformer, `7/8` winning cells are off-diagonal (with diagonal `(0.25, 0.25)` improving tLP by only `1.0%` vs `10.2%` for `(0.3, 1.0)`). On RealBasicVSR, `(0.5, 1.0)` beats 5B DOVE by `−12.5%` LPIPS at `18.7×` FPS; on RealViformer, `(0.3, 1.0)` significantly beats base across all 4 PSNR/LPIPS/DISTS/tLP axes ($p \le 0.016$) and `(0.5, 1.0)` reaches LPIPS `0.4099` at `43.7×` DOVE's FPS. \*DISTS is in Stage-1 loss; AlexNet LPIPS is fully independent.)*

### 3. Cross-Architecture 5×5 Decoupling Grid, 5,000-Step Horizon Optimum, and 100-Frame Stability

- **Cross-Architecture 5×5 Functional Decoupling Grid (`wsi_2d_heatmap.png`):** On both bidirectional CNN RealBasicVSR (`6.29M`) and unidirectional Transformer RealViformer (`5.82M`), winning 1-pass mixtures concentrate strongly in the $\alpha_{\text{head}} > \alpha_{\text{prop}}$ upper-right triangle (under $E_{\text{warp}}$, `0/5` diagonal on both with `5/5` off-diag on RBV and `3/3` off-diag on RVF; under tLP on RVF, `7/8` off-diag with only marginal `−1.0%` tLP at diagonal `(0.25, 0.25)`). On blind **VideoLQ** (50 clips), 1-pass `Decoupled WSI (0.5, 1.0)` beats 2-pass `Out(0.5)` on both backbones (`+2.05` MUSIQ $p=5.0\times 10^{-8}$ on RBV; `+1.91` MUSIQ $p=6.3\times 10^{-9}$ on RVF); on unseen dual-camera **MVSR4x**, 2-pass `Out(0.5)` remains more reliable across both backbones (`LPIPS 0.3639` vs `0.3869` on RVF).
- **5,000-Step Training Horizon Ablation (`horizon_ablation.png`):** Extending synthetic GAN fine-tuning past 1,500 steps (`rel_l2`: `1.72%` @ 500 → `3.11%` @ 1,500 → `4.05%` @ 3,000 → `4.45%` @ 5,000) monotonically erodes 1-pass WSI PSNR (`21.418 → 21.305 dB`), rebounds REDS LPIPS (`0.4324 → 0.4504`), and flips unseen MVSR4x `Out(0.5)` LPIPS from positive (`0.3828`, `−3.1%`) to worse than RBV (`0.4026`). **Short-horizon fine-tuning (500–1,500 steps) is a proven structural optimum.**
- **100-Frame Handheld Long-Horizon Stability (`long100_stability.png`):** Over 5 unseen smartphone recordings × 100 contiguous frames (`500` frames), 1-pass `Decoupled WSI (0.3, 1.0)` beats 2-pass `Out(0.5)` on PSNR (`21.470` vs `21.461`), LPIPS (`0.4184` vs `0.4237`), and DISTS (`0.2102` vs `0.2176`) with zero cumulative drift over 100 frames.

<p align="center">
  <img src="results/figures/realworld_vsr/wsi_2d_heatmap.png" alt="5x5 Functional Decoupling Heatmap" width="96%"/>
  <br/>
  <em>Full 5×5 functional decoupling grid ($\alpha_{\text{prop}} \times \alpha_{\text{head}}$, 1-pass WSI on REDS-Real). Green boxes mark 1-pass 4-axis wins over RBV—all strictly off-diagonal ($\alpha_{\text{head}} > \alpha_{\text{prop}}$).</em>
</p>

<p align="center">
  <img src="results/figures/realworld_vsr/horizon_ablation.png" alt="5000-step Training Horizon Ablation" width="96%"/>
  <br/>
  <em>Controlled 5,000-step training horizon ablation confirming 500–1,500 steps ($\|\Delta\theta\|/\|\theta_0\| \lesssim 3\%$) as the joint optimum for 1-pass decoupled WSI and unseen MVSR4x transfer.</em>
</p>

<p align="center">
  <img src="results/figures/realworld_vsr/compare_wsi_vs_output.png" alt="1-Pass WSI vs 2-Pass Output Blending visual comparison" width="96%"/>
  <br/>
  <em>1-pass Weight-Space Interpolation vs. 2-pass Output Blending ($\alpha=0.5$) on REDS-Real clips <code>000</code>, <code>011</code>, and <code>015</code>.</em>
</p>

### 4. Degradation-Spectrum Law & Cross-Domain Generalization

| Dataset | Effective Degradation | Best Fidelity (PSNR ↑) | Best Perceptual (LPIPS ↓ / MUSIQ ↑) | Key Takeaway |
|---|---|---|---|---|
| **REDS-val** (30 clips) | Clean ×4 bicubic | EDVR (`30.904`) | **FT-EDVR (`0.1402`)** | Diffusion priors fail (`+152–197%` worse texture LPIPS) |
| **RealVSR** (50 clips) | Real ~2× (adapted to ×4) | EDVR (`23.036`) | **FT-EDVR (`0.1979`)** | Mild degradation favors regression; DOVE (`0.2215`) approaches EDVR |
| **MVSR4x** (15 clips, unseen real dual-cam) | True ×4 optical | **`WSI(0.4,1.0)` (`22.276`)** / **`const_05` (`22.263`)** vs RBV (`22.074`) | **`const_05` (`0.3929`)** vs RBV (`0.3948`) / DOVE (`0.3670`) | 1-pass `WSI(0.4,1.0)` peaks PSNR (`+0.203 dB`) & improves DISTS/$E_{\text{warp}}$; 2-pass **`const_05` improves all 3 metrics simultaneously** (`PSNR +0.190 dB`, `LPIPS −0.48%`, `DISTS −3.45%`) |
| **REDS-Real** (30 clips) | 2nd-order real degradation | *Bicubic (`21.004`)* / **`const_05` (`20.956`)** | **`const_a600` (`0.4562`)** / **`WSI(0.5,1.0)` (`−6.8%` vs RBV)** | Clean EDVR drops below bicubic; 6.29M pixel FT + interpolation beats 5B diffusion, with 1-pass decoupled WSI achieving 4-axis win at `2.00×` speed |
| **VideoLQ** (50 clips, no GT) | Wild internet videos | *(No GT)* | MUSIQ: OSEDiff (`66.85`), **`B1` (`59.35`)**, **`WSI(0.5,1.0)` (`54.52`)** vs RBV (`48.13`) | 1-pass `WSI(0.5,1.0)` strictly beats 2-pass `const_05` on both MUSIQ (`54.52` vs `52.47`) and HR $E_{\text{warp}}$ (`33.11` vs `33.23`); `B1` recovers `+11.21` MUSIQ |

---

## AIAA3201 Project 1 Coverage

| Course Requirement (`Project1_VideoSuperResolution.pdf`) | Delivered Scope & Location |
|---|---|
| **Part 1 — Hand-Crafted Baselines (§5.1)** | Bicubic, Lanczos, EDSR ×4, 3/5-frame avg (+ USM), plus optical-flow alignment (+ FB occlusion mask) & speed/VRAM profiling → `experiments/01_baselines/`, [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) |
| **Part 2 — SOTA Reproduction (§5.2)** | EDVR-L (PCD + TSA, REDS & Vimeo architectures, neighbor ablation) + Official TF1 TecoGAN (`--shift 0.375` grid fix, degradation-mismatch refutation) → `experiments/02_sota_benchmarks/` |
| **Part 3 — Exploration / Direction C (§5.3)** | Uncertainty calibration (`U1–U4`), clean-domain `FT-EDVR` (`−31.2%` LPIPS), 5-dataset degradation spectrum, 8× VAE bottleneck proof, 6.29M pixel-space FT + output interpolation, and 1-pass decoupled WSI (`2.00×` speedup) → `models/`, `experiments/04_*`–`06_*`, [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) |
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
│   ├── 06_realworld_pixel_ft/         # Final M2-B pixel-space FT, output & decoupled WSI, cross-domain eval
│   └── demo_generation/               # 1080p / 24 fps 2×2 comparison video builders
├── paper/                             # CVPR-format course paper (LaTeX source, figures, compiled main.pdf)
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

# Stage 2: Whole-clip inference, output interpolation, and 1-pass decoupled WSI + speed benchmark
python experiments/06_realworld_pixel_ft/eval_rbv_ft.py --run runs/realworld_pixel_ft/B1_uniform/last.pth --name full_b1
python experiments/06_realworld_pixel_ft/blend_sweep.py
python experiments/06_realworld_pixel_ft/eval_weight_interp.py
python experiments/06_realworld_pixel_ft/eval_wsi_cross.py
python experiments/06_realworld_pixel_ft/bench_wsi_speed.py
```

Full step-by-step reproduction commands for every table and figure are provided in [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md).

---

## Demo Video Gallery

All deliverable comparison videos share a unified specification: **1920×1080 / 24 fps / H.264 `yuv420p` / CRF 18 / `+faststart`**, provided in both full-frame and **2× magnified loupe inset** (`_inset`) variants.

| Suite | Layout (2×2) | Clips Included | Location |
|---|---|---|---|
| **Real-World VSR (REDS-Real)** | EDVR \| RealBasicVSR / OSEDiff \| Ours (`blend_sqrt`)\* | `000` (brick wall), `005` (scaffolding), `016` (foliage) — 100 frames | [`demos/realworld_vsr/`](demos/realworld_vsr/) |
| **Real-World VSR (Wild 100f WSI)** | RBV \| Stage-1 B1 / Output Blend (2×) \| **Decoupled WSI (0.5, 1.0) [1×]** | `wild_E_100f_wsi_demo2x2.mp4` (100f + 2× loupe inset) | [`demos/realworld_vsr/`](demos/realworld_vsr/) |
| **REDS Clean SOTA** | GT \| Bicubic / EDVR-L \| TecoGAN | `002`, `011`, `013`, `015`, `016`, `018` + [`picks_sheet.png`](demos/reds_sota/picks_sheet.png) | [`demos/reds_sota/`](demos/reds_sota/) |
| **Wild Video (Handheld)** | GT \| Bicubic / EDVR-L \| TecoGAN | `A02`, `B01`, `C03`, `D00`, `E00` (+ raw sources in [`demos/wild_source/`](demos/wild_source/)) | [`demos/wild/`](demos/wild/) |

*(\*The 100-frame real-world demos display our zero-free-parameter Stage-2 `blend_sqrt` operating point, which achieves a 4-axis win over RBV; uniform `const_05` and 1-pass `Decoupled WSI (0.5, 1.0)` further improve PSNR/LPIPS and run `2.00×–3.01×` faster.)*

---

## Citation

If you find this benchmark, audited evaluation toolkit, or empirical findings useful in your research or coursework, please cite:

```bibtex
@misc{aiaa3201_vsr_2026,
  title  = {When Do Generative Priors Help Video Super-Resolution? Empirical Audits, Pixel-Space Fine-Tuning, and Decoupled Weight Interpolation},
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
