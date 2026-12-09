<div align="center">

# Physics-Guided Adaptive Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution

### Mechanistic Proof, Single-Pass Physical Routing (`AdaWSI-Phys`), Head Re-Calibration, and 3-Endpoint Weight Soups Across CNN & Transformer

[![Paper](https://img.shields.io/badge/Paper-CVPR%208%2B1%20PDF-b31b1b.svg)](paper/main.pdf)
[![Paper + Suppl](https://img.shields.io/badge/Paper%20%2B%20Suppl-19p%20PDF-8b0000.svg)](paper/main_with_suppl.pdf)
[![Course](https://img.shields.io/badge/AIAA3201-Computer%20Vision-1f6feb.svg)](#aiaa3201-project-1-coverage)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**English**](README.md) | [**中文**](README_zh.md)

[Key Findings](#key-findings) • [Main Results](#main-results) • [Repository Structure](#repository-structure) • [Documentation](#documentation-map) • [Quickstart](#quickstart--reproducibility) • [Demos](#demo-video-gallery) • [Citation](#citation)

</div>

---

## Abstract

Adapting compact pixel-space Video Super-Resolution (VSR) models on a single GPU avoids the latency, temporal jitter, and $8\times$ lossy VAE error floor ($\approx 11.5/255$) of billion-parameter diffusion priors, yet perceptual fine-tuning trades fidelity and stability for sharpness—and uniform single-pass weight-space interpolation (WSI) rarely achieves simultaneous multi-axis gains. Moreover, any *fixed* interpolation ratio faces an intrinsic cross-regime conflict between high-frequency-starved compressed footage and uncompressed optical blur.

We present a systematic, audited $\times 4$ VSR study combining **macro-level empirical diagnostics** with a **mechanistically grounded, single-pass adaptive pixel-space framework** validated across bidirectional CNN **RealBasicVSR** (`6.29M`) and unidirectional Channel-Attention Transformer **RealViformer** (`5.82M`, ECCV 2024):

1. **Cross-Architecture Functional Decoupling & Mechanistic Proof:** Across full $5\times 5$ $(\alpha_{\text{prop}}, \alpha_{\text{head}})$ grids, **temporal propagation** amplifies recurrent feature drift (`+60%–86%` over 25 unseen frames) to inject texture sharpness and jitter, whereas the **`PixelShuffle` upsampling head** (`0.32–0.34M`) stays single-frame bounded and restores fidelity and temporal stability. Consequently, 1-pass 4-axis wins concentrate in $\alpha_{\text{head}} > \alpha_{\text{prop}}$ (**0/5** diagonal under $E_{\text{warp}}$ on both backbones; **7/8** off-diagonal under formal tLP on RealViformer). Spectral PSD forensics, `PixelShuffle` sub-module splits, pure **VGG-19** training (**10/10** head-heavy vs. **0/10** propagation-heavy wins on PSNR/LPIPS/$E_{\text{warp}}$), 100% zero-shot smartphone transfer, and a non-recurrent **EDVR-L** control (`0.974×` drift) confirm this recurrent-vs-upsampler mechanism.
2. **Physics-Guided Single-Pass Adaptive WSI (`AdaWSI-Phys`):** Spectral forensics show why no fixed $\alpha_{\text{prop}}$ generalizes: compressed **REDS-Real** bases are HF-starved (`0.23–0.31× GT`), whereas unseen optical **MVSR4x** bases already overshoot GT (`1.21–1.47× GT`). `AdaWSI-Phys` pairs two dimensionless, resolution-invariant LR probes (`sharp_ratio` $q$ and $8\times 8$ `blockiness_8` $b_8$, $\approx 2\text{ ms/clip}$) with an in-place GPU `DecoupledWeightSlider` ($\approx 1\text{ ms/clip}$, **`36.4 FPS` @ 720p RTX 4090**, `1.14%–1.28%` overhead), achieving top pooled five-regime utility $U_{\text{5reg}}$ on both backbones (`+1.765` RBV / `+2.097` RVF) with significant paired Wilcoxon and 10,000-resample cluster-stratified bootstrap gains over mean-matched ($p \le 2.1\times 10^{-3}$) and shuffled controls while lowering dynamic mid-video boundary $E_{\text{warp}}$ (`7.285 → 6.943` RBV; `6.069 → 5.996` RVF).
3. **Breaking the Linear WSI Frontier (`Head Re-Cal` & `AdaSoup-ReCal`):** A 200-step ($\approx 2\text{ min}$, $1\times$ pass) **Post-WSI Head Re-Calibration** solves the 1-pass MVSR4x LPIPS barrier on both CNN (`0.3883 < 2-pass 0.3926`) and Transformer (`0.3738 < base 0.3814`), with a Mild-GAN variant restoring blind VideoLQ MUSIQ. Composing Head Re-Cal with our 3-endpoint **Adaptive Decoupled Weight Soup (`AdaSoup-Phys`)** yields **`AdaSoup-ReCal (zero)`** (`+1.03–1.11 dB` on clean/mild video; sharpest REDS-trained 1-pass MVSR4x LPIPS: **`0.3861`** RBV / **`0.3684`** RVF) and **`AdaSoup-Hybrid-ReCal`** (top RVF MVSR4x PSNR **`22.786 dB`** > 2-pass `22.751`).
4. **Audited Measurement & Negative-Pilot Foundation:** A 12-baseline clean REDS-val audit (resolving formal tLP vs. Flow-warp LPIPS rank inversions), five-regime diffusion comparison (OSEDiff, SUPIR, DOVE), two controlled negative pilots (clean uncertainty routing and 5-arm SD 2.1 $8\times$ VAE latent LoRA), a 5,000-step horizon U-curve, and mean-matched ablations anchor every claim.

> **Paper & Repository Assets:** Read the compiled CVPR-format paper in [`paper/main.pdf`](paper/main.pdf) (8 pages main + 1 page references) or the full version with supplementary material in [`paper/main_with_suppl.pdf`](paper/main_with_suppl.pdf) (19 pages; source in [`paper/main_with_suppl.tex`](paper/main_with_suppl.tex)). This repository contains source code, configurations, audited quantitative JSONs, publication figures, and 28 curated 1080p 2×2 comparison videos. Datasets and pretrained weights are excluded from git; see [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) for SHA256 manifests and download instructions.

<p align="center">
  <img src="paper/fig/fig_teaser_2row.png" alt="Why single-pass decoupled WSI needs input adaptation on REDS-Real and MVSR4x" width="96%"/>
  <br/>
  <em><strong>Top (Compressed REDS-Real, HF-starved):</strong> Zero-shot 5B DOVE oversmooths brick mortar (1.02 FPS) and 1.3B OSEDiff injects jitter (E<sub>warp</sub>=10.78), whereas 1-pass decoupled WSI (0.5, 1.0) recovers crisp mortar and pipes across both CNN RealBasicVSR (36.4 FPS @ 4090) and Transformer RealViformer (44.6 FPS). <strong>Bottom (Optical MVSR4x #263, HF-overshot):</strong> The same fixed WSI (0.5, 1.0) produces harsh ringing cracks on smooth walls (LPIPS 0.447), whereas input-adaptive <code>AdaWSI-Phys</code>, <code>Head Re-Cal</code>, and <code>AdaSoup-ReCal (zero)</code> suppress ringing and sharpen mullions in one pass (LPIPS 0.385).</em>
</p>

---

## Key Findings

1. **No Single Model Wins Every Axis on Clean Bicubic VSR (30 clips × 100 frames × 12 methods):**
   EDVR-L leads PSNR (`30.904 dB`), SSIM (`0.8789`), LPIPS (`0.2039`), and FID (`6.31`), but trails EDSR (`0.0072`) and TecoGAN (`0.0106`) on formal reference-based tLP (`0.0123`). Crucially, **formal tLP and Flow-warp LPIPS rank methods in opposite directions** because excessive temporal smoothing lowers warp error while diverging from ground-truth dynamics ($d_{\text{SR}} \ll d_{\text{GT}}$).
2. **Controlled Audits Refute Three Common Intuitions:**
   - *Degradation mismatch* does **not** explain TecoGAN's `5.06 dB` gap to EDVR (Gaussian $\sigma=1.5$ shifts TecoGAN by only `−0.26 dB`; training domain accounts for `0.55 dB`).
   - *Motion magnitude* amplifies optical-flow alignment gain ($\rho = +0.738, p < 0.001$), yet **EDVR's gain over EDSR is motion-invariant** ($\rho = -0.012, p = 0.951$).
   - *Internal attention weights* (`U3_attn`) do **not** proxy predictive error ($\rho = -0.038$), whereas model disagreement (`U2`, $\rho = +0.404$) and flip-TTA spread (`U1`, $\rho = 0.36\text{–}0.46$) calibrate reliably—yet mean-matched ablations prove **interpolation itself, not spatial $U_1$ routing**, drives output-space Pareto gains.
3. **Degradation-Intensity Law & 8× VAE Bottleneck Across 5 Regimes:**
   Zero-shot diffusion priors (OSEDiff, SUPIR, DOVE) hurt clean REDS bicubic and mild ~2× RealVSR (`+152%–197%` worse texture LPIPS, `−1.3 to −2.8 dB` PSNR; clean-domain **FT-EDVR** cuts LPIPS `−31.2%` on 30/30 clips), gaining traction only under severe $\times 4$ optical (MVSR4x) or 2nd-order degradation (REDS-Real, VideoLQ), where clean EDVR drops below bicubic. Grafting a zero-initialized SD 2.1 latent LoRA + gate (**M2 Stage A**, 5 arms) fails even after fixing 7 implementation defects because SD 2.1's $8\times$ lossy VAE round-trip floor (`~11.5/255`) matches RealBasicVSR's entire residual error.
4. **Cross-Architecture Propagation-vs-Head Decoupling & Mechanistic Proof:**
   Short-horizon pixel-space fine-tuning (`500–1,500` steps, `1.22%–2.33%` rel. $\ell_2$ drift, frozen SpyNet) induces orthogonal specialization on both bidirectional CNN RealBasicVSR (`6.29M`) and unidirectional Transformer RealViformer (`5.82M`): recurrent propagation drives sharpness (`LPIPS −6.8% to −9.9%`) while amplifying hidden drift `+60%–86%` over 25 frames, whereas the `PixelShuffle` head stays single-frame flat (`0.023–0.025`) and restores fidelity/stability. Removing recurrence in non-recurrent **EDVR-L** (`20.6M`) flattens 25-frame drift to `0.974×` and eliminates body PSNR collapse, while VGG-19 training (**10/10** vs. **0/10** wins) and 100% zero-shot smartphone training confirm loss- and dataset-agnostic generality.
5. **Physics-Guided 1-Pass `AdaWSI-Phys` Beats Learned Routers & Controls:**
   Because RealBasicVSR's `image_cleaning` reacts more strongly to optical blur (`0.0198`) than to H.264 compression (`0.0191`) and 10-feature `Ridge`/`MLP` routers overfit to `nsr`, two-probe `AdaWSI-Phys` (`sharp_ratio` $q$, `blockiness_8` $b_8$) achieves the highest pooled utility $U_{\text{5reg}}$ on both backbones (`+1.765` RBV / `+2.097` RVF) at `36.4 FPS` (`1.14%–1.28%` overhead), beating `Const-Mean` and `Shuffled` controls ($p \le 2.1\times 10^{-3}$ RBV, $p \le 8.0\times 10^{-4}$ RVF; 10k cluster-stratified bootstrap 95% CIs strictly $> 0$) and tracking mid-video regime shifts on 100-frame streams with lower boundary $E_{\text{warp}}$.
6. **Breaking the Linear Frontier (`Head Re-Cal` + 3-Endpoint `AdaSoup-Phys` → `AdaSoup-ReCal`):**
   200-step Post-WSI Head Re-Calibration ($\approx 2\text{ min}$, $1\times$ pass) eliminates feature-manifold mismatch and solves 1-pass MVSR4x LPIPS on both CNN (`0.3883 < 2-pass 0.3926`) and Transformer (`0.3738 < base 0.3814`). Merging an optical-blur specialist and heavy-compression specialist dynamically in weight space (`AdaSoup-Phys`) avoids mixed-training gradient interference, and composing both into **`AdaSoup-ReCal (zero)`** gains **`+1.03–1.11 dB`** on clean/mild video while reaching **`0.3861` (RBV) / `0.3684` (RVF)** 1-pass MVSR4x LPIPS.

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

### 2. Unified Single-Build Real-World Benchmark — REDS-Real (30 clips × 9 frames)

All methods evaluated head-to-head on identical 270 frames (`reds_real_c9`, GT $E_{\text{warp}} = 5.757$). 720p latency on RTX 5070 (RBV; `36.4 FPS` on RTX 4090) and $^\dagger$RTX 4090 (DOVE, OSEDiff, RVF). `4-Win` beats zero-shot base on PSNR, LPIPS, DISTS, and the listed temporal axis.

| Method | Params | ms/f (FPS) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS\* ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 4-Win (tLP) | 4-Win ($E_{\text{warp}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| *Bicubic ×4 (ref.)* | *—* | *—* | *21.461* | *0.5120* | *0.7186* | *0.3376* | *0.0622* | *4.781* | *—* | *—* |
| DOVE (CogVideoX-5B) | ~5B | 978$^\dagger$ (1.02) | 21.328 | **0.5155** | 0.4977 | 0.2321 | 0.0423 | 5.688 | — | — |
| OSEDiff (SD 2.1) | ~1.3B | 439$^\dagger$ (2.28) | 20.036 | 0.4409 | 0.4587 | 0.2074 | 0.0472 | 10.782 | — | — |
| RBV → OSEDiff | ~1.3B | 491$^\dagger$ (2.04) | 19.915 | 0.4814 | 0.4814 | 0.2082 | **0.0329** | 8.289 | — | — |
| **RBV Base `(0, 0)` (Bi-CNN)** | 6.29M | 52.5 (19.1) | 21.305 | 0.5111 | 0.4674 | 0.2167 | 0.0338 | 6.056 | Base | Base |
| RBV Stage-1 B1 `(1, 1)` | 6.29M | 52.5 (19.1) | 21.109 | 0.4670 | 0.4359 | 0.1573 | 0.0461 | 6.074 | No | No |
| RBV Output blend `(0.5)` [2×] | 6.29M | 104.9 (9.5) | 21.473 | 0.5066 | 0.4394 | 0.1801 | 0.0456 | 5.248 | No | Yes (2×) |
| RBV Uniform WSI `(0.5, 0.5)` [1×] | 6.29M | 52.5 (19.1) | 21.252 | 0.4918 | 0.4252 | 0.1793 | 0.0394 | 6.002 | No | No |
| **RBV Decoupled WSI `(0.3, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.431 | 0.5038 | 0.4477 | 0.1838 | 0.0355 | 5.723 | No | **Yes (1×)** |
| **RBV Decoupled WSI `(0.5, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.359 | 0.4937 | 0.4354 | 0.1710 | 0.0387 | 5.812 | No | **Yes (1×)** |
| **RVF Base `(0, 0)` (Uni-Transf.)** | 5.82M | 22.4$^\dagger$ (44.6) | 21.391 | 0.5089 | 0.4365 | 0.2271 | 0.0405 | 5.279 | Base | Base |
| RVF Stage-1 FT `(1, 1)` | 5.82M | 22.4$^\dagger$ (44.6) | 20.959 | 0.4748 | 0.4132 | **0.1437** | 0.0470 | 5.387 | No | No |
| RVF Output blend `(0.5)` [2×] | 5.82M | 44.9$^\dagger$ (22.3) | **21.512** | 0.5097 | 0.4280 | 0.1829 | 0.0516 | **4.666** | No | Yes (2×) |
| RVF Uniform WSI `(0.5, 0.5)` [1×] | 5.82M | 22.4$^\dagger$ (44.6) | 21.406 | 0.5005 | **0.4049** | 0.1656 | 0.0422 | 5.283 | No | No |
| **RVF Decoupled WSI `(0.3, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.444 | 0.5000 | 0.4174 | 0.1685 | 0.0364 | 5.456 | **Yes (1×)** | No |
| **RVF Decoupled WSI `(0.5, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.404 | 0.4958 | 0.4099 | 0.1540 | 0.0390 | 5.411 | **Yes (1×)** | No |

<p align="center">
  <img src="results/figures/realworld_vsr/wsi_2d_heatmap.png" alt="Cross-architecture 5x5 functional decoupling grids" width="94%"/>
  <br/>
  <em>Full 5×5 functional decoupling grids ($\alpha_{\text{prop}} \times \alpha_{\text{head}}$, 1-pass WSI on REDS-Real) across CNN RealBasicVSR and Transformer RealViformer. Winning 1-pass mixtures concentrate in $\alpha_{\text{head}} > \alpha_{\text{prop}}$ (0/5 diagonal under $E_{\text{warp}}$ on both; 7/8 off-diagonal under tLP on RVF).</em>
</p>

### 3. Mechanistic Proof & Generality Audits (Loss-Agnostic, Zero-Shot, Non-Recurrent)

Three zero-training probes + three controlled audits confirm why $\alpha_{\text{head}} > \alpha_{\text{prop}}$ holds and why no single fixed $\alpha_{\text{prop}}$ generalizes across regimes (full details in [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md)):
- **Spectral PSD Starvation vs. Overshoot:** REDS-Real bases are HF-starved (`0.312×` RBV / `0.234×` RVF GT), whereas optical MVSR4x bases *already overshoot GT* (`1.468×` / `1.209×`); `Prop(1,0)` blows MVSR4x HF up to `2.088× / 1.564× GT` while `Head(0,1)` restores it toward GT (`1.208 / 1.166`, flicker `0.917× GT`).
- **Recurrent Amplification vs. Non-Recurrent EDVR-L Control:** Over 25 unseen frames, recurrent `Prop(1,0)` hidden drift grows `+60%–86%` (heads stay flat `0.023–0.025`). Removing recurrence in **EDVR-L** (`20.6M`) flattens body drift to **`0.974×`** and eliminates catastrophic body collapse, while head-heavy `(0.25, 1.0)` still Pareto-dominates `(1.0, 0.25)`.
- **Loss-Agnostic VGG-19 & 100% Zero-Shot Smartphone Audits:** Pure VGG-19 training (zero DISTS) yields **10/10** head-heavy wins vs. **0/10** prop-heavy wins on PSNR/LPIPS/$E_{\text{warp}}$; fine-tuning strictly on 5 unseen handheld clips (0 REDS frames) beats zero-shot 5B DOVE on REDS-Real LPIPS (`−8.0%`) at `35.7×` speed, beats 1.3B OSEDiff on every metric, and cuts MVSR4x LPIPS to `0.3826` (`−3.1%`).

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_mechanistic_proof.png" alt="Three-part mechanistic analysis across CNN, Transformer, and EDVR-L" width="96%"/>
  <br/>
  <em>Three-part mechanistic analysis: (a) Spectral PSD starvation on REDS-Real vs. overshoot on optical MVSR4x; (b) 25-frame recurrent drift growth (+60%–86%) vs. flat heads and non-recurrent EDVR-L control (0.974×); (c) Exact fidelity/stability flip at <code>PixelShuffle</code>.</em>
</p>

### 4. Complete Five-Regime True 1-Pass Evaluation (155 Clip–Degradation Pairs, RTX 4090)

Every row evaluates a single unmixed configuration across all five regimes (`90` REDS pairs from 30 shared source clips + `15` unseen MVSR4x + `50` blind VideoLQ = `155` pairs) under true 1-pass GPU inference (`36.4 FPS` @ 720p, `1.14%–1.28%` overhead).

| Arch | Method [Passes] | REDS-Bicubic PSNR / LPIPS | REDS-Mild PSNR / LPIPS | MVSR4x PSNR / LPIPS | REDS-Real PSNR / LPIPS / $E_{\text{warp}}$ | VideoLQ MUSIQ ↑ |
|---|---|---:|---:|---:|---:|---:|
| **RBV** | Zero-shot Base `(0, 0)` [1×] | 26.923 / 0.1673 | 26.572 / 0.1803 | 22.074 / 0.3948 | 21.305 / 0.4674 / 6.056 | 48.11 |
| RBV | Fixed WSI `(0.3, 1.0)` [1×] | 27.144 / 0.1682 | 26.755 / 0.1797 | 22.295 / 0.4125 | 21.431 / 0.4477 / 5.723 | 51.68 |
| RBV | Fixed WSI `(0.5, 1.0)` [1×] | 27.089 / 0.1698 | 26.690 / 0.1800 | 22.260 / 0.4235 | 21.360 / 0.4354 / 5.812 | **54.51** |
| RBV | 2-pass `Out(0.5)` [2×] | 27.315 / 0.1774 | 26.928 / 0.1863 | 22.255 / 0.3926 | 21.473 / 0.4394 / **5.249** | 52.46 |
| RBV | **`AdaWSI-Phys` [1×]** | 27.125 / 0.1687 | 26.736 / 0.1793 | 22.304 / 0.4083 | 21.368 / 0.4363 / 5.805 | 53.62 |
| RBV | `Head Re-Cal (GAN-free, zero)` [1×] | 27.337 / 0.1854 | 26.968 / 0.1974 | 22.438 / 0.3883 | **21.486** / 0.4363 / 5.328 | 49.00 |
| RBV | `Head Re-Cal (Mild-GAN, phys)` [1×] | 27.307 / 0.1845 | 26.934 / 0.1943 | 22.374 / 0.3972 | 21.445 / 0.4328 / 5.414 | 51.40 |
| RBV | **3-Endpoint `AdaSoup-Phys` [1×]** | 27.707 / **0.1579** | 27.324 / **0.1684** | 22.455 / 0.4023 | 21.364 / 0.4356 / 5.795 | 51.07 |
| RBV | **`AdaSoup-ReCal (zero)` [1×]** | **28.035** / 0.1740 | **27.636** / 0.1831 | **22.526** / **0.3861** | 21.438 / **0.4327** / 5.421 | 48.59 |
| RBV | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.723 / 0.1582 | 27.335 / 0.1687 | 22.426 / 0.3991 | 21.436 / **0.4327** / 5.432 | 50.06 |
| **RVF** | Zero-shot Base `(0, 0)` [1×] | 26.666 / 0.1494 | 26.350 / 0.1620 | 22.732 / 0.3814 | 21.391 / 0.4365 / 5.279 | 46.05 |
| RVF | Fixed WSI `(0.3, 1.0)` [1×] | 26.771 / 0.1483 | 26.488 / 0.1614 | 22.584 / 0.3869 | 21.444 / 0.4174 / 5.456 | 50.30 |
| RVF | Fixed WSI `(0.5, 1.0)` [1×] | 26.849 / 0.1500 | 26.584 / 0.1629 | 22.507 / 0.3879 | 21.404 / **0.4099** / 5.411 | **52.53** |
| RVF | 2-pass `Out(0.5)` [2×] | 27.088 / 0.1607 | 26.803 / 0.1732 | 22.751 / **0.3639** | **21.512** / 0.4280 / **4.666** | 50.62 |
| RVF | **`AdaWSI-Phys` [1×]** | 26.817 / 0.1491 | 26.544 / 0.1620 | 22.628 / 0.3855 | 21.406 / 0.4104 / 5.409 | 52.00 |
| RVF | `Head Re-Cal (GAN-free, zero)` [1×] | 26.865 / 0.1666 | 26.598 / 0.1799 | 22.643 / 0.3738 | 21.456 / 0.4159 / 5.030 | 47.23 |
| RVF | `Head Re-Cal (Mild-GAN, phys)` [1×] | 26.957 / 0.1659 | 26.713 / 0.1793 | 22.557 / 0.3748 | 21.413 / 0.4122 / 5.092 | 49.40 |
| RVF | **3-Endpoint `AdaSoup-Phys` [1×]** | 27.488 / **0.1462** | 27.148 / **0.1611** | 22.752 / 0.3804 | 21.407 / 0.4103 / 5.394 | 48.59 |
| RVF | **`AdaSoup-ReCal (zero)` [1×]** | **27.695** / 0.1605 | **27.386** / 0.1759 | 22.691 / **0.3684** | 21.408 / 0.4119 / 5.096 | 46.40 |
| RVF | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.497 / 0.1466 | 27.153 / 0.1616 | **22.786** / 0.3780 | 21.407 / 0.4119 / 5.101 | 47.46 |

**1-Pass Routing Ablation on $U_{\text{5reg}}$ (155 pairs):** `AdaWSI-Phys` achieves the top mean $U_{\text{5reg}}$ on both RBV (**`+1.765`** vs. Best Fixed `p030` `+1.606`, `MLP` `+1.567`, `CleanOnly` `+1.543`, `Ridge` `+1.502`, `Const-Mean` `+1.471` $p=2.1\times 10^{-3}$, `Shuffled` `+1.432` $p=3.1\times 10^{-3}$) and RVF (**`+2.097`** vs. `MLP` `+1.956`, Best Fixed `p050` `+1.933`, `Ridge` `+1.931`, `CleanOnly` `+1.923`, `Const-Mean` `+1.907` $p=8.0\times 10^{-4}$, `Shuffled` `+1.884` $p=0.013$). Cluster-stratified 10,000-resample bootstrap 95% CIs vs. `Const-Mean` lie strictly above zero on both backbones (`[+0.130, +0.476]` RBV; `[+0.056, +0.383]` RVF).

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_adawsi_and_recal.png" alt="Physical phase space and breaking the linear WSI frontier on unseen MVSR4x" width="96%"/>
  <br/>
  <em><strong>(a)</strong> Dimensionless probes $(q, b_8)$ cleanly separate all 5 regimes under zero-fit <code>AdaWSI-Phys-Zero</code>. <strong>(b, c)</strong> 200-step <code>Head Re-Cal</code>, 3-Endpoint <code>AdaSoup-Phys</code>, and <code>AdaSoup-ReCal (zero)</code> leap strictly off the linear WSI ridge on unseen optical MVSR4x across both CNN (RBV) and Transformer (RVF).</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_horizon_dyn_soup.png" alt="Horizon optimum, 100f dynamic streaming, and AdaSoup comparison" width="94%"/>
  <br/>
  <em><strong>(a)</strong> 5,000-step horizon U-curve confirming 500–1,500 steps as the structural optimum. <strong>(b)</strong> Dynamic 100-frame streaming (clean → H.264 → defocus) lowers boundary $E_{\text{warp}}$ below fixed <code>p050</code>. <strong>(c)</strong> 3-Endpoint <code>AdaSoup-Phys</code> and <code>AdaSoup-ReCal (zero)</code> raise PSNR over mixed training and static 50/50 soups on clean, mild, and MVSR4x.</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_qualitative_mvsr_vlq.png" alt="Qualitative comparison on unseen MVSR4x and blind VideoLQ" width="96%"/>
  <br/>
  <em>Qualitative comparison on unseen optical MVSR4x (rows 1–2) and blind VideoLQ (rows 3–4) on RealBasicVSR (1× pass): fixed WSI (0.5, 1.0) rings on smooth MVSR4x walls, whereas unified <code>AdaSoup-ReCal</code> removes ringing and recovers crisp geometry; on blind VideoLQ, <code>AdaWSI-Phys</code> and <code>Head Re-Cal (Mild-GAN)</code> restore sharp mullions and foliage.</em>
</p>

---

## AIAA3201 Project 1 Coverage

| Course Requirement (`Project1_VideoSuperResolution.pdf`) | Delivered Scope & Location |
|---|---|
| **Part 1 — Hand-Crafted Baselines (§5.1)** | Bicubic, Lanczos, EDSR ×4, 3/5-frame avg (+ USM), plus optical-flow alignment (+ FB occlusion mask) & speed/VRAM profiling → `experiments/01_baselines/`, [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) |
| **Part 2 — SOTA Reproduction (§5.2)** | EDVR-L (PCD + TSA, REDS & Vimeo architectures, neighbor ablation, non-recurrent control) + Official TF1 TecoGAN (`--shift 0.375` grid fix, degradation-mismatch refutation) → `experiments/02_sota_benchmarks/` |
| **Part 3 — Exploration / Direction C (§5.3)** | Uncertainty calibration (`U1–U4`), clean-domain `FT-EDVR` (`−31.2%` LPIPS), 5-regime diffusion audit, $8\times$ VAE bottleneck proof, cross-architecture decoupled WSI (RBV + RVF), mechanistic proof, physics-guided 1-pass `AdaWSI-Phys`, `Head Re-Cal`, and `AdaSoup-ReCal` → `models/`, `experiments/04_*`–`07_*`, [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md), [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) |
| **Datasets (§6.1)** | Mandatory Wild Video (`demos/wild_source/`, 20 clips) + REDS-val (30×100) + Vimeo-90K (7,824) + **3 additional real datasets** (RealVSR, MVSR4x, VideoLQ) + REDS-Real → [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) |
| **Metrics, Paper & Processed Videos (§6.2)** | PSNR, SSIM, LPIPS, DISTS, FID (3,000 frames), formal tLP, Flow-warp LPIPS, $E_{\text{warp}}$, NIQE, MUSIQ, DOVER + 8+1 CVPR paper ([`paper/main.pdf`](paper/main.pdf), full w/ suppl [`paper/main_with_suppl.pdf`](paper/main_with_suppl.pdf)) + 28 curated 1080p/24fps 2×2 demo videos → `evalkit/`, `paper/`, `demos/` |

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
├── evalkit/                           # Unified audited evaluation toolkit (PSNR/SSIM/LPIPS/tLP/Flow-warp)
├── models/                            # Standalone RealBasicVSR, UA-RealBasicVSR, occlusion-aware warp
├── experiments/                       # Reproducible experiment suites by research stage
│   ├── 01_baselines/                  # Part 1: Hand-crafted interpolation, EDSR, flow calibration
│   ├── 02_sota_benchmarks/            # Part 2 + P0: 12-method REDS-val, Vimeo-90K, diagnostics
│   ├── 03_wild_video/                 # Handheld real-world video benchmark (5 sources × 20 clips)
│   ├── 04_uncertainty_and_ft/         # U1–U4 uncertainty calibration, TTA, IQA suite, EDVR FT
│   ├── 05_generative_priors/          # Cross-domain OSEDiff / SUPIR / DOVE / RBVSR qualification
│   ├── 06_realworld_pixel_ft/         # Pixel-space FT, output & static decoupled WSI (RBV + RVF), 5k horizon, 100f
│   ├── 07_adaptive_wsi/               # AdaWSI-Phys, GPU weight slider, mechanistic proof, Head Re-Cal, AdaSoup-ReCal, EDVR-L control
│   └── demo_generation/               # 1080p / 24 fps 2×2 comparison video builders
├── paper/                             # CVPR-format paper (LaTeX source, figures, main.pdf, main_with_suppl.pdf)
├── results/                           # All audited JSON metrics, summary tables, self-checks & figures
│   ├── figures/                       # Publication figures grouped by study (`adaptive_wsi/`, `realworld_vsr/`, etc.)
│   ├── 01_baselines/ ... 07_adaptive_wsi/
├── demos/                             # Deliverable 2×2 comparison videos (1920×1080, 24 fps H.264)
│   ├── reds_sota/                     # 6 REDS clips (normal + 2× loupe inset)
│   ├── wild/                          # 5 handheld Wild clips (normal + inset)
│   ├── wild_source/                   # 5 original un-transcoded mobile source recordings
│   └── realworld_vsr/                 # REDS-Real & Wild 100f WSI comparison demos
├── docs/                              # Consolidated academic documentation suite (7 guides)
└── archive/                           # Terminated explorations preserved for provenance (U-TRD, StableSR, Stage A)
```

---

## Documentation Map

| Document | Scope |
|---|---|
| [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md) | **Flagship adaptive WSI study:** 5-regime physical phase space $(q, b_8)$, `AdaWSI-Phys` zero-leakage evaluation & honest controls, dynamic 100f streaming, 3-part mechanistic proof + EDVR-L causal control, 200-step `Head Re-Cal` (GAN-free & Mild-GAN), 3-endpoint `AdaSoup-Phys`, unified `AdaSoup-ReCal`, VGG-19 & zero-shot smartphone audits. |
| [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) | Foundational Part 3 / real-world trajectory: uncertainty calibration (`U1–U4`), clean-domain `FT-EDVR`, 5-dataset degradation spectrum, `UA-RealBasicVSR` pixel-space FT, zero-training output blending & static decoupled WSI, spatial-vs-constant ablation. |
| [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) | Formal definitions of PSNR, SSIM, LPIPS, DISTS, formal tLP vs. Flow-warp LPIPS, occlusion-aware $E_{\text{warp}}$, FID, NIQE/MUSIQ/DOVER; metric audits and known pitfalls. |
| [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) | Full 12-method REDS-val benchmark, Vimeo-90K cross-weight study, motion stratification, alignment diagnostics (FB consistency mask), degradation-mismatch refutation, EDVR neighbor ablation, and speed/VRAM profiling. |
| [`docs/WILD_VIDEO_STUDY.md`](docs/WILD_VIDEO_STUDY.md) | Handheld Wild Video benchmark (5 sources × 20 clips × 12 methods), inverted-U multi-frame gain, and synthesis protocol caveats. |
| [`docs/NEGATIVE_RESULTS_AND_ABLATIONS.md`](docs/NEGATIVE_RESULTS_AND_ABLATIONS.md) | Dedicated record of all eight controlled negative/No-Go findings (`U3` attention, bicubic routing, U-TRD, StableSR fusion, M2 Stage A $8\times$ VAE bottleneck & cyan bias, training-time $U_1$ weighting, spatial vs. constant blend attribution). |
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

### 3. Run Core Benchmarks, Pixel-Space FT, and `AdaWSI-Phys` / `AdaSoup-ReCal`

```bash
# Clean 12-method REDS-val benchmark (smoke-test with --clips 000)
python experiments/02_sota_benchmarks/full_eval.py --out outputs/full --clips 000 --methods bicubic --verify-clip 000
python experiments/02_sota_benchmarks/fid_full.py outputs/full
python experiments/02_sota_benchmarks/aggregate_full.py outputs/full

# Stage 1: Real-world pixel-space multi-frame fine-tuning (B1_uniform: 1,500 steps, ~5.8 GB VRAM)
python experiments/06_realworld_pixel_ft/selfcheck_rbv.py
python experiments/06_realworld_pixel_ft/train_rbv_ft.py --name B1_uniform --uniform

# Stage 2: Static decoupled WSI & cross-architecture grids
python experiments/06_realworld_pixel_ft/eval_weight_interp.py
python experiments/06_realworld_pixel_ft/eval_wsi_grid_and_stats.py

# Adaptive WSI (AdaWSI-Phys), Mechanistic Proof, Head Re-Cal, AdaSoup-ReCal & Generality Audits
python experiments/07_adaptive_wsi/phase0_five_regime_probe.py
python experiments/07_adaptive_wsi/phase1_calibrate_and_eval.py
python experiments/07_adaptive_wsi/phase2_dynamic_stream.py
python experiments/07_adaptive_wsi/phase3_head_recal.py
python experiments/07_adaptive_wsi/phase4_mixed_and_adasoup.py
python experiments/07_adaptive_wsi/phase5_mechanistic_probe.py
python experiments/07_adaptive_wsi/phase6_rvf_adasoup_and_ganrecal.py
python experiments/07_adaptive_wsi/phase7_generality_and_zeroshot.py
python experiments/07_adaptive_wsi/phase8a_adasoup_recal_and_visuals.py
python experiments/07_adaptive_wsi/phase8b_edvr_nonrecurrent.py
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

*(\*The 100-frame REDS-Real demos display the zero-free-parameter Stage-2 `blend_sqrt` operating point; 1-pass `Decoupled WSI`, `AdaWSI-Phys`, and `AdaSoup-ReCal` further improve PSNR/LPIPS and eliminate multi-pass latency.)*

---

## Citation

If you find this paper, audited evaluation toolkit, or empirical findings useful in your research or coursework, please cite:

```bibtex
@misc{he2026adawsi,
  title        = {Physics-Guided Adaptive Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution},
  author       = {Guance He and Liuhang Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/logiyaxh-droid/aiaa3201-proj}}
}
```

## Acknowledgments

We gratefully acknowledge the authors of the upstream architectures, toolkits, and datasets used in our evaluations:
[BasicSR](https://github.com/XPixelGroup/BasicSR) (EDSR, EDVR, BasicVSR++), [TecoGAN](https://github.com/thunil/TecoGAN), [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR), [RealViformer](https://github.com/zzyfd/RealViformer) (ECCV 2024), OSEDiff, SUPIR, DOVE, REDS (Nah et al., CVPRW 2019), Vimeo-90K (Xue et al., IJCV 2019), RealVSR (Yang et al., ICCV 2021), MVSR4x (CVPRW 2023), and VideoLQ (Chan et al., CVPR 2022).

## License

This project is released under the [MIT License](LICENSE). Third-party weights and datasets remain subject to their original licenses.
