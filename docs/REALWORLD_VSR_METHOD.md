# Uncertainty-Aware & Real-World Video Super-Resolution

This document presents the foundational Part 3 (Direction C) trajectory: from pixel-level uncertainty calibration and clean-domain perceptual fine-tuning, to the five-dataset **Degradation-Intensity Law**, to our **6.29M-parameter pixel-space real-world fine-tuning method (`UA-RealBasicVSR`)**, zero-training output blending, and static decoupled WSI ablations.

> **Continuation — Flagship Adaptive Framework:** For the subsequent cross-architecture mechanistic proof (PSD, 25-frame drift, `PixelShuffle` flip, non-recurrent EDVR-L control, VGG-19 & zero-shot smartphone audits), physics-guided 1-pass **`AdaWSI-Phys`**, 200-step **`Head Re-Cal`**, and 3-endpoint **`AdaSoup-Phys` / `AdaSoup-ReCal`**, see [`docs/ADAPTIVE_DECOUPLED_WSI.md`](ADAPTIVE_DECOUPLED_WSI.md).

---

## 1. Pixel-Level Uncertainty Calibration (Clean Domain)

Before designing any routing mechanism, we audited whether pixel-level uncertainty can reliably predict where VSR models fail. Four uncertainty estimators were evaluated (`experiments/04_uncertainty_and_ft/uncertainty/`, metrics in `results/04_uncertainty_and_ft/uncertainty/`):

| Estimator | Definition | Extra Cost | Spearman $\rho$ (vs GT Error) | Error Capture @10% | Selective PSNR ↑ |
|---|---|---|---:|---:|---:|
| **`U1` (Flip-TTA Spread)** | $\|Y(x) - \text{flip}(Y(\text{flip}(x)))\|$ | 1× forward | `0.36–0.46` | — | — |
| **`U2` (Model Disagreement)** | $\|Y_{\text{BasicVSR++}} - Y_{\text{EDVR}}\|$ | 1× forward | **+0.404** | **24.3%** | **32.84 dB** |
| **`U3` (EDVR Temporal Attention)** | $1 - \text{mean}_t(\text{corr\_prob})$ | 0 (free) | **−0.038** | 13.1% | 31.79 dB |
| **`U4` (Laplacian Blind Baseline)** | $\|\nabla^2 Y\|$ | 0 (model-free) | +0.399 | 18.1% | 32.17 dB |
| *(Random Baseline)* | — | — | 0.000 | 10.0% | — |

**Key findings:**
1. **Free internal attention (`U3`) fails as an uncertainty estimator** ($\rho = -0.038$, barely above random chance).
2. **`U2` and blind `U4` both calibrate strongly** ($\rho \approx 0.40$), and across semantic variance strata (`flat` / `mid` / `textured` on clip `000`), mean `U2` tracks mean true error with **$r = 0.992$** (top-10% overlap `32.2%`, `3.2×` random).
3. **Flip-TTA (`U1`) is a genuine free lunch on clean VSR:** averaging horizontally flipped BasicVSR++ predictions improves PSNR on 3/3 clips (`+0.115 / +0.135 / +0.074 dB`) with negligible LPIPS cost (`< 0.002`) while yielding calibrated uncertainty (`U1`) from a single model.
4. **Why routing fails on clean bicubic:** Because `U4` alone predicts error nearly as well as `U2`, error concentrates on intrinsic high-frequency texture where Real-ESRGAN is strictly dominated (`23.506` vs `31.418 dB`, `−7.9 dB`). Both hard routing and soft residual fusion degrade all metrics monotonically (detailed in [`NEGATIVE_RESULTS_AND_ABLATIONS.md`](NEGATIVE_RESULTS_AND_ABLATIONS.md)).

<p align="center">
  <img src="../results/figures/uncertainty/fig1_uncertainty_compare.png" alt="Uncertainty maps vs true error" width="48%"/>
  <img src="../results/figures/uncertainty/fig2_calibration.png" alt="Decile calibration curves" width="48%"/>
</p>
<p align="center">
  <img src="../results/figures/uncertainty/fig3_error_capture.png" alt="Error capture curves" width="32%"/>
  <img src="../results/figures/uncertainty/fig4_tta_gain.png" alt="TTA PSNR gain and LPIPS cost" width="32%"/>
  <img src="../results/figures/uncertainty/fig5_region_profile.png" alt="Semantic region difficulty profile" width="32%"/>
</p>

---

## 2. Clean-Domain Positive Deliverable: EDVR Perceptual Fine-Tuning

When the restoration backbone dominates external priors in-domain, improving perceptual quality requires optimizing the backbone directly. Fine-tuning **EDVR-L ×4** with `Charbonnier (1.0) + DISTS (0.03) + SN-UNet RaGAN (0.001)` for 900 steps (`lr = 3e-5`, batch 8, LR crop `64×64`; `configs/edvr_perceptual_ft.json`) across all 30 REDS-val clips:

| Metric | Baseline EDVR-L | Fine-Tuned EDVR-L (`FT-EDVR`) | Delta | Per-Clip Win Rate |
|---|---:|---:|---:|---:|
| **PSNR ↑** | **30.9042** | 30.5231 | −0.381 dB | 0/30 |
| **LPIPS ↓** (independent) | 0.2039 | **0.1402** | **−31.2%** | **30/30** |
| **tLP ↓** (independent) | 0.0123 | **0.0077** | **−36.6%** | **29/30** |
| DISTS ↓ *(training loss)* | 0.0870 | 0.0433 | −50.2% | 30/30 |

**Mechanistic diagnostics (`results/04_uncertainty_and_ft/edvr_finetune/runs_metrics/`):**
- **Texture synthesis vs recovery:** High-frequency energy ratio (`hf_ratio`) rises toward GT (`0.539 → 0.611` on clip `000` textures) while pixel-wise high-frequency correlation (`hf_corr`) slightly drops (`0.533 → 0.507`), confirming genuine perceptual texture synthesis rather than a global sharpening filter (residual linear-filter fit $R^2 = 0.004$).
- **Role of lightweight adversarial term (`0.001`):** Suppresses flat-region noise energy (`0.593 → 0.538`) compared to DISTS-only fine-tuning while further lowering LPIPS.
- **Scope boundary:** Because training (`train_sample`) and validation (`val_sharp`) share the REDS bicubic domain, this gain is **in-domain** and does not generalize to severe real-world degradation (see §3).

---

## 3. The Degradation-Intensity Law (5 Datasets × 10+ Models)

Evaluating external generative priors (**OSEDiff**, **SUPIR v0F**, **DOVE 5B**) alongside regression backbones across five datasets reveals a clean unifying rule: **whether generative priors help is governed by effective degradation severity, not dataset provenance.**

### 3.1 Clean REDS Bicubic (Paired GT)

On textured patches where `FT-EDVR` achieves LPIPS `0.0659`, all three real-world generative priors fail decisively by hallucinating mismatched textures:
- **OSEDiff:** `0.1660` (`+151.8%`, PSNR `22.93 dB`)
- **SUPIR v0F:** `0.1955` (`+196.6%`, PSNR `26.15 dB`)
- **DOVE 5B:** `0.1963` (`+197.2%`, PSNR `25.34 dB`)

### 3.2 RealVSR — Paired Real ~2× Degradation (50 clips × 5 frames)

RealVSR LQ and GT share the same pixel grid (`512×1024`) with measured effective bandwidth ratio ~`2×` (LQ high-frequency energy `0.316%` vs `GT↓2` `0.298%` vs `GT↓4` `0.065%`). Adapting LQ via `×4` downsampling for a unified `×4` protocol (note: not directly comparable to official `upscale=1` tables):

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ |
|---|---:|---:|---:|---:|---:|
| EDVR-L | **23.036** | **0.7590** | 0.2404 | 0.1315 | 0.0128 |
| FT-EDVR | 22.871 | 0.7452 | **0.1979** | **0.0944** | **0.0094** |
| Bicubic ×4 | 22.147 | 0.6480 | 0.4997 | 0.2118 | 0.0287 |
| SUPIR v0F | 22.082 | 0.6470 | 0.3347 | 0.1774 | 0.0111 |
| DOVE 5B | 21.577 | 0.6666 | 0.2215 | 0.1118 | 0.0177 |
| OSEDiff | 20.049 | 0.5875 | 0.2710 | 0.1397 | 0.0143 |

Under mild ~2× degradation, regression models retain superiority; DOVE narrows the perceptual gap (`+11.9%` LPIPS vs `FT-EDVR`), while OSEDiff drops `2.1 dB` below bicubic.

### 3.3 MVSR4x — Paired Real Dual-Camera True ×4 (15 clips × 5 frames)

Wide (`13 mm`) vs telephoto (`90 mm`) real dual-camera pairs (`1024×1024`), verified as true `×4` bandwidth (`wide` high-frequency energy `0.033%` vs `tele↓4` `0.029%`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ |
|---|---:|---:|---:|---:|---:|
| Bicubic ×4 | **23.649** | **0.7400** | 0.4789 | 0.3128 | 0.0250 |
| FT-EDVR | 23.548 | 0.7368 | 0.4598 | 0.2889 | 0.0258 |
| EDVR-L | 23.282 | 0.7294 | 0.4832 | 0.3004 | 0.0323 |
| **DOVE 5B** *(12/15 clips)* | 21.758 | 0.6905 | **0.3670** | **0.2193** | **0.0158** |
| OSEDiff | 21.159 | 0.6863 | 0.4114 | 0.2551 | 0.0290 |

Here the conclusion **reverses**: clean-domain EDVR falls below bicubic (`−0.37 dB`), while DOVE leads LPIPS (`−23.4%`), DISTS (`−29.9%`), and tLP (`−36.7%`).

### 3.4 REDS-Real — Paired 2nd-Order Real-World Degradation (30 clips × 9 frames)

Constructed by applying RealBasicVSR's two-pass degradation pipeline (blur → random resize → Gaussian/Poisson noise → JPEG → video compression) to clean REDS-val GT and downsampling to `GT/4` (frozen manifest SHA256 `8ab95add…`; LR Laplacian energy `15.11` vs `25.64` for clean bicubic LR).

> **Build Note (§3.4–§5 vs. §7–§8):** Sections 3.4, 4.2, and 5.1 report controlled comparisons on the **initial cluster REDS-Real build** (where baseline RealBasicVSR scores `20.822 dB / 0.4881 LPIPS`). Sections 7–8 and our main paper tables (`tab:reds_real`, `tab:adawsi_5reg`) evaluate all methods (including DOVE, OSEDiff, RBV, and RVF) on a **unified single-build local `reds_real_c9` regeneration** (where baseline RealBasicVSR scores `21.305 dB / 0.4674 LPIPS`). All comparisons remain strictly within-build.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | $E_{\text{warp}} - \text{GT}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic ×4 | **21.004** | 0.5019 | 0.7271 | 0.3463 | 0.0744 | **4.994** | −0.763 |
| EDVR-L | 20.916 | 0.4902 | 0.6351 | 0.3577 | 0.0630 | 5.528 | −0.229 |
| FT-EDVR | 20.862 | 0.4840 | 0.6163 | 0.3525 | 0.0631 | 5.738 | −0.019 |
| **RealBasicVSR** | 20.822 | 0.4989 | 0.4881 | 0.2282 | 0.0443 | 6.346 | +0.589 |
| DOVE 5B | 20.856 | **0.5023** | 0.5149 | 0.2392 | 0.0526 | 5.866 | +0.109 |
| OSEDiff | 19.812 | 0.4454 | **0.4771** | 0.2235 | 0.0479 | 10.251 | +4.494 |
| RealBasicVSR → OSEDiff | 19.583 | 0.4747 | 0.5057 | **0.2227** | **0.0392** | 8.352 | +2.595 |

Clean-domain EDVR drops below bicubic (`20.916` vs `21.004 dB`). **RealBasicVSR** preserves fidelity (`−0.18 dB`) while slashing LPIPS by `32.9%` and tLP by `40.5%`. Zero-shot chaining `RealBasicVSR → OSEDiff` degrades both PSNR (`−1.24 dB`) and temporal error (`+0.589 → +2.595`, **4.4× worse**).

### 3.5 No-GT Real-World Benchmarks (VideoLQ & Mobile Footage)

On official **VideoLQ** (50 clips × 5 frames, native resolution), OSEDiff leads NIQE (`4.109`) and MUSIQ (`66.85`) vs EDVR (`5.673 / 55.81`). On 6 contiguous 97-frame VideoLQ clips, **DOVE** achieves the highest DOVER technical (`−0.0715`) and aesthetic (`0.1488`) scores, followed closely by OSEDiff (`−0.0775 / 0.1480`).

---

## 4. Pixel-Space Multi-Frame Fine-Tuning (`UA-RealBasicVSR`)

After M2 Stage A proved that SD 2.1's **8× lossy VAE** incurs a `~11.5/255` round-trip error floor comparable to RealBasicVSR's residual error (see [`NEGATIVE_RESULTS_AND_ABLATIONS.md`](NEGATIVE_RESULTS_AND_ABLATIONS.md)), we eliminated the VAE entirely and fine-tuned **RealBasicVSR** end-to-end in pixel space (`models/ua_realbasicvsr.py`, `experiments/06_realworld_pixel_ft/`).

### 4.1 Architecture & Training Objective

- **Parameter Budget:** `6.29M` total (`image_cleaning` `1.48M` + `spynet` `1.44M` frozen in `eval()` mode; **`3.37M`** trainable in bidirectional `forward_resblocks`, `backward_resblocks`, `fusion`, `upsample1/2`, `conv_hr`, `conv_last`).
- **Multi-Frame End-to-End Window:** 5-frame LR crop (`96×96` → `384×384`, center-cropped to `256×256` HR); supervision applied to the **middle 3 frames (`idx = [1, 2, 3]`)** so both temporal pairs `(2 ← 1)` and `(3 ← 2)` carry gradients through both forward and backward propagation.
- **Composite Loss:**
  $$\mathcal{L}_G = \lambda_{\text{pix}} \mathcal{L}_{\text{Charb}} + \lambda_{\text{dists}} \mathcal{L}_{\text{DISTS}} + \lambda_{\text{temp}} \mathcal{L}_{\text{temp}}^{\text{occ}} + \lambda_{\text{adv}} \mathcal{L}_{\text{RaGAN}}$$
  where $\mathcal{L}_{\text{temp}}^{\text{occ}}$ uses frozen SpyNet flow with forward-backward occlusion masking (`models/warp.py`, threshold `3.0 px`), and $\mathcal{L}_{\text{RaGAN}}$ uses a per-pixel SN-UNet discriminator (`lr_G = 3e-5`, `lr_D = 1e-4`, 1,500 steps, peak VRAM `5.76 GB`).
- **8-Point Pre-Training Self-Check (`results/06_realworld_pixel_ft/selfcheck/selfcheck_rbv.json`):** Verified `max|d| = 0.0000e+00` step-0 equivalence, exact freeze audit (`3.37M` trainable), `-77%` warp residual reduction, strict `< 3e-8` batch mean alignment between uniform and uncertainty-weighted arms, stable `adv_d ≈ 0.693`, and bit-exact checkpoint resume.

### 4.2 Three Training Arms on REDS-Real (30 clips × 270 frames)

| Arm | Spatial Loss Weighting | $(\lambda_{\text{pix}}, \lambda_{\text{dists}}, \lambda_{\text{adv}}, \lambda_t)$ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RealBasicVSR (step-0) | — | — | 20.8220 | 0.4989 | 0.48810 | 0.22820 | **0.0443** | **6.3458** |
| **`B1_uniform`** | Uniform (mean-aligned) | `(0.50, 0.15, 0.003, 0.30)` | 20.5826 | 0.4489 | **0.45727** | **0.16590** | 0.0564 | 6.5346 |
| `B2_uncertain` | Training-time $U_1$ (mean-aligned) | `(0.50, 0.15, 0.003, 0.30)` | 20.5458 | 0.4479 | 0.46135 | 0.16605 | 0.0558 | 6.5964 |
| `B2b_perc_boost` | Training-time $U_1$ (high perc) | `(0.35, 0.25, 0.005, 0.20)` | 20.2682 | 0.4258 | 0.45427 | 0.16091 | 0.0509 | 7.8002 |

**Regional Decomposition (`results/06_realworld_pixel_ft/metrics/regions.json`, `flat`: $u \le 0.25$, `textured`: $u \ge 0.75$):**

| Model | Region | PSNR ↑ | $E_{\text{warp}}$ ↓ | HF Energy | GT HF Energy |
|---|---|---:|---:|---:|---:|
| RealBasicVSR | flat / textured | **24.187** / 15.988 | **3.919** / 13.056 | **8.861** / 77.530 | 33.738 / 102.593 |
| **`B1_uniform`** | flat / textured | 23.786 / **16.037** | 4.266 / **10.971** | 20.580 / 84.253 | 33.738 / 102.593 |
| `B2_uncertain` | flat / textured | 23.798 / 15.944 | 4.228 / 11.428 | 20.209 / 88.638 | 33.738 / 102.593 |
| `B2b_perc_boost` | flat / textured | 23.581 / 15.583 | 4.827 / 13.780 | 24.213 / 102.600 | 33.738 / 102.593 |

**Insight:** In textured regions, `B1_uniform` improves **both** PSNR (`+0.049 dB`) and temporal consistency (`E_warp` **−16.0%**, `13.056 → 10.971`). The entire `−0.24 dB` global PSNR cost originates from elevated high-frequency energy in flat regions. Training-time $U_1$ weighting (`B2`) reduces flat HF by only `1.8%` while pushing textured GAN weight to `1.0` under strict mean alignment—worsening textured $E_{\text{warp}}$ (`11.428` vs `10.971`).

---

## 5. Stage 2: Zero-Training Same-Domain Output Interpolation & Spatial Ablation

Because `B1_uniform` and baseline RealBasicVSR share the exact same architecture, degradation domain, and pixel grid, output-level interpolation $Y = (1 - W) \odot Y_{\text{RBV}} + W \odot Y_{\text{B1}}$ introduces zero phase mismatch and requires zero additional training.

### 5.1 Complete Pareto Sweep: Uniform Output Interpolation vs Uncertainty-Mapped Blending (30 clips × 270 frames)

Across all 270 frames, $U_1$ is heavily right-skewed (median `0.208`, `58.1%` of pixels $< 0.25$), while $|Y_{\text{B1}} - Y_{\text{RBV}}|$ concentrates in textures (`15.96/255` vs `4.11/255` in flat regions). All 6 metrics below are verified directly from `results/06_realworld_pixel_ft/metrics/*/metrics.json`:

| Variant | Weight Rule $W$ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | Beats RBV (All 4) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| RealBasicVSR | `0` | 20.8220 | 0.4989 | 0.48810 | 0.22820 | 0.0443 | 6.3458 | Baseline |
| `B1_uniform` | `1` | 20.5826 | 0.4489 | 0.45727 | **0.16590** | 0.0564 | 6.5346 | No |
| `blend_binary` | $\mathbb{1}[U_1 \ge 0.5]$ | 20.7996 | 0.4931 | 0.49092 | 0.20984 | **0.0416** | 6.2052 | No |
| `blend_sq` | $U_1^2$ | 20.9006 | **0.5007** | 0.48614 | 0.21097 | 0.0467 | 5.8172 | No |
| `blend_norm` | $(U_1 - p_{10})/(p_{90} - p_{10})$ | 20.8374 | 0.4952 | 0.47880 | 0.19344 | 0.0488 | 5.7883 | No |
| `blend_raw` | $U_1$ | 20.8906 | 0.4989 | 0.47798 | 0.19831 | 0.0516 | 5.6370 | No |
| **`blend_sqrt`** | $\sqrt{U_1}$ *(mean 0.5079)* | 20.8352 | 0.4897 | 0.46444 | 0.18056 | 0.0567 | 5.6627 | **Yes (Zero-Free-Param)** |
| `const_a300` | Fixed `0.3` | 20.9602 | 0.5002 | 0.46990 | 0.21061 | 0.0549 | 5.6944 | **Yes** |
| `const_a400` | Fixed `0.4` | **20.9636** | 0.4965 | 0.46350 | 0.19947 | 0.0573 | 5.6251 | **Yes** |
| **`const_05`** | Fixed `0.5` | 20.9564 | 0.4913 | 0.45900 | 0.18927 | 0.0588 | **5.6207** | **Yes (Recommended Pareto)** |
| **`const_a600`** | Fixed `0.6` | 20.9124 | 0.4845 | 0.45615 | 0.18047 | 0.0595 | 5.6854 | **Yes (Perceptual Pareto)** |
| `const_a700` | Fixed `0.7` | 20.8586 | 0.4768 | **0.45492** | 0.17397 | 0.0593 | 5.8125 | **Yes** |
| `const_sqrt` | Per-frame `mean(sqrt(U1))` | 20.9434 | 0.4903 | 0.45940 | 0.18793 | 0.0586 | 5.6413 | **Yes** |

**Key methodological & ablation findings:**
1. **Same-domain output interpolation (analogous to output-space Model Soup) drives the 4-metric Pareto win.** Every uniform mixing ratio $\alpha \in [0.3, 0.7]$ simultaneously beats baseline RealBasicVSR on PSNR, LPIPS, DISTS, and $E_{\text{warp}}$. In particular, **`const_05` ($\alpha = 0.5$)** improves PSNR by `+0.134 dB`, cuts LPIPS by `−5.96%`, cuts DISTS by `−17.06%`, and lowers $E_{\text{warp}}$ by `−11.43%` (`5.621`, even smoother than GT `5.757`), while **`const_a600` ($\alpha = 0.6$)** even surpasses standalone `B1_uniform` on LPIPS (`0.4562` vs `0.4573`) while keeping PSNR `+0.090 dB` above baseline!
2. **Spatial uncertainty ablation (`blend_sqrt` vs mean-matched `const_sqrt`):** Removing spatial structure while matching the exact per-frame mean weight reveals that `blend_sqrt` wins **0/30** clips on PSNR, **4/30** on LPIPS, **11/30** on $E_{\text{warp}}$, and **27/30** on DISTS. Regionally, `blend_sqrt` loses **−0.2945 dB** in textured regions (`15.985` vs `16.280 dB`) while gaining only `+0.0374 dB` in flat regions.
3. **Recommended Operating Points:**
   - **`const_05` / `const_a600` (Uniform Same-Domain Interpolation):** Primary recommended operating points—strictly stronger on the PSNR–LPIPS–$E_{\text{warp}}$ Pareto frontier and strictly positive cross-domain on MVSR4x (§6.1).
   - **`B1_uniform` (Standalone Stage 1):** Strongest standalone single-pass DISTS (`0.1659`) and VideoLQ MUSIQ (`59.35`).
   - **`blend_sqrt` ($W = \sqrt{U_1}$):** Zero-free-parameter variant beating RBV on all 4 metrics and winning `27/30` clips on DISTS over `const_sqrt`.

---

## 6. Cross-Domain Generalization

Trained solely on 20 REDS `train_sample_sharp` clips with synthetic 2nd-order degradation, evaluated zero-shot on two completely unseen real-world datasets:

### 6.1 MVSR4x (15 clips × 5 frames, Real Dual-Camera, Paired GT)

| Method | PSNR ↑ | LPIPS ↓ | DISTS ↓ | $E_{\text{warp}}$ ↓ | Delta vs RealBasicVSR |
|---|---:|---:|---:|---:|---|
| RealBasicVSR | 22.0737 | 0.39479 | 0.24342 | **2.8558** | Baseline |
| `B1_uniform` (Stage 1) | 22.1692 | 0.43703 | 0.24705 | 3.0395 | PSNR **+0.096 dB** / LPIPS **+10.69%** (12/15 worse) |
| `blend_sqrt` (Stage 2, $\overline{\sqrt{U_1}}=0.482$) | 22.2589 | 0.39608 | 0.23667 | — | PSNR **+0.185 dB** / LPIPS +0.33% / DISTS −2.77% |
| **`const_05` (Stage 2, $\alpha=0.5$)** | **22.2633** | **0.39290** | **0.23501** | — | **PSNR +0.190 dB / LPIPS −0.48% / DISTS −3.45% (All 3 positive)** |

**Cross-domain insight:** Standalone `B1_uniform` generalizes positively on fidelity (`+0.096 dB`) but oversharpens perceptually (`+10.69%` LPIPS) because MVSR4x's optical degradation is milder than REDS-Real's 2nd-order degradation. Applying **Stage 2 uniform output interpolation (`const_05`)** doubles the PSNR gain to **`+0.190 dB`** while flipping LPIPS to **`−0.48%`** and DISTS to **`−3.45%`**—achieving simultaneous improvement across all three metrics on completely unseen real dual-camera hardware, and independently confirming that uniform interpolation outperforms spatial $U_1$ weighting (`blend_sqrt`) cross-domain as well.

### 6.2 VideoLQ (50 clips, Real Internet Videos, No GT)

| Method | MUSIQ ↑ | HR $E_{\text{warp}}$ ↓ | Notes |
|---|---:|---:|---|
| RealBasicVSR (step-0) | 48.133 | 33.962 | Severe `−11.54` drop vs raw LR input (`59.674`) |
| **`B1_uniform`** | **59.347** | **32.882** | Recovers **+11.21 MUSIQ** and improves HR $E_{\text{warp}}$ by **−3.18%** vs RBV |
| `B2_uncertain` | 59.128 | 33.030 | Slightly trails `B1` on both axes |
| `B2b_perc_boost` | 60.830 | 33.723 | Highest MUSIQ (`+1.16` over raw input) but loses cross-domain PSNR on MVSR4x (`−0.256 dB`) |

*(Note: Raw LR input $E_{\text{warp}}$ (`29.397`) is measured at `1×` resolution and is not directly comparable to `4×` HR $E_{\text{warp}}$; see [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md) §1.5.)*

---

## 7. Weight-Space vs. Output-Space Interpolation (Zero-Overhead Single-Pass Study)

To eliminate the $2\times$ inference cost of Stage-2 output blending (`104.9 ms/frame`) and $3\times$ cost of spatial $\sqrt{U_1}$ blending (`157.7 ms/frame`), we audited linear weight-space interpolation $\theta(\alpha_{\text{prop}}, \alpha_{\text{head}}) = \theta_{\text{RBV}} + \alpha_{\text{prop}}\Delta\theta_{\text{prop}} + \alpha_{\text{head}}\Delta\theta_{\text{head}}$ (`experiments/06_realworld_pixel_ft/eval_weight_interp.py`, `eval_wsi_cross.py`, `bench_wsi_speed.py`; results in `results/06_realworld_pixel_ft/metrics/weight_interp/`).

### 7.1 Controlled Same-Build REDS-Real Comparison & Functional Decoupling

Because RealBasicVSR has **no BatchNorm layers**, frozen modules (`image_cleaning`, `spynet`) exhibit exact `0.0` drift, and the `3.37M` trainable parameters shift by only **`2.33%` relative $\ell_2$ norm** (`conv_last` `5.96%`, `conv_hr` `4.38%`, `fusion` `2.80%`, `forward_resblocks` `2.45%`, `upsample2` `2.35%`, `backward_resblocks` `2.19%`, `upsample1` `2.03%`).

| Variant ($\alpha_{\text{prop}}, \alpha_{\text{head}}$) | Latency (720p, RTX 5070) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 4-Axis Win |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| RealBasicVSR `(0, 0)` | 52.5 ms/f (19.1 FPS) | 21.305 | 0.5111 | 0.4674 | 0.2167 | **0.0338** | 6.056 | Baseline |
| Stage-1 `B1_uniform` `(1, 1)` | 52.5 ms/f (19.1 FPS) | 21.109 | 0.4670 | 0.4359 | **0.1573** | 0.0461 | 6.074 | No |
| Output blend ($\alpha=0.5$, 2-pass) | 104.9 ms/f (9.5 FPS) | **21.473** | 0.5066 | 0.4394 | 0.1801 | 0.0456 | **5.249** | Yes |
| Spatial `blend_sqrt` (3-pass) | 157.7 ms/f (6.3 FPS) | 21.357 | 0.5057 | 0.4442 | 0.1720 | 0.0442 | 5.268 | Yes |
| Uniform WSI `(0.5, 0.5)` (1-pass) | **52.5 ms/f (19.1 FPS)** | 21.252 | 0.4918 | 0.4252 | 0.1793 | 0.0394 | 6.002 | No |
| Uniform WSI `(0.6, 0.6)` (1-pass) | **52.5 ms/f (19.1 FPS)** | 21.234 | 0.4873 | **0.4241** | 0.1727 | 0.0410 | 5.991 | No |
| Prop only `(1.0, 0.0)` (1-pass) | 52.5 ms/f | 20.797 | 0.4573 | 0.4209 | 0.1695 | 0.0471 | 6.636 | No |
| Head only `(0.0, 1.0)` (1-pass) | 52.5 ms/f | **21.505** | **0.5159** | 0.4794 | 0.2105 | 0.0351 | 5.612 | No |
| **Decoupled WSI `(0.3, 1.0)` (1-pass)** | **52.5 ms/f (19.1 FPS)** | **21.431** | 0.5038 | 0.4477 | 0.1838 | 0.0355 | **5.723** (<GT) | **Yes (1-pass!)** |
| **Decoupled WSI `(0.5, 1.0)` (1-pass)** | **52.5 ms/f (19.1 FPS)** | **21.360** | 0.4937 | **0.4354** | **0.1710** | 0.0387 | **5.812** | **Yes (1-pass!)** |

### 7.2 Key Findings
1. **Ensemble Variance vs. Phase Coherence:** 2-pass output blending drops textured Laplacian energy by `−17.3%` (`82.5 → 68.2` vs GT `99.0`), boosting PSNR (`30/30` clips) and suppressing $E_{\text{warp}}$ (`30/30` clips) via pixel-level variance reduction, whereas 1-pass uniform WSI retains sharp phase-coherent textures (`86.2`), winning `24/30` clips on LPIPS, `18/30` on DISTS, and `26/30` on formal tLP.
2. **Functional Decoupling → Zero-Overhead 4-Axis Win:** Keeping 100% of the fine-tuned upsampling head (`0.34M`, fidelity & warp stability) while interpolating bidirectional propagation (`3.04M`, perceptual sharpness) to $\alpha_{\text{prop}} \in [0.3, 0.6]$ achieves a **1-pass 4-axis Pareto win at exact `2.00×` speedup (`19.06 FPS`, `1.29 GB` peak VRAM)**.
3. **Cross-Domain Behavior:** On blind **VideoLQ** (50 clips), 1-pass decoupled `WSI(0.5, 1.0)` strictly dominates 2-pass output blending on **both** MUSIQ (`54.52` vs `52.47`, `42/50`, $p=5.0\times 10^{-8}$) and HR $E_{\text{warp}}$ (`33.11` vs `33.23`, `36/50`, $p=1.2\times 10^{-3}$). On mild-blur **MVSR4x** (15 clips), static 1-pass `WSI(0.4, 1.0)` achieves higher PSNR (`22.276 dB`, `+0.203 dB`, `13/15`, $p=4.3\times 10^{-4}$) and improves DISTS/$E_{\text{warp}}$ while trailing 2-pass `Out(0.5)` on LPIPS (`0.3928`); as shown in [`ADAPTIVE_DECOUPLED_WSI.md`](ADAPTIVE_DECOUPLED_WSI.md), throttling $\alpha_{\text{prop}}\!\to\!0$ (`p000_h100`, `0.3886`) and adding 200-step **`Head Re-Cal`** (`0.3883`) or **`AdaSoup-ReCal (zero)`** (`0.3861`) subsequently break this 1-pass MVSR4x LPIPS barrier.

---

## 8. Unified Single-Build Baselines, 5×5 Decoupling Grid, 5,000-Step Horizon Ablation & 100-Frame Stability

To eliminate cross-build discrepancies and stress-test decoupled WSI, we ran four additional audited studies (`eval_wsi_grid_and_stats.py`, `eval_long100_wild.py`, `run_horizon_ablation.py`, `run_s11_unified_reds_real.py` + `score_s11_unified.py`):

1. **Unified Single-Build REDS-Real External Priors (`unified_external_baselines.json`):** Running official zero-shot **DOVE 5B** (`978 ms/f` / `1.02 FPS` on RTX 4090), **OSEDiff 1.3B** (`439 ms/f` / `2.28 FPS`), and **RBV → OSEDiff** on the exact same local `reds_real_c9` build (GT $E_{\text{warp}}=5.757$) yields:
   - *Bicubic ×4*: PSNR `21.461`, SSIM `0.5120`, LPIPS `0.7186`, DISTS `0.3376`, tLP `0.0622`, $E_{\text{warp}}$ `4.781`
   - **DOVE 5B**: PSNR `21.328`, SSIM `0.5155`, LPIPS `0.4977`, DISTS `0.2321`, tLP `0.0423`, $E_{\text{warp}}$ `5.688`
   - **OSEDiff 1.3B**: PSNR `20.036`, SSIM `0.4409`, LPIPS `0.4587`, DISTS `0.2074`, tLP `0.0472`, $E_{\text{warp}}$ `10.782`
   - **RBV → OSEDiff**: PSNR `19.915`, SSIM `0.4814`, LPIPS `0.4814`, DISTS `0.2082`, tLP `0.0329`, $E_{\text{warp}}$ `8.289`
   - Against these same-build priors, 2-pass `Output blend (0.5)` exceeds Bicubic PSNR (`21.473 > 21.461 dB`) and significantly beats DOVE 5B on all 4 axes, while 1-pass `Decoupled WSI (0.5, 1.0)` (`19.1 FPS` on RTX 5070, `18.7×` faster than DOVE on 4090) beats DOVE 5B by `−12.5%` LPIPS (`29/30`, $p=3.7\times 10^{-9}$) and OSEDiff by `+1.324 dB` PSNR (`30/30`, $p=1.9\times 10^{-9}$) and `−46.1%` $E_{\text{warp}}$ (`30/30`).
2. **Full 5×5 Functional Decoupling Grid (`grid_2d_and_stats.json`, `results/figures/realworld_vsr/wsi_2d_heatmap.png`):** Across $\alpha_{\text{prop}}, \alpha_{\text{head}} \in \{0, 0.25, 0.5, 0.75, 1.0\}$, **0/5** diagonal uniform-WSI points win all 4 axes, whereas **all 5** 1-pass 4-axis wins lie strictly in the decoupled $\alpha_{\text{head}} > \alpha_{\text{prop}}$ upper triangle.
3. **5,000-Step Training Horizon Ablation (`horizon_ablation.json`, `results/figures/realworld_vsr/horizon_ablation.png`):** Relative $\ell_2$ drift grows `1.72%` (500) → `3.11%` (1,500) → `4.05%` (3,000) → `4.45%` (5,000). Both in-domain 1-pass `WSI(0.5, 1.0)` (PSNR `21.418 → 21.354 → 21.331 → 21.305`, LPIPS `0.4373 → 0.4324 → 0.4470 → 0.4504`, $E_{\text{warp}}$ `5.579 → 5.757 → 5.893 → 6.041`) and unseen MVSR4x `Out(0.5)` LPIPS (`0.3881 → 0.3828 → 0.4005 → 0.4026` vs RBV `0.3952`) peak at **500–1,500 steps**, proving short-horizon fine-tuning is a structural optimum rather than a compute compromise.
4. **100-Frame Handheld Long-Horizon Stability (`long100_wild.json`, `results/figures/realworld_vsr/long100_stability.png`, `demos/realworld_vsr/wild_E_100f_wsi_demo2x2.mp4`):** Over 5 unseen handheld videos × 100 contiguous frames (`500` frames, `495` transitions, GT $E_{\text{warp}}=3.061$), 1-pass `WSI(0.3, 1.0)` beats 2-pass `Out(0.5)` on PSNR (`21.470` vs `21.461`), LPIPS (`0.4184` vs `0.4237`), and DISTS (`0.2102` vs `0.2176`) with zero cumulative drift over 100 frames (late-minus-early LPIPS matches RBV within `0.0005`).
