# Input-Adaptive Decoupled Weight-Space Interpolation (AdaWSI-Phys)

> **Branch**: `exp/adaptive-decoupled-wsi` (isolated exploration on top of the complete CVPR baseline in `refactor/paper-repo`)
> **Hardware**: RTX 4090 (`s11`), single-pass in-place GPU weight synthesis (`DecoupledWeightSlider`)

---

## 1. Motivation: Closing the Loop Between the 5-Regime Degradation Spectrum and Decoupled WSI

Our main paper established two pillars: (i) across a five-regime degradation spectrum, the optimal restoration strategy depends strongly on effective degradation severity; and (ii) during short-horizon pixel-space fine-tuning, temporal propagation ($\Delta\theta_{\text{prop}}$) and the pixel-shuffle upsampling head ($\Delta\theta_{\text{head}}$) specialize orthogonally across both bidirectional CNN (`RealBasicVSR`, 6.29M) and unidirectional Transformer (`RealViformer`, 5.82M).

However, a **single fixed** propagation ratio $\alpha_{\text{prop}}$ cannot be simultaneously optimal across all degradation regimes:
- **Unseen dual-camera optical blur (`MVSR4x`)**: Phase 0 reveals that **head-only `p000_h100` ($\alpha_{\text{prop}}=0, \alpha_{\text{head}}=1$)** achieves a strict **1-pass 4-axis win** on RealBasicVSR (`PSNR 22.353 (+0.280 dB)`, `SSIM 0.7157`, `LPIPS 0.3886 (-1.56%)`, `DISTS 0.2387`, `E_warp 2.759 (-9.0%)`), even beating 2-pass `out50` (`LPIPS 0.3926`). Turning on $\alpha_{\text{prop}} \ge 0.3$ monotonically degrades MVSR4x LPIPS (`0.3886 → 0.4364`).
- **Clean & mild 1st-order optical regimes (`REDS-Bicubic`, `REDS-Mild`)**: optimal $\alpha_{\text{prop}} \approx 0.20\text{--}0.30$ (peak PSNR `+0.22 dB`, formal tLP `-17%` to `-28%`).
- **Heavy compressed 2nd-order & blind wild video (`REDS-Real`, `VideoLQ`)**: optimal $\alpha_{\text{prop}} \approx 0.45\text{--}0.60$ (`LPIPS -6.1% to -7.2%`, `MUSIQ +5.5 to +6.5`).

**Core Idea**: Keep $\alpha_{\text{head}} \equiv 1.0$ and dynamically slide $\alpha_{\text{prop}}(X) \in [0, \alpha_{\max}]$ **in-place on GPU** before each clip/chunk using a zero-extra-network physical degradation probe. Because $\theta_0$ and $\Delta\theta_{\text{prop}}$ occupy only `25.7–33.4 MB` on GPU, switching weights takes **`0.72–0.95 ms`** (end-to-end probe + switch overhead **`1.14%–1.28%`** at 720p, preserving **`36.4 FPS`** on RTX 4090).

---

## 2. Two-Axis Dimensionless Degradation Phase Space (Phase 0 Audit)

Auditing 25+ input probes across 155 clips spanning 5 regimes (`reds_bicubic`, `reds_mild`, `mvsr4x`, `reds_real`, `videolq`) exposes why a naive internal residual probe fails and what actually governs optimal $\alpha_{\text{prop}}$:

1. **Why naive `image_cleaning` residual (`clean_l1`) fails**: RealBasicVSR's `image_cleaning` reacts aggressively to **pure uncompressed optical blur** (`MVSR4x clean_l1 = 0.0198`, `clean_sharp_ratio = 1.507` — already sharpening edges by `+51%`!), even stronger than on compressed `REDS-Real` (`clean_l1 = 0.0191`). Consequently, a monotonic `clean_l1` router misclassifies MVSR4x as heavy degradation (`a = 0.44`) and causes severe double over-sharpening.
2. **Resolution-invariant 2D physical phase space** ([`fig_adawsi_phase_space.png`](../results/figures/adaptive_wsi/fig_adawsi_phase_space.png)):
   - **Compression blockiness (`blockiness_8`)**: dimensionless ratio of 8×8 block-boundary gradients to interior gradients. Cleanly isolates compressed regimes (`REDS-Real = 1.486`, `VideoLQ = 1.069`) from uncompressed optical capture (`REDS-Bicubic = 1.005`, `REDS-Mild = 1.004`, `MVSR4x = 1.009`); top paired-regime physics predictor on both backbones ($\rho = +0.418, p = 9.2\times 10^{-6}$ on RBV; $\rho = +0.363, p = 1.4\times 10^{-4}$ on RVF).
   - **Optical sharpness support (`sharp_ratio = |Lap| / |Sobel|`)**: isolates severe uncompressed optical PSF blur (`MVSR4x = 1.124`, over-sharpening danger zone) from sharp/mild optical inputs (`1.92–2.16`).

This yields the **2-probe monotonic physical law (`AdaWSI-Phys`)**:
$$\alpha_{\text{prop}}(q, b_8) = \operatorname{clip}\!\left(\frac{a_{\text{opt}}}{1 + \exp\!\big(-(q - q_0)/\tau_q\big)} + a_{\text{comp}}\Big(1 - \exp\!\big(-\max(0, b_8 - b_0)/\tau_c\big)\Big),\; 0,\; \alpha_{\max}\right)$$
where $q = \text{sharp\_ratio}$ and $b_8 = \text{blockiness}_8$.

<p align="center">
  <img src="../results/figures/adaptive_wsi/fig_adawsi_phase_space.png" width="96%"/>
</p>

---

## 3. Zero-Leakage 5-Regime Evaluation & Honest Controls (Phase 1 & Phase 1b)

All routers in Phase 1 are calibrated/trained **strictly on the 20 `REDS-train` clips** under 6 synthetic regimes (`tr_bicubic`, `tr_opt_mild`, `tr_opt_heavy`, `tr_v0`, `tr_v1`, `tr_v2`) with **zero access to any test clip** and **zero resolution/motion dataset cheats**. Every test metric below is from **true 1-pass GPU inference** via `DecoupledWeightSlider`.

### 3.1 RealBasicVSR (Bidirectional CNN, 6.29M — `36.4 FPS` @ 720p, overhead `1.14%`)

| Method | $U_{\text{5reg}}$ ↑ | MVSR4x PSNR ↑ | MVSR4x LPIPS ↓ | REDS-Real PSNR ↑ | REDS-Real LPIPS ↓ | VideoLQ MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot Base `(0, 0)` | +0.000 | 22.074 | 0.3948 | 21.305 | 0.4674 | 48.110 |
| Fixed `p000_h100` (1×) | +0.148 | **22.353** | **0.3886** | **21.505** | 0.4794 | 47.076 |
| Fixed `p030_h100` (1×) | +1.606 | 22.295 | 0.4125 | 21.431 | 0.4477 | 51.680 |
| Fixed `p050_h100` (1×) | +1.192 | 22.260 | 0.4235 | 21.360 | **0.4354** | **54.508** |
| 2-pass `Out(0.5)` (2×) | +0.589 | 22.255 | 0.3926 | 21.473 | 0.4394 | 52.464 |
| `CleanOnly` (`clean_l1`) | +1.543 | 22.267 | 0.4203 | 21.383 | 0.4383 | 53.433 |
| `AdaWSI-Ridge` (10 feats) | +1.502 | 22.255 | 0.4255 | 21.382 | 0.4378 | 54.622 |
| `AdaWSI-MLP` (5-fold ens.) | +1.567 | 22.258 | 0.4242 | 21.381 | 0.4385 | 54.624 |
| `Const-Mean` Ctrl ($\bar\alpha=0.410$) | +1.471 | 22.274 | 0.4190 | 21.392 | 0.4397 | 53.299 |
| `Shuffled-Ada` Ctrl | +1.432 | 22.276 | 0.4170 | 21.388 | 0.4409 | 53.087 |
| **`AdaWSI-Phys` [TrainCal] (1×)** | **+1.765** | 22.304 | 0.4083 | 21.368 | 0.4363 | 53.617 |
| **`AdaWSI-Phys-Zero` [0-fit] (1×)** | — | 22.337 | 0.3991 | 21.380 | 0.4380 | 51.600 |

### 3.2 RealViformer (Unidirectional Transformer, 5.82M — `36.4 FPS` @ 720p, overhead `1.28%`)

| Method | $U_{\text{5reg}}$ ↑ | MVSR4x PSNR ↑ | MVSR4x LPIPS ↓ | REDS-Real PSNR ↑ | REDS-Real LPIPS ↓ | VideoLQ MUSIQ ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot Base `(0, 0)` | +0.000 | **22.732** | 0.3814 | 21.391 | 0.4365 | 46.054 |
| Fixed `p000_h100` (1×) | +0.670 | 22.689 | 0.3854 | 21.426 | 0.4374 | 47.019 |
| Fixed `p030_h100` (1×) | +1.729 | 22.584 | 0.3869 | 21.444 | 0.4174 | 50.295 |
| Fixed `p050_h100` (1×) | +1.933 | 22.507 | 0.3879 | 21.404 | **0.4099** | **52.529** |
| 2-pass `Out(0.5)` (2×) | +0.975 | 22.751 | **0.3639** | **21.512** | 0.4280 | 50.615 |
| `CleanOnly` (`clean_l1`) | +1.923 | 22.530 | 0.3876 | 21.422 | 0.4115 | 51.854 |
| `AdaWSI-Ridge` (10 feats) | +1.931 | 22.530 | 0.3876 | 21.417 | 0.4110 | 51.954 |
| `AdaWSI-MLP` (5-fold ens.) | +1.956 | 22.547 | 0.3868 | 21.412 | 0.4107 | 51.816 |
| `Const-Mean` Ctrl ($\bar\alpha=0.421$) | +1.907 | 22.537 | 0.3874 | 21.426 | 0.4121 | 51.646 |
| `Shuffled-Ada` Ctrl | +1.884 | 22.533 | 0.3873 | 21.417 | 0.4124 | 51.675 |
| **`AdaWSI-Phys` [TrainCal] (1×)** | **+2.097** | 22.628 | 0.3855 | 21.406 | 0.4104 | 51.997 |
| **`AdaWSI-Phys-Zero` [0-fit] (1×)** | — | 22.676 | 0.3852 | 21.416 | 0.4125 | 50.181 |

### 3.3 Statistical Significance & Key Scientific Insights
1. **Strict Honest-Attribution Wins on Both Backbones**:
   - **RBV**: `AdaWSI-Phys` beats its exact global mean-matched constant `Const-Mean` (`p = 2.13 × 10⁻³`, winning **simultaneously** on MVSR4x LPIPS `11/15 p=0.0125`, REDS-Real LPIPS `25/30 p=6.92 × 10⁻⁶`, and VideoLQ MUSIQ `36/50 p=3.10 × 10⁻³`) and `Shuffled-Ada` (`p = 3.12 × 10⁻³`).
   - **RVF**: `AdaWSI-Phys` beats `Const-Mean` (`93/155, p = 8.04 × 10⁻⁴`, winning REDS-Real LPIPS `25/30 p=1.89 × 10⁻⁴`, VideoLQ MUSIQ `40/50 p=2.43 × 10⁻⁵`, and MVSR4x PSNR `+0.091 dB` / tLP `-12.5%`) and `Shuffled-Ada` (`p = 1.28 × 10⁻²`).
2. **Why Physical Inductive Bias Beats 10-Feature Learned Routers (`Ridge` / `MLP`)**: Unconstrained routers fitted on `REDS-train` latch onto low `nsr` as a proxy for heavy degradation and misclassify low-noise optical blur (`MVSR4x`) as heavy compression ($\alpha \approx 0.51\text{--}0.54$), whereas the 2-probe monotonic law cannot overfit to `nsr`.
3. **Scene-Memorization Optimism Bias (Phase 1b Audit)**: Calibrating on Stage-1's own memorized `REDS-train` scenes inflates the uncompressed optical oracle (`0.35–0.46`) relative to truly unseen smartphone scenes (`0.08–0.10` vs `0.31–0.39` for compressed tiers — a 4× separation!). Removing this bias via `UnseenCal` or first-principles `AdaWSI-Phys-Zero` throttles MVSR4x all the way down to $\alpha \approx 0.08$, achieving `#1` PSNR on clean/mild REDS (`27.149 / 26.768`), MVSR4x SSIM surpassing 2-pass `out50` (`0.7104` vs `0.7053`), and strict 4-axis wins on REDS-Real on both architectures.

<p align="center">
  <img src="../results/figures/adaptive_wsi/fig_adawsi_5regime_ridge.png" width="98%"/>
</p>

---

## 4. Dynamic 100-Frame Variable-Degradation Streaming Audit (Phase 2)

On 5 unseen handheld 100-frame sequences (500 frames, 495 transitions, `chunk=11`) undergoing mid-video regime switches (`0–32`: clean/mild → `33–65`: heavy H.264 collapse → `66–99`: optical defocus):
- Per-chunk `AdaWSI-Phys` tracks regime shifts in real time (`<1 ms` in-place weight switch) and **beats both fixed `p050_h100` and 2-pass `out50`** in overall LPIPS and DISTS on both backbones.
- **Zero chunk-boundary flicker penalty**: boundary-transition $E_{\text{warp}}$ is lower than `p050_h100` on both architectures (`6.943` vs `7.285` on RBV; `5.996` vs `6.069` on RVF) and lower than zero-shot base (`7.105`) on RBV.

<p align="center">
  <img src="../results/figures/adaptive_wsi/fig_adawsi_dynamic100.png" width="96%"/>
</p>

---

## 5. Reproducibility & Server Cleanup Manifest (`s11`)

- **Code**: [`experiments/07_adaptive_wsi/`](../experiments/07_adaptive_wsi/) (`probes.py`, `weight_slider.py`, `phase0_five_regime_probe.py`, `phase1_calibrate_and_eval.py`, `phase1b_unseen_cal_audit.py`, `phase2_dynamic_stream.py`, `analyze_phase1_stats.py`, `plot_adaptive_wsi.py`)
- **Audited JSONs**: [`results/07_adaptive_wsi/`](../results/07_adaptive_wsi/) (`phase0/`, `phase1/`, `phase1b/`, `phase2/`)
- **Figures**: [`results/figures/adaptive_wsi/`](../results/figures/adaptive_wsi/)
- **Remote Server (`s11`) Footprint**: Strictly isolated under `/mnt/data/aiaa3201_adaptive_wsi` (`1.1 GB` total; existing `~/aiaa3201_unified` untouched and symlinked read-only; no new conda/venv installed on `/`). To reclaim all server space in one command when ready:
  ```bash
  rm -rf /mnt/data/aiaa3201_adaptive_wsi
  ```
