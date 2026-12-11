<div align="center">

# Physics-Guided Adaptive Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution

### Single-Pass Physical Routing (`AdaWSI-Phys`), Head Re-Calibration, and 3-Endpoint Weight Soups Across CNN & Transformer

[![Paper](https://img.shields.io/badge/Paper-CVPR%208%2B2%20PDF-b31b1b.svg)](paper/main.pdf)
[![Paper + Suppl](https://img.shields.io/badge/Paper%20%2B%20Suppl-20p%20PDF-8b0000.svg)](paper/main_with_suppl.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**English**](README.md) | [**中文**](README_zh.md)

[Highlights](#highlights) • [Main Results](#main-results) • [Quickstart](#quickstart) • [Docs & Demos](#documentation--demos) • [Citation](#citation)

</div>

<p align="center">
  <img src="paper/fig/fig_teaser_2row.png" alt="Why single-pass decoupled WSI needs input adaptation on REDS-Real and MVSR4x" width="96%"/>
  <br/>
  <em><strong>Top (Compressed REDS-Real, HF-starved):</strong> 1-pass decoupled WSI (0.5, 1.0) recovers crisp mortar and pipes across CNN RealBasicVSR (36.4 FPS @ 4090) and Transformer RealViformer (44.6 FPS), avoiding 5B DOVE oversmoothing and 1.3B OSEDiff jitter. <strong>Bottom (Optical MVSR4x #263, HF-overshot):</strong> Fixed WSI rings on smooth walls (LPIPS 0.447), whereas <code>AdaWSI-Phys</code>, <code>Head Re-Cal</code>, and <code>AdaSoup-ReCal (zero)</code> remove ringing in one pass (LPIPS 0.385).</em>
</p>

---

## Highlights

Compact pixel-space VSR backbones avoid the latency, jitter, and $8\times$ VAE floor ($\approx 11.5/255$) of billion-parameter diffusion priors, yet perceptual fine-tuning trades fidelity/stability for sharpness and fixed weight-space interpolation (WSI) conflicts across degradation regimes. Across bidirectional CNN **RealBasicVSR** (`6.29M`) and unidirectional Transformer **RealViformer** (`5.82M`), we establish:

- **Cross-Architecture Decoupling & Mechanistic Proof:** Temporal propagation amplifies 25-frame recurrent drift (`+60%–86%`) to inject sharpness and jitter, while the `PixelShuffle` head stays single-frame bounded and restores fidelity/stability—so 1-pass 4-axis wins concentrate in $\alpha_{\text{head}} > \alpha_{\text{prop}}$ (**0/5** diagonal under $E_{\text{warp}}$ on both; **7/8** off-diagonal under tLP on RVF). Verified by PSD forensics, `PixelShuffle` splits, pure **VGG-19** training (**10/10** vs. **0/10** wins), 100% zero-shot smartphone transfer, and a non-recurrent **EDVR-L** control (`0.974×` drift).
- **Physics-Guided 1-Pass `AdaWSI-Phys`:** Two dimensionless LR probes (`sharp_ratio` $q$, $8\times 8$ `blockiness_8` $b_8$, $\approx 2\text{ ms/clip}$) drive an in-place GPU `DecoupledWeightSlider` ($\approx 1\text{ ms/clip}$, **`36.4 FPS` @ 720p RTX 4090**, `1.14%–1.28%` overhead). Achieves top pooled utility $U_{\text{5reg}}$ on both backbones (**`+1.765`** RBV / **`+2.097`** RVF; paired Wilcoxon $p \le 2.1\times 10^{-3}$ & 10k cluster bootstrap CIs $>0$ vs. `Const-Mean`/`Shuffled`) while lowering dynamic 100f boundary $E_{\text{warp}}$ (`7.285 → 6.943` RBV; `6.069 → 5.996` RVF).
- **Breaking the Linear WSI Frontier (`Head Re-Cal` & `AdaSoup-ReCal`):** 200-step Post-WSI **Head Re-Calibration** ($\approx 2\text{ min}$, $1\times$) breaks the 1-pass MVSR4x LPIPS barrier on CNN (`0.3883 < 2-pass 0.3926`) and Transformer (`0.3738 < base 0.3814`). Composing it with 3-endpoint **`AdaSoup-Phys`** yields **`AdaSoup-ReCal (zero)`** (`+1.03–1.11 dB` clean/mild; sharpest REDS-trained 1-pass MVSR4x LPIPS: **`0.3861`** RBV / **`0.3684`** RVF) and **`AdaSoup-Hybrid-ReCal`** (top RVF MVSR4x PSNR **`22.786 dB`** > 2-pass `22.751`).
- **Audited Foundation:** Grounded by a 12-baseline clean REDS-val audit, 5-regime diffusion comparison (OSEDiff/SUPIR/DOVE), two controlled negative pilots (clean routing & SD 2.1 $8\times$ VAE LoRA), a 5,000-step horizon U-curve, and mean-matched ablations.

---

## Main Results

### Five-Regime True 1-Pass Evaluation (155 Clip–Degradation Pairs, RTX 4090)

Each row evaluates a single unmixed configuration across 5 regimes (`90` REDS pairs + `15` unseen dual-camera MVSR4x + `50` blind VideoLQ) at `36.4 FPS` @ 720p (`1.14%–1.28%` overhead).

| Arch | Method [Passes] | REDS-Bicubic PSNR / LPIPS | REDS-Mild PSNR / LPIPS | MVSR4x PSNR / LPIPS | REDS-Real PSNR / LPIPS / $E_{\text{warp}}$ | VideoLQ MUSIQ ↑ |
|---|---|---:|---:|---:|---:|---:|
| **RBV** | Zero-shot Base `(0, 0)` [1×] | 26.923 / 0.1673 | 26.572 / 0.1803 | 22.074 / 0.3948 | 21.305 / 0.4674 / 6.056 | 48.11 |
| RBV | Fixed WSI `(0.5, 1.0)` [1×] | 27.089 / 0.1698 | 26.690 / 0.1800 | 22.260 / 0.4235 | 21.360 / 0.4354 / 5.812 | **54.51** |
| RBV | 2-pass `Out(0.5)` [2×] | 27.315 / 0.1774 | 26.928 / 0.1863 | 22.255 / 0.3926 | 21.473 / 0.4394 / **5.249** | 52.46 |
| RBV | **`AdaWSI-Phys` [1×]** | 27.125 / 0.1687 | 26.736 / 0.1793 | 22.304 / 0.4083 | 21.368 / 0.4363 / 5.805 | 53.62 |
| RBV | `Head Re-Cal (GAN-free, zero)` [1×] | 27.337 / 0.1854 | 26.968 / 0.1974 | 22.438 / 0.3883 | **21.486** / 0.4363 / 5.328 | 49.00 |
| RBV | **3-Endpoint `AdaSoup-Phys` [1×]** | 27.707 / **0.1579** | 27.324 / **0.1684** | 22.455 / 0.4023 | 21.364 / 0.4356 / 5.795 | 51.07 |
| RBV | **`AdaSoup-ReCal (zero)` [1×]** | **28.035** / 0.1740 | **27.636** / 0.1831 | **22.526** / **0.3861** | 21.438 / **0.4327** / 5.421 | 48.59 |
| RBV | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.723 / 0.1582 | 27.335 / 0.1687 | 22.426 / 0.3991 | 21.436 / **0.4327** / 5.432 | 50.06 |
| **RVF** | Zero-shot Base `(0, 0)` [1×] | 26.666 / 0.1494 | 26.350 / 0.1620 | 22.732 / 0.3814 | 21.391 / 0.4365 / 5.279 | 46.05 |
| RVF | Fixed WSI `(0.5, 1.0)` [1×] | 26.849 / 0.1500 | 26.584 / 0.1629 | 22.507 / 0.3879 | 21.404 / **0.4099** / 5.411 | **52.53** |
| RVF | 2-pass `Out(0.5)` [2×] | 27.088 / 0.1607 | 26.803 / 0.1732 | 22.751 / **0.3639** | **21.512** / 0.4280 / **4.666** | 50.62 |
| RVF | **`AdaWSI-Phys` [1×]** | 26.817 / 0.1491 | 26.544 / 0.1620 | 22.628 / 0.3855 | 21.406 / 0.4104 / 5.409 | 52.00 |
| RVF | `Head Re-Cal (GAN-free, zero)` [1×] | 26.865 / 0.1666 | 26.598 / 0.1799 | 22.643 / 0.3738 | 21.456 / 0.4159 / 5.030 | 47.23 |
| RVF | **3-Endpoint `AdaSoup-Phys` [1×]** | 27.488 / **0.1462** | 27.148 / **0.1611** | 22.752 / 0.3804 | 21.407 / 0.4103 / 5.394 | 48.59 |
| RVF | **`AdaSoup-ReCal (zero)` [1×]** | **27.695** / 0.1605 | **27.386** / 0.1759 | 22.691 / **0.3684** | 21.408 / 0.4119 / 5.096 | 46.40 |
| RVF | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.497 / 0.1466 | 27.153 / 0.1616 | **22.786** / 0.3780 | 21.407 / 0.4119 / 5.101 | 47.46 |

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_adawsi_and_recal.png" alt="Physical phase space and breaking the linear WSI frontier on unseen MVSR4x" width="96%"/>
  <br/>
  <em><strong>(a)</strong> Dimensionless probes (<i>q</i>, <i>b</i><sub>8</sub>) separate all 5 regimes under zero-fit <code>AdaWSI-Phys-Zero</code>. <strong>(b, c)</strong> <code>Head Re-Cal</code> and <code>AdaSoup-ReCal</code> leap off the linear WSI ridge on unseen MVSR4x across both CNN and Transformer.</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_mechanistic_proof.png" alt="Three-part mechanistic analysis across CNN, Transformer, and EDVR-L" width="96%"/>
  <br/>
  <em>Three-part mechanistic proof: (a) PSD starvation (REDS-Real) vs. overshoot (MVSR4x); (b) 25-frame recurrent drift (+60%–86%) vs. flat heads and non-recurrent EDVR-L control (0.974×); (c) Exact fidelity/stability flip at <code>PixelShuffle</code>.</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_qualitative_mvsr_vlq.png" alt="Qualitative comparison on unseen MVSR4x and blind VideoLQ" width="96%"/>
  <br/>
  <em>Qualitative comparison (1× pass, RealBasicVSR) on unseen optical MVSR4x (rows 1–2) and blind VideoLQ (rows 3–4).</em>
</p>

<details>
<summary><strong>Expand: Unified REDS-Real vs. 5B DOVE / 1.3B OSEDiff & 5×5 Decoupling Grid</strong></summary>

| Method | Params | ms/f (FPS) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS\* ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 4-Win (tLP) | 4-Win ($E_{\text{warp}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| *Bicubic ×4 (ref.)* | *—* | *—* | *21.461* | *0.5120* | *0.7186* | *0.3376* | *0.0622* | *4.781* | *—* | *—* |
| DOVE (CogVideoX-5B) | ~5B | 978$^\dagger$ (1.02) | 21.328 | **0.5155** | 0.4977 | 0.2321 | 0.0423 | 5.688 | — | — |
| OSEDiff (SD 2.1) | ~1.3B | 439$^\dagger$ (2.28) | 20.036 | 0.4409 | 0.4587 | 0.2074 | 0.0472 | 10.782 | — | — |
| RBV Base `(0, 0)` | 6.29M | 52.5 (19.1) | 21.305 | 0.5111 | 0.4674 | 0.2167 | 0.0338 | 6.056 | Base | Base |
| RBV Output blend `(0.5)` [2×] | 6.29M | 104.9 (9.5) | 21.473 | 0.5066 | 0.4394 | 0.1801 | 0.0456 | 5.249 | No | Yes (2×) |
| **RBV Decoupled WSI `(0.3, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.431 | 0.5038 | 0.4477 | 0.1838 | 0.0355 | 5.723 | No | **Yes (1×)** |
| **RBV Decoupled WSI `(0.5, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.360 | 0.4937 | 0.4354 | 0.1710 | 0.0387 | 5.812 | No | **Yes (1×)** |
| RVF Base `(0, 0)` | 5.82M | 22.4$^\dagger$ (44.6) | 21.391 | 0.5089 | 0.4365 | 0.2271 | 0.0405 | 5.279 | Base | Base |
| RVF Output blend `(0.5)` [2×] | 5.82M | 44.9$^\dagger$ (22.3) | **21.512** | 0.5097 | 0.4280 | 0.1829 | 0.0516 | **4.666** | No | Yes (2×) |
| **RVF Decoupled WSI `(0.3, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.444 | 0.5000 | 0.4174 | 0.1685 | **0.0364** | 5.456 | **Yes (1×)** | No |
| **RVF Decoupled WSI `(0.5, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.404 | 0.4958 | **0.4099** | **0.1540** | 0.0390 | 5.411 | **Yes (1×)** | No |

<sub>*In-loss DISTS (AlexNet LPIPS is fully independent). <sup>†</sup>Measured at 720p on RTX 4090 (standalone RVF reaches 44.6 FPS; 9-frame end-to-end <code>AdaWSI-Phys</code> runs at 36.4 FPS on both RBV and RVF). Unmarked RBV latencies are measured on RTX 5070 (19.1 FPS; 36.4 FPS on RTX 4090).</sub>

<p align="center">
  <img src="results/figures/realworld_vsr/wsi_2d_heatmap.png" alt="Cross-architecture 5x5 functional decoupling grids" width="92%"/>
</p>

</details>

<details>
<summary><strong>Expand: Clean 12-Method REDS-val Benchmark & AIAA3201 Course Coverage</strong></summary>

| Method | Category | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Flow-warp LPIPS ↓ | Formal tLP ↓ | FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Bicubic / Lanczos / +USM | Hand-crafted | 26.403 / 26.546 / 26.642 | 0.7384–0.7517 | 0.4398–0.4861 | 0.0507–0.0642 | 0.0159–0.0281 | 35.62–41.41 |
| EDSR ×4 (DIV2K) | Single-frame CNN | 28.284 | 0.8067 | 0.3087 | 0.0811 | **0.0072** | 16.56 |
| 5-Frame Avg / Flow-Aligned | Multi-frame / Flow | 21.852 / 25.834 | 0.5903 / 0.7195 | 0.6052 / 0.5096 | 0.0893 / **0.0236** | 0.1351 / 0.0437 | 97.15 / 48.67 |
| **EDVR-L ×4 (REDS)** | **Deformable VSR** | **30.904** | **0.8789** | 0.2039 | 0.0647 | 0.0123 | **6.31** |
| TecoGAN ×4 (`--shift 0.375`) | Recurrent GAN VSR | 25.843 | 0.7187 | 0.3337 | 0.0800 | 0.0106 | 40.65 |
| **FT-EDVR (DISTS+RaGAN)** | **Clean-Domain FT** | 30.523 | — | **0.1402** | — | 0.0077 | — |

**AIAA3201 Project 1 Coverage:**
- **Part 1 (§5.1 Baselines):** Bicubic/Lanczos/EDSR/multi-frame/flow-aligned (+ FB occlusion mask) → `experiments/01_baselines/`, [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md)
- **Part 2 (§5.2 SOTA):** EDVR-L (REDS & Vimeo) + TF1 TecoGAN (`--shift 0.375`) → `experiments/02_sota_benchmarks/`
- **Part 3 (§5.3 Exploration):** Uncertainty audit (`U1–U4`), `FT-EDVR`, 5-regime diffusion spectrum, $8\times$ VAE floor proof, cross-architecture decoupled WSI, `AdaWSI-Phys`, `Head Re-Cal`, and `AdaSoup-ReCal` → `models/`, `experiments/04_*`–`07_*`
- **Datasets & Deliverables (§6.1–6.2):** Wild Video (20 clips) + REDS-val + Vimeo-90K + RealVSR + MVSR4x + REDS-Real + VideoLQ; CVPR paper ([`main.pdf`](paper/main.pdf) & [`main_with_suppl.pdf`](paper/main_with_suppl.pdf)) + 34 curated 1080p comparison videos (incl. flagship sliding-wipe showcase [`00_adawsi_showcase_master_1080p.mp4`](demos/adaptive_wsi/00_adawsi_showcase_master_1080p.mp4) & Vimeo-LR [`04_vimeo_lr_mandatory_1080p.mp4`](demos/adaptive_wsi/04_vimeo_lr_mandatory_1080p.mp4)) in [`demos/`](demos/).

</details>

---

## Quickstart

```bash
git clone https://github.com/logiyaxh-droid/aiaa3201-proj.git && cd aiaa3201-proj
pip install -e .                 # Optional: pip install -e ".[iqa,priors]"

# Configure dataset & checkpoint roots (weights/datasets excluded from git)
export VSR_DATA_ROOT=/path/to/project1_video_sr
export VSR_CKPT_ROOT=/path/to/checkpoints
export RBVSR_CKPT=$VSR_CKPT_ROOT/RealBasicVSR_x4.pth
export RBVSR_DATA=/path/to/reds_real_c9
export ADAWSI_WORK_ROOT=/path/to/adawsi_work   # contains assets/{data,ckpts}

# Stage 1: Pixel-space multi-frame fine-tuning (~5.8 GB VRAM, 1,500 steps)
python experiments/06_realworld_pixel_ft/selfcheck_rbv.py
python experiments/06_realworld_pixel_ft/train_rbv_ft.py --name B1_uniform --uniform

# Stage 2: AdaWSI-Phys, Mechanistic Proof, Head Re-Cal & AdaSoup-ReCal (Phase 0–8b)
python experiments/07_adaptive_wsi/phase0_five_regime_probe.py
python experiments/07_adaptive_wsi/phase1_calibrate_and_eval.py
python experiments/07_adaptive_wsi/phase3_head_recal.py
python experiments/07_adaptive_wsi/phase5_mechanistic_probe.py
python experiments/07_adaptive_wsi/phase8a_adasoup_recal_and_visuals.py
```

Full step-by-step reproduction commands and SHA256 checkpoint manifests are in [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md).

---

## Documentation & Demos

```text
aiaa3201-proj/
├── paper/           # CVPR LaTeX source, main.pdf (8+2p), main_with_suppl.pdf (20p)
├── evalkit/         # Unified audited metrics (PSNR/SSIM/LPIPS/DISTS/tLP/Flow-warp/Ewarp)
├── models/          # Standalone RealBasicVSR, UA-RealBasicVSR, occlusion-aware warp
├── experiments/     # 01_baselines ... 06_realworld_pixel_ft, 07_adaptive_wsi, demo_generation
├── results/         # Audited JSON metrics, tables, and publication figures
├── demos/           # 34 curated 1080p comparison videos (incl. high-contrast AdaWSI & Vimeo-LR wipes) + 5 raw sources
├── docs/            # 7 detailed academic technical reports
└── archive/         # Terminated negative pilots preserved for provenance
```

| Resource | Description |
|---|---|
| [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md) | **Flagship report:** `AdaWSI-Phys`, 3-part mechanistic proof + EDVR-L control, `Head Re-Cal`, `AdaSoup-ReCal`, VGG-19 & Wild-ZS audits |
| [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) | Foundational Part 3 narrative: `U1–U4`, `FT-EDVR`, 5-regime spectrum, pixel FT, output & static decoupled WSI |
| [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) | Full 12-method REDS-val, Vimeo-90K, motion stratification, alignment & speed profiling |
| [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) | Metric definitions, tLP vs. Flow-warp LPIPS rank inversion, and implementation audits |
| [`docs/NEGATIVE_RESULTS_AND_ABLATIONS.md`](docs/NEGATIVE_RESULTS_AND_ABLATIONS.md) | All 8 controlled negative/No-Go findings (incl. SD 2.1 $8\times$ VAE floor & spatial routing ablation) |
| [`docs/WILD_VIDEO_STUDY.md`](docs/WILD_VIDEO_STUDY.md) | Handheld Wild Video study (5 smartphone sources × 20 clips × 12 methods) |
| [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) | Dataset specs, SHA256 checkpoint manifests, environment setup & full commands |
| [`demos/`](demos/) | 1080p comparison gallery ([`adaptive_wsi/`](demos/adaptive_wsi/) incl. [`00_adawsi_showcase_master_1080p.mp4`](demos/adaptive_wsi/00_adawsi_showcase_master_1080p.mp4), [`realworld_vsr/`](demos/realworld_vsr/), [`reds_sota/`](demos/reds_sota/), [`wild/`](demos/wild/), [`wild_source/`](demos/wild_source/)) |

---

## Citation

```bibtex
@misc{he2026adawsi,
  title        = {Physics-Guided Adaptive Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution},
  author       = {Guance He and Liuhang Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/logiyaxh-droid/aiaa3201-proj}}
}
```

## Acknowledgments & License

Built upon and evaluated against [BasicSR](https://github.com/XPixelGroup/BasicSR), [TecoGAN](https://github.com/thunil/TecoGAN), [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR), [RealViformer](https://github.com/zzyfd/RealViformer), OSEDiff, SUPIR, DOVE, REDS, Vimeo-90K, RealVSR, MVSR4x, and VideoLQ. Released under the [MIT License](LICENSE).
