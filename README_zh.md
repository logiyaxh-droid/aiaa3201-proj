<div align="center">

# 物理引导的自适应解耦权重空间插值：面向真实世界视频超分辨率

### 跨 CNN 与 Transformer 的单遍物理路由（`AdaWSI-Phys`）、轻量头重校准与三端点权重汤

[![论文](https://img.shields.io/badge/Paper-CVPR%208%2B2%20PDF-b31b1b.svg)](paper/main.pdf)
[![论文含附录](https://img.shields.io/badge/Paper%20%2B%20Suppl-20p%20PDF-8b0000.svg)](paper/main_with_suppl.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**English**](README.md) | [**中文**](README_zh.md)

[核心亮点](#核心亮点) • [主要结果](#主要结果) • [快速开始](#快速开始) • [文档与演示](#文档与演示视频) • [引用](#引用)

</div>

<p align="center">
  <img src="paper/fig/fig_teaser_2row.png" alt="REDS-Real 与 MVSR4x 上静态解耦 WSI 与输入自适应方案视觉对比" width="96%"/>
  <br/>
  <em><strong>上行（压缩退化 REDS-Real，高频匮乏）：</strong>单遍解耦 WSI (0.5, 1.0) 在 CNN RealBasicVSR（4090 上 36.4 FPS）与 Transformer RealViformer（44.6 FPS）上还原清晰砖缝与管道，避开 5B DOVE 过度平滑与 1.3B OSEDiff 闪烁。<strong>下行（光学模糊 MVSR4x #263，高频过冲）：</strong>固定 WSI 在平滑墙面引发振铃裂纹（LPIPS 0.447），而 <code>AdaWSI-Phys</code>、<code>Head Re-Cal</code> 与 <code>AdaSoup-ReCal (zero)</code> 单遍消除伪影（LPIPS 0.385）。</em>
</p>

---

## 核心亮点

轻量化像素空间 VSR 主干可避开十亿级扩散先验的高延迟、闪烁与 $8\times$ VAE 底板（$\approx 11.5/255$），但感知微调常牺牲保真度与稳定性，且固定比例的权重空间插值（WSI）在不同退化域间必然冲突。我们在双向 CNN **RealBasicVSR**（`6.29M`）与单向 Transformer **RealViformer**（`5.82M`）上完成了机理解剖与单遍自适应方案闭环：

- **跨架构解耦与机理解剖**：时序传播沿 25 帧递归链放大特征漂移（`+60%–86%`）以注入锐度与抖动，`PixelShuffle` 上采样头则单帧有界并修复保真与稳定性，因此单遍四轴获胜区集中于 $\alpha_{\text{head}} > \alpha_{\text{prop}}$（$E_{\text{warp}}$ 下两套架构对角线均 **0/5**；RVF 正式 tLP 下 **7/8** 非对角）。经 PSD 频谱取证、`PixelShuffle` 拆分、纯 **VGG-19** 审计（**10/10** vs. **0/10** 胜）、100% 零 REDS 手机实拍迁移及非循环 **EDVR-L** 对照（漂移 `0.974×`）全面确证。
- **物理引导单遍 `AdaWSI-Phys`**：提取两个无量纲 LR 物理探针（光学锐度支持度 $q$、$8\times 8$ 块效应 $b_8$，$\approx 2\text{ ms/clip}$）驱动 GPU 原地权重滑块（$\approx 1\text{ ms/clip}$，**RTX 4090 720p 下 `36.4 FPS`**，总开销 `1.14%–1.28%`）。两套架构均拿下最高五域综合效用 $U_{\text{5reg}}$（**`+1.765`** RBV / **`+2.097`** RVF；Wilcoxon $p \le 2.1\times 10^{-3}$，10k cluster bootstrap 置信区间严格 $>0$），并降低 100 帧动态切域边界 $E_{\text{warp}}$（`7.285 → 6.943` RBV；`6.069 → 5.996` RVF）。
- **突破线性 WSI 前沿（`Head Re-Cal` 与 `AdaSoup-ReCal`）**：200 步 Post-WSI **头重校准**（$\approx 2$ 分钟，$1\times$）攻克 CNN（`0.3883 < 2-pass 0.3926`）与 Transformer（`0.3738 < base 0.3814`）的 1-pass MVSR4x LPIPS 瓶颈。与三端点 **`AdaSoup-Phys`** 组合得到 **`AdaSoup-ReCal (zero)`**（干净/轻退化提 `+1.03–1.11 dB`；创 REDS 训练模型最优单遍 MVSR4x LPIPS：**`0.3861`** RBV / **`0.3684`** RVF）与 **`AdaSoup-Hybrid-ReCal`**（RVF MVSR4x PSNR 达 **`22.786 dB`** > 2-pass `22.751`）。
- **完备实证与负结果审计**：涵盖 12 方法干净域 REDS-val 基准、五域扩散先验对比（OSEDiff/SUPIR/DOVE）、两项受控负结果先导实验（干净域路由与 SD 2.1 $8\times$ VAE LoRA）、5,000 步训练周期 U 形曲线及均值对齐消融。

---

## 主要结果

### 五域完整真单遍评测（155 组片段–退化对，RTX 4090）

每行均为单一未混杂配置在五类退化域（90 组 REDS + 15 组未见双摄 MVSR4x + 50 组盲测 VideoLQ）上的真单遍 GPU 推理结果（`36.4 FPS` @ 720p，开销 `1.14%–1.28%`）。

| 架构 | 方法 [前向遍数] | REDS-Bicubic PSNR / LPIPS | REDS-Mild PSNR / LPIPS | MVSR4x PSNR / LPIPS | REDS-Real PSNR / LPIPS / $E_{\text{warp}}$ | VideoLQ MUSIQ ↑ |
|---|---|---:|---:|---:|---:|---:|
| **RBV** | 零样本基线 `(0, 0)` [1×] | 26.923 / 0.1673 | 26.572 / 0.1803 | 22.074 / 0.3948 | 21.305 / 0.4674 / 6.056 | 48.11 |
| RBV | 固定 WSI `(0.5, 1.0)` [1×] | 27.089 / 0.1698 | 26.690 / 0.1800 | 22.260 / 0.4235 | 21.360 / 0.4354 / 5.812 | **54.51** |
| RBV | 两遍输出混合 `Out(0.5)` [2×] | 27.315 / 0.1774 | 26.928 / 0.1863 | 22.255 / 0.3926 | 21.473 / 0.4394 / **5.249** | 52.46 |
| RBV | **`AdaWSI-Phys` [1×]** | 27.125 / 0.1687 | 26.736 / 0.1793 | 22.304 / 0.4083 | 21.368 / 0.4363 / 5.805 | 53.62 |
| RBV | `Head Re-Cal (GAN-free, zero)` [1×] | 27.337 / 0.1854 | 26.968 / 0.1974 | 22.438 / 0.3883 | **21.486** / 0.4363 / 5.328 | 49.00 |
| RBV | **三端点 `AdaSoup-Phys` [1×]** | 27.707 / **0.1579** | 27.324 / **0.1684** | 22.455 / 0.4023 | 21.364 / 0.4356 / 5.795 | 51.07 |
| RBV | **`AdaSoup-ReCal (zero)` [1×]** | **28.035** / 0.1740 | **27.636** / 0.1831 | **22.526** / **0.3861** | 21.438 / **0.4327** / 5.421 | 48.59 |
| RBV | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.723 / 0.1582 | 27.335 / 0.1687 | 22.426 / 0.3991 | 21.436 / **0.4327** / 5.432 | 50.06 |
| **RVF** | 零样本基线 `(0, 0)` [1×] | 26.666 / 0.1494 | 26.350 / 0.1620 | 22.732 / 0.3814 | 21.391 / 0.4365 / 5.279 | 46.05 |
| RVF | 固定 WSI `(0.5, 1.0)` [1×] | 26.849 / 0.1500 | 26.584 / 0.1629 | 22.507 / 0.3879 | 21.404 / **0.4099** / 5.411 | **52.53** |
| RVF | 两遍输出混合 `Out(0.5)` [2×] | 27.088 / 0.1607 | 26.803 / 0.1732 | 22.751 / **0.3639** | **21.512** / 0.4280 / **4.666** | 50.62 |
| RVF | **`AdaWSI-Phys` [1×]** | 26.817 / 0.1491 | 26.544 / 0.1620 | 22.628 / 0.3855 | 21.406 / 0.4104 / 5.409 | 52.00 |
| RVF | `Head Re-Cal (GAN-free, zero)` [1×] | 26.865 / 0.1666 | 26.598 / 0.1799 | 22.643 / 0.3738 | 21.456 / 0.4159 / 5.030 | 47.23 |
| RVF | **三端点 `AdaSoup-Phys` [1×]** | 27.488 / **0.1462** | 27.148 / **0.1611** | 22.752 / 0.3804 | 21.407 / 0.4103 / 5.394 | 48.59 |
| RVF | **`AdaSoup-ReCal (zero)` [1×]** | **27.695** / 0.1605 | **27.386** / 0.1759 | 22.691 / **0.3684** | 21.408 / 0.4119 / 5.096 | 46.40 |
| RVF | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.497 / 0.1466 | 27.153 / 0.1616 | **22.786** / 0.3780 | 21.407 / 0.4119 / 5.101 | 47.46 |

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_adawsi_and_recal.png" alt="物理相空间与未见 MVSR4x 突破线性 WSI 前沿图" width="96%"/>
  <br/>
  <em><strong>(a)</strong> 无量纲探针 (<i>q</i>, <i>b</i><sub>8</sub>) 在零拟合 <code>AdaWSI-Phys-Zero</code> 下分离五类退化域。<strong>(b, c)</strong> <code>Head Re-Cal</code> 与 <code>AdaSoup-ReCal</code> 在 CNN 与 Transformer 上均严格跃出 MVSR4x 线性 WSI 前沿。</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_mechanistic_proof.png" alt="CNN、Transformer 与 EDVR-L 三联机理解剖图" width="96%"/>
  <br/>
  <em>三联机理解剖：(a) REDS-Real 高频匮乏 vs. 光学 MVSR4x 高频过冲；(b) 25 帧递归漂移放大（+60%–86%）对比恒平上采样头与非循环 EDVR-L 对照（0.974×）；(c) <code>PixelShuffle</code> 层精确翻转。</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_qualitative_mvsr_vlq.png" alt="未见 MVSR4x 与盲测 VideoLQ 定性视觉对比" width="96%"/>
  <br/>
  <em>未见真实双摄 MVSR4x（1–2 行）与盲测 VideoLQ（3–4 行）定性放大对比（RealBasicVSR，单遍 1×）。</em>
</p>

<details>
<summary><strong>展开查看：REDS-Real 对比 5B DOVE / 1.3B OSEDiff 主表与 5×5 解耦网格</strong></summary>

| 方法 | 参数量 | 时延 (FPS) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS\* ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 4-Win (tLP) | 4-Win ($E_{\text{warp}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| *Bicubic ×4（参考）* | *—* | *—* | *21.461* | *0.5120* | *0.7186* | *0.3376* | *0.0622* | *4.781* | *—* | *—* |
| DOVE (CogVideoX-5B) | ~5B | 978$^\dagger$ (1.02) | 21.328 | **0.5155** | 0.4977 | 0.2321 | 0.0423 | 5.688 | — | — |
| OSEDiff (SD 2.1) | ~1.3B | 439$^\dagger$ (2.28) | 20.036 | 0.4409 | 0.4587 | 0.2074 | 0.0472 | 10.782 | — | — |
| RBV 基线 `(0, 0)` | 6.29M | 52.5 (19.1) | 21.305 | 0.5111 | 0.4674 | 0.2167 | 0.0338 | 6.056 | 基线 | 基线 |
| RBV 输出插值 `(0.5)` [2×] | 6.29M | 104.9 (9.5) | 21.473 | 0.5066 | 0.4394 | 0.1801 | 0.0456 | 5.249 | 否 | 是 (2×) |
| **RBV 解耦 WSI `(0.3, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.431 | 0.5038 | 0.4477 | 0.1838 | 0.0355 | 5.723 | 否 | **是 (1×)** |
| **RBV 解耦 WSI `(0.5, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.360 | 0.4937 | 0.4354 | 0.1710 | 0.0387 | 5.812 | 否 | **是 (1×)** |
| RVF 基线 `(0, 0)` | 5.82M | 22.4$^\dagger$ (44.6) | 21.391 | 0.5089 | 0.4365 | 0.2271 | 0.0405 | 5.279 | 基线 | 基线 |
| RVF 输出插值 `(0.5)` [2×] | 5.82M | 44.9$^\dagger$ (22.3) | **21.512** | 0.5097 | 0.4280 | 0.1829 | 0.0516 | **4.666** | 否 | 是 (2×) |
| **RVF 解耦 WSI `(0.3, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.444 | 0.5000 | 0.4174 | 0.1685 | **0.0364** | 5.456 | **是 (1×)** | 否 |
| **RVF 解耦 WSI `(0.5, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.404 | 0.4958 | **0.4099** | **0.1540** | 0.0390 | 5.411 | **是 (1×)** | 否 |

<sub>*DISTS 为训练损失内指标（AlexNet LPIPS 完全独立）。<sup>†</sup>于 RTX 4090 上 720p 实测（独立 RVF 达 44.6 FPS；9 帧端到端 <code>AdaWSI-Phys</code> 在 RBV 与 RVF 上均达 36.4 FPS）；未标注的 RBV 行测自 RTX 5070（19.1 FPS，RTX 4090 上为 36.4 FPS）。</sub>

<p align="center">
  <img src="results/figures/realworld_vsr/wsi_2d_heatmap.png" alt="跨架构 5x5 功能解耦热力图" width="92%"/>
</p>

</details>

<details>
<summary><strong>展开查看：REDS-val 12 方法干净域基准与 AIAA3201 课程覆盖总览</strong></summary>

| 方法 | 类别 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Flow-warp LPIPS ↓ | 正式 tLP ↓ | FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Bicubic / Lanczos / +USM | 手工基线 | 26.403 / 26.546 / 26.642 | 0.7384–0.7517 | 0.4398–0.4861 | 0.0507–0.0642 | 0.0159–0.0281 | 35.62–41.41 |
| EDSR ×4 (DIV2K) | 单帧 CNN | 28.284 | 0.8067 | 0.3087 | 0.0811 | **0.0072** | 16.56 |
| 5 帧平均 / 5 帧光流对齐 | 多帧 / 光流 | 21.852 / 25.834 | 0.5903 / 0.7195 | 0.6052 / 0.5096 | 0.0893 / **0.0236** | 0.1351 / 0.0437 | 97.15 / 48.67 |
| **EDVR-L ×4 (REDS)** | **可变形 VSR** | **30.904** | **0.8789** | 0.2039 | 0.0647 | 0.0123 | **6.31** |
| TecoGAN ×4 (`--shift 0.375`) | 循环 GAN VSR | 25.843 | 0.7187 | 0.3337 | 0.0800 | 0.0106 | 40.65 |
| **FT-EDVR (DISTS+RaGAN)** | **干净域微调** | 30.523 | — | **0.1402** | — | 0.0077 | — |

**AIAA3201 Project 1 课程要求覆盖：**
- **Part 1（§5.1 手工基线）**：Bicubic/Lanczos/EDSR/多帧平均/光流对齐（含前后向遮挡 mask）→ `experiments/01_baselines/`、[`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md)
- **Part 2（§5.2 SOTA 复现）**：EDVR-L（REDS & Vimeo）+ 官方 TF1 TecoGAN（`--shift 0.375`）→ `experiments/02_sota_benchmarks/`
- **Part 3（§5.3 探索主线）**：不确定性校准（`U1–U4`）、`FT-EDVR`、五域退化光谱、$8\times$ VAE 瓶颈证伪、跨架构解耦 WSI、`AdaWSI-Phys`、`Head Re-Cal` 与 `AdaSoup-ReCal` → `models/`、`experiments/04_*`–`07_*`
- **数据集与成品（§6.1–6.2）**：自拍 Wild Video（20 片段）+ REDS-val + Vimeo-90K + RealVSR + MVSR4x + REDS-Real + VideoLQ；CVPR 论文（[`main.pdf`](paper/main.pdf) 与 [`main_with_suppl.pdf`](paper/main_with_suppl.pdf)）+ 34 段 1080p 对比演示视频（含旗舰卷帘总览 [`00_adawsi_showcase_master_1080p.mp4`](demos/adaptive_wsi/00_adawsi_showcase_master_1080p.mp4) 及必做 Vimeo-LR 演示 [`04_vimeo_lr_mandatory_1080p.mp4`](demos/adaptive_wsi/04_vimeo_lr_mandatory_1080p.mp4)，见 [`demos/`](demos/)）。

</details>

---

## 快速开始

```bash
git clone https://github.com/logiyaxh-droid/aiaa3201-proj.git && cd aiaa3201-proj
pip install -e .                 # 可选依赖：pip install -e ".[iqa,priors]"

# 配置本地数据与权重根目录（数据集与权重均不入库）
export VSR_DATA_ROOT=/path/to/project1_video_sr
export VSR_CKPT_ROOT=/path/to/checkpoints
export RBVSR_CKPT=$VSR_CKPT_ROOT/RealBasicVSR_x4.pth
export RBVSR_DATA=/path/to/reds_real_c9
export ADAWSI_WORK_ROOT=/path/to/adawsi_work   # 含 assets/{data,ckpts}

# Stage 1：真实退化像素空间多帧微调（~5.8 GB 显存，1,500 步）
python experiments/06_realworld_pixel_ft/selfcheck_rbv.py
python experiments/06_realworld_pixel_ft/train_rbv_ft.py --name B1_uniform --uniform

# Stage 2：AdaWSI-Phys、机理解剖、Head Re-Cal 与 AdaSoup-ReCal（Phase 0–8b）
python experiments/07_adaptive_wsi/phase0_five_regime_probe.py
python experiments/07_adaptive_wsi/phase1_calibrate_and_eval.py
python experiments/07_adaptive_wsi/phase3_head_recal.py
python experiments/07_adaptive_wsi/phase5_mechanistic_probe.py
python experiments/07_adaptive_wsi/phase8a_adasoup_recal_and_visuals.py
```

完整端到端复现指令与 SHA256 权重核验表见 [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md)。

---

## 文档与演示视频

```text
aiaa3201-proj/
├── paper/           # CVPR LaTeX 源码、main.pdf（8+2 页）、main_with_suppl.pdf（20 页）
├── evalkit/         # 统一审计评测包（PSNR/SSIM/LPIPS/DISTS/tLP/Flow-warp/Ewarp）
├── models/          # 独立 RealBasicVSR、UA-RealBasicVSR 与遮挡感知光流 warp
├── experiments/     # 01_baselines ... 06_realworld_pixel_ft、07_adaptive_wsi、demo_generation
├── results/         # 全量审计定量 JSON、汇总表与发表级矢量/位图
├── demos/           # 34 段 1080p 对比视频（含最新高反差 AdaWSI/AdaSoup 与 Vimeo-LR 卷帘演示）+ 5 段手机原片
├── docs/            # 7 篇系统化英文学术专题文档
└── archive/         # 已终止负结果探索归档（U-TRD、StableSR、M2 Stage A）
```

| 专题文档 / 资产 | 内容概要 |
|---|---|
| [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md) | **核心专章**：`AdaWSI-Phys`、三联机理解剖与 EDVR-L 因果对照、`Head Re-Cal`、`AdaSoup-ReCal`、VGG-19 与零样本实拍审计 |
| [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) | Part 3 基础主线：`U1–U4` 校准、`FT-EDVR`、五域退化光谱、像素微调、输出与静态解耦 WSI |
| [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) | 12 方法 REDS-val 基准、Vimeo-90K 权重错配、运动分层、光流对齐与速度显存测试 |
| [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) | 全部指标定义、正式 tLP 与 Flow-warp LPIPS 排序反转及实现审计 |
| [`docs/NEGATIVE_RESULTS_AND_ABLATIONS.md`](docs/NEGATIVE_RESULTS_AND_ABLATIONS.md) | 八项受控负结果记录（含 SD 2.1 $8\times$ VAE 底板与空间路由归因消融） |
| [`docs/WILD_VIDEO_STUDY.md`](docs/WILD_VIDEO_STUDY.md) | 自拍手机视频研究（5 源 × 20 片段 × 12 方法）与倒 U 形多帧增益规律 |
| [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) | 数据集规格、SHA256 权重清单、环境安装与完整复现命令 |
| [`demos/`](demos/) | 1080p 演示视频库（[`adaptive_wsi/`](demos/adaptive_wsi/) 含 [`00_adawsi_showcase_master_1080p.mp4`](demos/adaptive_wsi/00_adawsi_showcase_master_1080p.mp4)、[`realworld_vsr/`](demos/realworld_vsr/)、[`reds_sota/`](demos/reds_sota/)、[`wild/`](demos/wild/)、[`wild_source/`](demos/wild_source/)） |

---

## 引用

```bibtex
@misc{he2026adawsi,
  title        = {Physics-Guided Adaptive Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution},
  author       = {Guance He and Liuhang Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/logiyaxh-droid/aiaa3201-proj}}
}
```

## 致谢与协议

本工作基于并评测了 [BasicSR](https://github.com/XPixelGroup/BasicSR)、[TecoGAN](https://github.com/thunil/TecoGAN)、[RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR)、[RealViformer](https://github.com/zzyfd/RealViformer)、OSEDiff、SUPIR、DOVE 及 REDS、Vimeo-90K、RealVSR、MVSR4x、VideoLQ 数据集。自研代码基于 [MIT License](LICENSE) 开源。
