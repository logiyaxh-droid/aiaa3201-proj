<div align="center">

# 真实世界视频超分辨率的解耦权重空间插值

### 跨 CNN 与 Transformer 架构分离时序传播与像素上采样研究

[![Course](https://img.shields.io/badge/AIAA3201-Computer%20Vision-1f6feb.svg)](#aiaa3201-课程要求覆盖总览)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**English**](README.md) | [**中文**](README_zh.md)

[核心发现](#核心发现) • [主要实验结果](#主要实验结果) • [课程要求覆盖](#aiaa3201-课程要求覆盖总览) • [仓库结构](#仓库结构) • [文档导航](#文档导航) • [快速开始与复现](#快速开始与复现) • [演示视频](#演示视频总览)

</div>

---

## 摘要

现有的视频超分辨率（VSR）评测通常聚焦于合成双三次（bicubic）下采样上的单一失真指标，掩盖了**像素保真（PSNR/SSIM）**、**感知质量（LPIPS/DISTS/FID）**与**时序一致性（正式 tLP、Flow-warp LPIPS、$E_{\text{warp}}$）**之间的深层权衡，也无法预测模型在真实世界退化下的表现。

本仓库结合**系统性实证诊断**与**轻量化真实退化方法设计**，呈现完整的 $\times 4$ 视频超分辨率研究：
1. **多轴基准与机制审计**：在 REDS、Vimeo-90K 与自拍 Wild Video 上统一评测 12 个经典与 SOTA 方法，揭示两类时序指标排序反转机理，并逐一证伪了多项常见直觉（TecoGAN 退化失配、EDVR 增益随运动放大、内部注意力即不确定性）。
2. **跨 5 大数据集的退化光谱定律**：系统评测外部扩散先验（OSEDiff、SUPIR、DOVE）在 REDS bicubic、RealVSR（~2×）、MVSR4x（真 ×4）、REDS-Real（二阶退化）与 VideoLQ 上的表现，证明**决定生成先验是否有用的是有效退化强度，而非数据来源标签**。
3. **两阶段轻量化方案（像素空间微调 + 零训练插值，仅 6.29M 参数）**：在实证 SD 2.1 的 8× 有损 VAE 存在 `~11.5/255` 往返误差底板（导致潜空间 LoRA 门控 M2 Stage A 全线 No-Go）后，我们彻底绕开 VAE，在像素空间端到端微调 RealBasicVSR（仅 `3.37M` 可训练参数），再通过**零训练输出插值与解耦权重插值**在基线与微调权重间构建帕累托前沿。以 **DOVE 5B 仅 1/800 的参数量**，2-pass 均匀输出插值（`const_05`，$\alpha=0.5$）在 REDS-Real 上同时改善独立 LPIPS（`−6.0%`）、PSNR（`+0.134 dB`）、$E_{\text{warp}}$（`5.621 < GT 5.757`）及训练期 DISTS（`−17.1%`），并在**完全未见的真实双摄 MVSR4x 上实现三项指标全部正向泛化**（PSNR `+0.190 dB`、LPIPS `−0.48%`、DISTS `−3.45%`）。
4. **跨架构解耦权重空间插值（零推理开销，CNN 与 Transformer 双重验证）**：在**双向 CNN（RealBasicVSR，`6.29M`）**与**单向 Channel-Attention Transformer（RealViformer，`5.82M`，ECCV 2024）**两套截然不同架构上扫描完整 $5\times 5$ $(\alpha_{\text{prop}}, \alpha_{\text{head}})$ 网格，揭示出完全一致的模块功能分工——时序传播主干主导感知锐度（LPIPS `−6.8% 至 −9.9%`，但折损 PSNR `−0.50 dB` 并放大抖动），像素上采样头（`0.32–0.34M`）主导像素保真与时序稳定。两套架构上的单遍四轴获胜配置均明显偏向高上采样头权重（$\alpha_{\text{head}} > \alpha_{\text{prop}}$）：按 $E_{\text{warp}}$ 计，等比例对角线在两套架构均为 **0/5**；按 RealViformer 的正式 tLP 计，8 个获胜格中有 **7/8** 赋予输出层更高权重（唯一对角线点 `(0.25, 0.25)` 仅降 `1.0%` tLP，而解耦 `(0.3, 1.0)` 降 `10.2%`）。在单遍零开销前向下，**解耦 WSI**（$\alpha_{\text{prop}} \in [0.3, 0.5], \alpha_{\text{head}} = 1.0$）在两套架构均实现多轴改善（RealBasicVSR `19.1 FPS` @ 720p RTX 5070；RealViformer `44.6 FPS` @ 720p RTX 4090，`+0.052 dB` PSNR、`−4.4%` LPIPS、`−25.8%` DISTS、`−10.2%` tLP 全部 $p \le 0.016$，`(0.5, 1.0)` LPIPS 达 `0.4099`），全面超越 5B DOVE 与 1.3B OSEDiff，并在盲测 **VideoLQ** 上于两套架构均显著超越 2-pass 输出混合（$p < 10^{-7}$）；而在强 OOD 真实双摄 **MVSR4x** 上，2-pass 输出平均仍更稳健。

> **资产说明**：本仓库仅包含源码、配置、审计后的定量指标、论文图表与精选 2×2 演示视频。数据集与预训练模型权重均不入库，获取方式与 SHA256 核验清单见 [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md)。

<p align="center">
  <img src="results/figures/realworld_vsr/compare_textures_m2b_blendsqrt.png" alt="REDS-Real 真实退化视觉对比" width="96%"/>
  <br/>
  <em>REDS-Real（二阶真实退化）六路纹理对比：真值（GT）、干净域 EDVR-L、RealBasicVSR、OSEDiff，以及本文 6.29M 参数像素空间微调模型（<code>B1_uniform</code> 与 <code>blend_sqrt</code>）。</em>
</p>

---

## 核心发现

1. **干净双三次域上没有任何单一模型同时赢下所有轴（30 clip × 100 帧 × 12 方法）**：
   EDVR-L 在 PSNR（`30.904 dB`）、SSIM（`0.8789`）、LPIPS（`0.2039`）与 FID（`6.31`）上全面领先，但在参考式正式 tLP（`0.0123`）上劣于 EDSR（`0.0072`）与 TecoGAN（`0.0106`）。更重要的是，**正式 tLP 与无参考 Flow-warp LPIPS 的方法排序几乎相反**：过度平滑虽压低光流重投影差，却使输出帧间变化 $d_{\text{SR}}$ 严重偏离真值 $d_{\text{GT}}$，因此两类时序指标必须并列报告。
2. **三项常见直觉被严格对照实验否定**：
   - *退化失配* **并非** TecoGAN 落后 EDVR `5.06 dB` 的主因（换回其匹配的高斯 $\sigma=1.5$ 退化核后 TecoGAN 仅变化 `−0.26 dB`；训练数据域差异仅解释 `0.55 dB`）。
   - *运动强度* 显著放大传统光流对齐收益（$\rho = +0.738, p < 0.001$），但 **EDVR 相对 EDSR 的增益与运动强度无关**（$\rho = -0.012, p = 0.951$）。
   - *网络内部注意力权重*（`U3_attn`）**不能**充当预测不确定性代理（$\rho = -0.038$），而模型分歧（`U2`，$\rho = +0.404$）与翻转 TTA 离散度（`U1`，$\rho = 0.36\text{–}0.46$）校准良好。
3. **跨 5 大数据集的“退化强度定律”**：
   在干净 REDS bicubic 与 ~2× 轻退化 RealVSR 上，真实退化扩散先验的纹理块 LPIPS 劣于微调 EDVR `152%–197%`、PSNR 低 `1.3–2.8 dB`（干净域的最优解是直接微调回归底座 **`FT-EDVR`**：LPIPS `−31.2%` 30/30 全胜、tLP `−36.6%` 29/30 胜）。而在重度真实退化（**MVSR4x 真 ×4** 与 **REDS-Real**）上，干净域 EDVR **连 bicubic 都打不过**（`20.916` vs `21.004 dB`），生成先验则在感知轴全面反超（`LPIPS −34.4%`）。
4. **8× 有损 VAE 往返瓶颈解释了潜空间扩散嫁接的失效机理**：
   零样本串联 `RealBasicVSR → OSEDiff` 使相对 GT 的时序重投影偏移扩大 **4.4 倍**；进一步训练零初始化 SD 2.1 潜空间残差 LoRA + 不确定性门控（**M2 Stage A**，五臂 Pilot），即便在审计并修复 7 处实现缺陷后仍全线 **No-Go**：SD 2.1 的 8× VAE 往返误差（`~11.5/255`）与 RealBasicVSR 的剩余误差同阶，并因 `neg_raw` 放大通道偏置引入 8×8 青色斑块。
5. **两阶段轻量化像素空间方案（6.29M 参数）全面超越 5B 扩散先验**：
   - **第一阶段 · 像素空间多帧微调（`B1_uniform`）**：冻结 `image_cleaning` 与 `spynet`，在像素空间微调传播与上采样分支（`3.37M` 可训练），联合优化 `Charbonnier + DISTS + SN-UNet RaGAN + 遮挡感知 L_temp`，在 REDS-Real 上拿下单模型最佳感知（**LPIPS `0.4573`**、**DISTS `0.1659`**），全面胜过 1.3B OSEDiff（$E_{\text{warp}}$ 降低 `36.3%`、PSNR 高 `0.77 dB`）与 800 倍参数量的 DOVE 5B（LPIPS `0.5149`），并在 VideoLQ 上相对原版回收 **`+11.21` MUSIQ**。
   - **第二阶段 · 零训练同域输出插值（$Y = (1 - W)\odot Y_{\text{RBV}} + W\odot Y_{\text{B1}}$）**：利用基线与微调模型架构与相位完全一致的特性，零训练勾勒完整帕累托前沿。简单均匀插值（**`const_05`**，$\alpha = 0.5$）不仅在 **REDS-Real 上四项指标全部胜过原版 RealBasicVSR**（PSNR `+0.134 dB`、LPIPS `−6.0%`、DISTS `−17.1%`、$E_{\text{warp}}$ `5.621` 甚至优于 GT 的 `5.757`），更在**未见真实双摄 MVSR4x 上实现三项指标全部正向泛化**（PSNR `+0.190 dB`、LPIPS `−0.48%`、DISTS `−3.45%`）。
6. **关于 Direction C 不确定性加权的诚实消融归因**：
   严格对照实验解耦了**混合强度**与**空间不确定性路由**：训练期 $U_1$ 加权（`B2_uncertain`）在均值严格对齐下劣于均匀加权（`B1_uniform`）；推理期空间融合（`blend_sqrt`，$W=\sqrt{U_1}$）可作为零自由参数方案实现四项全胜并在 DISTS 上 `27/30` 片段优于同均值常数 `const_sqrt`，但在 PSNR、LPIPS 以及跨域 MVSR4x 上均不如均匀插值（`const_05`/`const_a600`）。**真正驱动四项全胜与跨域泛化的，是同域插值本身，而非空间不确定性路由。**
7. **子网络功能解耦带来零开销单遍权重插值（2.00× 加速）**：
   得益于 RealBasicVSR 无 BatchNorm 的残差结构与极小参数位移（`2.33%` 相对 $\ell_2$，冻结模块漂移精确为 `0.0`），将微调增量按模块解耦合并进单一 `6.29M` 权重（$\theta(\alpha_{\text{prop}}, \alpha_{\text{head}}) = \theta_{\text{RBV}} + \alpha_{\text{prop}}\Delta\theta_{\text{prop}} + \alpha_{\text{head}}\Delta\theta_{\text{head}}$）即可消除 2-pass 推理开销。保持上采样头 $\alpha_{\text{head}}=1.0$、调节传播主干 $\alpha_{\text{prop}} \in [0.3, 0.6]$ 可实现**单遍 4 轴全胜**（RTX 5070 720p `19.1 FPS`、`1.29 GB` 峰值显存）并在 VideoLQ 上全面超越 2-pass 输出混合；而在轻度模糊跨域（MVSR4x）需要压制高频过锐时，2-pass 输出平均仍具独特优势。

---

## 主要实验结果

### 1. 干净双三次基准 — REDS 官方验证集（30 clip × 100 帧）

在统一评测包 `evalkit/` 下全量复算（`cutfr=0`，每段 99 个相邻帧对计算 tLP，全量 3,000 帧计算 FID）。完整分析见 [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md)。

| 方法 | 类别 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Flow-warp LPIPS ↓ | 正式 tLP ↓ | FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Bicubic | 插值基线 | 26.403 | 0.7384 | 0.4835 | 0.0519 | 0.0270 | 41.41 |
| Lanczos | 插值基线 | 26.546 | 0.7441 | 0.4861 | 0.0507 | 0.0281 | 36.33 |
| Bicubic + USM | 锐化基线 | 26.642 | 0.7517 | 0.4398 | 0.0642 | 0.0159 | 35.62 |
| EDSR ×4 (DIV2K) | 单帧深度超分 | 28.284 | 0.8067 | 0.3087 | 0.0811 | **0.0072** | 16.56 |
| 3 帧平均（无对齐） | 朴素多帧 | 23.203 | 0.6374 | 0.5595 | 0.1017 | 0.0895 | 65.26 |
| 5 帧平均（无对齐） | 朴素多帧 | 21.852 | 0.5903 | 0.6052 | 0.0893 | 0.1351 | 97.15 |
| 5 帧平均 + USM | 朴素多帧+锐化 | 21.960 | 0.5983 | 0.5590 | 0.1006 | 0.1274 | 92.15 |
| 3 帧光流对齐 | 光流融合 | 26.132 | 0.7286 | 0.4993 | 0.0281 | 0.0387 | 46.12 |
| 5 帧光流对齐 | 光流融合 | 25.834 | 0.7195 | 0.5096 | **0.0236** | 0.0437 | 48.67 |
| 5 帧光流对齐 + USM | 光流+锐化 | 26.164 | 0.7364 | 0.4692 | 0.0276 | 0.0349 | 43.62 |
| **EDVR-L ×4 (REDS)** | **可变形对齐 VSR** | **30.904** | **0.8789** | 0.2039 | 0.0647 | 0.0123 | **6.31** |
| TecoGAN ×4 | 循环 GAN VSR | 25.843 | 0.7187 | 0.3337 | 0.0800 | 0.0106 | 40.65 |
| **FT-EDVR (DISTS+RaGAN)** | **干净域微调（本文）** | 30.523 | — | **0.1402** | — | 0.0077 | — |

*（注：`FT-EDVR` 在干净域感知微调评测套件中统计全量 30 片段的 PSNR、独立 LPIPS、训练期 DISTS `0.0433` 对 EDVR `0.0870` 及正式 tLP；`—` 表示该套件外的列。）*

<p align="center">
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_tlp.png" alt="PSNR 与正式 tLP 权衡图" width="48%"/>
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_fid.png" alt="PSNR 与 FID 权衡图" width="48%"/>
</p>

### 2. 统一同口径真实退化主表 — REDS-Real 连续 9 帧子集（30 clip × 270 帧）

所有真实退化模型均在**完全同一份 270 帧**（`reds_real_c9`，二阶真实退化；GT 自身 $E_{\text{warp}} = 5.757$）与统一 `evalkit` 评测口径下头对头对比。720p 时延于 RTX 5070（本文/RBV）与 $^\dagger$RTX 4090（DOVE/OSEDiff）实测。完整 Paired Wilcoxon 检验与消融见 [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md)。

| 方法 | 参数量 | 时延 (FPS) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS\* ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 四项全胜 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| *Bicubic ×4（解析参考）* | *—* | *—* | *21.461* | *0.5120* | *0.7186* | *0.3376* | *0.0622* | *4.781* | *—* |
| RealBasicVSR `(0, 0)`（基线） | 6.29M | 52.5 ms/f (19.1) | 21.305 | 0.5111 | 0.4674 | 0.2167 | 0.0338 | 6.056 | 基线 |
| DOVE (CogVideoX-5B) | ~5B | 978$^\dagger$ ms/f (1.02) | 21.328 | **0.5155** | 0.4977 | 0.2321 | 0.0423 | 5.688 | 否 |
| OSEDiff (SD 2.1) | ~1.3B | 439$^\dagger$ ms/f (2.28) | 20.036 | 0.4409 | 0.4587 | 0.2074 | 0.0472 | 10.782 | 否 |
| RealBasicVSR → OSEDiff（串联） | ~1.3B | 491$^\dagger$ ms/f (2.04) | 19.915 | 0.4814 | 0.4814 | 0.2082 | **0.0329** | 8.289 | 否 |
| Stage-1 `B1_uniform` `(1, 1)` | 6.29M | 52.5 ms/f (19.1) | 21.109 | 0.4670 | 0.4359 | **0.1573** | 0.0461 | 6.074 | 否 |
| **输出插值 ($\alpha=0.5$, 2-pass)** | **6.29M** | 104.9 ms/f (9.5) | **21.473** | 0.5066 | 0.4394 | 0.1801 | 0.0456 | **5.248** | **是（30/30, $p<10^{-8}$）** |
| 空间融合 `blend_sqrt` (3-pass) | 6.29M | 157.7 ms/f (6.3) | 21.357 | 0.5057 | 0.4442 | 0.1720 | 0.0442 | 5.268 | 是 |
| 均匀 WSI `(0.5, 0.5)` (1-pass) | 6.29M | 52.5 ms/f (19.1) | 21.252 | 0.4918 | **0.4252** | 0.1793 | 0.0394 | 6.002 | 否 |
| 仅传播层 `(1.0, 0.0)` (1-pass) | 6.29M | 52.5 ms/f (19.1) | 20.797 | 0.4573 | 0.4209 | 0.1695 | 0.0471 | 6.636 | 否 |
| 仅上采样头 `(0.0, 1.0)` (1-pass) | 6.29M | 52.5 ms/f (19.1) | 21.505 | 0.5159 | 0.4794 | 0.2105 | 0.0351 | 5.612 | 否 |
| **RBV 解耦 WSI `(0.3, 1.0)` (1-pass)** | **6.29M** | **52.5 ms/f (19.1)** | 21.431 | 0.5038 | 0.4477 | 0.1838 | 0.0355 | 5.723 (<GT) | **是（单遍）** |
| **RBV 解耦 WSI `(0.5, 1.0)` (1-pass)** | **6.29M** | **52.5 ms/f (19.1)** | 21.359 | 0.4937 | 0.4354 | 0.1710 | 0.0387 | 5.812 | **是（单遍）** |
| RealViformer `(0, 0)`（单向 Transformer 基线） | 5.82M | 22.4$^\dagger$ ms/f (44.6) | 21.391 | 0.5089 | 0.4365 | 0.2271 | 0.0405 | 5.279 | 架构 2 基线 |
| RVF 输出插值 ($\alpha=0.5$, 2-pass) | 5.82M | 44.9$^\dagger$ ms/f (22.3) | **21.512** | 0.5097 | 0.4280 | 0.1829 | 0.0516 | **4.666** | 仅 $E_{\text{warp}}$ |
| RVF 均匀 WSI `(0.5, 0.5)` (1-pass) | 5.82M | 22.4$^\dagger$ ms/f (44.6) | 21.406 | 0.5005 | **0.4049** | 0.1656 | 0.0422 | 5.283 | 否 |
| **RVF 解耦 WSI `(0.3, 1.0)` (1-pass)** | **5.82M** | **22.4$^\dagger$ ms/f (44.6)** | 21.444 | 0.5000 | 0.4174 | 0.1685 | 0.0364 | 5.456 | **是（单遍, tLP）** |
| **RVF 解耦 WSI `(0.5, 1.0)` (1-pass)** | **5.82M** | **22.4$^\dagger$ ms/f (44.6)** | 21.404 | 0.4958 | 0.4099 | **0.1540** | 0.0390 | 5.411 | **是（单遍, tLP）** |

*（Bicubic 以斜体作为低通解析参考。在**两套架构**上，单遍有效混合配置均明显偏向更高上采样头权重（$\alpha_{\text{head}} > \alpha_{\text{prop}}$）：按 $E_{\text{warp}}$ 计两套架构对角线均为 `0/5`；按 RealViformer 的正式 tLP 计 8 个获胜格有 `7/8` 位于非对角区（对角线 `(0.25, 0.25)` 仅降 `1.0%` tLP，远小于解耦 `(0.3, 1.0)` 的 `10.2%`）。RealBasicVSR `(0.5, 1.0)` 较 5B DOVE 降 `−12.5%` LPIPS 且快 `18.7×`；RealViformer `(0.3, 1.0)` 在 PSNR/LPIPS/DISTS/tLP 四轴全部显著胜基线（$p \le 0.016$），`(0.5, 1.0)` 取得 `0.4099` LPIPS 且快 DOVE `43.7×`。\*DISTS 位于训练损失，AlexNet LPIPS 完全独立。）*

### 3. 跨架构 5×5 功能解耦热力图、5,000 步训练周期最优点与 100 帧长视频稳定性

- **跨架构 5×5 功能解耦网格（`wsi_2d_heatmap.png`）**：在双向 CNN RealBasicVSR（`6.29M`）与单向 Transformer RealViformer（`5.82M`）上，单遍有效配置均明显集中于 $\alpha_{\text{head}} > \alpha_{\text{prop}}$ 非对角上三角（按 $E_{\text{warp}}$ 计两套架构对角线均 `0/5`，RBV `5/5` 非对角、RVF `3/3` 非对角；按 RVF 正式 tLP 计 `7/8` 非对角，唯一对角点 `(0.25, 0.25)` 仅微降 `1.0%` tLP）。在盲测 **VideoLQ**（50 片段）上，单遍 `Decoupled WSI (0.5, 1.0)` 在两套架构均显著超越 2-pass `Out(0.5)`（RBV `+2.05` MUSIQ $p=5.0\times 10^{-8}$；RVF `+1.91` MUSIQ $p=6.3\times 10^{-9}$）；而在强 OOD 光学域偏移的未见双摄 **MVSR4x** 上，2-pass `Out(0.5)` 在两套架构均更可靠（RVF LPIPS `0.3639` 优于单遍 `0.3869`）。
- **5,000 步训练周期消融（`horizon_ablation.png`）**：把合成二阶退化 GAN 微调拉长至 3k–5k 步（相对参数位移 `1.72% → 3.11% → 4.05% → 4.45%`）会单调侵蚀单遍 WSI PSNR（`21.418 → 21.305 dB`）、使 REDS LPIPS 反弹恶化（`0.4324 → 0.4504`），并把未见 MVSR4x 上 `Out(0.5)` 的 LPIPS 从正向（`0.3828`, `−3.1%`）打回负向（`0.4026 > RBV 0.3952`）——**证明 500–1,500 步短程微调是结构性最优点，而非算力妥协**。
- **100 帧手持长视频稳定性审计（`long100_stability.png`）**：在 5 段未见手机原片 × 100 连续帧（`500` 帧）上，单遍 `Decoupled WSI (0.3, 1.0)` 在 PSNR（`21.470` vs `21.461`）、LPIPS（`0.4184` vs `0.4237`）与 DISTS（`0.2102` vs `0.2176`）三项同时优于 2-pass `Out(0.5)`，且 100 帧全程零累积漂移。

<p align="center">
  <img src="results/figures/realworld_vsr/wsi_2d_heatmap.png" alt="5x5 功能解耦热力图" width="96%"/>
  <br/>
  <em>完整 5×5 功能解耦网格（$\alpha_{\text{prop}} \times \alpha_{\text{head}}$，单遍 WSI，REDS-Real）。绿框标示单遍四轴全胜区——全部严格位于对角线上方（$\alpha_{\text{head}} > \alpha_{\text{prop}}$）。</em>
</p>

<p align="center">
  <img src="results/figures/realworld_vsr/horizon_ablation.png" alt="5000 步训练周期消融" width="96%"/>
  <br/>
  <em>5,000 步训练周期消融：同域 LPIPS 与未见双摄 MVSR4x 迁移均在 500–1,500 步（$\|\Delta\theta\|/\|\theta_0\| \lesssim 3\%$）达到清晰 U 形最优，拉长至 3k–5k 步显著恶化。</em>
</p>

<p align="center">
  <img src="results/figures/realworld_vsr/compare_wsi_vs_output.png" alt="单遍权重插值与两遍输出混合视觉对比" width="96%"/>
  <br/>
  <em>REDS-Real <code>000</code> / <code>011</code> / <code>015</code> 片段上 1-pass 权重插值（WSI）与 2-pass 输出混合（$\alpha=0.5$）对比。</em>
</p>

### 4. 退化光谱定律与跨域泛化

| 数据集 | 有效退化强度 | 最优保真（PSNR ↑） | 最优感知（LPIPS ↓ / MUSIQ ↑） | 核心结论 |
|---|---|---|---|---|
| **REDS-val**（30 段） | 干净 ×4 bicubic | EDVR（`30.904`） | **FT-EDVR（`0.1402`）** | 外部生成先验全线失败（纹理块 LPIPS 劣 152–197%） |
| **RealVSR**（50 段） | 真实 ~2×（适配至 ×4） | EDVR（`23.036`） | **FT-EDVR（`0.1979`）** | 轻度退化下回归模型占优；DOVE（`0.2215`）逼近 EDVR |
| **MVSR4x**（15 段，未见真实双摄） | 真实双摄 ×4 | **`WSI(0.4,1.0)`（`22.276`）** / **`const_05`（`22.263`）** 对 RBV（`22.074`） | **`const_05`（`0.3929`）** 对 RBV（`0.3948`）/ DOVE（`0.3670`） | 1-pass `WSI(0.4,1.0)` 取得最高 PSNR（`+0.203 dB`）并改善 DISTS/$E_{\text{warp}}$；2-pass **`const_05` 三项全部正向泛化**（PSNR `+0.190 dB`、LPIPS `−0.48%`、DISTS `−3.45%`） |
| **REDS-Real**（30 段） | 二阶真实退化 | *Bicubic（`21.004`）* / **`const_05`（`20.956`）** | **`const_a600`（`0.4562`）** / **`WSI(0.5,1.0)`（相对 RBV `−6.8%`）** | 干净域 EDVR 跌破 bicubic；6.29M 微调+插值击败 5B 扩散，单遍解耦 WSI 在 `2.00×` 速度下拿下 4 轴全胜 |
| **VideoLQ**（50 段，无 GT） | 真实网络视频 | *（无 GT）* | MUSIQ：OSEDiff（`66.85`），**`B1`（`59.35`）**、**`WSI(0.5,1.0)`（`54.52`）** 对 RBV（`48.13`） | 单遍 `WSI(0.5,1.0)` 在 MUSIQ（`54.52` vs `52.47`）与 HR $E_{\text{warp}}$（`33.11` vs `33.23`）双指标严格超越 2-pass `const_05`；`B1` 回收 `+11.21` MUSIQ |

---

## AIAA3201 课程要求覆盖总览

| 课程要求（`Project1_VideoSuperResolution.pdf`） | 完成范围与仓库位置 |
|---|---|
| **Part 1 · 手工基线（§5.1）** | Bicubic、Lanczos、EDSR ×4、3/5 帧平均（+ USM），并扩展光流对齐（+ 前后向遮挡 mask）与速度/显存基准 → `experiments/01_baselines/`、[`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) |
| **Part 2 · SOTA 复现（§5.2）** | EDVR-L（PCD + TSA、REDS/Vimeo 双权重架构核查、邻帧消融）+ 官方 TF1 TecoGAN（`--shift 0.375` 网格修正、退化失配证伪）→ `experiments/02_sota_benchmarks/` |
| **Part 3 · 探索 / Direction C（§5.3）** | 四类不确定性校准（`U1–U4`）、干净域 `FT-EDVR`（`−31.2%` LPIPS）、5 数据集退化光谱、8× VAE 瓶颈证明、6.29M 像素微调 + 输出插值与单遍解耦 WSI（`2.00×` 加速）→ `models/`、`experiments/04_*`–`06_*`、[`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) |
| **数据集（§6.1）** | 必做 Wild Video（`demos/wild_source/`，20 片段）+ REDS-val（30×100）+ Vimeo-90K（7,824）+ **额外 3 个真实数据集**（RealVSR、MVSR4x、VideoLQ）+ REDS-Real → [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) |
| **评测指标与成品视频（§6.2）** | PSNR、SSIM、LPIPS、DISTS、FID（3,000 帧）、正式 tLP、Flow-warp LPIPS、$E_{\text{warp}}$、NIQE、MUSIQ、DOVER + 28 段 1080p/24fps 2×2 对比视频 → `evalkit/`、`demos/` |

---

## 仓库结构

```text
aiaa3201-proj/
├── README.md                          # 英文论文级主文档
├── README_zh.md                       # 中文论文级主文档（本文件）
├── LICENSE                            # MIT 开源协议及第三方声明
├── pyproject.toml                     # Python 包定义（导出 evalkit 与 models）
├── requirements.txt                   # 核心与可选依赖清单
├── configs/                           # 评测与训练 YAML/JSON 配置模板
├── evalkit/                           # 统一审计评测包（PSNR/SSIM/LPIPS/tLP/Flow-warp）
├── models/                            # 核心网络结构（RealBasicVSR、UA-RealBasicVSR、遮挡光流 warp）
├── experiments/                       # 按研究阶段组织的可复现实验代码
│   ├── 01_baselines/                  # Part 1：插值 / EDSR / 多帧平均 / 光流标定
│   ├── 02_sota_benchmarks/            # Part 2 + P0：12 方法全量 REDS、Vimeo-90K 与全套诊断
│   ├── 03_wild_video/                 # 自拍 Wild Video 评测（5 源 × 20 片段 × 12 方法）
│   ├── 04_uncertainty_and_ft/         # U1–U4 不确定性校准、TTA、感知 IQA 与 EDVR 感知微调
│   ├── 05_generative_priors/          # 外部生成先验跨 5 数据集资格评测
│   ├── 06_realworld_pixel_ft/         # 最终 M2-B 像素空间微调、输出/解耦权重插值与跨域验收
│   └── demo_generation/               # 1080p / 24 fps 2×2 演示视频合成脚本
├── paper/                             # CVPR 格式课程论文（LaTeX 源码、矢量图表与编译版 main.pdf）
├── results/                           # 全量定量 JSON、汇总表、自检报告与论文图表
│   ├── figures/                       # 按主题整理的论文级配图
│   ├── 01_baselines/ ... 06_realworld_pixel_ft/
├── demos/                             # 成品 2×2 对比视频（1920×1080，24 fps H.264）
│   ├── reds_sota/                     # REDS 6 片段（普通版 + 2× 放大镜版）
│   ├── wild/                          # Wild Video 5 片段（普通版 + 放大镜版）
│   ├── wild_source/                   # 5 段手机原始未重压缩素材
│   └── realworld_vsr/                 # REDS-Real 3 片段（EDVR / RBV / OSEDiff / Ours）
├── docs/                              # 系统化英文学术专题文档（6 篇）
└── archive/                           # 已终止探索的完整归档（U-TRD、StableSR、M2 Stage A）
```

---

## 文档导航

| 文档 | 内容概要 |
|---|---|
| [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) | 全部空间/感知/时序/分布指标（PSNR/SSIM/LPIPS/DISTS/正式 tLP/Flow-warp LPIPS/$E_{\text{warp}}$/FID/NIQE/MUSIQ/DOVER）定义、口径审计与常见陷阱。 |
| [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) | 12 方法全量 REDS、Vimeo-90K 权重错配实验、运动三分位分组、光流前后向一致性诊断、TecoGAN 退化失配证伪、EDVR 邻帧消融与速度/显存基准。 |
| [`docs/WILD_VIDEO_STUDY.md`](docs/WILD_VIDEO_STUDY.md) | 自拍真实视频评测（5 源 × 20 片段 × 12 方法）、多帧收益倒 U 形规律与口径声明。 |
| [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) | 完整方法论与实证主线：不确定性校准、干净域 EDVR 微调、5 数据集退化光谱、`UA-RealBasicVSR` 像素微调、零训练同域输出插值、空间路由消融与跨域泛化。 |
| [`docs/NEGATIVE_RESULTS_AND_ABLATIONS.md`](docs/NEGATIVE_RESULTS_AND_ABLATIONS.md) | 全项目负面结果与消融专章（U3 注意力失效、bicubic 路由失效、U-TRD、StableSR、M2 Stage A 8× VAE 瓶颈与青色伪影、训练期 $U_1$ 加权与同域插值归因）。 |
| [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) | 数据集规格、权重 SHA256 清单、REDS 划分零重叠核查、环境重建与端到端复现命令。 |
| [`archive/README.md`](archive/README.md) | 已归档探索目录说明（`utrd/`、`stablesr_fusion/`、`m2_stageA_latent_lora/`）。 |

---

## 快速开始与复现

### 1. 安装环境

```bash
git clone https://github.com/logiyaxh-droid/aiaa3201-proj.git
cd aiaa3201-proj
pip install -e .
# 可选：安装感知 IQA（DISTS/MUSIQ/NIQE）与外部生成先验依赖
pip install -e ".[iqa,priors]"
```

### 2. 配置数据与权重环境变量

核心模块均已解耦本地服务器路径，通过环境变量指定根目录即可运行：

```bash
export VSR_DATA_ROOT=/path/to/project1_video_sr
export VSR_CKPT_ROOT=/path/to/checkpoints
export RBVSR_CKPT=$VSR_CKPT_ROOT/RealBasicVSR_x4.pth
export RBVSR_DATA=/path/to/reds_real_c9
export TORCH_HOME=~/.cache/torch
```

### 3. 运行核心评测与两阶段真实退化方案

```bash
# 统一 12 方法 REDS-val 评测（支持断点续跑；可用 --clips 000 做冒烟核对）
python experiments/02_sota_benchmarks/full_eval.py --out outputs/full --clips 000 --methods bicubic --verify-clip 000
python experiments/02_sota_benchmarks/fid_full.py outputs/full
python experiments/02_sota_benchmarks/aggregate_full.py outputs/full

# Stage 1：真实退化像素空间多帧微调（B1_uniform：1,500 步，峰值显存 ~5.8 GB）
python experiments/06_realworld_pixel_ft/selfcheck_rbv.py
python experiments/06_realworld_pixel_ft/train_rbv_ft.py --name B1_uniform --uniform

# Stage 2：全量推理、输出插值与单遍解耦权重插值（WSI + 速度基准）
python experiments/06_realworld_pixel_ft/eval_rbv_ft.py --run runs/realworld_pixel_ft/B1_uniform/last.pth --name full_b1
python experiments/06_realworld_pixel_ft/blend_sweep.py
python experiments/06_realworld_pixel_ft/eval_weight_interp.py
python experiments/06_realworld_pixel_ft/eval_wsi_cross.py
python experiments/06_realworld_pixel_ft/bench_wsi_speed.py
```

每张主表与图表的完整复现命令见 [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md)。

---

## 演示视频总览

所有成品视频均统一编码为 **1920×1080 / 24 fps / H.264 `yuv420p` / CRF 18 / `+faststart`**，每片段均提供普通全帧版与 **2× 局部放大镜版（`_inset`）**。

| 系列 | 2×2 四路布局 | 包含片段 | 目录 |
|---|---|---|---|
| **真实退化 VSR（REDS-Real）** | EDVR \| RealBasicVSR / OSEDiff \| Ours（`blend_sqrt`）\* | `000`（砖墙红管）、`005`（脚手架）、`016`（细密树叶），100 帧 | [`demos/realworld_vsr/`](demos/realworld_vsr/) |
| **真实退化 VSR（Wild 100 帧 WSI）** | RBV \| Stage-1 B1 / Output Blend (2×) \| **解耦 WSI (0.5, 1.0) [1×]** | `wild_E_100f_wsi_demo2x2.mp4`（100 帧 + 2× 放大镜） | [`demos/realworld_vsr/`](demos/realworld_vsr/) |
| **REDS 干净域 SOTA** | GT \| Bicubic / EDVR-L \| TecoGAN | `002`, `011`, `013`, `015`, `016`, `018` 及总览 [`picks_sheet.png`](demos/reds_sota/picks_sheet.png) | [`demos/reds_sota/`](demos/reds_sota/) |
| **自拍 Wild Video** | GT \| Bicubic / EDVR-L \| TecoGAN | `A02`, `B01`, `C03`, `D00`, `E00`（原片存于 [`demos/wild_source/`](demos/wild_source/)） | [`demos/wild/`](demos/wild/) |

*（\*100 帧真实退化演示视频展示零自由参数 Stage-2 变体 `blend_sqrt`（相对 RBV 同样实现 4 轴全胜）；均匀 `const_05` 与单遍 `Decoupled WSI (0.5, 1.0)` 在 PSNR/LPIPS 上进一步占优且提速 `2.00×–3.01×`。）*

---

## 引用

若本仓库的评测工具包、实验基准或结论对你的研究与报告有帮助，欢迎按以下格式引用：

```bibtex
@misc{aiaa3201_vsr_2026,
  title  = {When Do Generative Priors Help Video Super-Resolution? Empirical Audits, Pixel-Space Fine-Tuning, and Decoupled Weight Interpolation},
  author = {AIAA3201 Project Contributors},
  year   = {2026},
  howpublished = {\url{https://github.com/logiyaxh-droid/aiaa3201-proj}}
}
```

## 致谢

衷心感谢本研究所评测和依赖的开源项目与数据集作者：
[BasicSR](https://github.com/XPixelGroup/BasicSR)（EDSR、EDVR、BasicVSR++）、[TecoGAN](https://github.com/thunil/TecoGAN)、[RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR)、OSEDiff、SUPIR、DOVE，以及 REDS、Vimeo-90K、RealVSR、MVSR4x 与 VideoLQ 数据集团队。

## 许可协议

本项目自研代码基于 [MIT License](LICENSE) 开源；第三方模型权重与数据集遵循各自原作者协议。
