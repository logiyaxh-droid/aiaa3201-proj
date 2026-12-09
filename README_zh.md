<div align="center">

# 物理引导的自适应解耦权重空间插值：面向真实世界视频超分辨率

### 跨 CNN 与 Transformer 的机理解剖、单遍物理路由（`AdaWSI-Phys`）、轻量头重校准与三端点权重汤

[![论文](https://img.shields.io/badge/Paper-CVPR%208%2B1%20PDF-b31b1b.svg)](paper/main.pdf)
[![论文含附录](https://img.shields.io/badge/Paper%20%2B%20Suppl-19p%20PDF-8b0000.svg)](paper/main_with_suppl.pdf)
[![课程](https://img.shields.io/badge/AIAA3201-Computer%20Vision-1f6feb.svg)](#aiaa3201-课程要求覆盖总览)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**English**](README.md) | [**中文**](README_zh.md)

[核心发现](#核心发现) • [主要实验结果](#主要实验结果) • [课程要求覆盖](#aiaa3201-课程要求覆盖总览) • [仓库结构](#仓库结构) • [文档导航](#文档导航) • [快速开始与复现](#快速开始与复现) • [演示视频](#演示视频总览)

</div>

---

## 摘要

在单张消费级 GPU 上直接适配轻量化像素空间视频超分辨率（VSR）模型，可避开十亿级扩散先验的高延迟、帧间闪烁与 $8\times$ 有损 VAE 误差底板（$\approx 11.5/255$）；然而感知微调常以牺牲像素保真度与时序稳定性为代价换取锐度，而全网等比例单遍权重空间插值（WSI）又难以实现多轴共赢。更根本的是，任何**固定插值比例**都会在“高频匮乏的压缩视频”与“已然高频过冲的光学模糊视频”之间产生内在冲突。

本仓库结合**系统性实证审计**与**机理可证伪的单遍自适应像素空间框架**，在双向 CNN **RealBasicVSR**（`6.29M`）与单向 Channel-Attention Transformer **RealViformer**（`5.82M`，ECCV 2024）两类异构主干上完成完整验证：

1. **跨架构功能解耦与机理解剖**：完整 $5\times 5$ $(\alpha_{\text{prop}}, \alpha_{\text{head}})$ 网格揭示出一致的正交分工——**时序传播**在 25 帧递归链上将特征漂移放大 `+60%–86%` 以注入高频锐度（同时引入抖动），而 **`PixelShuffle` 上采样头**（`0.32–0.34M`）保持单帧有界并主导保真与稳定。单遍四轴获胜区高度集中于 $\alpha_{\text{head}} > \alpha_{\text{prop}}$（按 $E_{\text{warp}}$ 计两套架构对角线均为 **0/5**；按 RealViformer 正式 tLP 计 **7/8** 位于非对角区）。频谱 PSD 取证、`PixelShuffle` 子层拆分、纯 **VGG-19** 损失审计（上三角 **10/10** vs. 下三角 **0/10** 同时赢下 PSNR/LPIPS/$E_{\text{warp}}$）、100% 零 REDS 手机实拍迁移，以及非循环 **EDVR-L** 因果对照（25 帧漂移 `0.974×`）共同确证了该机理。
2. **物理引导单遍自适应权重插值（`AdaWSI-Phys`）**：频谱分析表明 REDS-Real 基线严重高频匮乏（`0.23–0.31× GT`），而未见真实双摄 **MVSR4x** 基线本就高频过冲（`1.21–1.47× GT`）。`AdaWSI-Phys` 从低清亮度图提取两个无量纲、分辨率无关的物理探针（光学锐度支持度 $q$ 与 $8\times 8$ 块效应 $b_8$，$\approx 2\text{ ms/clip}$），经 6 参数单调物理律驱动 GPU 原地权重滑块 `DecoupledWeightSlider`（$\approx 1\text{ ms/clip}$，**RTX 4090 720p 下 `36.4 FPS`**，总开销仅 `1.14%–1.28%`），在五域 155 组评测对上取得两套架构最高综合效用 $U_{\text{5reg}}$（RBV `+1.765` / RVF `+2.097`），经 Paired Wilcoxon 检验与 10,000 次 cluster-stratified bootstrap 均显著超越均值匹配（$p \le 2.1\times 10^{-3}$）与打乱对照，并在 100 帧动态切域流上把切换边界 $E_{\text{warp}}$ 压低至固定 `p050` 以下（`7.285 → 6.943` RBV；`6.069 → 5.996` RVF）。
3. **打破线性 WSI 前沿（`Head Re-Cal` 与 `AdaSoup-ReCal`）**：冻结主干并仅对 `PixelShuffle` 头做 200 步轻量重校准（$\approx 2$ 分钟，单遍 $1\times$）即正面攻克 1-pass MVSR4x LPIPS 瓶颈（CNN `0.3883 < 2-pass 0.3926`；Transformer `0.3738 < base 0.3814`），辅以 Mild-GAN 变体即可兼顾盲测 VideoLQ MUSIQ。进一步与三端点自适应权重汤 **`AdaSoup-Phys`** 组合，得到 **`AdaSoup-ReCal (zero)`**（干净/轻退化域提 `+1.03–1.11 dB`，创 REDS 训练模型最优单遍 MVSR4x LPIPS：**`0.3861`** RBV / **`0.3684`** RVF）与 **`AdaSoup-Hybrid-ReCal`**（RVF MVSR4x PSNR 达 **`22.786 dB`** > 2-pass `22.751`）。
4. **完备审计与负结果基石**：涵盖 12 基线 REDS-val 统一基准（揭示正式 tLP 与 Flow-warp LPIPS 排序反转）、五域扩散先验对比（OSEDiff/SUPIR/DOVE）、两项受控负结果先导实验（干净域不确定性路由与 SD 2.1 $8\times$ VAE 潜空间 LoRA）、5,000 步训练周期 U 形曲线及均值对齐消融。

> **论文与仓库资产说明**：编译版 CVPR 8+1 页主论文见 [`paper/main.pdf`](paper/main.pdf)，含全部附录的 19 页完整版见 [`paper/main_with_suppl.pdf`](paper/main_with_suppl.pdf)（合编源码见 [`paper/main_with_suppl.tex`](paper/main_with_suppl.tex)）。本仓库包含全部源码、配置、审计定量 JSON、发表级配图与 28 段 1080p 2×2 演示视频；数据集与预训练权重不入库，获取方式与 SHA256 核验清单见 [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md)。

<p align="center">
  <img src="paper/fig/fig_teaser_2row.png" alt="REDS-Real 与 MVSR4x 上静态解耦 WSI 与输入自适应方案视觉对比" width="96%"/>
  <br/>
  <em><strong>上行（压缩退化 REDS-Real，高频匮乏）：</strong>零样本 5B DOVE 过度抹平砖缝（1.02 FPS），1.3B OSEDiff 产生剧烈闪烁（E<sub>warp</sub>=10.78）；单遍解耦 WSI (0.5, 1.0) 在 CNN RealBasicVSR（4090 上 36.4 FPS）与 Transformer RealViformer（44.6 FPS）上均还原清晰砖缝与管道。<strong>下行（光学模糊 MVSR4x #263，高频过冲）：</strong>同一固定 WSI (0.5, 1.0) 在平滑墙面引发明显振铃裂纹（LPIPS 0.447），而输入自适应 <code>AdaWSI-Phys</code>、<code>Head Re-Cal</code> 与 <code>AdaSoup-ReCal (zero)</code> 在单遍内消除振铃并锐化窗框结构（LPIPS 0.385）。</em>
</p>

---

## 核心发现

1. **干净双三次域上没有任何单一模型同时赢下所有轴（30 clip × 100 帧 × 12 方法）**：
   EDVR-L 在 PSNR（`30.904 dB`）、SSIM（`0.8789`）、LPIPS（`0.2039`）与 FID（`6.31`）全面领先，但在参考式正式 tLP（`0.0123`）上劣于 EDSR（`0.0072`）与 TecoGAN（`0.0106`）。**正式 tLP 与无参考 Flow-warp LPIPS 的方法排序几乎相反**：过度时序平滑压低光流误差却严重偏离真值动态（$d_{\text{SR}} \ll d_{\text{GT}}$）。
2. **三项常见直觉被严格对照实验否定**：
   - *退化失配* **并非** TecoGAN 落后 EDVR `5.06 dB` 的主因（换回高斯 $\sigma=1.5$ 仅变 `−0.26 dB`；训练域差异仅占 `0.55 dB`）。
   - *运动强度* 放大传统光流对齐收益（$\rho = +0.738, p < 0.001$），但 **EDVR 相对 EDSR 的增益与运动无关**（$\rho = -0.012, p = 0.951$）。
   - *网络内部注意力*（`U3_attn`）不能代理误差（$\rho = -0.038$）；模型分歧（`U2`）与翻转 TTA（`U1`）校准良好，但严格均值对齐消融证实**输出空间帕累托收益来自插值本身，而非空间 $U_1$ 路由**。
3. **五域退化强度定律与 8× 有损 VAE 瓶颈**：
   在干净 REDS 与轻退化 ~2× RealVSR 上，外部扩散先验使纹理 LPIPS 恶化 `+152%–197%`、PSNR 下降 `1.3–2.8 dB`（干净域最优解为直接微调 **`FT-EDVR`**：LPIPS `−31.2%` 30/30 全胜）；仅在重度 $\times 4$ 光学（MVSR4x）或二阶压缩（REDS-Real/VideoLQ）下扩散先验才具优势，此时干净 EDVR 跌破 bicubic。零初始化 SD 2.1 潜空间 LoRA + 门控（**M2 Stage A**，五臂）在修复 7 处实现缺陷后仍全线 No-Go，根因在于 SD 2.1 的 $8\times$ VAE 往返误差底板（`~11.5/255`）与 RealBasicVSR 残差同阶。
4. **跨架构传播-上采样头解耦与因果机理解剖**：
   短程像素微调（`500–1,500` 步，`1.22%–2.33%` 相对 $\ell_2$ 位移，冻结 SpyNet）在双向 CNN RealBasicVSR 与单向 Transformer RealViformer 上均诱发正交分工：递归传播在 25 帧上将特征漂移放大 `+60%–86%` 驱动锐度与抖动，而 `PixelShuffle` 上采样头单帧有界（`0.023–0.025`）并修复保真与稳定性。移除递归的非循环 **EDVR-L**（`20.6M`）对照将 25 帧漂移拉平至 `0.974×` 并消除主体崩溃；纯 VGG-19 训练（**10/10** vs. **0/10** 胜）与 100% 零 REDS 手机实拍微调证实该规律与损失函数及数据同源性无关。
5. **物理引导单遍 `AdaWSI-Phys` 全面超越学习型路由器与均值对照**：
   由于 `image_cleaning` 对纯光学模糊（`0.0198`）反应甚至强于 H.264 压缩（`0.0191`），且 10 特征 `Ridge`/`MLP` 易对 `nsr` 过拟合，双探针 `AdaWSI-Phys`（$q, b_8$）在两套架构均拿下最高 $U_{\text{5reg}}$（`+1.765` RBV / `+2.097` RVF，`36.4 FPS`，开销 `1.14%–1.28%`），显著优于 `Const-Mean` 与 `Shuffled` 对照（$p \le 2.1\times 10^{-3}$ RBV，$p \le 8.0\times 10^{-4}$ RVF；10,000 次 cluster-stratified bootstrap 95% 置信区间严格 $> 0$），并在 100 帧动态切域流上无闪烁追踪退化切换。
6. **突破线性前沿（`Head Re-Cal` + 三端点 `AdaSoup-Phys` → `AdaSoup-ReCal`）**：
   200 步 Post-WSI 头重校准（$\approx 2$ 分钟，单遍 $1\times$）消除特征分布失配，在 CNN（`0.3883 < 2-pass 0.3926`）与 Transformer（`0.3738 < base 0.3814`）上双双攻克 1-pass MVSR4x LPIPS 屏障。三端点 `AdaSoup-Phys` 动态合并光学模糊专家与重压缩专家以规避混合训练梯度冲突，与头重校准组合得到的 **`AdaSoup-ReCal (zero)`** 在干净/轻退化域提 **`+1.03–1.11 dB`**，并创下 REDS 训练模型最佳 1-pass MVSR4x LPIPS（**`0.3861`** RBV / **`0.3684`** RVF）。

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

<p align="center">
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_tlp.png" alt="PSNR 与正式 tLP 权衡图" width="48%"/>
  <img src="results/figures/benchmarks/fig_tradeoff_psnr_fid.png" alt="PSNR 与 FID 权衡图" width="48%"/>
</p>

### 2. 统一同口径真实退化主表 — REDS-Real（30 clip × 9 帧）

所有真实退化模型在完全同一份 270 帧（`reds_real_c9`，GT $E_{\text{warp}} = 5.757$）上头对头评测。720p 时延于 RTX 5070（RBV；RTX 4090 上 `36.4 FPS`）与 $^\dagger$RTX 4090（DOVE、OSEDiff、RVF）实测。`4-Win` 分别按 tLP 与 $E_{\text{warp}}$ 列示是否四轴同时胜过对应零样本基线。

| 方法 | 参数量 | 时延 (FPS) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS\* ↓ | tLP ↓ | $E_{\text{warp}}$ ↓ | 4-Win (tLP) | 4-Win ($E_{\text{warp}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| *Bicubic ×4（解析参考）* | *—* | *—* | *21.461* | *0.5120* | *0.7186* | *0.3376* | *0.0622* | *4.781* | *—* | *—* |
| DOVE (CogVideoX-5B) | ~5B | 978$^\dagger$ (1.02) | 21.328 | **0.5155** | 0.4977 | 0.2321 | 0.0423 | 5.688 | — | — |
| OSEDiff (SD 2.1) | ~1.3B | 439$^\dagger$ (2.28) | 20.036 | 0.4409 | 0.4587 | 0.2074 | 0.0472 | 10.782 | — | — |
| RBV → OSEDiff | ~1.3B | 491$^\dagger$ (2.04) | 19.915 | 0.4814 | 0.4814 | 0.2082 | **0.0329** | 8.289 | — | — |
| **RBV 基线 `(0, 0)`（双向 CNN）** | 6.29M | 52.5 (19.1) | 21.305 | 0.5111 | 0.4674 | 0.2167 | 0.0338 | 6.056 | 基线 | 基线 |
| RBV Stage-1 B1 `(1, 1)` | 6.29M | 52.5 (19.1) | 21.109 | 0.4670 | 0.4359 | 0.1573 | 0.0461 | 6.074 | 否 | 否 |
| RBV 输出插值 `(0.5)` [2×] | 6.29M | 104.9 (9.5) | 21.473 | 0.5066 | 0.4394 | 0.1801 | 0.0456 | 5.248 | 否 | 是 (2×) |
| RBV 均匀 WSI `(0.5, 0.5)` [1×] | 6.29M | 52.5 (19.1) | 21.252 | 0.4918 | 0.4252 | 0.1793 | 0.0394 | 6.002 | 否 | 否 |
| **RBV 解耦 WSI `(0.3, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.431 | 0.5038 | 0.4477 | 0.1838 | 0.0355 | 5.723 | 否 | **是 (1×)** |
| **RBV 解耦 WSI `(0.5, 1.0)` [1×]** | **6.29M** | **52.5 (19.1)** | 21.359 | 0.4937 | 0.4354 | 0.1710 | 0.0387 | 5.812 | 否 | **是 (1×)** |
| **RVF 基线 `(0, 0)`（单向 Transf.）** | 5.82M | 22.4$^\dagger$ (44.6) | 21.391 | 0.5089 | 0.4365 | 0.2271 | 0.0405 | 5.279 | 基线 | 基线 |
| RVF Stage-1 FT `(1, 1)` | 5.82M | 22.4$^\dagger$ (44.6) | 20.959 | 0.4748 | 0.4132 | **0.1437** | 0.0470 | 5.387 | 否 | 否 |
| RVF 输出插值 `(0.5)` [2×] | 5.82M | 44.9$^\dagger$ (22.3) | **21.512** | 0.5097 | 0.4280 | 0.1829 | 0.0516 | **4.666** | 否 | 是 (2×) |
| RVF 均匀 WSI `(0.5, 0.5)` [1×] | 5.82M | 22.4$^\dagger$ (44.6) | 21.406 | 0.5005 | **0.4049** | 0.1656 | 0.0422 | 5.283 | 否 | 否 |
| **RVF 解耦 WSI `(0.3, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.444 | 0.5000 | 0.4174 | 0.1685 | 0.0364 | 5.456 | **是 (1×)** | 否 |
| **RVF 解耦 WSI `(0.5, 1.0)` [1×]** | **5.82M** | **22.4$^\dagger$ (44.6)** | 21.404 | 0.4958 | 0.4099 | 0.1540 | 0.0390 | 5.411 | **是 (1×)** | 否 |

<p align="center">
  <img src="results/figures/realworld_vsr/wsi_2d_heatmap.png" alt="跨架构 5x5 功能解耦热力图" width="94%"/>
  <br/>
  <em>跨架构 5×5 功能解耦网格（$\alpha_{\text{prop}} \times \alpha_{\text{head}}$，单遍 WSI，REDS-Real）。绿框标示单遍四轴获胜区，均高度集中于 $\alpha_{\text{head}} > \alpha_{\text{prop}}$（$E_{\text{warp}}$ 下两套架构对角线均 0/5；RVF 正式 tLP 下 7/8 非对角）。</em>
</p>

### 3. 三联机理解剖与泛化审计（损失无关、零样本迁移与非循环对照）

三项零训练探针 + 三项受控审计从因果层面解释了 $\alpha_{\text{head}} > \alpha_{\text{prop}}$ 的成因与固定比例失效的根源（详见 [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md)）：
- **频谱 PSD 匮乏 vs. 过冲**：REDS-Real 基线高频匮乏（`0.312×` RBV / `0.234×` RVF GT），而光学 MVSR4x 基线*已高频过冲*（`1.468×` / `1.209×`）；`Prop(1,0)` 把 MVSR4x 推高至 `2.088× / 1.564× GT`，`Head(0,1)` 则将其拉回 GT 附近（`1.208 / 1.166`，高频闪烁 `0.917× GT`）。
- **25 帧递归漂移放大 vs. 非循环 EDVR-L 对照**：递归传播 `Prop(1,0)` 隐藏特征漂移沿时间单调放大 `+60%–86%`（上采样头恒平 `0.023–0.025`）。移除递归的非循环 **EDVR-L**（`20.6M`）漂移比保持 **`0.974×`** 且无主体崩溃，但头重组合 `(0.25, 1.0)` 仍帕累托支配主体重组合 `(1.0, 0.25)`。
- **纯 VGG-19 与 100% 零 REDS 手机实拍审计**：纯 VGG-19（零 DISTS）重现 **10/10** 上三角胜 vs. **0/10** 下三角胜；仅用 5 段自拍手机视频微调（0 帧 REDS）即在 REDS-Real LPIPS 上胜过零样本 5B DOVE（`−8.0%`，`35.7×` 速度）、全指标胜过 1.3B OSEDiff，并将 MVSR4x LPIPS 压至 `0.3826`（`−3.1%`）。

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_mechanistic_proof.png" alt="CNN、Transformer 与 EDVR-L 三联机理解剖图" width="96%"/>
  <br/>
  <em>三联机理解剖：(a) REDS-Real 高频匮乏 vs. 光学 MVSR4x 高频过冲；(b) 25 帧递归漂移放大（+60%–86%）对比恒平上采样头与非循环 EDVR-L 对照（0.974×）；(c) 保真与稳定性在 <code>PixelShuffle</code> 层精确翻转。</em>
</p>

### 4. 五域完整真单遍评测（155 组片段–退化对，RTX 4090）

每行均为**单一未混杂配置**在五类退化域（90 组共享 30 源片段的 REDS 评测 + 15 组未见 MVSR4x + 50 组盲测 VideoLQ = 155 组）上的真单遍 GPU 推理结果（`36.4 FPS` @ 720p，总开销 `1.14%–1.28%`）。

| 架构 | 方法 [前向遍数] | REDS-Bicubic PSNR / LPIPS | REDS-Mild PSNR / LPIPS | MVSR4x PSNR / LPIPS | REDS-Real PSNR / LPIPS / $E_{\text{warp}}$ | VideoLQ MUSIQ ↑ |
|---|---|---:|---:|---:|---:|---:|
| **RBV** | 零样本基线 `(0, 0)` [1×] | 26.923 / 0.1673 | 26.572 / 0.1803 | 22.074 / 0.3948 | 21.305 / 0.4674 / 6.056 | 48.11 |
| RBV | 固定 WSI `(0.3, 1.0)` [1×] | 27.144 / 0.1682 | 26.755 / 0.1797 | 22.295 / 0.4125 | 21.431 / 0.4477 / 5.723 | 51.68 |
| RBV | 固定 WSI `(0.5, 1.0)` [1×] | 27.089 / 0.1698 | 26.690 / 0.1800 | 22.260 / 0.4235 | 21.360 / 0.4354 / 5.812 | **54.51** |
| RBV | 两遍输出混合 `Out(0.5)` [2×] | 27.315 / 0.1774 | 26.928 / 0.1863 | 22.255 / 0.3926 | 21.473 / 0.4394 / **5.249** | 52.46 |
| RBV | **`AdaWSI-Phys` [1×]** | 27.125 / 0.1687 | 26.736 / 0.1793 | 22.304 / 0.4083 | 21.368 / 0.4363 / 5.805 | 53.62 |
| RBV | `Head Re-Cal (GAN-free, zero)` [1×] | 27.337 / 0.1854 | 26.968 / 0.1974 | 22.438 / 0.3883 | **21.486** / 0.4363 / 5.328 | 49.00 |
| RBV | `Head Re-Cal (Mild-GAN, phys)` [1×] | 27.307 / 0.1845 | 26.934 / 0.1943 | 22.374 / 0.3972 | 21.445 / 0.4328 / 5.414 | 51.40 |
| RBV | **三端点 `AdaSoup-Phys` [1×]** | 27.707 / **0.1579** | 27.324 / **0.1684** | 22.455 / 0.4023 | 21.364 / 0.4356 / 5.795 | 51.07 |
| RBV | **`AdaSoup-ReCal (zero)` [1×]** | **28.035** / 0.1740 | **27.636** / 0.1831 | **22.526** / **0.3861** | 21.438 / **0.4327** / 5.421 | 48.59 |
| RBV | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.723 / 0.1582 | 27.335 / 0.1687 | 22.426 / 0.3991 | 21.436 / **0.4327** / 5.432 | 50.06 |
| **RVF** | 零样本基线 `(0, 0)` [1×] | 26.666 / 0.1494 | 26.350 / 0.1620 | 22.732 / 0.3814 | 21.391 / 0.4365 / 5.279 | 46.05 |
| RVF | 固定 WSI `(0.3, 1.0)` [1×] | 26.771 / 0.1483 | 26.488 / 0.1614 | 22.584 / 0.3869 | 21.444 / 0.4174 / 5.456 | 50.30 |
| RVF | 固定 WSI `(0.5, 1.0)` [1×] | 26.849 / 0.1500 | 26.584 / 0.1629 | 22.507 / 0.3879 | 21.404 / **0.4099** / 5.411 | **52.53** |
| RVF | 两遍输出混合 `Out(0.5)` [2×] | 27.088 / 0.1607 | 26.803 / 0.1732 | 22.751 / **0.3639** | **21.512** / 0.4280 / **4.666** | 50.62 |
| RVF | **`AdaWSI-Phys` [1×]** | 26.817 / 0.1491 | 26.544 / 0.1620 | 22.628 / 0.3855 | 21.406 / 0.4104 / 5.409 | 52.00 |
| RVF | `Head Re-Cal (GAN-free, zero)` [1×] | 26.865 / 0.1666 | 26.598 / 0.1799 | 22.643 / 0.3738 | 21.456 / 0.4159 / 5.030 | 47.23 |
| RVF | `Head Re-Cal (Mild-GAN, phys)` [1×] | 26.957 / 0.1659 | 26.713 / 0.1793 | 22.557 / 0.3748 | 21.413 / 0.4122 / 5.092 | 49.40 |
| RVF | **三端点 `AdaSoup-Phys` [1×]** | 27.488 / **0.1462** | 27.148 / **0.1611** | 22.752 / 0.3804 | 21.407 / 0.4103 / 5.394 | 48.59 |
| RVF | **`AdaSoup-ReCal (zero)` [1×]** | **27.695** / 0.1605 | **27.386** / 0.1759 | 22.691 / **0.3684** | 21.408 / 0.4119 / 5.096 | 46.40 |
| RVF | **`AdaSoup-Hybrid-ReCal` [1×]** | 27.497 / 0.1466 | 27.153 / 0.1616 | **22.786** / 0.3780 | 21.407 / 0.4119 / 5.101 | 47.46 |

**单遍路由器消融（$U_{\text{5reg}}$，155 组）**：`AdaWSI-Phys` 在 RBV（**`+1.765`** 对最优固定 `p030` `+1.606`、`MLP` `+1.567`、`CleanOnly` `+1.543`、`Ridge` `+1.502`、`Const-Mean` `+1.471` $p=2.1\times 10^{-3}$、`Shuffled` `+1.432` $p=3.1\times 10^{-3}$）与 RVF（**`+2.097`** 对 `MLP` `+1.956`、`p050` `+1.933`、`Ridge` `+1.931`、`CleanOnly` `+1.923`、`Const-Mean` `+1.907` $p=8.0\times 10^{-4}$、`Shuffled` `+1.884` $p=0.013$）均列第一；10,000 次 cluster-stratified bootstrap 相对 `Const-Mean` 的 95% 置信区间严格大于 0（RBV `[+0.130, +0.476]`；RVF `[+0.056, +0.383]`）。

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_adawsi_and_recal.png" alt="物理相空间与未见 MVSR4x 突破线性 WSI 前沿图" width="96%"/>
  <br/>
  <em><strong>(a)</strong> 无量纲探针 $(q, b_8)$ 在零拟合 <code>AdaWSI-Phys-Zero</code> 下清晰分离五类退化域。<strong>(b, c)</strong> 200 步 <code>Head Re-Cal</code>、三端点 <code>AdaSoup-Phys</code> 与 <code>AdaSoup-ReCal (zero)</code> 在 CNN 与 Transformer 上均严格跃出线性 WSI 前沿。</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_horizon_dyn_soup.png" alt="5k 步训练视野、100 帧动态流与 AdaSoup 对比图" width="94%"/>
  <br/>
  <em><strong>(a)</strong> 5,000 步训练周期 U 形曲线确证 500–1,500 步为结构性最优。<strong>(b)</strong> 100 帧动态切域流（干净 → H.264 → 失焦）中 <code>AdaWSI-Phys</code> 平滑追踪退化并压低切换边界 $E_{\text{warp}}$。<strong>(c)</strong> 三端点 <code>AdaSoup-Phys</code> 与 <code>AdaSoup-ReCal (zero)</code> 在干净、轻退化与 MVSR4x 上全面提升 PSNR。</em>
</p>

<p align="center">
  <img src="results/figures/adaptive_wsi/fig_qualitative_mvsr_vlq.png" alt="未见 MVSR4x 与盲测 VideoLQ 定性视觉对比" width="96%"/>
  <br/>
  <em>RealBasicVSR（单遍 1×）在未见真实双摄 MVSR4x（1–2 行）与盲测 VideoLQ（3–4 行）上的放大对比：固定 WSI (0.5, 1.0) 在 MVSR4x 平滑墙面产生过锐裂纹，而统一 <code>AdaSoup-ReCal</code> 彻底消除振铃并还原清晰几何；盲测 VideoLQ 上 <code>AdaWSI-Phys</code> 与 <code>Head Re-Cal (Mild-GAN)</code> 恢复锐利建筑窗格与枝叶细节。</em>
</p>

---

## AIAA3201 课程要求覆盖总览

| 课程要求（`Project1_VideoSuperResolution.pdf`） | 完成范围与仓库位置 |
|---|---|
| **Part 1 · 手工基线（§5.1）** | Bicubic、Lanczos、EDSR ×4、3/5 帧平均（+ USM），并扩展光流对齐（+ 前后向遮挡 mask）与速度/显存基准 → `experiments/01_baselines/`、[`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) |
| **Part 2 · SOTA 复现（§5.2）** | EDVR-L（PCD + TSA、REDS/Vimeo 双权重架构核查、邻帧消融、非循环因果对照）+ 官方 TF1 TecoGAN（`--shift 0.375` 网格修正、退化失配证伪）→ `experiments/02_sota_benchmarks/` |
| **Part 3 · 探索 / Direction C（§5.3）** | 四类不确定性校准（`U1–U4`）、干净域 `FT-EDVR`（`−31.2%` LPIPS）、5 域退化光谱、$8\times$ VAE 瓶颈证明、跨架构解耦 WSI（RBV + RVF）、机理解剖、物理引导单遍 `AdaWSI-Phys`、`Head Re-Cal` 与 `AdaSoup-ReCal` → `models/`、`experiments/04_*`–`07_*`、[`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md)、[`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) |
| **数据集（§6.1）** | 必做 Wild Video（`demos/wild_source/`，20 片段）+ REDS-val（30×100）+ Vimeo-90K（7,824）+ **额外 3 个真实数据集**（RealVSR、MVSR4x、VideoLQ）+ REDS-Real → [`docs/DATASETS_AND_REPRODUCIBILITY.md`](docs/DATASETS_AND_REPRODUCIBILITY.md) |
| **评测指标、论文与成品视频（§6.2）** | PSNR、SSIM、LPIPS、DISTS、FID（3,000 帧）、正式 tLP、Flow-warp LPIPS、$E_{\text{warp}}$、NIQE、MUSIQ、DOVER + CVPR 8+1 页论文（[`paper/main.pdf`](paper/main.pdf)，含附录完整版 [`paper/main_with_suppl.pdf`](paper/main_with_suppl.pdf)）+ 28 段 1080p/24fps 2×2 对比视频 → `evalkit/`、`paper/`、`demos/` |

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
│   ├── 06_realworld_pixel_ft/         # 像素空间微调、输出与静态解耦 WSI（RBV+RVF）、5k 视野与 100 帧审计
│   ├── 07_adaptive_wsi/               # AdaWSI-Phys、GPU 权重滑块、机理解剖、Head Re-Cal、AdaSoup-ReCal、EDVR-L 对照
│   └── demo_generation/               # 1080p / 24 fps 2×2 演示视频合成脚本
├── paper/                             # CVPR 格式论文（LaTeX 源码、矢量图表、main.pdf 与 main_with_suppl.pdf）
├── results/                           # 全量定量 JSON、汇总表、自检报告与论文图表
│   ├── figures/                       # 按主题整理的发表级配图（adaptive_wsi/、realworld_vsr/ 等）
│   ├── 01_baselines/ ... 07_adaptive_wsi/
├── demos/                             # 成品 2×2 对比视频（1920×1080，24 fps H.264）
│   ├── reds_sota/                     # REDS 6 片段（普通版 + 2× 放大镜版）
│   ├── wild/                          # Wild Video 5 片段（普通版 + 放大镜版）
│   ├── wild_source/                   # 5 段手机原始未重压缩素材
│   └── realworld_vsr/                 # REDS-Real 与 Wild 100 帧 WSI 对比视频
├── docs/                              # 系统化英文学术专题文档（7 篇）
└── archive/                           # 已终止探索的完整归档（U-TRD、StableSR、M2 Stage A）
```

---

## 文档导航

| 文档 | 内容概要 |
|---|---|
| [`docs/ADAPTIVE_DECOUPLED_WSI.md`](docs/ADAPTIVE_DECOUPLED_WSI.md) | **旗舰自适应 WSI 专章**：五域物理相空间 $(q, b_8)$、`AdaWSI-Phys` 零泄漏评测与严格对照、100 帧动态切域流、三联机理解剖与 EDVR-L 因果对照、200 步 `Head Re-Cal`（GAN-free 与 Mild-GAN）、三端点 `AdaSoup-Phys`、统一 `AdaSoup-ReCal`、VGG-19 与零样本手机实拍审计。 |
| [`docs/REALWORLD_VSR_METHOD.md`](docs/REALWORLD_VSR_METHOD.md) | Part 3 基础主线：不确定性校准、干净域 EDVR 微调、5 数据集退化光谱、`UA-RealBasicVSR` 像素微调、零训练输出插值、静态解耦 WSI 与空间路由消融归因。 |
| [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) | 全部空间/感知/时序/分布指标（PSNR/SSIM/LPIPS/DISTS/正式 tLP/Flow-warp LPIPS/$E_{\text{warp}}$/FID/NIQE/MUSIQ/DOVER）定义、口径审计与常见陷阱。 |
| [`docs/BENCHMARKS_AND_DIAGNOSTICS.md`](docs/BENCHMARKS_AND_DIAGNOSTICS.md) | 12 方法全量 REDS、Vimeo-90K 权重错配实验、运动三分位分组、光流前后向一致性诊断、TecoGAN 退化失配证伪、EDVR 邻帧消融与速度/显存基准。 |
| [`docs/WILD_VIDEO_STUDY.md`](docs/WILD_VIDEO_STUDY.md) | 自拍真实视频评测（5 源 × 20 片段 × 12 方法）、多帧收益倒 U 形规律与口径声明。 |
| [`docs/NEGATIVE_RESULTS_AND_ABLATIONS.md`](docs/NEGATIVE_RESULTS_AND_ABLATIONS.md) | 全项目八项负面结果与消融专章（U3 注意力失效、bicubic 路由失效、U-TRD、StableSR、M2 Stage A $8\times$ VAE 瓶颈与青色伪影、训练期 $U_1$ 加权与同域插值归因）。 |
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

### 3. 运行核心评测、像素微调与 `AdaWSI-Phys` / `AdaSoup-ReCal`

```bash
# 统一 12 方法 REDS-val 评测（可用 --clips 000 做冒烟核对）
python experiments/02_sota_benchmarks/full_eval.py --out outputs/full --clips 000 --methods bicubic --verify-clip 000
python experiments/02_sota_benchmarks/fid_full.py outputs/full
python experiments/02_sota_benchmarks/aggregate_full.py outputs/full

# Stage 1：真实退化像素空间多帧微调（B1_uniform：1,500 步，峰值显存 ~5.8 GB）
python experiments/06_realworld_pixel_ft/selfcheck_rbv.py
python experiments/06_realworld_pixel_ft/train_rbv_ft.py --name B1_uniform --uniform

# Stage 2：静态解耦 WSI 与跨架构 5×5 网格审计
python experiments/06_realworld_pixel_ft/eval_weight_interp.py
python experiments/06_realworld_pixel_ft/eval_wsi_grid_and_stats.py

# 自适应 WSI（AdaWSI-Phys）、机理解剖、Head Re-Cal、AdaSoup-ReCal 与泛化审计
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

*（\*100 帧 REDS-Real 演示视频展示零自由参数 Stage-2 `blend_sqrt` 工作点；单遍 `Decoupled WSI`、`AdaWSI-Phys` 与 `AdaSoup-ReCal` 在 PSNR/LPIPS 上进一步占优并彻底消除多遍推理延迟。）*

---

## 引用

若本论文、评测工具包、实验基准或结论对你的研究与报告有帮助，欢迎按以下格式引用：

```bibtex
@misc{he2026adawsi,
  title        = {Physics-Guided Adaptive Decoupled Weight-Space Interpolation for Real-World Video Super-Resolution},
  author       = {Guance He and Liuhang Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/logiyaxh-droid/aiaa3201-proj}}
}
```

## 致谢

衷心感谢本研究所评测和依赖的开源项目与数据集作者：
[BasicSR](https://github.com/XPixelGroup/BasicSR)（EDSR、EDVR、BasicVSR++）、[TecoGAN](https://github.com/thunil/TecoGAN)、[RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR)、[RealViformer](https://github.com/zzyfd/RealViformer)（ECCV 2024）、OSEDiff、SUPIR、DOVE，以及 REDS、Vimeo-90K、RealVSR、MVSR4x 与 VideoLQ 数据集团队。

## 许可协议

本项目自研代码基于 [MIT License](LICENSE) 开源；第三方模型权重与数据集遵循各自原作者协议。
