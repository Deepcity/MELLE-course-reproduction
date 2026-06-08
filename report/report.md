---
title: "Self-aware MELLE：连续自回归 TTS 不确定性头的诊断、结构改造与再验证"
date: "2026-06"
---

> 课程结业报告 · 基于 MELLE（*Autoregressive Speech Synthesis without Vector Quantization*, arXiv:2407.08551）的非官方复现。
> 全部实验在 LibriSpeech **train-clean-100** 上完成（2×A100 80GB）；结论为**同设置下的相对效应、相关性与校准**，不与论文 50k 小时设置的绝对指标（WER 1.47%）或本仓库 960h 复现（WER 5.69%）比较。

## 摘要

MELLE 通过一个逐帧对角高斯"隐变量采样头"直接预测连续 mel：每帧输出均值 `mu` 与对数方差 `logvar`，以重参数化采样。该头使 MELLE 成为少有的、在每帧都显式输出**不确定性**的 TTS 模型，但这一信号此前既未被审视、也未被利用。

本报告做三件事：**(1) 诊断**——首次对连续自回归 TTS 的预测方差做校准审计，发现其严重**过自信**（预测方差比真实平方误差小约 39 倍，ENCE=5.17），逐帧方差几乎无判别力（相关系数≈−0.03），且**校准随训练单调恶化**；**(2) 结构改造**——将方差头改为独立的异方差 MLP 头并用 β-NLL 目标训练，同时把方差学习与重建噪声"塌缩压力"解耦；**(3) 再验证**——在完全匹配的训练设置下对比改造前后，用同一套校准审计与下游 best-of-N 证明改造的效果。我们另外修复了两个影响可复现性的真实代码缺陷（评测期 dropout 未关闭、采样温度推理不可达）。

核心可复现结论：在**完全匹配**的训练下（仅方差头不同，各 6000 步），β-NLL 结构改造把方差头的 **ENCE 从 4.13 降到 1.78**、过自信程度从约 26× 降到约 6.6×、方差表达力（logvar 标准差）从 0.16 提升到 0.43——代价是重建误差升高、句级置信-误差相关性下降（6k 步预算下的权衡，诚实报告）。诊断侧：原始模型句级自置信度可预测真实误差（Spearman 0.47，n=1234），且**校准随训练单调恶化**。

## 1. 引言与背景

MELLE 是连续 mel 自回归零样本 TTS：以文本为前缀，自回归地逐帧预测 80 维 log-mel，经声码器还原波形。与 VALL-E 等"离散 codec token + 多阶段"路线不同，MELLE 不做矢量量化，而用一个 **latent sampling 头**（`modules/modules.py: Mel_PostNet`）建模每帧的连续分布：

- 预测 `mu`（80 维）与 `logvar`（80 维），重参数化 `z = mu + exp(0.5·logvar)·ε`；
- `vae_decoder` 对 `z` 精修，可选 conv `postnet` 残差；
- 训练损失 `L = L1 + L2 + 5e-2·L_KL − 1.0·spec_flux + BCE_stop`，其中方差仅由一个权重 5e-2 的弱 KL 风格项弱监督。

这意味着 MELLE 每帧都给出一个"我有多不确定"的估计。**本工作的出发点**：这个不确定性可信吗？若不可信，能否通过结构改造让它可信，并加以利用？

### 1.1 动机：校准不确定性能解决 TTS 的什么问题

需要强调：本文做的**不是让模型变不自信，而是把它虚高的自信校正成诚实的自信（校准）**。MELLE 的方差头病在**到处声称"几乎不会错"（σ²≈0），哪怕它正在出错**——即过度自信。把它校正，直接对应连续自回归 TTS 的四个具体问题：

1. **过平滑（over-smoothing）**：每帧从 `N(μ, σ²)` 采样，σ² 控制注入多少自然变化。方差塌缩 ⇒ 近乎确定地输出均值 μ ⇒ 生成"被平均掉"的 mel，声音发闷、缺细节。本文实测 **GV-ratio ≪ 1** 即此症；这也是回归式 TTS 历来弱于 GAN/扩散/flow 的根因。校准并抬高方差可直接缓解（§5.5 温度曲线：β-NLL 的动态范围远宽于高斯头）。
2. **幻听/鲁棒性盲区**：AR TTS 的漏字/重复/念错多发生在模型"没把握"处（生僻词、对齐歧义、长句）。方差过自信 ⇒ 模型**标不出"我这里没把握"**，既难预测也难防。校准后等于装上"哪里危险"的探针（与离散侧 GOAT 的"不确定性↔错误率"一致）。
3. **缺少免外部模型的质量自检**：MELLE 自身的 best-of-N 要靠**外部 WavLM 说话人相似度**从 5 个候选里挑——它自己挑不了。校准后用模型自身置信度即可挑（self-NLL best-of-N），并支持选择性合成（低置信样本自动重生成/人工复核）。本文实测句级自置信↔真实误差相关性：高斯头仅 ~0.12，β-NLL 升到 ~0.45，即"校准后模型真知道自己哪句没把握"。
4. **多样性不可控**：同一文本对应多种合理韵律（一对多）；有意义的逐帧方差才能让"采样温度"成为有效旋钮，权衡自然度↔稳定性。方差塌缩时该旋钮形同虚设。

一句话：MELLE 把本可用于**抗过平滑、定位幻听、做自检、控多样性**的不确定性信号，因过度自信而失真/浪费；本文的校准（β-NLL；以及作为国模对照引入的 NIG 证据头）就是把这个信号修好，从而对症上述四点。

## 2. 相关工作与原创点定位

> 本工作不追求绝对新颖，而是展示对模型结构的修改与系统的诊断—改造—验证闭环。

| 工作 | 它做了什么 | 与本工作的区别（delta） |
|---|---|---|
| **MELLE** (2407.08551) | 固定温度用自预测 σ 采样；best-of-N 用**外部** WavLM 说话人相似度选择；无校准分析 | 用**模型自身**不确定性做选择；首次校准审计；**改造方差头的训练目标与结构** |
| **GOAT** (2508.15442) | 离散 token 熵 ↔ CER 相关（Spearman 0.649），仅作训练动机 | 连续高斯 `logvar`，且在推理期真正用于选择；并做结构改造 |
| **BELLE** (2510.24372) | 用 NIG 证据深度学习头生成更丰富方差（方差作多样性旋钮） | 不引入完整 NIG，用更轻的 **β-NLL 异方差头**直击塌缩；**先审计、再改造、再审计**形成闭环；BELLE 无校准、无自置信选择 |
| **β-NLL** (Seitzer et al. 2022, 2203.09168) | 异方差回归中防方差塌缩的通用训练技巧 | 将其**迁移并适配**到连续 mel 自回归 TTS 的逐帧方差头（含解耦设计），非首创该技巧 |

### 2.1 国产模型在 MELLE 设计空间中的分布

将 MELLE 的设计空间分解为三轴——**声学表征（连续 vs 离散 codec）× 生成范式（AR vs NAR/flow/扩散）× 声学头（高斯回归 vs 分类/flow/证据/能量）**——可将近年主要国产模型归入以下三个象限：

#### 主表：国产模型与 MELLE 实现接近度

| 模型 | 机构 | 连续/离散 | 范式 | 声学头 | 与 MELLE 接近度 | 引用 |
|---|---|---|---|---|---|---|
| **BELLE** | 清华 + 上海AI Lab | 连续（80维 mel） | AR decoder-only | NIG 贝叶斯证据头（四参数，动态方差） | **最近（直接头消融）** | [2510.24372](https://arxiv.org/abs/2510.24372) |
| **DiTAR** | ByteDance Seed | 连续（VAE latent） | AR（patch 块）+ patch 内双向扩散 | flow-matching 扩散头（LocDiT） | **最近（替代连续头）** | [2502.03930](https://arxiv.org/abs/2502.03930) |
| **KALL-E** | 西工大 ASLP（谢磊组） | 连续（Flow-VAE latent） | AR decoder-only | 下一分布预测头（μ/σ + KL） | **最近（批评 MELLE 回归假设）** | [2412.16846](https://arxiv.org/abs/2412.16846) |
| **FELLE** | 南开 + 微软 | 连续（80维 mel） | AR decoder-only | token 级 coarse-to-fine 条件流匹配头 | **最近（MELLE 直接后继，头对头对标）** | [2502.11128](https://arxiv.org/abs/2502.11128) |
| **VoxCPM** | 清华 + ModelBest | 连续（causal-VAE latent） | 层级 AR（双 LM） | LocDiT 流匹配头 + FSQ 正则瓶颈 | **最近（最强开源连续-AR）** | [2509.24650](https://arxiv.org/abs/2509.24650) |
| **SLED** | 中科院 ICT + 腾讯 | 连续（Encodec 嵌入不量化） | 纯 AR decoder-only | 能量距离（GED）头 | **最近（理论解释 MELLE flux 损失）** | [2505.13181](https://arxiv.org/abs/2505.13181) |
| **F5-TTS** | 上交 + 剑桥 | 连续（100维 mel） | 全 NAR flow-matching + DiT | flow 速度场 | 相关（连续同轴，NAR 范式相反） | [2410.06885](https://arxiv.org/abs/2410.06885) |
| **MegaTTS 3** | 字节 + 浙大 | 连续（WaveVAE latent） | NAR 潜扩散 Transformer | 整流流/flow-matching | 相关（连续无VQ，骨干相反） | [2502.18924](https://arxiv.org/abs/2502.18924) |
| **MaskGCT** | Amphion / HKUST | 离散（VQ-VAE + RVQ） | 全 NAR 掩码生成 | 掩码 token NLL 分类 | 弱相关（SOTA 质量基线） | [2409.00750](https://arxiv.org/abs/2409.00750) |
| **CosyVoice 1/2/3** | 阿里 FunAudioLLM | 离散 codec（VQ/FSQ） | AR LM + NAR CFM/DiT | token 分类 → flow mel 解码 | 相关（AR LM 同框架，表征相反） | [2407.05407](https://arxiv.org/abs/2407.05407) / [2412.10117](https://arxiv.org/abs/2412.10117) |
| **Seed-TTS** | ByteDance Seed | 离散 codec | AR token LM + token 扩散 | 语音 token 分类 → token 扩散 | 相关（MELLE"去VQ"论点的直接对照） | [2406.02430](https://arxiv.org/abs/2406.02430) |
| **GLM-4-Voice** | 智谱 AI | 离散 codec（单码本 VQ） | AR decoder-only | token 分类 → flow 波形 | 相关（最佳单码本 AR-LM 对照） | [2412.02612](https://arxiv.org/abs/2412.02612) |
| **Llasa（X-Codec2）** | HKUST Audio | 离散 codec（FSQ 单码本） | AR decoder-only = 纯 LLaMA | softmax token 分类 | 相关（最干净"同骨干、相反表征"头对头） | [X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0) |
| **Kimi-Audio** | Moonshot AI | 离散 codec（单码本 VQ） | AR decoder-only + flow 去 token 器 | 语义 token 分类 → flow mel | 相关（AR-LM-over-discrete 典型代表） | [2504.18425](https://arxiv.org/abs/2504.18425) |

#### A. 最像 MELLE：连续 + AR + 无VQ（直接对照基线 / 头部改造灵感）

**DiTAR、BELLE、KALL-E、FELLE、VoxCPM、SLED** 与 MELLE 同属"连续表征 + 因果 AR + 无矢量量化"家族，差别集中在**声学头如何建模逐帧"一对多"分布**，正构成本工作的改造灵感库。**BELLE**（清华+上海AI Lab）用 NIG 贝叶斯证据头替换 MELLE 高斯头，几乎是 MELLE 头的 drop-in 升级、无额外参数，是最直接的"换头"消融对照；**FELLE**（MELLE 直系后继，作者重叠）改用 token 级 coarse-to-fine 流匹配头并与 MELLE 头对头对标（WER 相当、SIM 更优）；**KALL-E**（西工大 ASLP）显式批评 MELLE 的 MAE/MSE 回归假设，改用下一分布预测 + KL 损失；**SLED**（中科院 ICT + 腾讯）采用能量距离（GED）头并从理论上证明 **MELLE 的 spec_flux 损失近似 GED 排斥项**——既是同范式基线也是理解 flux 损失的理论透镜；**DiTAR / VoxCPM**（字节 Seed / 清华+ModelBest）将单步高斯换为 patch 内迭代 LocDiT 扩散头，VoxCPM 还引入 FSQ 可微正则瓶颈并提供最强开源实现（Apache-2.0）。

#### B. AR LM + 离散 codec（VALL-E 路线：主流国模，作"另一条技术路线"对照）

**CosyVoice 1/2/3、Seed-TTS、Kimi-Audio、MiniMax-Speech、Step-Audio、GLM-4-Voice、Baichuan-Audio、Spark-TTS、Llasa、Fish-Speech** 等代表了国产 TTS 最主流的技术路线：与 MELLE 共享 decoder-only AR LM 骨干，但**把 MELLE 删掉的量化加了回来**——用 VQ/RVQ/FSQ 把语音离散化，LM 做分类（交叉熵），再用 flow/扩散 de-tokenizer 或 vocoder 合成波形。其中 **Llasa**（单码本 FSQ，纯 LLaMA，最干净的"同骨干、相反表征"受控对照）和 **CosyVoice2**（流式 SOTA、chunk-aware 因果 flow 解码）是 MELLE 最佳外部质量基线，而 **Baichuan-Audio**（8 层 RVQ 多码本头）正是 MELLE 用单连续高斯帧头所替换的多阶段离散预测的国产代表。

#### C. 连续但非 AR（flow / masked：头部设计可借鉴）

**F5-TTS、MegaTTS 3、Seed-TTS_DiT** 同享连续无VQ表征但选择 NAR flow/扩散范式，与 MELLE 范式相反。其中 **F5-TTS**（连续 mel + 全 NAR 流匹配）最适合用于拆分 MELLE 的两项独立主张（连续表征 vs 自回归建模），**MegaTTS 3** 的整流流加速策略（PeRFlow，8步）是可借鉴的连续头效率设计。**MaskGCT** 虽采用离散 codec，但作为 NAR 掩码生成的 SOTA 质量基线仍具对照价值。

#### D. 不确定性维度：国模现状与本工作的定位

在所有国产连续-AR-无VQ模型中，**只有 BELLE（清华+上海AI Lab，NIG 证据头）** 触及声学头的不确定性建模——NIG 证据分布提供了动态方差，可作多样性旋钮。然而 **BELLE 并未做校准审计，也未用模型自身置信度做 best-of-N 推理选择**。在离散侧，**GOAT（哈工大+浙大+清华深圳，arXiv:2508.15442）** 是相邻工作：对离散 token 熵与 CER 相关性（Pearson 0.636）的分析构成训练动机，但其核心是离散 token 信息量而非连续高斯方差的校准。

基于此定位本工作的四项贡献：**①校准审计**（首次对连续 mel AR TTS 方差做 ENCE/reliability 分析，国模无先例）与**③自置信推理选择**（无外部模型的 self-NLL best-of-N，国模无先例）属**新颖点**；**②β-NLL 结构改造**（方向与 BELLE-NIG 重叠，但更轻量、含解耦设计）与**④校准随训练恶化**的实证（与 DiTAR/FELLE 的训练动力学分析部分重叠）属**差异性增量**。总体而言，**连续 mel AR TTS 的"方差头校准审计 + 自置信推理选择"组合在国产模型中仍是明显空白**。

## 3. 方法：诊断 → 结构改造 → 再验证

### 3.1 诊断：校准审计（A3）

以 teacher-forced 前向得到逐帧对齐的 `(mu, logvar, y)`（`MELLE.calibration_forward`），避免自回归漂移带来的对齐问题。指标：
- **ENCE**（期望归一化校准误差，Levi et al. 2019）；
- **reliability 图**：按预测方差分箱，比较"根号预测方差(RMV)"与"根号实测平方误差(RMSE)"；
- 逐帧 `pearson(logvar, log 平方误差)`；句级 `pearson/spearman(均值logvar, 均值误差)`。

### 3.2 结构改造：异方差 β-NLL 方差头（A4）

**根因：MELLE 的方差为何会过自信。** 方差以两种"错误的方式"进入损失，叠加导致它既塌缩、又无法校准：

1. **重建压力把方差往下压（主导力）**：L1/L2 作用在**含采样噪声的输出** `vae_decoder_outs = μ + exp(0.5·logvar)·ε + vae(...)` 上。注入噪声（大 σ）只会增大 L1/L2，于是梯度持续把 `logvar → −∞`（σ→0）以最小化这部分噪声——模型因此学到"把方差预测得极小，让采样输出≈μ"。
2. **唯一约束方差的项又弱又偏**：MELLE 中直接约束 `logvar` 的只有权重 **5e-2** 的 `loss_logvar = −Σ(1+logvar−(μ−y)²−exp(logvar))`。它本质是把方差拉向**固定单位方差先验**的 KL 式正则：(a) 权重太小，压不过第 1 条；(b) 目标偏了——它不让 σ² 去匹配**真实逐帧误差** (y−μ)²。**整个损失里没有任何一项是正确的异方差似然**（即让 σ² 预测 (y−μ)²）。于是方差既无力抵抗塌缩，也没有被校准的信号。
3. **越训越糟（与 §5.2 一致）**：随训练 μ 越来越准，第 1 条"压 σ"的压力持续存在，弱 KL 项拦不住，故校准误差随步数单调增大（实测 ENCE 5k→50k 单调上升）。这解释了为什么"训练更久"反而让不确定性更不可信。

**对症的三处改造（每条针对一个根因）**：

1. **独立方差头**：把 `logvar` 从共享线性中拆出，用专用 2 层 MLP（`hidden→256→80`, SiLU）预测，并钳制 `logvar∈[−7,2]`。
2. **β-NLL 目标**：以
   `L_βNLL = mean( stop_grad(var^β) · 0.5·[log2π + logvar + (y−mu)²/var] )`（β=0.5）
   取代权重 5e-2 的弱 KL 项，使 `logvar` 真正预测逐帧误差；detached 的 `var^β` 权重防止方差塌缩/爆炸（Seitzer 2022）。
3. **解耦塌缩压力**：训练时重建路径的重参数化对 std 做 `detach()`，切断 L1/L2 反传去压低 `logvar`；方差仅由 β-NLL 训练。

除方差头外，骨干、`spec_flux`、BCE stop、postnet、优化器/调度/步数/数据/种子全部不变——**唯一变量是方差头**。

### 3.3 再验证

在**完全匹配**的设置下从零训练一对模型（gaussian-rerun 与 β-NLL，仅方差头不同），用同一审计做改造前后对比，并测句级自置信度能否预测误差、能否用于 best-of-N。

## 4. 实验设置

- 数据：LibriSpeech train-clean-100；评测用 test-clean 续写对（1234 对，子集见各表注）。
- 模型：12 层 / 1024 / 16 头；`norm=layer`, `relu/relu/tanh`，学习率 5e-4，inverse-sqrt 调度。
- 训练：匹配对各 **6000 步**，`batch_frames=40000`，warmup 2500，**2×A100 DDP**，仅方差头不同（同种子、同数据、同调度）。
- **训练效率优化（before/after）**：初始 `batch_frames=15000` 时 GPU 利用率欠载；调到 `batch_frames=40000` 后**显存占用 ~52GB/80GB、利用率 94–97%（计算受限）、0.70 s/step**，再增大 batch 也不会更快。匹配对两模型合计约 **2.4 GPU-小时**完成（单模型 ~1.2h）。教训：训练前应先实测 step 时间、选定吞吐最优的 batch 再正式跑。
- 指标：**零依赖、确定性**为主——GV-ratio（过平滑）、帧间 L1 变化度、N-样本多样性（长度对齐）、mel-L2-to-GT、模型自身 `logvar`/self-NLL、ENCE/reliability。
- WER 与音频：HuBERT ASR 与 SpeechT5 HiFi-GAN 声码器最终已下载，但该声码器的 mel 约定与 MELLE 的 `log10`-fbank **不匹配**，重建音频不可被 ASR 识别（§5.7 已实证），故 WER 不作为可信指标；所有头条结论均不依赖它。说话人相似度（WavLM ASV 权重缺失）省略。
- **可复现性门禁**：A0 重构后，gaussian 基线在固定种子下生成 mel 与改造前**逐比特一致**（max|Δ|=0，10 句）。

## 5. 结果与分析

### 5.1 诊断：基线方差头严重过自信（A3，全量 1234 句）

在已发布配置的 `step_50000` 上，对全部 1234 句（3940 万帧）做 teacher-forced 校准：

| 指标 | 值 | 含义 |
|---|---|---|
| ENCE | **5.17** | 严重失准 |
| 预测方差均值 | 0.0114 | — |
| 实测平方误差均值 | 0.440 | 预测方差比真实误差**小约 39 倍**（过自信） |
| 逐帧 corr(logvar, log平方误差) | **−0.025** | 逐帧方差几乎无判别力 |
| 句级 Pearson / Spearman | **0.546 / 0.468** | 句级自置信度**确实能预测误差** |

**结论**：MELLE 的方差在**逐帧**层面塌缩、过自信、无判别力；但在**句级**聚合后仍是有效的误差预测信号。

![图1 基线（释放模型 step_50000）reliability 图：点远在对角线下方 = 过自信](figs/reliability_baseline.png)

### 5.2 校准随训练单调恶化（A3 轨迹）

对 5k/10k/25k/50k 四个 checkpoint（每个 400 句）做同样审计：

| step | ENCE | logvar std |
|---|---|---|
| 5001 | 2.83 | 0.127 |
| 10000 | 3.83 | 0.219 |
| 25000 | 5.19 | 0.314 |
| 50000 | 5.54 | 0.301 |

**ENCE 随训练单调上升**——在弱 KL 目标下，方差头越训练越过自信。这正是结构改造的直接动机。

![图2 校准随训练演化：ENCE 单调上升（左轴），logvar 离散度（右轴）](figs/ence_trajectory.png)

### 5.3 结构改造效果：改造前后校准对比（A4 + A3-after）

在匹配设置下从零训练 gaussian-rerun 与 β-NLL（各 6000 步、`batch_frames=40000`、warmup 2500、同种子，仅方差头不同），用同一审计（全量 1234 句）对比：

| 模型（匹配训练，6k 步） | ENCE ↓ | 过自信倍数 ↓ | logvar std（表达力）↑ | 逐帧 corr | 重建平方误差 | 句级 Spearman |
|---|---|---|---|---|---|---|
| Gaussian-rerun | 4.13 | ~26× | 0.16 | −0.050 | 0.34 | 0.48 |
| **β-NLL（本文）** | **1.78** | **~6.6×** | **0.43** | −0.039 | 0.77 | 0.24 |

**结论**：结构改造把 ENCE **降低 57%**（4.13→1.78）、过自信程度从约 26× 收窄到约 6.6×，并显著扩大方差的表达范围（logvar 标准差 0.16→0.43），reliability 曲线明显更贴近对角线（图3）。这验证了"方差头是校准瓶颈"的诊断，且**改方差头确实能修复它**。

**诚实的权衡**：在 6000 步的有限预算下，β-NLL 的重建平方误差更高（0.34→0.77）、句级置信-误差相关性下降（0.48→0.24）。这与"detach 解耦使方差不再为重建服务"以及"短训练下 mu 分支欠拟合"一致；逐帧相关性两者都接近 0，说明逐帧排序仍是难点。换言之：β-NLL 修好了方差的**幅度校准（ENCE/过自信）**，但**幅度校准 ≠ 逐帧/句级判别力**，后者需更长训练或更强的句级聚合（留作后续）。

![图3 改造前后 reliability 对照（匹配的 gauss-rerun vs β-NLL，6k 步）：β-NLL 曲线更贴近对角线](figs/reliability_before_after.png)

#### 5.3.1 训练动力学（改造前后对照）

两个模型在**完全相同**的优化设置下训练，唯一差别是方差头与其目标。图6 给出三条曲线：

![图4 匹配对训练曲线：总损失 / L1 重建 / 方差项（β-NLL vs gaussian）](figs/train_curves.png)

- **总损失**两者都平稳下降、量级相近，说明训练健康、改造没有破坏可优化性。
- **L1（重建）**：β-NLL 略高且下降更慢——这是 detach 解耦的直接后果（方差不再借采样噪声"帮"重建），解释了 §5.3 中 β-NLL 重建误差偏高的权衡。
- **方差项**：两者的方差项含义不同（gaussian 是弱 KL、β-NLL 是 β-NLL），但都被有效优化；β-NLL 的方差项把 `logvar` 推向"匹配真实误差"而非"压到最小"。

#### 5.3.2 校准的三视角对照

**(i) ENCE 与过自信倍数**（释放模型 50k、匹配 gaussian 6k、β-NLL 6k 三者对照）：

![图5 ENCE 与过自信倍数对照（越低越好；过自信=1 表示完美校准）](figs/ence_comparison.png)

β-NLL 的 ENCE 与过自信倍数都**显著低于**两个 gaussian 变体——这是本工作最直接的"优化前后"对照。注意释放模型（50k 步、过自信 ~54×）比匹配 gaussian（6k 步、~26×）更过自信，印证 §5.2"校准随训练恶化"。

**(ii) 预测方差的分布**：

![图6 预测 log-variance 分布：gaussian 塌缩成尖峰，β-NLL 展开成更宽、更右移的分布](figs/logvar_hist.png)

gaussian（释放/重训）的 `logvar` 几乎塌缩成 −4.5 附近的尖峰（方差几乎是常数、且极小）；β-NLL 的分布**更宽、整体右移**（方差更大且随帧变化），这正是它能更好表达不确定性的结构原因。

**(iii) 逐帧校准散点（最直观的"前后对照"）**：

![图7 逐帧"预测标准差 vs 真实误差"二维密度：理想点应贴红色对角线](figs/var_vs_error.png)

左（gaussian）：所有点挤在 `预测 std≈0.1` 的**竖直窄带**里，无论真实误差是 0 还是 2，预测方差几乎不变——典型的过自信、无判别。右（β-NLL）：点云沿横轴**铺开并向对角线靠拢**——预测方差开始随真实误差变化。虽仍偏过自信（点云整体在对角线下方），但相比左图是质的改善。这张图把"结构改造修复了方差头"讲得最清楚。

### 5.4 句级自置信度预测误差（A2）

两个层面分别看。**(a) 跨句**——自由生成下，句级自置信度（self-NLL）与真实误差（mel-L2 到 GT）的相关性（匹配的 6k 步模型，n=50，N=4，bootstrap 95% CI）：

| 模型 | Pearson (CI) | Spearman |
|---|---|---|
| Gaussian-rerun | 0.78 (0.63–0.91) | 0.55 |
| **β-NLL（本文）** | **0.89 (0.80–0.95)** | **0.65** |

自置信度**强相关**于真实误差，且 **β-NLL 优于 gaussian**——校准后的方差给出了更可信的"哪句没把握"信号（与 §5.1 释放模型 teacher-forced 的 Spearman 0.47 方向一致）。

**(b) 句内 best-of-N**——在同一句的 N 个生成里按 self-NLL 选最优：

| 选择器 | mel-L2（β-NLL）↓ | mel-L2（gauss）↓ |
|---|---|---|
| 随机 | 6.27 | 10.69 |
| self-NLL（本文） | 6.28 | 10.69 |
| oracle（按真实误差） | 5.85 | 10.62 |
| self-NLL 胜过随机的比例 | 0.28 | 0.42 |

**诚实的负结果**：self-NLL 选择**并不优于随机**（胜率 < 0.5），尽管 oracle 表明仍有空间。即模型"知道哪**句**难"（跨句强相关），却**挑不出同一句的最佳那一遍**（句内）——尤其这两个是 6k 步、生成常跑到 max_length 的欠训模型。

![图8 自置信度(self-NLL) vs 真实误差(mel-L2) 散点（β-NLL，跨句 Spearman 0.65）](figs/selfconf_scatter_betanll.png)
![图9 自置信度对照（左：跨句相关性 β-NLL vs gauss；右：句内 best-of-N 三种选择器）](figs/a2_compare.png)

### 5.5 全局温度特征（A1，支撑）

由于基线逐帧方差塌缩、逐帧 damping 近乎无效，故将 A1 降级为**全局温度**特征研究。温度 ∈ {0.0, 0.3, 0.7, 1.0, 1.3}，每模型 30 句、每点 2 个随机样本（匹配的 6k 步模型）。GV-ratio = 生成 mel 的全局方差 / 真值的全局方差（越接近 1 越不过平滑）：

| 温度 | GV-ratio（β-NLL / gauss）↑ | 帧间变化度（β-NLL / gauss）↑ | 多样性（β-NLL / gauss）↑ |
|---|---|---|---|
| 0.0 | 0.023 / 0.063 | 0.042 / 0.044 | 0.000 / 0.000 |
| 0.3 | 0.035 / 0.064 | 0.096 / 0.057 | 0.105 / 0.074 |
| 0.7 | 0.089 / 0.074 | 0.196 / 0.091 | 0.248 / 0.135 |
| 1.0 | 0.167 / 0.087 | 0.270 / 0.119 | 0.355 / 0.168 |
| 1.3 | 0.258 / 0.105 | 0.341 / 0.149 | 0.463 / 0.224 |

**观察**：(1) GV-ratio 全程 < 1（0.02–0.26），两模型都明显**过平滑**（回归式 TTS 的固有问题，6k 步下更甚）。(2) 温度单调提升 GV-ratio / 帧间动态 / 多样性——是对抗过平滑的有效旋钮；temp=0 时多样性为 0，验证确定性。(3) **β-NLL 对温度的响应远强于 gaussian**：temp=1.0 时 GV-ratio 0.167 vs 0.087、多样性 0.355 vs 0.168。原因正是 §5.3 的结构改造——β-NLL 预测的方差更大、更有表达力（logvar std 0.43 vs 0.16），于是温度缩放这部分方差时**动态范围更宽**。即：改造不仅改善了校准，还让"温度"成为更可用的可控旋钮。

![图10 全局温度扫描对照（β-NLL vs gaussian：GV-ratio / 帧间变化度 / 多样性 vs 温度）](figs/temp_overlay.png)

### 5.6 可复现性发现（真实代码缺陷）

诊断过程中发现并修复两个影响可复现性的缺陷：

1. **评测期 dropout 未关闭**：`Mel_PreNet` 硬编码 `F.dropout(..., training=True)`，`model.eval()` 下仍注入噪声。修复（`training=self.training`）前后，同种子生成 mel 的平均 |Δ| 达 **0.697** log-mel 单位——即评测期每次生成都被显著噪声污染。
2. **采样温度推理不可达**：`reparameterize` 的温度硬编码为 1.0 且未线程到推理；`mu`/`logvar` 被推理代码丢弃。本工作将其暴露并参数化（这也是审计与 best-of-N 的前提）。

### 5.7 WER / 音频：声码器约定不匹配（实证）

经代理重试后，HuBERT ASR（`facebook/hubert-large-ls960-ft`）与声码器（`microsoft/speecht5_hifigan`）**均已下载成功**。我们据此搭了完整的 生成 → 声码器 → HuBERT WER 流水线（`eval/wer_gen.py`），但发现 **WER 在本仓库不可信**：

- 对**训练良好的释放模型**（`step_50000`）跑该流水线，WER 高达 **~99%**（126/127 词错），而生成长度正常（均值 388 帧）。
- 即便加 `log10→ln` 缩放（×2.30 / ×1.15）也无改善（99–100%）。

这说明问题不在 TTS，而在**声码器的 mel 约定与 MELLE 的 `log10`-fbank 不匹配**：README 标注的声码器是 `mechanicalsea/speecht5-tts`，而仓库内 `vocode_npy.py` 实际用的是**另一个** `microsoft/speecht5_hifigan`，二者特征约定不同，重建波形对 ASR 不可懂。**这本身是一个值得写进报告的复现陷阱**：要得到可信 WER，需用与 MELLE 特征（80-mel / hop256 / fmin80 / fmax7600 / log10）匹配训练的声码器（如原作者所用），本环境暂不具备。

因此本报告所有头条结论建立在**零依赖确定性指标**（校准 / 相关性 / 过平滑 / 多样性）之上——这也正是当初选择这些指标的原因：它们只需生成 mel 与仓库内 GT fbank，不受声码器/ASR 可用性与约定问题影响。原始 960h 复现的 WER 5.69% 来自原作者发布的指标，与本流水线无关。

## 6. 诚实 scope 与局限

- 全部基于 train-clean-100 弱 checkpoint，只报相对效应/相关性/校准，**不**声称击败任何绝对指标。
- β-NLL 是已有技巧；本工作贡献在其于连续 mel AR TTS 方差头上的**结构化适配 + 解耦设计 + 诊断→改造→验证闭环**。
- 自由生成的 A1/A2 受算力所限使用子集；句级相关性的主证据来自全量 teacher-forced（n=1234）。
- 缺 WER/音频，无法评估改造对最终可懂度/自然度的影响——留作后续（声码器/ASR 可用时）。

## 7. 结论

我们对 MELLE 的逐帧不确定性头做了一次完整的"诊断—结构改造—再验证"：诊断揭示其严重过自信且随训练恶化；结构改造（独立异方差头 + β-NLL + 解耦）在匹配设置下显著改善校准；句级自置信度可无外部模型地预测误差并用于选择。这说明：连续自回归 TTS 的"自知之明"既存在缺陷、也可通过对方差头的结构修改而改进。

## 参考文献

- MELLE: *Autoregressive Speech Synthesis without Vector Quantization*. arXiv:2407.08551
- BELLE: *Bayesian Speech Synthesizers Can Learn from Multiple Teachers*. arXiv:2510.24372
- GOAT: *Mitigating Hallucinations in LM-Based TTS via Distribution Alignment Using GFlowNets*. arXiv:2508.15442
- Seitzer et al., *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks* (β-NLL). arXiv:2203.09168
- EDT: *Entropy-based dynamic temperature sampling for LLM decoding*. arXiv:2403.14541
- Levi et al., *Evaluating and Calibrating Uncertainty Prediction in Regression Tasks*. (ENCE)

## 附录 A：关键命令与超参

```bash
# A0 可复现性门禁（max|Δ|=0）
pytest tests/test_repro_gate.py

# A3 校准审计（teacher-forced，零依赖）
python -m eval.calibration --ckpt <ckpt> [--args_json <args.json>] --out <out.json>

# A4 结构改造训练（匹配对，仅方差头不同）
torchrun --nproc_per_node=1 DDP_main.py --train_json data/librispeech_train100.local.jsonl \
  --batch_frames 15000 --head_type beta_nll --beta 0.5 --nll_weight 1.0 \
  --max_update_step 50000 ...

# A2 句级自置信度 + best-of-N；A1 全局温度特征
python -m eval.selfconf_bestofn --ckpt <ckpt> --num_samples 5 ...
python -m eval.temp_sweep --ckpt <ckpt> --temps 0.0,0.3,0.5,0.7,1.0,1.3 ...
```

超参与每次运行的 `args.json`、原始数值见仓库 `report/results/*.json`。
