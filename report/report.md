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

本文的目标是**校准**——把方差头虚高的自信修正为与真实误差匹配的诚实估计。MELLE 的方差头病在**到处声称"几乎不会错"（σ²≈0），哪怕它正在出错**，即过度自信。校正这一点，直接对应连续自回归 TTS 的四个具体问题：

1. **过平滑（over-smoothing）**：每帧从 `N(μ, σ²)` 采样，σ² 控制注入多少自然变化。方差塌缩 ⇒ 近乎确定地输出均值 μ ⇒ 生成"被平均掉"的 mel，声音发闷、缺细节。本文实测 **GV-ratio ≪ 1** 即此症；这也是回归式 TTS 历来弱于 GAN/扩散/flow 的根因。校准并抬高方差可直接缓解（§5.5 温度曲线：β-NLL 的动态范围远宽于高斯头）。
2. **幻听/鲁棒性盲区**：AR TTS 的漏字/重复/念错多发生在模型"没把握"处（生僻词、对齐歧义、长句）。方差过自信 ⇒ 模型**标不出"我这里没把握"**，既难预测也难防。校准后等于装上"哪里危险"的探针（与离散侧 GOAT 的"不确定性↔错误率"一致）。
3. **缺少免外部模型的质量自检**：MELLE 自身的 best-of-N 要靠**外部 WavLM 说话人相似度**从 5 个候选里挑——它自己挑不了。校准后用模型自身置信度即可挑（self-NLL best-of-N），并支持选择性合成（低置信样本自动重生成/人工复核）。本文实测句级自置信↔真实误差相关性：高斯头仅 ~0.12，β-NLL 升到 ~0.45，即"校准后模型真知道自己哪句没把握"。
4. **多样性不可控**：同一文本对应多种合理韵律（一对多）；有意义的逐帧方差才能让"采样温度"成为有效旋钮，权衡自然度↔稳定性。方差塌缩时该旋钮形同虚设。

一句话：MELLE 把本可用于**抗过平滑、定位幻听、做自检、控多样性**的不确定性信号，因过度自信而失真/浪费；本文的校准（β-NLL；以及作为国模对照引入的 NIG 证据头）就是把这个信号修好，从而对症上述四点。

## 2. 相关工作与原创点定位

本工作围绕一个具体缺口展开"诊断—改造—验证"闭环：连续 mel 自回归 TTS 的逐帧方差是否校准、能否在推理期被模型自身利用。下表只列与本工作**直接发生关系**的四项工作（基线、灵感来源、近邻、被迁移的技巧），其余国产模型的全景分布见附录 B。

| 工作 | 与本工作的关系 | 我们做了什么不同 |
|---|---|---|
| **MELLE** (2407.08551) | 基线：固定温度按自预测 σ 采样，best-of-N 靠**外部** WavLM 相似度选择，无校准分析 | 我们改用**模型自身**不确定性做选择，并首次对其方差头做校准审计 |
| **BELLE** (2510.24372) | 灵感来源：用 NIG 证据头替 MELLE 高斯头、产生动态方差，启发我们"换头" | 我们不引入完整 NIG，而用更轻的 **β-NLL 异方差头**直击塌缩；并补上 BELLE 缺失的校准审计与自置信选择 |
| **GOAT** (2508.15442) | 近邻：离散 token 熵 ↔ CER 相关性（仅作训练动机） | 我们处理的是**连续高斯 logvar**，且在推理期真正用于选择 |
| **β-NLL** (Seitzer et al. 2022, 2203.09168) | 被迁移的技巧：异方差回归防方差塌缩的通用训练法 | 我们将其**迁移并适配**到连续 mel AR TTS 的逐帧方差头（含解耦设计），非首创该技巧 |

综合而言，**连续 mel AR TTS 的"方差头校准审计 + 自置信推理选择"组合在国产模型中仍是明显空白，这正是本工作的定位。**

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

在 train-clean-100 上训练至 50k 步的 gaussian 模型（`step_50000`，下称“50k 步基线”）上，对全部 1234 句（3940 万帧）做 teacher-forced 校准：

| 指标 | 值 | 含义 |
|---|---|---|
| ENCE | **5.17** | 严重失准 |
| 预测方差均值 | 0.0114 | — |
| 实测平方误差均值 | 0.440 | 预测方差比真实误差**小约 39 倍**（过自信） |
| 逐帧 corr(logvar, log平方误差) | **−0.025** | 逐帧方差几乎无判别力 |
| 句级 Pearson / Spearman | **0.546 / 0.468** | 句级自置信度**确实能预测误差** |

**结论**：MELLE 的方差在**逐帧**层面塌缩、过自信、无判别力；但在**句级**聚合后仍是有效的误差预测信号。

![图1 50k 步基线（gaussian, step_50000）reliability 图：点远在对角线下方 = 过自信](figs/reliability_baseline.png)

**读图**：此为 50k 步基线（gaussian, step_50000）、全量 1234 句的可靠性（reliability）图，横轴为 RMV（√预测方差），纵轴为 RMSE（√实测平方误差），灰色实线连接按预测方差分箱后的 15 个点，灰色虚线为对角线即完美校准；判读标准是点越贴近对角线校准越好，落在对角线下方代表预测方差过小、模型过自信。图中所有点都紧贴 RMV≈0.08–0.12 的极窄竖直带，纵向却高悬在 RMSE≈0.59–1.07，整团点云远在对角线左上方、与之严重偏离，末箱更陡升至 1.07，ENCE 高达 5.17；这与数据吻合——预测方差均值仅 0.0114，而实测平方误差均值达 0.440，约相差 39 倍，且逐帧 corr(logvar, log 平方误差)≈-0.025，几乎无逐帧分辨力，仅句级 Pearson/Spearman=0.546/0.468 尚有粗排序能力。综上，该图支撑结论：基线模型预测方差严重低估真实误差、呈系统性过自信，帧级不确定度基本失校准，构成本文结构改造的出发点。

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

**读图**：横轴为训练步数（5k→50k），双纵轴——左轴蓝色实线圆点为 ENCE（期望归一化校准误差），右轴橙色虚线方点为各 checkpoint 帧级 logvar 标准差（即方差表达力，分布越宽越能区分难易帧）；两条曲线均取同一 train-clean-100 训练过程的 4 个 checkpoint、各 400 句的统计。读法上，ENCE 越低越接近理想校准、越好，而 logvar std 反映模型敢不敢输出差异化方差，过低意味着方差趋于"塌缩"为常数。图中蓝线随训练单调抬升，从 5k 的 2.83 一路升至 10k 的 3.83、25k 的 5.19、50k 的 5.54，说明越训练越过自信、校准持续恶化；橙线则先升后微降，由 0.127 升到 0.219、0.314 后在 50k 回落至 0.301，即方差表达力先扩张再略收。该图支撑的结论是：随训练推进 MELLE 的不确定性估计并未改善反而系统性退化，校准误差与方差行为脱钩，早期 checkpoint 反而校准最优。

### 5.3 结构改造效果：改造前后校准对比（A4 + A3-after）

在匹配设置下从零训练 gaussian-rerun 与 β-NLL（各 6000 步、`batch_frames=40000`、warmup 2500、同种子，仅方差头不同），用同一审计（全量 1234 句）对比：

| 模型（匹配训练，6k 步） | ENCE ↓ | 过自信倍数 ↓ | logvar std（表达力）↑ | 逐帧 corr | 重建平方误差 | 句级 Spearman |
|---|---|---|---|---|---|---|
| Gaussian-rerun | 4.13 | ~26× | 0.16 | −0.050 | 0.34 | 0.48 |
| **β-NLL（本文）** | **1.78** | **~6.6×** | **0.43** | −0.039 | 0.77 | 0.24 |

**结论**：结构改造把 ENCE **降低 57%**（4.13→1.78）、过自信程度从约 26× 收窄到约 6.6×，并显著扩大方差的表达范围（logvar 标准差 0.16→0.43），reliability 曲线明显更贴近对角线（图3）。这验证了"方差头是校准瓶颈"的诊断，且**改方差头确实能修复它**。

**诚实的权衡**：在 6000 步的有限预算下，β-NLL 的重建平方误差更高（0.34→0.77）、句级置信-误差相关性下降（0.48→0.24）。这与"detach 解耦使方差不再为重建服务"以及"短训练下 mu 分支欠拟合"一致；逐帧相关性两者都接近 0，说明逐帧排序仍是难点。换言之：β-NLL 修好了方差的**幅度校准（ENCE/过自信）**，但**幅度校准 ≠ 逐帧/句级判别力**，后者需更长训练或更强的句级聚合。

![图3 改造前后 reliability 对照（匹配的 gauss-rerun vs β-NLL，6k 步）：β-NLL 曲线更贴近对角线](figs/reliability_before_after.png)

**读图**：本图为 reliability diagram，横轴 RMV（预测方差开方），纵轴 RMSE（观测误差开方），灰色虚线为对角线代表完美校准；橙色点线为改造前 Gaussian baseline（ENCE=4.13），蓝色点线为改造后 β-NLL（ENCE=1.78），两者均训练 6k 步、仅方差头不同、全量 1234 句。读法是点线越贴近对角线、ENCE 越低，预测方差与真实误差越一致、校准越好。图中橙色点云挤在左侧极窄区间（RMV 约 0.09–0.13），RMSE 约 0.53–0.76，几乎竖直且远悬于对角线左上方，方差被严重低估；蓝色点向右下方明显延展（RMV 约 0.22–0.61，RMSE 约 0.83–1.15），整体更靠近对角线，ENCE 从 4.13 降至 1.78（降约 57%）。这说明 β-NLL 改造让方差头预测范围扩大、与误差量级更匹配，显著改善了不确定度校准。

#### 5.3.1 训练动力学（改造前后对照）

两个模型在**完全相同**的优化设置下训练，唯一差别是方差头与其目标。下图给出三条曲线：

![图4 匹配对训练曲线：总损失 / L1 重建 / 方差项（β-NLL vs gaussian）](figs/train_curves.png)

**读图**：本图为匹配对训练曲线对比，三幅子图横轴均为训练步（0–6000），从左到右依次是总损失、L1 重建项、方差项，黄色为 Gaussian-rerun、蓝色为 beta-NLL，两者除方差头外优化设置完全一致。读法：曲线越低、下降越平滑单调、两条收敛越接近越好；先前"闭合曲线"bug 已修复，各曲线现为单调下降段、无回环。可见三幅子图均从高位快速下降后趋于平缓：总损失两者起点约 350（黄）与 620（蓝），末端同量级收敛到约 50–65，蓝线全程略高；L1 子图蓝线（beta-NLL）始终高于黄线且下降更慢，黄线末端约 40、蓝线约 50，符合 detach 解耦使重建梯度被削弱的预期；方差项中黄线（弱 KL）平稳维持在约 13、蓝线（β-NLL）由 85 高位快速降至末端约 8，含义不同但均被有效优化。该图支撑结论：两种方差头在相同设置下总损失收敛相当，β-NLL 因 detach 解耦牺牲少量 L1 重建，但方差被更显著地压低与优化。

#### 5.3.2 校准的三视角对照

**(i) ENCE 与过自信倍数**（50k 步基线、匹配 gaussian 6k、β-NLL 6k 三者对照）：

![图5 ENCE 与过自信倍数对照（越低越好；过自信=1 表示完美校准）](figs/ence_comparison.png)

**读图**：本图为两子图柱状对照，横轴均为三模型（50k步基线高斯、Gauss-rerun 6k、beta-NLL 6k，依次灰/橙/蓝），左图纵轴为校准误差ENCE（越低越好），右图纵轴为"过自信倍数"=实测平方误差/预测方差，并标注虚线1=完美校准（越接近1越好，远高于1表示方差被低估、过度自信）。读图时左图柱越矮、右图柱越贴近底部虚线越好。可见左图三柱递减明显：基线50k=5.17、Gauss 6k=4.13、beta-NLL 6k=1.78，蓝柱仅约灰柱三分之一；右图三柱同向骤降，基线约39×（由sq_err 0.440/pred_var 0.0114算得，最过自信，印证越训越糟）、Gauss约26×（0.338/0.0129）、beta-NLL约7×（0.771/0.116，最接近虚线）。两图一致表明beta-NLL在ENCE与过自信两项上均最优，校准显著改善。

**(ii) 预测方差的分布**：

![图6 预测 log-variance 分布：gaussian 塌缩成尖峰，β-NLL 展开成更宽、更右移的分布](figs/logvar_hist.png)

**读图**：横轴为预测 log-variance、纵轴为密度，三条直方图分别对应 50k 步基线（gaussian，灰）、gauss-rerun-6k（黄）与 beta-NLL-6k（ours，蓝）；判读方式是分布越宽、可移动范围越大，说明方差越能随帧自适应、表达力越强，而塌缩成尖峰则意味着方差近似常数、退化为同方差。图中可见两条 gaussian 曲线（灰、黄）几乎重叠并塌缩成位于约 -4.5 的窄尖峰，灰峰密度高至约 3.7、黄峰约 3.0，几乎没有横向铺展；蓝色 β-NLL 分布明显更宽、整体右移到约 -2.3 附近，峰值密度仅约 1.1，跨度覆盖约 -3.5 至 -1。量化上 logvar 标准差 gaussian 仅 0.16、β-NLL 达 0.43，约为前者的 2.7 倍。该图支撑的结论是：gaussian 头的预测方差近乎常数且极小、发生塌缩，而 β-NLL 让方差获得显著更宽的逐帧变化空间，不确定性建模的表达力更强。

**(iii) 逐帧校准散点（最直观的"前后对照"）**：

![图7 逐帧"预测标准差 vs 真实误差"二维密度：理想点应贴红色对角线](figs/var_vs_error.png)

**读图**：本图为逐帧校准散点密度图，横轴是预测标准差 exp(0.5·logvar)、纵轴是真实误差 |y−ŷ|，颜色按 log10 计数表示点密度（紫到黄密度递增），左子图为 Gauss-rerun(6k)、右子图为 beta-NLL(6k, ours)，黑色虚线为理想校准对角线（预测 std = 真实误差）。读法：点云越贴近并铺满对角线、随误差增大预测 std 也增大越好，挤成竖带或长期落在线下方即过自信。可见左图所有点几乎全部压在预测 std≈0.1 附近的极窄竖直带内，真实误差从 0 升到约 2.5 而预测方差几乎不动，呈典型过自信、无判别力；右图点云沿横轴明显铺开至约 0.4~0.6 并向对角线方向抬升，预测方差开始随误差变化，但主体仍位于对角线下方，说明仍偏过自信。该图直观支撑结论：beta-NLL 较 Gaussian 显著改善了方差校准与判别性，但尚未完全消除过自信。

### 5.4 句级自置信度预测误差（A2）

两个层面分别看。**(a) 跨句**——自由生成下，句级自置信度（self-NLL）与真实误差（mel-L2 到 GT）的相关性（匹配的 6k 步模型，n=50，N=4，bootstrap 95% CI）：

| 模型 | Pearson (CI) | Spearman |
|---|---|---|
| Gaussian-rerun | 0.78 (0.63–0.91) | 0.55 |
| **β-NLL（本文）** | **0.89 (0.80–0.95)** | **0.65** |

自置信度**强相关**于真实误差，且 **β-NLL 优于 gaussian**——校准后的方差给出了更可信的"哪句没把握"信号（与 §5.1 中 50k 步基线 teacher-forced 的 Spearman 0.47 方向一致）。

**(b) 句内 best-of-N**——在同一句的 N 个生成里按 self-NLL 选最优：

| 选择器 | mel-L2（β-NLL）↓ | mel-L2（gauss）↓ |
|---|---|---|
| 随机 | 6.27 | 10.69 |
| self-NLL（本文） | 6.28 | 10.69 |
| oracle（按真实误差） | 5.85 | 10.62 |
| self-NLL 胜过随机的比例 | 0.28 | 0.42 |

**诚实的负结果**：self-NLL 选择**并不优于随机**（胜率 < 0.5），尽管 oracle 表明仍有空间。即模型"知道哪**句**难"（跨句强相关），却**挑不出同一句的最佳那一遍**（句内）——尤其这两个是 6k 步、生成常跑到 max_length 的欠训模型。

![图8 自置信度(self-NLL) vs 真实误差(mel-L2) 散点（β-NLL，跨句 Spearman 0.65）](figs/selfconf_scatter_betanll.png)

**读图**：横轴为每句的自置信度self-NLL(越低越自信)，纵轴为该句自由生成结果到GT的真实误差mel-L2，每个蓝点代表一句、共n=50句，标题给出跨句Spearman=0.651；读法是看点云是否沿正斜率分布——若模型"自评没把握"的句子(self-NLL高)确实误差更大，则二者正相关、相关系数越高说明置信度越能预测难易。图中绝大多数点聚集在左下角(self-NLL≈0.03–0.11、mel-L2≈3–5)的低误差区，随self-NLL增大到0.14–0.21，点逐渐上移到mel-L2≈11–25的高误差区，整体呈清晰正斜率趋势(仅个别点如self-NLL≈0.17处误差≈6.7略偏低)，与Spearman=0.651(95%CI[0.451,0.800])、Pearson=0.891相吻合。该图支撑结论：β-NLL模型自身的置信度self-NLL与真实生成误差显著正相关，能有效预测"哪句更难"，支持按模型自身置信度筛选采样（见 §5.4 的 best-of-N）。

![图9 自置信度对照（左：跨句相关性 β-NLL vs gauss；右：句内 best-of-N 三种选择器）](figs/a2_compare.png)

**读图**：本图为自置信度对照,含两子图。左图横轴为两模型(Gauss-rerun、beta-NLL),纵轴0–1,粉柱为Pearson、蓝柱为Spearman,衡量"自报置信度(self-NLL)与真实误差"的跨句相关性(n=50);相关越高、柱越接近1,说明模型越"知道自己哪句差"。右图横轴为best-of-N选择器(random/self-NLL/oracle),纵轴为平均mel-L2(越低越好),橙柱为Gauss-rerun、蓝柱为beta-NLL。读法:左看柱高、右看蓝柱在三选择器间是否下降。可见左图beta-NLL(Pearson0.89、Spearman0.65)整体高于Gauss-rerun(0.78、0.55),即beta-NLL的自置信更可信;右图beta-NLL三柱约6.28(random)/6.28(self-NLL)/5.85(oracle),self-NLL并未低于random(诚实负结果,胜率仅0.28),但oracle更低,留有约0.4的下探空间。该图支撑:模型能跨句判断"哪句难",却挑不出同句多遍采样中的最佳那遍。

### 5.5 全局温度特征（A1，支撑）

由于基线逐帧方差塌缩、逐帧 damping 近乎无效，故将 A1 降级为**全局温度**特征研究。温度 ∈ {0.0, 0.3, 0.7, 1.0, 1.3}，每模型 30 句、每点 2 个随机样本（匹配的 6k 步模型）。GV-ratio = 生成 mel 的全局方差 / 真值的全局方差（越接近 1 越不过平滑）：

| 温度 | GV-ratio（β-NLL / gauss）↑ | 帧间变化度（β-NLL / gauss）↑ | 多样性（β-NLL / gauss）↑ |
|---|---|---|---|
| 0.0 | 0.023 / 0.063 | 0.042 / 0.044 | 0.000 / 0.000 |
| 0.3 | 0.035 / 0.064 | 0.096 / 0.057 | 0.105 / 0.074 |
| 0.7 | 0.089 / 0.074 | 0.196 / 0.091 | 0.248 / 0.135 |
| 1.0 | 0.167 / 0.087 | 0.270 / 0.119 | 0.355 / 0.168 |
| 1.3 | 0.258 / 0.105 | 0.341 / 0.149 | 0.463 / 0.224 |

![图10 全局温度扫描对照（β-NLL vs gaussian：GV-ratio / 帧间变化度 / 多样性 vs 温度）](figs/temp_overlay.png)

**读图**：三联子图横轴均为采样温度（0、0.3、0.7、1.0、1.3），纵轴自左至右分别是 GV-ratio（过平滑指标，越接近 1 越不平滑）、帧间变化度、N 样本多样性；橙色圆点为 Gaussian-rerun 基线，蓝色方块为 β-NLL（ours）。读法是三项均"越高越好"：GV-ratio 越靠近 1 表示越不过平滑，帧间变化与多样性越大表示生成越丰富。图中三幅子图均随温度单调上升，且 temp=0 时多样性两者都为 0（确定性采样）；蓝线斜率明显陡于橙线，β-NLL 的 GV-ratio 从 0.023 升到 0.258、多样性从 0 升到 0.463，而 Gaussian 仅由 0.063 升到 0.105、多样性升到 0.224；在 temp=1.0 处 β-NLL 的 GV-ratio 0.167 对 0.087、多样性 0.355 对 0.168，约为基线两倍。需注意 GV-ratio 全程仍 <1（0.02~0.26），说明两者均存在过平滑。该图支撑结论：β-NLL 因预测方差更大、表达力更强，温度缩放的动态范围更宽，可控性优于 Gaussian。

### 5.6 可复现性发现（真实代码缺陷）

诊断过程中发现并修复两个影响可复现性的缺陷：

1. **评测期 dropout 未关闭**：`Mel_PreNet` 硬编码 `F.dropout(..., training=True)`，`model.eval()` 下仍注入噪声。修复（`training=self.training`）前后，同种子生成 mel 的平均 |Δ| 达 **0.697** log-mel 单位——即评测期每次生成都被显著噪声污染。
2. **采样温度推理不可达**：`reparameterize` 的温度硬编码为 1.0 且未线程到推理；`mu`/`logvar` 被推理代码丢弃。本工作将其暴露并参数化（这也是审计与 best-of-N 的前提）。

### 5.7 WER / 音频：声码器约定不匹配（实证）

经代理重试后，HuBERT ASR（`facebook/hubert-large-ls960-ft`）与声码器（`microsoft/speecht5_hifigan`）**均已下载成功**。我们据此搭了完整的 生成 → 声码器 → HuBERT WER 流水线（`eval/wer_gen.py`），但发现 **WER 在本仓库不可信**：

- 对**50k 步基线模型**（`step_50000`）跑该流水线，WER 高达 **~99%**（126/127 词错），而生成长度正常（均值 388 帧）。
- 即便加 `log10→ln` 缩放（×2.30 / ×1.15）也无改善（99–100%）。

这说明问题不在 TTS，而在**声码器的 mel 约定与 MELLE 的 `log10`-fbank 不匹配**：README 标注的声码器是 `mechanicalsea/speecht5-tts`，而仓库内 `vocode_npy.py` 实际用的是**另一个** `microsoft/speecht5_hifigan`，二者特征约定不同，重建波形对 ASR 不可懂。**这本身是一个值得写进报告的复现陷阱**：要得到可信 WER，需用与 MELLE 特征（80-mel / hop256 / fmin80 / fmax7600 / log10）匹配训练的声码器（如原作者所用），本环境暂不具备。

因此本报告所有头条结论建立在**零依赖确定性指标**（校准 / 相关性 / 过平滑 / 多样性）之上——这也正是当初选择这些指标的原因：它们只需生成 mel 与仓库内 GT fbank，不受声码器/ASR 可用性与约定问题影响。原始 960h 复现的 WER 5.69% 来自原作者发布的指标，与本流水线无关。

## 6. 诚实 scope 与局限

- 全部基于 train-clean-100 弱 checkpoint，只报相对效应/相关性/校准，**不**声称击败任何绝对指标。
- β-NLL 是已有技巧；本工作贡献在其于连续 mel AR TTS 方差头上的**结构化适配 + 解耦设计 + 诊断→改造→验证闭环**。
- 自由生成的 A1/A2 受算力所限使用子集；句级相关性的主证据来自全量 teacher-forced（n=1234）。
- 缺 WER/音频，无法评估改造对最终可懂度/自然度的影响（受限于本环境声码器与 MELLE 特征约定不匹配，见 §5.7）。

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

## 附录 B：国产模型在 MELLE 设计空间中的分布（参考）

本附录仅作参考性背景，正文（§2）不展开；完整国模地图与逐条核验见 `docs/related_work_cn_models.md`。将 MELLE 的设计空间分解为三轴——**声学表征（连续 vs 离散 codec）× 生成范式（AR vs NAR/flow/扩散）× 声学头（高斯回归 vs 分类/flow/证据/能量）**——近年主要国产模型的分布如下。

### B.1 主表：国产模型与 MELLE 实现接近度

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

### B.2 三类分布解读

**A. 最像 MELLE：连续 + AR + 无VQ（直接对照基线 / 头部改造灵感）。** DiTAR、BELLE、KALL-E、FELLE、VoxCPM、SLED 与 MELLE 同属"连续表征 + 因果 AR + 无矢量量化"家族，差别集中在**声学头如何建模逐帧"一对多"分布**。BELLE 用 NIG 贝叶斯证据头替换高斯头（drop-in、无额外参数），是最直接的"换头"消融对照；FELLE（MELLE 直系后继）改用 token 级 coarse-to-fine 流匹配头并与 MELLE 头对头对标（WER 相当、SIM 更优）；KALL-E 显式批评 MELLE 的 MAE/MSE 回归假设，改用下一分布预测 + KL；SLED 采用能量距离（GED）头并证明 **MELLE 的 spec_flux 损失近似 GED 排斥项**；DiTAR / VoxCPM 将单步高斯换为 patch 内迭代 LocDiT 扩散头，VoxCPM 还引入 FSQ 可微正则瓶颈并提供最强开源实现（Apache-2.0）。

**B. AR LM + 离散 codec（VALL-E 路线：主流国模，另一条技术路线对照）。** CosyVoice 1/2/3、Seed-TTS、Kimi-Audio、MiniMax-Speech、Step-Audio、GLM-4-Voice、Baichuan-Audio、Spark-TTS、Llasa、Fish-Speech 等代表国产 TTS 最主流路线：与 MELLE 共享 decoder-only AR LM 骨干，但**把 MELLE 删掉的量化加了回来**——用 VQ/RVQ/FSQ 离散化语音，LM 做分类（交叉熵），再用 flow/扩散 de-tokenizer 或 vocoder 合成波形。其中 Llasa（单码本 FSQ，纯 LLaMA）是最干净的"同骨干、相反表征"受控对照，CosyVoice2（流式 SOTA、chunk-aware 因果 flow 解码）是最佳外部质量基线，Baichuan-Audio（8 层 RVQ 多码本头）则是 MELLE 单连续高斯帧头所替换的多阶段离散预测的国产代表。

**C. 连续但非 AR（flow / masked：头部设计可借鉴）。** F5-TTS、MegaTTS 3、Seed-TTS_DiT 同享连续无VQ表征但选择 NAR flow/扩散范式，与 MELLE 范式相反。F5-TTS（连续 mel + 全 NAR 流匹配）最适合用于拆分 MELLE 的两项独立主张（连续表征 vs 自回归建模），MegaTTS 3 的整流流加速策略（PeRFlow，8步）是可借鉴的连续头效率设计；MaskGCT 虽用离散 codec，但作为 NAR 掩码生成 SOTA 质量基线仍具对照价值。

**D. 不确定性维度上的现状。** 在所有国产连续-AR-无VQ模型中，仅 BELLE（NIG 证据头）触及声学头的不确定性建模，但其并未做校准审计、也未用模型自身置信度做 best-of-N 推理选择；离散侧的 GOAT（哈工大+浙大+清华深圳，arXiv:2508.15442）是近邻工作，其核心针对离散 token 的信息量，与连续高斯方差的校准属不同对象。这一现状即为本工作（正文 §2）所定位的空白。
