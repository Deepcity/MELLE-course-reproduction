---
title: "MELLE（Autoregressive Speech Synthesis without Vector Quantization，无矢量量化自回归语音合成）连续自回归文本转语音不确定性头：诊断、改造与验证"
date: "2026-06"
---

> 课程结业报告 · 基于 MELLE（模型名；原论文为 Autoregressive Speech Synthesis without Vector Quantization，意为“无矢量量化的自回归语音合成”）的非官方复现。诊断与改造主要在 LibriSpeech train-clean-100 上完成；§5.8 在 train-960（960 小时）上复核三种方差头（均 2×A100 80GB）。本文只讨论同设置下的相对效果、相关性与校准结果；模型未训练至论文的 50k 小时规模，因此不与论文的词错误率（Word Error Rate，WER）1.47% 这一绝对指标比较。

## 摘要

MELLE 用逐帧对角高斯头预测连续 mel：每帧输出均值 mu 与对数方差 logvar，并通过重参数化采样。这个头让模型在每一帧都给出不确定性估计，但原始论文和常规复现并未检验这个估计是否可信。

本报告围绕三件事展开：第一，审计连续自回归文本转语音（Text-to-Speech，TTS）的预测方差，发现基线明显过自信，预测方差约比真实平方误差小 39 倍（期望归一化校准误差，Expected Normalized Calibration Error，ENCE=5.17），逐帧相关性接近 0，且训练越久校准越差；第二，把方差头改为独立的异方差多层感知机（Multilayer Perceptron，MLP），并用 β 加权负对数似然（Beta Negative Log-Likelihood，β-NLL）训练，减少重建损失对方差的压缩；第三，在匹配设置下比较改造前后，并用同一套审计和 best-of-N（从 N 个候选中选最优）实验检验效果。报告还记录了两个影响复现的代码问题：评测期 dropout 未关闭，采样温度在推理中不可达。

主要结论是：在仅方差头不同、各训练 6000 步的匹配设置下，β-NLL 把 ENCE 从 4.13 降到 1.78，过自信倍数从约 26× 降到约 6.6×，logvar 标准差从 0.16 提升到 0.43。代价也需要说明：重建误差升高，句级置信-误差相关性下降，说明 6k 步预算下校准改善与重建质量之间存在权衡。train-960 的三头对比显示，β-NLL 的幅度校准最好（ENCE 4.15→1.13、过自信 26×→3.8×），正态-逆伽马（Normal-Inverse-Gamma，NIG）证据头的句级排序最好（Spearman 0.54），两者各有优势，均优于原高斯头。

## 1. 引言：从复读现象说起

本工作起于一个可复现的复读现象：50k 步基线（train-clean-100、gaussian 头）在 test-clean 推理时，部分含常见词组的句子会反复生成同一小段声学内容。图1 的目标文本以“…GOOD BYE”结尾，生成 mel 频谱出现明显重复块，repeat_peak=0.92；同条件下一句正常生成仅为 0.15。

![图1 复读 vs 正常：生成 mel 频谱（50k 步基线）](figs/rep_spectrogram.png)

图1 展示两个生成 mel 频谱。上图的 repeat_peak=0.92，时间轴上出现成块重复的竖直纹理；下图 repeat_peak=0.15，频谱随时间持续变化。repeat_peak 是去均值后 mel 序列在 lag≥25 帧上的最大自相似峰，越接近 1 越接近复读。这个例子说明基线确实会进入重复轨迹。

为定位成因，对该基线做一组受控生成：统一以约 3 s 参考提示 + 800 帧生成预算，每组 12 句，按目标文本是否含常见词组（GOOD NIGHT / THANK YOU / GOOD BYE 等）分组，并扫描采样温度。用两个指标量化：repeat_peak（上述复读强度）与 never-stop 率（生成跑满 800 帧预算、停止头始终不触发的比例）。

![图2 复读强度 / 失控率 vs 采样温度](figs/rep_temperature.png)

图2 比较不同采样温度下的复读强度和 never-stop 率。温度从 0 升到 1.0 时，含词组组的 repeat_peak 从 0.82 降到 0.42，对照组从 0.84 降到 0.39，两组几乎同步下降；never-stop 只在含词组组出现，约 0.08（12 句中 1 句）。这说明复读强度主要受采样确定性影响，而不是由某个具体词组单独触发；极端的“停不下来”则更少见，并集中在含常见词组的样本中。

![图3 分布内（in-domain，train）vs 分布外（Out-of-Distribution，OOD，test）](figs/rep_train_vs_test.png)

图3 固定温度 1.0，比较 test/train × 含词组/对照四组。train 与 test 的 repeat_peak 接近（约 0.34–0.42），train 组没有 never-stop。模型见过训练句并不能消除复读，因此这个问题更像解码动力学问题，而不是简单的分布外（Out-of-Distribution，OOD）或记忆失败。

这个现象把问题引向 MELLE 的不确定性头。自回归 TTS 在逐帧采样接近确定时，容易进入重复轨迹；提高温度能缓解复读，也与图2 的趋势一致。MELLE 每帧的采样幅度由预测方差控制，如果方差长期偏小，默认生成就接近确定。接下来要检验的是：MELLE 的逐帧方差是否可信，修正它是否有助于改善这类失效。

### 1.1 MELLE 与其逐帧不确定性头

MELLE 是连续 mel 自回归零样本 TTS：以文本为前缀，自回归地逐帧预测 80 维 log-mel，经声码器还原波形。与 VALL-E 等“离散 codec token + 多阶段”路线不同，MELLE 不做矢量量化，而用一个 **latent sampling 头**（`modules/modules.py: Mel_PostNet`）建模每帧的连续分布：

  - 预测 `mu`（80 维）与 `logvar`（80 维），重参数化 `z = mu + exp(0.5·logvar)·ε`；
  - `vae_decoder` 对 `z` 精修，可选 conv `postnet` 残差；
  - 训练损失 L = L1 + L2 + 5e-2·L_KL − 1.0·spec_flux + BCE_stop，其中 KL 表示 Kullback-Leibler divergence（KL 散度，用于约束分布差异），BCE 表示 Binary Cross-Entropy（二元交叉熵，用于停止头）；方差仅由一个权重 5e-2 的弱 KL 风格项弱监督。

因此，MELLE 每帧都输出一个不确定性估计。本文的问题很直接：这个估计能否反映真实误差？如果不能，是否可以通过改造方差头让它更可信，并在推理中使用？

### 1.2 动机：校准不确定性能解决文本转语音的什么问题

本文的目标是校准：让预测方差与真实误差的量级一致。基线的核心问题是系统性过自信：即便正在出错，它给出的 σ² 仍然很小，已超出“方差略有偏差”的范畴。这个问题会影响连续自回归 TTS 的四类能力：

1.  过平滑：每帧从 N(μ, σ²) 采样，σ² 控制注入的自然变化。方差塌缩会让输出近似均值 μ，导致 mel 被平均化、声音缺少细节。本文用全局方差比（Global Variance ratio，GV-ratio）≪1 观察到这一点；校准并抬高方差后，温度调节范围明显变宽（§5.5）。
2.  错误与鲁棒性盲区：漏字、重复和念错常出现在模型不确定的位置。若方差长期过小，模型就无法标出这些风险片段；校准后的方差可以作为“哪里可能出错”的内部信号。
3.  质量自检：原 MELLE 的 best-of-N 依赖外部 WavLM 说话人相似度。若模型自身置信度可信，就可以用模型自身负对数似然（self Negative Log-Likelihood，self-NLL）做候选筛选，或对低置信样本触发重生成和人工复核。本文实测句级 self-NLL 与真实误差存在相关性。
4.  多样性不可控：同一文本对应多种合理韵律（一对多）；有意义的逐帧方差才能让“采样温度”成为有效旋钮，权衡自然度↔稳定性。方差塌缩时该旋钮形同虚设。

简言之，MELLE 本来可以用不确定性来缓解过平滑、标记高风险片段、做质量自检并控制多样性；但基线方差过小，使这些信号失真。本文用 β-NLL 和 NIG 对照来检验：换一个方差学习目标，能否让这一路信号重新可用。

## 2. 相关工作与原创点定位

本工作关注一个具体空白：连续 mel 自回归 TTS 的逐帧方差是否校准，以及这种方差能否在推理期被模型自身使用。下表只保留与本文直接相关的四类工作；更完整的国产模型分布放在附录 B。表中 AR 表示 Autoregressive（自回归），CER 表示 Character Error Rate（字符错误率）。

| 工作                             | 与本工作的关系                                              | 本文做了什么不同                                                     |
| ------------------------------ | ---------------------------------------------------- | ------------------------------------------------------------ |
| **MELLE**                      | 基线：固定温度按自预测 σ 采样，best-of-N 靠**外部** WavLM 相似度选择，无校准分析 | 本文改用**模型自身**不确定性做选择，并首次对其方差头做校准审计                            |
| **BELLE**                      | 灵感来源：用 NIG 证据头替 MELLE 高斯头、产生动态方差，启发“换头”              | 本文不引入完整 NIG，仅以更轻的 **β-NLL 异方差头**直击塌缩；并补上 BELLE 缺失的校准审计与自置信选择 |
| **GOAT**                       | 近邻：离散 token 熵 ↔ CER 相关性（仅作训练动机）                     | 本文处理的是**连续高斯 logvar**，且在推理期真正用于选择                            |
| **β-NLL**（Seitzer et al. 2022） | 被迁移的技巧：异方差回归防方差塌缩的通用训练法                              | 本文将其**迁移并适配**到连续 mel AR TTS 的逐帧方差头（含解耦设计），非首创该技巧             |

总的来说，现有工作很少同时审计连续 mel 自回归 TTS 的方差校准，并把模型自身置信度用于推理选择；本文的贡献就落在这个交叉点上。

## 3. 方法：诊断、改造与验证

### 3.1 诊断：校准审计（A3）

诊断时使用 teacher-forced 前向，得到逐帧对齐的 (mu, logvar, y)（MELLE.calibration_forward），避免自由生成中的对齐漂移。指标包括 ENCE、reliability 图（比较均方根预测方差，Root Mean Variance，RMV，与均方根误差，Root Mean Square Error，RMSE）、逐帧 pearson(logvar, log 平方误差)，以及句级 pearson/spearman(均值 logvar, 均值误差)。

### 3.2 结构改造：异方差 β-NLL（Beta Negative Log-Likelihood，β 加权负对数似然）方差头（A4）

基线方差过自信的原因主要有两点：方差在损失中既会被重建项压低，又没有得到足够明确的误差匹配监督。

1.  重建项会压低方差：L1/L2 作用在含采样噪声的输出上。更大的 σ 会引入更多噪声并增大重建损失，因此梯度倾向于把 logvar 压向更小值，让采样输出接近 μ。
2.  方差监督不匹配：原模型中直接约束 logvar 的主要是权重 5e-2 的 KL 风格项，它既太弱，也不是让 σ² 匹配真实逐帧误差 (y−μ)² 的异方差似然。因此方差既难以抵抗塌缩，也没有明确的校准目标。
3.  训练越久越过自信：随着 μ 变准，重建项继续压低 σ；弱 KL 项不足以抵消这一趋势。§5.2 中 ENCE 从 5k 到 50k 单调上升，正好对应这个机制。

对应地，本文做了三处改动：

1.  **独立方差头**：把 `logvar` 从共享线性中拆出，用专用 2 层 MLP（`hidden→256→80`, SiLU）预测，并钳制 `logvar∈[−7,2]`。
2.  **β-NLL 目标**：以 `L_βNLL = mean( stop_grad(var^β) · 0.5·[log2π + logvar + (y−mu)²/var] )`（β=0.5） 取代权重 5e-2 的弱 KL 项，使 `logvar` 真正预测逐帧误差；detached 的 `var^β` 权重防止方差塌缩/爆炸（Seitzer 2022）。
3.  **解耦塌缩压力**：训练时重建路径的重参数化对 std 做 `detach()`，切断 L1/L2 反传去压低 `logvar`；方差仅由 β-NLL 训练。

除方差头外，骨干、`spec_flux`、BCE stop、postnet、优化器/调度/步数/数据/种子全部不变——**唯一变量是方差头**。

### 3.3 再验证

再验证分两步：先在完全匹配设置下从零训练 gaussian-rerun 与 β-NLL，比较方差头改造前后的校准和自置信度；再在 train-960 上扩展为 gaussian / β-NLL / NIG 三种方差头对比，把 BELLE 的 NIG 证据头纳入同一审计。

## 4. 实验设置

  - 数据：LibriSpeech train-clean-100；评测用 test-clean 续写对（1234 对，子集见各表注）。
  - 模型：12 层 / 1024 / 16 头；`norm=layer`, `relu/relu/tanh`，学习率 5e-4，inverse-sqrt 调度。
  - 训练：匹配对各 6000 步，batch_frames=40000，warmup 2500，2×A100 分布式数据并行（Distributed Data Parallel，DDP），仅方差头不同（同种子、同数据、同调度）。
  - 训练效率优化：初始 batch_frames=15000 时图形处理器（Graphics Processing Unit，GPU）欠载；改为 40000 后显存约 52GB/80GB、利用率 94–97%、0.70 s/step，再增大 batch 已无明显收益。匹配对两模型合计约 2.4 GPU-小时。正式训练前先测 step time，比直接沿用默认 batch 更稳妥。
  - 960h 三头对比（§5.8）：LibriSpeech train-960，gaussian / β-NLL / NIG 各 10000 步，batch_frames=40000，warmup 10000，单卡匹配；仅方差头不同。NIG 使用 BELLE 式 Normal-Inverse-Gamma 证据头（eval/losses.py: nig_loss）。
  - 指标：以零依赖、确定性指标为主，包括 GV-ratio、帧间 L1 变化度、N 样本多样性（长度对齐）、mel-L2-to-GT（Ground Truth，真实标注）、模型自身 logvar/self-NLL、ENCE/reliability。
  - WER 与音频：HuBERT 自动语音识别（Automatic Speech Recognition，ASR）和 SpeechT5 HiFi-GAN（High-Fidelity Generative Adversarial Network，高保真生成对抗网络）可下载，但该声码器的 mel 约定与 MELLE 的 log10-fbank 不匹配，重建音频无法被 ASR 稳定识别。因此 WER 不作为可信指标；主要结论不依赖它。说话人相似度因 WavLM 自动说话人验证（Automatic Speaker Verification，ASV）权重缺失而省略。
  - **可复现性门禁**：A0 重构后，gaussian 基线在固定种子下生成 mel 与改造前**逐比特一致**（max|Δ|=0，10 句）。

## 5. 结果与分析

### 5.1 诊断：基线方差头严重过自信（A3，全量 1234 句）

在 train-clean-100 上训练至 50k 步的 gaussian 模型（`step_50000`，下称“50k 步基线”）上，对全部 1234 句（3940 万帧）做 teacher-forced 校准：

| 指标                       | 值                 | 含义                        |
| ------------------------ | ----------------- | ------------------------- |
| ENCE                     | **5.17**          | 严重失准                      |
| 预测方差均值                   | 0.0114            | —                         |
| 实测平方误差均值                 | 0.440             | 预测方差比真实误差**小约 39 倍**（过自信） |
| 逐帧 corr(logvar, log平方误差) | **−0.025**        | 逐帧方差几乎无判别力                |
| 句级 Pearson / Spearman    | **0.546 / 0.468** | 句级自置信度**确实能预测误差**         |

结果显示：基线方差在逐帧层面塌缩、过自信且几乎无判别力；聚合到句级后，它仍保留一定误差排序能力。

![图4 50k 步基线（gaussian, step_50000）reliability 图：点远在对角线下方 = 过自信](figs/reliability_baseline.png)

图4 是 50k 步基线在全量 1234 句上的 reliability 图。15 个分箱点几乎挤在 RMV≈0.08–0.12 的窄带内，而 RMSE 位于 0.59–1.07，整体远离理想对角线；ENCE=5.17。数值上，预测方差均值只有 0.0114，真实平方误差均值为 0.440，相差约 39 倍；逐帧 corr(logvar, log 平方误差)≈-0.025，几乎没有帧级分辨力。基线的问题因此很明确：预测方差系统性低估真实误差。

### 5.2 校准随训练单调恶化（A3 轨迹）

对 5k/10k/25k/50k 四个 checkpoint（每个 400 句）做同样审计：

| step  | ENCE | logvar std |
| ----- | ---- | ---------- |
| 5001  | 2.83 | 0.127      |
| 10000 | 3.83 | 0.219      |
| 25000 | 5.19 | 0.314      |
| 50000 | 5.54 | 0.301      |

ENCE 随训练步数单调上升。在当前弱 KL 目标下，方差头越训越过自信，可信度随训练持续下降。

![图5 校准随训练演化：ENCE 单调上升（左轴），logvar 离散度（右轴）](figs/ence_trajectory.png)

图5 追踪 5k、10k、25k、50k 四个 checkpoint。ENCE 从 2.83 升到 3.83、5.19、5.54；logvar std 先从 0.127 升到 0.314，50k 时回落到 0.301。也就是说，方差分布一度变宽，但校准仍持续恶化。这个趋势支持 §3.2 的解释：重建压力持续压低方差，弱 KL 项不足以把它拉回真实误差量级。

### 5.3 结构改造效果：改造前后校准对比（A4 + A3-after）

在匹配设置下从零训练 gaussian-rerun 与 β-NLL（各 6000 步、`batch_frames=40000`、warmup 2500、同种子，仅方差头不同），用同一审计（全量 1234 句）对比：

| 模型（匹配训练，6k 步）  | ENCE ↓   | 过自信倍数 ↓    | logvar std（表达力）↑ | 逐帧 corr | 重建平方误差 | 句级 Spearman |
| -------------- | -------- | ---------- | ---------------- | ------- | ------ | ----------- |
| Gaussian-rerun | 4.13     | ~26×      | 0.16             | −0.050  | 0.34   | 0.48        |
| **β-NLL（本文）**  | **1.78** | **~6.6×** | **0.43**         | −0.039  | 0.77   | 0.24        |

改造后，ENCE 从 4.13 降到 1.78，过自信倍数从约 26× 降到约 6.6×，logvar 标准差从 0.16 提升到 0.43；图6 的 reliability 曲线也更接近对角线。这说明校准瓶颈确实主要来自方差头。

同时，这个改造有代价：在 6000 步预算下，β-NLL 的重建平方误差从 0.34 升到 0.77，句级置信-误差相关性从 0.48 降到 0.24。也就是说，β-NLL 改善了方差的幅度校准，但没有同步解决逐帧排序和句级判别；这些可能需要更长训练或更好的聚合方法。

![图6 改造前后 reliability 对照（匹配的 gauss-rerun vs β-NLL，6k 步）：β-NLL 曲线更贴近对角线](figs/reliability_before_after.png)

图6 比较改造前后的 reliability 曲线。Gaussian-rerun 的分箱点集中在 RMV≈0.09–0.13、RMSE≈0.53–0.76，典型表现是方差范围窄且整体偏小；β-NLL 的点向 RMV≈0.22–0.61 展开，ENCE 从 4.13 降到 1.78。换句话说，β-NLL 让预测方差的量级更接近真实误差，但仍没有达到完全校准。

#### 5.3.1 训练动力学（改造前后对照）

两个模型在**完全相同**的优化设置下训练，唯一差别是方差头与其目标。下图给出三条曲线：

![图7 匹配对训练曲线：总损失 / L1 重建 / 方差项（β-NLL vs gaussian）](figs/train_curves.png)

图7 对比两个模型的训练曲线。总损失都快速下降并在后期趋稳，β-NLL 全程略高；L1 重建项中，β-NLL 高于 Gaussian-rerun，符合 detach 解耦削弱重建梯度的预期；方差项里，弱 KL 大致稳定在 13 左右，β-NLL 从约 85 降到约 8。两者都能正常优化，但 β-NLL 用一部分重建代价换来了更明确的方差学习信号。

#### 5.3.2 校准的三视角对照

**(i) ENCE 与过自信倍数**（50k 步基线、匹配 gaussian 6k、β-NLL 6k 三者对照）：

![图8 ENCE 与过自信倍数对照（越低越好；过自信=1 表示完美校准）](figs/ence_comparison.png)

图8 汇总 ENCE 与过自信倍数。50k 基线、Gauss-rerun 6k、β-NLL 6k 的 ENCE 分别为 5.17、4.13、1.78；过自信倍数约为 39×、26×、7×。β-NLL 在两项指标上都最接近理想值，说明它显著缓解了方差低估。

**(ii) 预测方差的分布**：

![图9 预测 log-variance 分布：gaussian 塌缩成尖峰，β-NLL 展开成更宽、更右移的分布](figs/logvar_hist.png)

图9 展示 logvar 分布。两个 gaussian 模型几乎都塌缩在约 -4.5 的窄峰附近；β-NLL 分布更宽，并整体右移到约 -2.3。logvar 标准差从 0.16 提升到 0.43，说明 β-NLL 让方差具备了更大的逐帧变化空间。

**(iii) 逐帧校准散点（最直观的“前后对照”）**：

![图10 逐帧“预测标准差 vs 真实误差”二维密度：理想点应贴红色对角线](figs/var_vs_error.png)

图10 是逐帧预测标准差与真实误差的密度图。Gaussian-rerun 几乎是一条 std≈0.1 的竖带，真实误差从 0 到约 2.5 时预测方差基本不变；β-NLL 沿横轴展开到约 0.4–0.6，并向对角线靠近。它改善了校准和判别性，但主体仍在线下方，说明过自信尚未完全消除。

### 5.4 句级自置信度预测误差（A2）

这里分两层看：(a) 跨句层面，自由生成下的句级 self-NLL 与 mel-L2-to-GT 的相关性（6k 步模型，n=50，N=4，bootstrap 95% 置信区间，Confidence Interval，CI）：

| 模型             | Pearson (CI)         | Spearman |
| -------------- | -------------------- | -------- |
| Gaussian-rerun | 0.78 (0.63–0.91)     | 0.55     |
| **β-NLL（本文）**  | **0.89 (0.80–0.95)** | **0.65** |

跨句结果表明，模型自身置信度能预测真实误差，β-NLL 强于 gaussian；这与 §5.1 中 50k 基线 teacher-forced 的句级 Spearman 0.47 方向一致。

**(b) 句内 best-of-N**——在同一句的 N 个生成里按 self-NLL 选最优：

| 选择器              | mel-L2（β-NLL）↓ | mel-L2（gauss）↓ |
| ---------------- | -------------- | -------------- |
| 随机               | 6.27           | 10.69          |
| self-NLL（本文）     | 6.28           | 10.69          |
| oracle（按真实误差）    | 5.85           | 10.62          |
| self-NLL 胜过随机的比例 | 0.28           | 0.42           |

负结果也需要保留：同一句的多次生成中，按 self-NLL 选择并不优于随机，胜率低于 0.5；oracle 结果说明存在可选择空间，但当前自置信度还不能稳定挑出同一句的最佳样本。一个可能原因是两个 6k 模型仍欠训，生成经常跑到 max_length。

![图11 自置信度(self-NLL) vs 真实误差(mel-L2) 散点（β-NLL，跨句 Spearman 0.65）](figs/selfconf_scatter_betanll.png)

图11 展示 β-NLL 的跨句 self-NLL 与 mel-L2 关系。self-NLL 越高，生成误差总体越大；Spearman=0.651（95% CI [0.451, 0.800]），Pearson=0.891。大多数低 self-NLL 样本集中在 mel-L2≈3–5，高 self-NLL 样本上移到 11–25 区间。这个结果支持“模型能判断哪句话更难”，但不等同于能在同一句内挑出最佳采样。

![图12 自置信度对照（左：跨句相关性 β-NLL vs gauss；右：句内 best-of-N 三种选择器）](figs/a2_compare.png)

图12 左侧比较跨句相关性：β-NLL 的 Pearson/Spearman 为 0.89/0.65，高于 Gauss-rerun 的 0.78/0.55。右侧比较 best-of-N：β-NLL 的 random 与 self-NLL 平均 mel-L2 都约 6.28，oracle 为 5.85；self-NLL 没有优于随机。结论是，置信度能做跨句难度排序，但暂时不能做稳定的句内选择。

### 5.5 全局温度对生成特征的影响（A1）

由于基线逐帧方差塌缩，逐帧 damping 几乎不起作用，A1 改为全局温度实验。温度取 {0.0, 0.3, 0.7, 1.0, 1.3}，每模型 30 句、每点 2 个随机样本；GV-ratio 定义为生成 mel 全局方差 / 真值全局方差，越接近 1 越不易过平滑。

| 温度  | GV-ratio（β-NLL / gauss）↑ | 帧间变化度（β-NLL / gauss）↑ | 多样性（β-NLL / gauss）↑ |
| --- | ------------------------ | --------------------- | ------------------- |
| 0.0 | 0.023 / 0.063            | 0.042 / 0.044         | 0.000 / 0.000       |
| 0.3 | 0.035 / 0.064            | 0.096 / 0.057         | 0.105 / 0.074       |
| 0.7 | 0.089 / 0.074            | 0.196 / 0.091         | 0.248 / 0.135       |
| 1.0 | 0.167 / 0.087            | 0.270 / 0.119         | 0.355 / 0.168       |
| 1.3 | 0.258 / 0.105            | 0.341 / 0.149         | 0.463 / 0.224       |

![图13 全局温度扫描对照（β-NLL vs gaussian：GV-ratio / 帧间变化度 / 多样性 vs 温度）](figs/temp_overlay.png)

图13 显示三项指标都随温度升高而上升。β-NLL 的变化更明显：GV-ratio 从 0.023 升到 0.258，多样性从 0 升到 0.463；Gaussian 分别只升到 0.105 和 0.224。temp=1.0 时，β-NLL 的 GV-ratio 和多样性约为 Gaussian 的两倍。不过两者 GV-ratio 仍远低于 1，说明过平滑并未消失，只是 β-NLL 给了更宽的温度调节范围。

### 5.6 可复现性发现（真实代码缺陷）

诊断过程中发现并修复两个影响可复现性的缺陷：

1.  **评测期 dropout 未关闭**：`Mel_PreNet` 硬编码 `F.dropout(..., training=True)`，`model.eval()` 下仍注入噪声。修复（`training=self.training`）前后，同种子生成 mel 的平均 |Δ| 达 **0.697** log-mel 单位——即评测期每次生成都被显著噪声污染。
2.  采样温度推理不可达：reparameterize 的温度硬编码为 1.0，且推理代码丢弃 mu/logvar。本工作将温度暴露为参数，并保留方差信息，作为审计和 best-of-N 的前提。

### 5.7 词错误率（Word Error Rate，WER）/ 音频：声码器约定不匹配（实证）

在代理重试后，HuBERT ASR（Automatic Speech Recognition，自动语音识别）和 SpeechT5 HiFi-GAN（High-Fidelity Generative Adversarial Network，高保真生成对抗网络）声码器均可下载。本文据此搭建了生成 → 声码器 → HuBERT WER 流水线（eval/wer_gen.py），但实验表明该流水线在本仓库中不可信：

  - 对**50k 步基线模型**（`step_50000`）跑该流水线，WER 高达 **~99%**（126/127 词错），而生成长度正常（均值 388 帧）。
  - 即便加 `log10→ln` 缩放（×2.30 / ×1.15）也无改善（99–100%）。

原因主要是 mel 约定不匹配，而不是 TTS 模型本身失效。README 标注的声码器是 mechanicalsea/speecht5-tts，仓库内 vocode_npy.py 实际使用 microsoft/speecht5_hifigan；二者与 MELLE 的 log10-fbank 特征约定并不一致，重建波形无法被 ASR 稳定识别。可信 WER 需要与 MELLE 特征（80-mel / hop256 / fmin80 / fmax7600 / log10）匹配训练的声码器，本环境暂不具备。

因此，本文的主要结论只依赖校准、相关性、过平滑和多样性等零依赖指标；这些指标只需要生成 mel 与仓库内真实标注（Ground Truth，GT）fbank，不受声码器和 ASR 约定影响。原始 960h 复现的 WER 5.69% 来自原作者发布结果，不来自本文这条流水线。

### 5.8 扩展：960h 全量数据上的三种方差头对比（含 NIG（Normal-Inverse-Gamma，正态-逆伽马）证据头）

前述实验主要在 train-clean-100 上完成。为了在更大数据规模上复核，并纳入 NIG 证据头，本文在 LibriSpeech train-960 上用匹配设置训练三种模型：gaussian、β-NLL、NIG，各 10000 步（batch_frames=40000、warmup 10000、单卡、同数据同调度），唯一变量仍是方差头。

  - **gaussian**：MELLE 原头（弱 KL）；
  - **β-NLL**：本文的异方差头（§3.2）；
  - NIG：BELLE 式贝叶斯证据头（Normal-Inverse-Gamma，预测 γ/ν/α/β，aleatoric 方差 = β/(α−1)）。它对外仍暴露 (mu, logvar) 接口（logvar=log(β/(α−1))），因此可复用同一套审计、自置信和推理代码。

对三者各跑全量 1234 句 teacher-forced 校准：

| head（960h, 10k 步） | ENCE ↓   | 过自信倍数 ↓    | 预测方差均值 | logvar std（表达力）↑ | 句级 Spearman（自置信↔误差）↑ |
| ----------------- | -------- | ---------- | ------ | ---------------- | --------------------- |
| gaussian（MELLE）   | 4.15     | ~26×      | 0.0138 | 0.20             | 0.118                 |
| **β-NLL（本文）**     | **1.13** | **~3.8×** | 0.117  | 0.48             | 0.447                 |
| **NIG（BELLE）**    | 4.72     | ~9.3×     | 0.035  | **0.62**         | **0.544**             |

![图14 三头 reliability 对照（960h，10k 步）：β-NLL 最贴对角线，NIG 跨度最大但仍偏上](figs/bakeoff960_reliability.png)

图14 是三种方差头的 reliability 图。gaussian 集中在 RMV≈0.08–0.13、RMSE≈0.56–0.68，明显过自信；β-NLL 向右展开到 RMV≈0.65，并最接近对角线（ENCE 1.13）；NIG 的 RMV 跨度最大（约 0.05→0.65），但整体仍高于对角线，ENCE=4.72。由此可见，β-NLL 的方差幅度最接近真实误差，NIG 的方差变化范围最大但整体仍偏小。

![图15 三头 ENCE / 过自信 / 句级自置信 对照](figs/bakeoff960_ence.png)

图15 汇总三项指标：ENCE 上，β-NLL=1.13 最低，gaussian=4.15，NIG=4.72；过自信倍数上，β-NLL≈4×，NIG≈9×，gaussian≈26×；句级 self-NLL 与误差的 Spearman 上，NIG=0.54 最高，β-NLL=0.45，gaussian=0.12。结论是：β-NLL 赢在幅度校准，NIG 赢在排序判别，二者都明显优于原高斯头。

![图16 三头预测 log-variance 分布：NIG 最宽，gaussian 最窄](figs/bakeoff960_logvar.png)

图16 展示三种 logvar 分布。gaussian 最窄（logvar std 0.20），β-NLL 更宽（0.48），NIG 最宽（0.62）。这与图14 中 NIG 的 RMV 跨度最大一致，也说明 NIG 更愿意输出差异化方差。

![图17 三头逐帧“预测 std vs 真实误差”二维密度](figs/bakeoff960_varerr.png)

图17 比较逐帧预测 std 与真实 |误差|。gaussian 仍挤在 std≈0.1 的竖带；β-NLL 与 NIG 沿横轴明显展开，说明方差会随误差变化。但两者主体仍在对角线上方，即真实误差大于预测 std，过自信尚未完全解决。

分项来看，三种方差头没有单一赢家：

  - 幅度校准（ENCE / 过自信）：β-NLL 最好（ENCE 1.13、过自信 3.8×），把高斯的 26× 收窄近一个量级；NIG 的过自信倍数居中（9.3×），但 ENCE 最高（4.72），说明它虽然更敢输出差异化方差，整体量级仍偏小。
  - 判别/排序（句级 self-NLL 预测误差）：NIG 最好（Spearman 0.544）> β-NLL（0.447）≫ gaussian（0.118）。证据头在“哪句更难”的排序上最强。
  - 两条改造（β-NLL、NIG）在自置信判别力上都远超原高斯头，验证“改/换方差头”这一方向的普遍有效性。

跨方法看，β-NLL 与 NIG 的优势互补：β-NLL 更适合需要绝对方差量级的场景，如温度标定和采样控制；NIG 更适合按难度排序的场景，如选择性合成或样本筛查。后续可以尝试用 β-NLL 校准幅度，同时保留证据头的排序能力。

补充说明：三种方差头都只训练到 10k 步，已经过完整 warmup，并覆盖 train-960 约 2 个 epoch；但它们仍不是 50k 步收敛态。因此 §5.8 只报告同预算下的相对结果。

## 6. 范围与局限

  - 全部基于 train-clean-100 弱 checkpoint，只报相对效应/相关性/校准，**不**声称击败任何绝对指标。
  - β-NLL 是已有技巧；本工作贡献在其于连续 mel AR TTS 方差头上的**结构化适配 + 解耦设计 + 诊断→改造→验证闭环**。
  - 自由生成的 A1/A2 受算力所限使用子集；句级相关性的主证据来自全量 teacher-forced（n=1234）。
  - 缺 WER/音频，无法评估改造对最终可懂度/自然度的影响（受限于本环境声码器与 MELLE 特征约定不匹配，见 §5.7）。

## 7. 结论

本文从基线复读现象出发，审计并改造了 MELLE 的逐帧不确定性头。诊断显示，原方差头严重过自信，并且校准随训练恶化；独立异方差头、β-NLL 与重建路径解耦能显著改善幅度校准；句级 self-NLL 可以预测样本难度，但还不能稳定完成同句 best-of-N。train-960 的三头对比进一步说明，β-NLL 更擅长校准方差量级，NIG 更擅长排序难样本，两者都优于原高斯头。总体来看，连续自回归 TTS 的不确定性信号并非不可用，但需要重新设计方差头和训练目标。

## 参考文献

  - MELLE: *Autoregressive Speech Synthesis without Vector Quantization*. arXiv:2407.08551
  - BELLE: *Bayesian Speech Synthesizers Can Learn from Multiple Teachers*. arXiv:2510.24372
  - GOAT: *Mitigating Hallucinations in LM-Based TTS via Distribution Alignment Using GFlowNets*. arXiv:2508.15442
  - Seitzer et al., *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks* (β-NLL). arXiv:2203.09168
  - EDT: *Entropy-based dynamic temperature sampling for LLM decoding*. arXiv:2403.14541
  - Levi et al., *Evaluating and Calibrating Uncertainty Prediction in Regression Tasks*. (ENCE)

## 附录 A：关键命令与超参

<div id="cb1" class="sourceCode">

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

</div>

超参与每次运行的 `args.json`、原始数值见仓库 `report/results/*.json`。

## 附录 B：相关国产模型的位置（参考）

本附录仅提供背景，正文 §2 不展开。这里把相关模型按三条轴整理：声学表征（连续 vs 离散 codec）、生成范式（自回归，Autoregressive，AR；非自回归，Non-Autoregressive，NAR；flow/扩散）、声学头（高斯回归 vs 分类/flow/证据/能量）。表中 VQ 表示 Vector Quantization（矢量量化），RVQ 表示 Residual Vector Quantization（残差矢量量化），FSQ 表示 Finite Scalar Quantization（有限标量量化），VAE 表示 Variational Autoencoder（变分自编码器），CFM 表示 Conditional Flow Matching（条件流匹配），DiT 表示 Diffusion Transformer（扩散 Transformer），LM 表示 Language Model（语言模型），SOTA 表示 State of the Art（当前先进水平）。

### B.1 主表：相关模型与 MELLE 的接近度

| 模型                  | 机构              | 连续/离散                 | 范式                               | 声学头                           | 与 MELLE 接近度                  | 引用                                                                                              |
| ------------------- | --------------- | --------------------- | -------------------------------- | ----------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------- |
| **BELLE**           | 清华 + 上海AI Lab   | 连续（80维 mel）           | AR decoder-only                  | NIG 贝叶斯证据头（四参数，动态方差）          | **最近（直接头消融）**                | [2510.24372](https://arxiv.org/abs/2510.24372)                                                  |
| **DiTAR**           | ByteDance Seed  | 连续（VAE latent）        | AR（patch 块）+ patch 内双向扩散         | flow-matching 扩散头（LocDiT）     | **最近（替代连续头）**                | [2502.03930](https://arxiv.org/abs/2502.03930)                                                  |
| **KALL-E**          | 西工大 ASLP（谢磊组）   | 连续（Flow-VAE latent）   | AR decoder-only                  | 下一分布预测头（μ/σ + KL）             | **最近（批评 MELLE 回归假设）**        | [2412.16846](https://arxiv.org/abs/2412.16846)                                                  |
| **FELLE**           | 南开 + 微软         | 连续（80维 mel）           | AR decoder-only                  | token 级 coarse-to-fine 条件流匹配头 | **最近（MELLE 直接后继，头对头对标）**     | [2502.11128](https://arxiv.org/abs/2502.11128)                                                  |
| **VoxCPM**          | 清华 + ModelBest  | 连续（causal-VAE latent） | 层级 AR（双 LM）                      | LocDiT 流匹配头 + FSQ 正则瓶颈        | **最近（最强开源连续-AR）**            | [2509.24650](https://arxiv.org/abs/2509.24650)                                                  |
| **SLED**            | 中科院 ICT + 腾讯    | 连续（Encodec 嵌入不量化）     | 纯 AR decoder-only                | 能量距离（GED）头                    | **最近（理论解释 MELLE flux 损失）**   | [2505.13181](https://arxiv.org/abs/2505.13181)                                                  |
| **F5-TTS**          | 上交 + 剑桥         | 连续（100维 mel）          | 全 NAR flow-matching + DiT        | flow 速度场                      | 相关（连续同轴，NAR 范式相反）            | [2410.06885](https://arxiv.org/abs/2410.06885)                                                  |
| **MegaTTS 3**       | 字节 + 浙大         | 连续（WaveVAE latent）    | NAR 潜扩散 Transformer              | 整流流/flow-matching             | 相关（连续无VQ，骨干相反）               | [2502.18924](https://arxiv.org/abs/2502.18924)                                                  |
| **MaskGCT**         | Amphion / HKUST | 离散（VQ-VAE + RVQ）      | 全 NAR 掩码生成                       | 掩码 token NLL 分类               | 弱相关（SOTA 质量基线）               | [2409.00750](https://arxiv.org/abs/2409.00750)                                                  |
| **CosyVoice 1/2/3** | 阿里 FunAudioLLM  | 离散 codec（VQ/FSQ）      | AR LM + NAR CFM/DiT              | token 分类 → flow mel 解码        | 相关（AR LM 同框架，表征相反）           | [2407.05407](https://arxiv.org/abs/2407.05407) / [2412.10117](https://arxiv.org/abs/2412.10117) |
| **Seed-TTS**        | ByteDance Seed  | 离散 codec              | AR token LM + token 扩散           | 语音 token 分类 → token 扩散        | 相关（MELLE“去VQ”论点的直接对照）        | [2406.02430](https://arxiv.org/abs/2406.02430)                                                  |
| **GLM-4-Voice**     | 智谱 AI           | 离散 codec（单码本 VQ）      | AR decoder-only                  | token 分类 → flow 波形            | 相关（最佳单码本 AR-LM 对照）           | [2412.02612](https://arxiv.org/abs/2412.02612)                                                  |
| **Llasa（X-Codec2）** | HKUST Audio     | 离散 codec（FSQ 单码本）     | AR decoder-only = 纯 LLaMA        | softmax token 分类              | 相关（最干净“同骨干、相反表征”头对头）         | [X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)                                         |
| **Kimi-Audio**      | Moonshot AI     | 离散 codec（单码本 VQ）      | AR decoder-only + flow 去 token 器 | 语义 token 分类 → flow mel        | 相关（AR-LM-over-discrete 典型代表） | [2504.18425](https://arxiv.org/abs/2504.18425)                                                  |

### B.2 三类分布解读

A. 与 MELLE 最接近：连续 + AR + 无 VQ。DiTAR、BELLE、KALL-E、FELLE、VoxCPM、SLED 与 MELLE 属于同一大类，差异主要在声学头如何表示逐帧的一对多分布。BELLE 的 NIG 头可作为直接换头对照；FELLE 将 MELLE 的头替换为 token 级 coarse-to-fine flow；KALL-E 改用下一分布预测 + KL；SLED 使用能量距离；DiTAR 与 VoxCPM 则把单步高斯换为 patch 内迭代扩散头。

B. AR LM + 离散 codec：VALL-E 路线。CosyVoice、Seed-TTS、Kimi-Audio、MiniMax-Speech、Step-Audio、GLM-4-Voice、Baichuan-Audio、Spark-TTS、Llasa、Fish-Speech 等模型与 MELLE 共享 decoder-only AR LM 思路，但使用 VQ/RVQ/FSQ 离散语音 token，再通过 flow、扩散解码器或声码器生成波形。它们是与 MELLE 连续 mel 路线相对的主要参照。

C. 连续但非 AR：flow / masked 路线。F5-TTS、MegaTTS 3、Seed-TTS_DiT 使用连续无 VQ 表征，但采用 NAR flow 或扩散范式。它们可用于区分“连续表征”和“自回归建模”这两项主张；MaskGCT 虽使用离散 codec，但可作为 NAR 掩码生成的质量参照。

D. 不确定性建模现状。在连续-AR-无 VQ 模型中，BELLE 的 NIG 证据头最接近本文关注的问题，但它没有做方差校准审计，也没有用模型自身置信度做 best-of-N。离散侧的 GOAT 讨论 token 不确定性与错误率，问题对象不同。本文的空白定位正来自这里：连续 mel 方差本身是否可信，以及能否服务推理。
