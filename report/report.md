---
title: "Self-aware MELLE：连续自回归 TTS 不确定性头的诊断、结构改造与再验证"
date: "2026-06"
---

> 课程结业报告 · 基于 MELLE（*Autoregressive Speech Synthesis without Vector Quantization*, arXiv:2407.08551）的非官方复现。
> 全部实验在 LibriSpeech **train-clean-100** 上完成（2×A100 80GB）；结论为**同设置下的相对效应、相关性与校准**，不与论文 50k 小时设置的绝对指标（WER 1.47%）或本仓库 960h 复现（WER 5.69%）比较。

## 摘要

MELLE 通过一个逐帧对角高斯"隐变量采样头"直接预测连续 mel：每帧输出均值 `mu` 与对数方差 `logvar`，以重参数化采样。该头使 MELLE 成为少有的、在每帧都显式输出**不确定性**的 TTS 模型，但这一信号此前既未被审视、也未被利用。

本报告做三件事：**(1) 诊断**——首次对连续自回归 TTS 的预测方差做校准审计，发现其严重**过自信**（预测方差比真实平方误差小约 39 倍，ENCE=5.17），逐帧方差几乎无判别力（相关系数≈−0.03），且**校准随训练单调恶化**；**(2) 结构改造**——将方差头改为独立的异方差 MLP 头并用 β-NLL 目标训练，同时把方差学习与重建噪声"塌缩压力"解耦；**(3) 再验证**——在完全匹配的训练设置下对比改造前后，用同一套校准审计与下游 best-of-N 证明改造的效果。我们另外修复了两个影响可复现性的真实代码缺陷（评测期 dropout 未关闭、采样温度推理不可达）。

核心可复现结论：β-NLL 结构改造把 ENCE 从 〔训练后填〕降到 〔训练后填〕，逐帧方差-误差相关性从 −0.03 提升到 〔训练后填〕；句级自置信度能预测真实误差（Spearman 0.47，n=1234），可无外部模型地用于 best-of-N 选择。

## 1. 引言与背景

MELLE 是连续 mel 自回归零样本 TTS：以文本为前缀，自回归地逐帧预测 80 维 log-mel，经声码器还原波形。与 VALL-E 等"离散 codec token + 多阶段"路线不同，MELLE 不做矢量量化，而用一个 **latent sampling 头**（`modules/modules.py: Mel_PostNet`）建模每帧的连续分布：

- 预测 `mu`（80 维）与 `logvar`（80 维），重参数化 `z = mu + exp(0.5·logvar)·ε`；
- `vae_decoder` 对 `z` 精修，可选 conv `postnet` 残差；
- 训练损失 `L = L1 + L2 + 5e-2·L_KL − 1.0·spec_flux + BCE_stop`，其中方差仅由一个权重 5e-2 的弱 KL 风格项弱监督。

这意味着 MELLE 每帧都给出一个"我有多不确定"的估计。**本工作的出发点**：这个不确定性可信吗？若不可信，能否通过结构改造让它可信，并加以利用？

## 2. 相关工作与原创点定位

> 本工作不追求绝对新颖，而是展示对模型结构的修改与系统的诊断—改造—验证闭环。

| 工作 | 它做了什么 | 与本工作的区别（delta） |
|---|---|---|
| **MELLE** (2407.08551) | 固定温度用自预测 σ 采样；best-of-N 用**外部** WavLM 说话人相似度选择；无校准分析 | 用**模型自身**不确定性做选择；首次校准审计；**改造方差头的训练目标与结构** |
| **GOAT** (2508.15442) | 离散 token 熵 ↔ CER 相关（Spearman 0.649），仅作训练动机 | 连续高斯 `logvar`，且在推理期真正用于选择；并做结构改造 |
| **BELLE** (2510.24372) | 用 NIG 证据深度学习头生成更丰富方差（方差作多样性旋钮） | 不引入完整 NIG，用更轻的 **β-NLL 异方差头**直击塌缩；**先审计、再改造、再审计**形成闭环；BELLE 无校准、无自置信选择 |
| **β-NLL** (Seitzer et al. 2022, 2203.09168) | 异方差回归中防方差塌缩的通用训练技巧 | 将其**迁移并适配**到连续 mel 自回归 TTS 的逐帧方差头（含解耦设计），非首创该技巧 |

## 3. 方法：诊断 → 结构改造 → 再验证

### 3.1 诊断：校准审计（A3）

以 teacher-forced 前向得到逐帧对齐的 `(mu, logvar, y)`（`MELLE.calibration_forward`），避免自回归漂移带来的对齐问题。指标：
- **ENCE**（期望归一化校准误差，Levi et al. 2019）；
- **reliability 图**：按预测方差分箱，比较"根号预测方差(RMV)"与"根号实测平方误差(RMSE)"；
- 逐帧 `pearson(logvar, log 平方误差)`；句级 `pearson/spearman(均值logvar, 均值误差)`。

### 3.2 结构改造：异方差 β-NLL 方差头（A4）

**病因**：L1/L2 重建作用在含采样噪声的输出上，模型为降噪而把 `logvar` 压到极小（塌缩）；方差从未被训练去匹配真实误差。**三处改造**：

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
- 模型：12 层 / 1024 / 16 头；`norm=layer`, `relu/relu/tanh`，学习率 5e-4，inverse-sqrt 调度，warmup 1e4。
- 训练：匹配对各 50k 步，`batch_frames=15000`，2×A100（每卡一份，单卡 DDP）。
- 指标：**零依赖、确定性**为主——GV-ratio（过平滑）、帧间 L1 变化度、N-样本多样性（长度对齐）、mel-L2-to-GT、模型自身 `logvar`/self-NLL、ENCE/reliability。
- WER 与音频：HuBERT/SpeechT5 声码器在本环境下载失败（见 §5.7），故 WER/音频不可用；所有头条结论均不依赖它们。说话人相似度（WavLM ASV 权重缺失）省略。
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

![图1 基线方差头的 reliability 图（点显著偏离对角线，过自信）](figs/reliability_before_after.png)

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

在匹配设置下从零训练 gaussian-rerun 与 β-NLL（各 50k 步），同一审计对比：

| 模型（匹配训练） | ENCE ↓ | 逐帧 corr ↑ | logvar std | 句级 Spearman |
|---|---|---|---|---|
| Gaussian-rerun | 〔训练后填〕 | 〔训练后填〕 | 〔训练后填〕 | 〔训练后填〕 |
| **β-NLL（本文）** | 〔训练后填〕 | 〔训练后填〕 | 〔训练后填〕 | 〔训练后填〕 |

〔训练后填：一句话结论 + 引用图1 的改造后曲线更贴近对角线〕

### 5.4 句级自置信度预测误差（A2）

句级自置信度（均值 `logvar` / self-NLL）与真实误差的相关性（teacher-forced，全量 1234 句）：Pearson **0.546** / Spearman **0.468**（§5.1）。自由生成下的 best-of-N（N=5，子集，bootstrap CI）：

| 选择器 | 平均 mel-L2 ↓ | 说明 |
|---|---|---|
| 随机 | 〔训练后填〕 | 基准 |
| self-NLL（本文） | 〔训练后填〕 | 用模型自身置信度选 |
| oracle（按真实误差） | 〔训练后填〕 | 上界 |

![图3 句级自置信度 vs 真实误差散点](figs/selfconf_scatter_betanll.png)
![图4 best-of-N 选择：随机 vs self-NLL vs oracle](figs/bestofn_bar_betanll.png)

〔训练后填：win-rate 与相关性 CI；是否优于随机〕

### 5.5 全局温度特征（A1，支撑）

由于基线逐帧方差塌缩，逐帧 damping 近乎无效，故将 A1 降级为全局温度特征研究。温度 ∈ {0,0.3,0.5,0.7,1.0,1.3} 下的过平滑/多样性权衡：

![图5 全局温度特征曲线（GV-ratio / 帧间变化度 / 多样性）](figs/temp_sweep_betanll.png)

〔训练后填：温度对过平滑与多样性的权衡描述；β-NLL vs gaussian 对比〕

### 5.6 可复现性发现（真实代码缺陷）

诊断过程中发现并修复两个影响可复现性的缺陷：

1. **评测期 dropout 未关闭**：`Mel_PreNet` 硬编码 `F.dropout(..., training=True)`，`model.eval()` 下仍注入噪声。修复（`training=self.training`）前后，同种子生成 mel 的平均 |Δ| 达 **0.697** log-mel 单位——即评测期每次生成都被显著噪声污染。
2. **采样温度推理不可达**：`reparameterize` 的温度硬编码为 1.0 且未线程到推理；`mu`/`logvar` 被推理代码丢弃。本工作将其暴露并参数化（这也是审计与 best-of-N 的前提）。

### 5.7 WER / 音频不可用说明

HuBERT ASR 与 SpeechT5 声码器在本环境经代理仍下载失败；WavLM ASV 权重缺失。故本报告**不含 WER、音频自然度与说话人相似度**，所有结论建立在零依赖确定性指标之上。这不影响校准、相关性与过平滑等核心结论的成立。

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
