# Self-aware MELLE:不确定性头的诊断、结构改造与再验证 — 设计文档

- 日期:2026-06-06
- 仓库:`/home/sungang/xmu-course/MELLE-report/MELLE-course-reproduction`
- 工作分支:建议从 `reproduce-course` 切出 `feat/uncertainty-head`(实现阶段创建)
- 课程结业报告的原创贡献设计
- 执行方式:Claude 在本机(2×A100 80GB + `.venv` torch 2.6.0+cu118)直接运行
- 预算:约 2 天墙钟,含 1 次 train-clean-100 通宵重训(~50k 步 ≈ 10h)

---

## 1. 背景与现状

本仓库是 MELLE(*Autoregressive Speech Synthesis without Vector Quantization*, Meng et al., arXiv:2407.08551)的非官方复现。MELLE 是连续 mel 自回归零样本 TTS:不做矢量量化,直接逐帧预测连续 mel,核心是一个**逐帧对角高斯"隐变量采样头"**(`modules/modules.py` 的 `Mel_PostNet`):每帧预测 `mu`(80 维)与 `logvar`(80 维),用重参数化 `z = mu + exp(0.5·logvar)·temp·ε` 采样,经 `vae_decoder` 精修,可选 conv `postnet` 残差。

已有复现结果(LibriSpeech-960h,非论文的 LibriHeavy-50k):WER 5.69% / sim_r 0.5047 / sim_o 0.4890。

**本设计不追求超过该数字。** 960h 的 `step_400000.pt` 已缺失;一切实验基于 train-clean-100 的 checkpoint(`quick_exp/melle_train100_fast/step_{5001,10000,25000,50000}.pt`),结论一律框定为**同设置下的相对效应 / 相关性 / 校准**。

### 预实验已验证的事实(n=10,不可直接引用,正式实验需在 ≥200 句重算)
- 同种子推理逐比特一致;不同种子有差异 → 种子可复现性成立,best-of-N 前提成立。
- **逐帧 `logvar` 塌缩/过自信**:预测方差 ≈ 0.011 vs 真实平方误差 ≈ 0.12(差 ~10×);逐帧 `logvar`↔误差相关性仅 ≈ 0.09–0.11。
- **句级**自置信度(均值 logvar / self-NLL)↔ 真实误差:Pearson ≈ 0.718 / Spearman ≈ 0.636。
- 校准宽度随训练改善(logvar std 0.11→0.30,跨 5k→50k)。

---

## 2. 目标与核心贡献

一句话:**Self-aware MELLE — 连续 mel 自回归 TTS 会"正确地"表达自己的不确定性吗?如果不会,如何通过结构改造让它学会?**

研究弧(diagnose → modify structure → re-validate):
1. **诊断**:用校准审计量化现有高斯头的不确定性质量(塌缩、过自信、逐帧无效但句级有效)。
2. **结构改造(头条创新)**:把方差头从"弱监督 KL 项"改造为**独立的异方差方差头 + β-NLL 训练目标**,并**解耦方差学习与重建噪声塌缩压力**,让 `logvar` 真正预测逐帧误差。重训 1 次。
3. **再验证**:用同一套审计 + 下游 best-of-N 选择,做 before/after 对比,证明改造后不确定性更可信、更可用。

报告核心贡献:不是"分析了一个模型",而是**"诊断出结构缺陷 → 提出并实现结构修改 → 闭环证明改进"**,完整展示对模型结构的修改与创新思考。

---

## 3. 原创点定位(诚实,允许与已有工作相邻)

> 用户已明确:不要求完全没人做过,重点是展示**结构修改 + 创新思考**。

| 工作 | 它做了什么 | 本工作的 delta |
|---|---|---|
| MELLE (2407.08551,基线) | 固定 temp=1.0 用自预测 σ 采样;best-of-N 用**外部** WavLM 说话人相似度选择;不做校准分析 | 用**模型自身**不确定性做选择;首次校准审计;**改造方差头训练目标** |
| GOAT (2508.15442) | **离散 token** 熵 ↔ CER 相关(Spearman 0.649),仅作训练动机 | **连续高斯 logvar**;推理期真正用于选择;并做结构改造 |
| BELLE (2510.24372,最需区分) | 换 NIG 证据深度学习头生成更丰富方差,方差作多样性旋钮 | 不引入完整 NIG;用**更轻的 β-NLL 异方差头**直击塌缩,且**先审计后改造再审计**形成闭环;BELLE 无校准/无自置信选择 |
| β-NLL (Seitzer et al. 2022, arXiv:2203.09168) | 异方差回归中防方差塌缩的通用训练技巧 | 把它**迁移到连续 mel AR TTS 的逐帧方差头**(迁移 + 适配,非首创该技巧) |
| EDT/AutoDeco (2403.14541) | LLM 上按熵调采样温度 | A1 全局温度特征,作支撑,明确定位为迁移 |

查重结论:整体 `partial_adjacent`。**A4 结构改造 = 头条创新(结构 + 思考),A3 校准审计是最干净的空白(诊断 + 验证工具),A2 自置信选择是未走过的一步,A1 为支撑。** 不夸大为"首次 exploit",定位为"audit + 结构改造 + 句级 selective exploitation"。

---

## 4. 核心结构改造:异方差 β-NLL 方差头(A4)

### 4.1 现状与不足
现损失(`MELLE.py` forward):`loss = L1 + L2 + 5e-2·loss_logvar − 1.0·spec_flux + bce`,其中
`loss_logvar = −Σ(1 + logvar − (mu−y)² − exp(logvar))`。
该 KL 风格项权重仅 5e-2,且 L1/L2 重建作用在**含采样噪声的** `vae_decoder_outs` 上 → 模型为降低注入噪声而把 `logvar` 压到极小(塌缩)。方差从未被训练去匹配真实误差。

### 4.2 结构改造的三个要素
1. **独立方差头(架构改动)**:把方差预测从共享线性 `before_outs_and_logvar_l` 中拆出,改为**专用的 2 层 MLP**(`hidden → n_units → odim`,SiLU),输出 `logvar`;`mu` 仍由原均值分支预测。`logvar` 做数值钳制 `clamp(logvar, -7, 2)` 防溢出。
2. **β-NLL 训练目标(目标改动)**:逐元素高斯 NLL
   `L_NLL(f,d) = 0.5·[ log(2π) + logvar + (y−mu)² / exp(logvar) ]`
   按 β-NLL 重加权(`var = exp(logvar)`,β=0.5,推荐值):
   `L_βNLL = mean( stop_grad(var^β) · L_NLL )`。
   总损失把 `5e-2·loss_logvar` 替换为 `λ_nll · L_βNLL`(λ_nll 初值 1.0,按量级微调)。
3. **解耦塌缩压力(关键创新思考)**:训练时重建路径(`vae_decoder`/`postnet`/L1/L2)的重参数化采样**对 std 做 `detach()`**(即 `z = mu + detach(exp(0.5·logvar))·ε`)——主选方案,保留生成式采样路径但切断 L1/L2 反传去压低 `logvar`;`logvar` 仅由 β-NLL 训练。**兜底**:若 detach 仍不足以止塌缩,改为重建直接走 `mu`(完全不注入方差噪声)。这是让校准真正发生的核心设计决策。

### 4.3 不变量(保证干净 A/B)
骨干(12 层/1024/16 头)、`spec_flux`(作用于 `mu`)、BCE stop、postnet、优化器/调度/步数(50k)、数据(train-clean-100)、随机种子 — 全部与 baseline 一致。**唯一变量 = 方差头结构 + 其训练目标 + 解耦。**

### 4.4 代码触点(实现阶段细化为步骤)
- `modules/modules.py`:`Mel_PostNet` 增独立 `logvar_head`;`reparameterize` 接受 `temp` 与可选 `detach_std`;新增 `beta_nll` 计算(或置于 `MELLE.py`)。
- `MELLE.py` forward:替换方差损失项为 β-NLL;重建路径用 detach 方差;其余项不变。
- `DDP_main.py`:新增 `--head_type {gaussian,beta_nll}`、`--beta`、`--nll_weight`、`--logvar_clamp`,写入 `args.json`。
- `infer_test_clean.py`:从 `args.json` 载入头类型/架构(修当前硬编码),新增 `--temp/--num_samples/--save_uncertainty`,默认 ckpt 指向 100h fast。

---

## 5. 系统组件(干净单元)

| 单元 | 职责 | 依赖 |
|---|---|---|
| `modules/modules.py`(改) | 高斯头 + β-NLL 异方差头,可切换;reparameterize 支持 temp/detach | torch |
| `MELLE.py`(改) | forward 损失切换;inference 捕获 mu/logvar、线程 temp、可选 logvar 解码规则 | modules |
| `metrics_lib.py`(新,零依赖) | GV-ratio、帧间 L1 变化度、N-样本多样性(长度对齐)、mel-L2-to-GT、self-NLL、ENCE、reliability 分箱 | numpy |
| `calibration.py`(新,A3) | teacher-forced 取 (mu,logvar,y) → reliability/ENCE/相关性;遍历 4 个 checkpoint | MELLE, metrics_lib |
| `selfconf_bestofn.py`(新,A2) | 句级自置信分;N=5 生成;选择 vs 随机 vs 外部上界;相关性散点 | MELLE, metrics_lib |
| `temp_sweep.py`(新,A1) | 全局温度网格推理 → GV/多样性/(WER)曲线 | MELLE, metrics_lib |
| `wer_eval.py`(新,可选次轴) | 仅 HuBERT WER,**新写**(不碰会在 import 崩的 `infer_compute_metrics.py`) | transformers(经代理) |
| 基线复现门禁(测试) | temp=1.0 + 固定种子,断言改造后管线生成 mel 与原管线逐比特一致 | — |

设计原则:每个新脚本单一职责、可独立运行与测试;头部切换通过 `--head_type` 与 `args.json` 显式驱动,杜绝静默架构错配。

---

## 6. 实验设计

### A0 · 前置(共用,~半天)
- 暴露 `inference` 丢弃的 `mu`/`logvar`;**正确改法**:保留 `Mel_PostNet.forward` 第 4 返回值 `vae_decoder_outs` 作自回归反馈,**额外**捕获 `[1]=mu,[2]=logvar`。
- 修 `modules/modules.py:117,120` 的 `F.dropout(..., training=True)` → `training=self.training`(eval 期 dropout 仍开的 bug)。
- 线程 `temp` 入 `Mel_PostNet.forward → reparameterize`(forward 与 inference 两处调用点)。
- **基线复现门禁**:断言 temp=1.0 + 固定种子下生成 mel 与未改动管线 max|Δ|=0。
- 验收:local10 烟测形状/确定性通过;门禁通过。

### A3-baseline · 诊断审计(teacher-forced,零依赖,~20 min)
- 用 teacher-forced 前向取对齐的 `(mu, logvar, y)`,避免自回归漂移。
- 产出:reliability diagram(分箱 预测方差 vs 实测平方误差)+ ENCE + Pearson(logvar, log 平方误差);逐句(均值 logvar vs 均值误差)散点。
- 遍历 4 个 checkpoint → **校准随训练演化轨迹(ENCE-vs-step)**。
- 预期(由预实验):近塌缩/过自信曲线 + 随训练略改善。**即便塌缩也是头条诊断结果。**

### A4 · 结构改造 + 重训(头条,~10h 通宵)
- 按 §4 实现 β-NLL 异方差头;`--head_type beta_nll --beta 0.5 --nll_weight 1.0`。
- 在 train-clean-100 重训 50k 步(与 baseline 同配置/同种子),独立 `--exp_name`。
- 50 步 health check(盯 AMP overflow / β-NLL 量级 / flux 项发散);head 用 fp32。
- 产物:`quick_exp/melle_train100_betanll/step_50000.pt`。

### A3-after · 再验证(对改造版重跑 A3)
- 同一审计跑 baseline vs β-NLL → **before/after**:ENCE↓、逐帧相关性↑、reliability 更贴对角线。
- 这是证明"结构改造有效"的核心图。

### A2 · 句级自置信度选择(≥200 句)
- 句级自置信分:均值 `logvar` 与 `self-NLL`(对自采样 `z` 计算)。
- ① 相关性:自置信 vs 真实误差(mel-L2;WER 可选),Pearson/Spearman + bootstrap CI,对标并引用 GOAT 0.636。
- ② best-of-N(N=5):self-NLL 选择 vs 随机 vs 外部-WER 上界;**baseline vs β-NLL 的选择增益对比**(改造后置信度是否是更好的选择器)。
- 兜底:即便增益≈0,也是"100h 下自置信度尚不足以做选择"的可写负结果。

### A1 · 全局温度特征(支撑,纯推理)
- temp ∈ {0,0.3,0.5,0.7,1.0,1.3} → GV-ratio / 帧间变化度 / N-样本多样性(/ WER 可选)。
- baseline vs β-NLL 两条曲线对比。逐帧 damping 因 baseline 方差塌缩近乎无效 → 作为一句发现写出,主打全局温度。

---

## 7. 指标方案与可用性

**主轴(零依赖、确定性,只需 生成/对齐 mel + 仓库内 `get_fbank_from_wav` 的 GT)**:
GV-ratio 过平滑度、帧间 L1 变化度、N-样本多样性(长度对齐)、mel-L2-to-GT、模型自身 logvar/self-NLL、ENCE、reliability 分箱。

**次轴(可选)**:WER(`facebook/hubert-large-ls960-ft`,需经本机 Clash 代理 `http_proxy=127.0.0.1:17899` 下载 ~1.2GB)、音频(`microsoft/speecht5_hifigan`)。Day1 上午第一件事预下载;失败则整份报告退到主轴即可成立。

**省略**:说话人相似度 SIM(`modules/asv_scripts/wavlm_large_finetune.pth` 缺失)。**任何头条结论不依赖需下载的东西。**

---

## 8. 评测与对照协议
- **基线复现门禁**先建,否则 A1/A2/A4 对比被污染。
- **同步预算 / matched-step**:A4 与 baseline 同 50k 步、同数据、同种子、同骨干,唯一变量是方差头。
- **多 seed(≥3)**:涉及随机生成的结论(A1/A2)报多 seed 重叠 CI(因 reparameterize 与已修前的 PreNet dropout 引入随机)。
- **长度对齐**:N-样本多样性与逐对 mel 比较前,截断/对齐到最短公共长度并说明。
- **统计**:句级相关性报 bootstrap CI;样本量在图注标明。

---

## 9. 风险与对冲(复核已实证)

| 风险 | 严重度 | 对冲 |
|---|---|---|
| β-NLL 重训不收敛 / AMP 溢出 | 中 | head 用 fp32;50 步 health check;β=0.5、λ_nll 量级对齐;必要时降 batch_frames 至 15000;退路:仅调大旧 KL 项权重做"轻改造"对照 |
| 改造后校准提升不明显 | 中 | before/after 即便小幅也成立;轨迹(随训练)与 A2 选择增益作多重证据;负结果亦可写并指向 BELLE 式更重方案 |
| `MELLE.py` 反馈改错破坏基线 | 中 | 复现门禁(逐比特)作硬 gate;保留第 4 返回值作反馈、额外读 [1][2] |
| HuBERT/vocoder 仅经代理可达 | 中 | WER/音频严格次轴;Day1 预下载;失败退主轴 |
| `infer_compute_metrics.py` import 即崩(缺 ASV) | 低 | 不改它,**新写** `wer_eval.py` |
| 句级相关性 n 太小不可引用 | 中 | ≥200 句重算 + bootstrap CI |
| 多样性度量因长度不一而病态 | 低 | 长度对齐后再算 |

---

## 10. 排期

**2 天**:
- Day1 上午:A0(改代码+烟测+门禁);预下载 HuBERT/vocoder(经代理);写 `metrics_lib.py`。
- Day1 下午:A3-baseline 全量校准(step_50000)+ 4-checkpoint 轨迹;启动 A2 200 句相关性。**当晚启动 A4 β-NLL 重训(通宵 ~10h)。**
- Day2 上午:A4 重训完成 → A3-after before/after;A1 温度扫描(200–300 句)。
- Day2 下午:整合图表、写可复现性段落(三 bug)、写 vs MELLE/BELLE/GOAT/β-NLL 区分与诚实 scope。

**1 天 MVP(保底,零外部依赖)**:A0 + A3-baseline 校准+轨迹 + A2 句级相关性&best-of-N(200 句)。已交付"首个连续 AR TTS 校准审计 + 句级自置信"两个发现。**A4 重训是头条但若时间紧可作为 Day2 主攻、MVP 之外。**

---

## 11. 诚实 scope 声明(写进报告)
- 全部基于 train-clean-100 弱 checkpoint;只报相对效应/相关性/校准,不与论文 5.69% 或 1.47% 比绝对值。
- β-NLL 是已有的异方差技巧,本工作贡献是其在连续 mel AR TTS 方差头上的**结构化适配 + 解耦设计 + 闭环验证**。
- 预实验数字(n=10)仅为可行性信号,正式结论以 ≥200 句重算为准。

---

## 12. 参考文献
- MELLE: arXiv:2407.08551
- BELLE (Bayesian, NIG evidential head): arXiv:2510.24372
- GOAT (GFlowNets, token-entropy↔CER): arXiv:2508.15442
- β-NLL (heteroscedastic regression pitfalls): arXiv:2203.09168
- EDT (entropy dynamic temperature, LLM): arXiv:2403.14541

## 13. 交付物

**首要交付物 = 一份可打印审阅的报告文档(PRIMARY)。** 其余都是为它服务的素材。
- **报告文档**:中文结业报告,结构化、含图表与表格、可一键导出**可打印 PDF**(Markdown + 图片,经 pandoc/LaTeX 或浏览器打印导出;A4 排版、图表带编号与图注、参考文献规范)。章节:摘要 / 引言与背景 / 相关工作与原创点定位 / 方法(诊断→结构改造→再验证)/ 实验设置 / 结果与分析(含 before/after)/ 可复现性发现 / 诚实 scope 与局限 / 结论 / 参考文献 / 附录(命令与超参)。**所有数字、图表来自真实运行,不编造;未跑到的项明确标注。**
- 配套素材(供文档引用):
  - 代码:可切换的 β-NLL 异方差头 + 修复(dropout/temp/捕获 logvar)+ 复现门禁。
  - checkpoint:`step_50000.pt`(β-NLL 重训)。
  - 图表(高分辨率,嵌入文档):reliability(before/after)、ENCE-vs-step、自置信↔误差散点(+CI)、best-of-N 柱状、温度权衡曲线;关键数值结果表。
- 文档质量门禁:打印预览无溢出/断图;每张图有编号+图注+在正文被引用;每个结论可追溯到具体脚本与运行产物。
