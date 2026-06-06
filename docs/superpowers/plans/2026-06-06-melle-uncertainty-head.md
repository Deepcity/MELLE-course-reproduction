# Self-aware MELLE (β-NLL 不确定性头) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 诊断 MELLE 高斯方差头的塌缩/过自信,做结构改造(独立方差头 + β-NLL 训练 + 解耦塌缩压力)并重训,用同一套校准审计 + 句级 best-of-N 做 before/after 验证,最终交付一份**可打印审阅的中文报告文档**。

**Architecture:** 在不改骨干的前提下,把方差头从"共享线性 + 弱 KL 项"换成"独立 MLP logvar 头 + β-NLL 目标 + 重建路径 detach std"。所有评测脚本零外部依赖(只用生成 mel + 仓库内 `get_fbank_from_wav` 的 GT),WER/音频为经代理可选次轴。报告文档为首要交付物,所有图表/数字来自真实运行。

**Tech Stack:** PyTorch 2.6.0+cu118(`.venv`)、2×A100 80GB、numpy、matplotlib、pandoc(+ xelatex 或 HTML 打印)做报告导出;transformers(经 Clash 代理)做可选 WER/vocoder。

**关键路径约定(全程一致):**
- 仓库根:`/home/sungang/xmu-course/MELLE-report/MELLE-course-reproduction`(以下命令均在此运行)
- Python:`.venv/bin/python`;torchrun:`.venv/bin/torchrun`
- 环境变量(下载相关任务才需要):
  ```bash
  export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
  export HF_HUB_DISABLE_XET=1
  export http_proxy=http://127.0.0.1:17899 https_proxy=http://127.0.0.1:17899
  ```
- baseline checkpoint:`quick_exp/melle_train100_fast/step_50000.pt`(config: `using_postnet=True, norm=layer, relu/relu/tanh, using_rope=False, using_qwen2mlp=False`)
- 10 句快验集:`data/librispeech_testclean_{prompt,generate}.local10.jsonl`
- 全量评测集:`data/librispeech_testclean_{prompt,generate}.local.jsonl`(1234 对)

---

## File Structure

**修改:**
- `modules/modules.py` — `reparameterize` 加 `temp`/`detach_std`;`Mel_PostNet` 加 `head_type`/独立 `logvar_head`/clamp;`Mel_PreNet` dropout 修复(单独提交)。
- `MELLE.py` — `__init__` 加 `head_type/beta/nll_weight/logvar_clamp`;`forward` 损失按 head 切换 + 重建 detach;`inference` 捕获 mu/logvar + 线程 temp;新增 `calibration_forward`。
- `DDP_main.py` — 新增 `--head_type/--beta/--nll_weight/--logvar_clamp`,透传给模型(`args.json` 已自动保存)。
- `infer_test_clean.py` — 从 `args.json` 载入架构;新增 `--temp/--num_samples/--save_uncertainty`;默认 ckpt 指向 100h fast。

**新建(代码):**
- `eval/metrics_lib.py` — 零依赖指标:gv_ratio / frame_variability / sample_diversity / mel_l2 / self_nll / ence / reliability_bins / pearson / spearman / bootstrap_ci。
- `eval/calibration.py` — A3:teacher-forced 取 (mu,logvar,y) → reliability/ENCE/相关性,遍历多 checkpoint。
- `eval/selfconf_bestofn.py` — A2:句级自置信度 + N=5 best-of-N + 相关性。
- `eval/temp_sweep.py` — A1:全局温度网格 → GV/多样性曲线。
- `eval/wer_eval.py` — 可选:仅 HuBERT WER(新写,不碰会崩的 `infer_compute_metrics.py`)。
- `scripts/predownload_models.sh` — 经代理预下载 HuBERT/vocoder。

**新建(测试):**
- `tests/test_metrics_lib.py`、`tests/test_beta_nll.py`、`tests/test_repro_gate.py`。

**新建(交付物 — 首要):**
- `report/report.md` — 中文报告主文档(嵌入图表)。
- `report/figs/` — 所有图表 PNG。
- `report/build_report.sh` — 导出可打印 HTML(必出)+ 尝试 PDF。
- `report/results/` — 各实验产出的 JSON/CSV 数值(报告引用来源)。

**测试运行约定:** `.venv/bin/python -m pytest tests/ -v`(若无 pytest:`uv pip install --python .venv/bin/python pytest matplotlib scipy`,scipy 可选)。

---

## Task 0: 分支与脚手架

**Files:**
- Create: `eval/__init__.py`, `tests/__init__.py`, `report/figs/.gitkeep`, `report/results/.gitkeep`

- [ ] **Step 1: 切工作分支**

Run:
```bash
git checkout -b feat/uncertainty-head
git rev-parse --abbrev-ref HEAD
```
Expected: 打印 `feat/uncertainty-head`

- [ ] **Step 2: 建目录骨架**

Run:
```bash
mkdir -p eval tests report/figs report/results scripts
touch eval/__init__.py tests/__init__.py report/figs/.gitkeep report/results/.gitkeep
```

- [ ] **Step 3: 确认依赖**

Run:
```bash
.venv/bin/python -c "import torch, numpy; print(torch.__version__, numpy.__version__)"
.venv/bin/python -c "import pytest" 2>/dev/null && echo "pytest ok" || uv pip install --python .venv/bin/python pytest matplotlib
```
Expected: 打印 torch 2.6.0+cu118;`pytest ok`(或安装成功)

- [ ] **Step 4: 提交 spec + 脚手架**

```bash
git add docs/superpowers eval tests report scripts
git commit -m "chore: scaffold uncertainty-head work + design spec"
```

---

## Task 1: 零依赖指标库 `eval/metrics_lib.py`(TDD)

**Files:**
- Create: `eval/metrics_lib.py`
- Test: `tests/test_metrics_lib.py`

- [ ] **Step 1: 写失败测试**

`tests/test_metrics_lib.py`:
```python
import numpy as np
from eval.metrics_lib import (
    gv_ratio, frame_variability, sample_diversity, mel_l2,
    ence, reliability_bins, pearson, spearman, align_len,
)

def test_align_len_truncates_to_min():
    a = np.zeros((10, 80)); b = np.zeros((7, 80))
    aa, bb = align_len(a, b)
    assert aa.shape == (7, 80) and bb.shape == (7, 80)

def test_gv_ratio_identity_is_one():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 80))
    assert abs(gv_ratio(x, x) - 1.0) < 1e-6

def test_gv_ratio_flat_gen_is_zero():
    rng = np.random.default_rng(0)
    gt = rng.standard_normal((100, 80))
    gen = np.zeros((100, 80))
    assert gv_ratio(gen, gt) < 1e-6

def test_frame_variability_constant_is_zero():
    x = np.ones((50, 80))
    assert frame_variability(x) == 0.0

def test_mel_l2_zero_for_identical():
    x = np.random.default_rng(1).standard_normal((30, 80))
    assert mel_l2(x, x) < 1e-9

def test_sample_diversity_zero_for_identical_set():
    x = np.ones((20, 80))
    assert sample_diversity([x, x, x]) < 1e-9

def test_pearson_matches_numpy():
    rng = np.random.default_rng(2)
    a = rng.standard_normal(200); b = 2*a + 0.1*rng.standard_normal(200)
    r = pearson(a, b)
    assert abs(r - np.corrcoef(a, b)[0, 1]) < 1e-9

def test_spearman_monotone_is_one():
    a = np.arange(50.0); b = np.exp(a/10)
    assert spearman(a, b) > 0.999

def test_ence_perfectly_calibrated_is_small():
    # observed sq error equals predicted variance -> ENCE ~ 0
    rng = np.random.default_rng(3)
    var = rng.uniform(0.01, 1.0, size=5000)
    sq_err = var.copy()  # perfectly calibrated
    assert ence(var, sq_err, n_bins=10) < 0.05

def test_ence_overconfident_is_large():
    rng = np.random.default_rng(4)
    var = rng.uniform(0.01, 0.05, size=5000)
    sq_err = var * 10.0  # 10x underestimate
    assert ence(var, sq_err, n_bins=10) > 0.5

def test_reliability_bins_shapes():
    var = np.linspace(0.01, 1.0, 1000)
    sq = var * 1.5
    centers, observed, counts = reliability_bins(var, sq, n_bins=10)
    assert len(centers) == len(observed) == len(counts) == 10
```

- [ ] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_metrics_lib.py -v`
Expected: FAIL（`ModuleNotFoundError: eval.metrics_lib` 或导入错误）

- [ ] **Step 3: 实现 `eval/metrics_lib.py`**

```python
"""Zero-dependency metrics for the uncertainty-head study (numpy only)."""
import numpy as np

LOG2PI = float(np.log(2.0 * np.pi))


def align_len(*arrays):
    """Truncate a set of [T, D] arrays to their common minimum length T."""
    t = min(a.shape[0] for a in arrays)
    return tuple(a[:t] for a in arrays)


def gv_ratio(gen_mel, gt_mel):
    """Global-variance ratio (over-smoothing): mean_bin Var_t(gen)/Var_t(gt)."""
    gen, gt = align_len(np.asarray(gen_mel), np.asarray(gt_mel))
    vg = gen.var(axis=0)
    vt = gt.var(axis=0)
    mask = vt > 1e-8
    return float((vg[mask] / vt[mask]).mean()) if mask.any() else 0.0


def frame_variability(mel):
    """Mean L1 of consecutive frame differences (dynamics)."""
    m = np.asarray(mel)
    if m.shape[0] < 2:
        return 0.0
    return float(np.abs(np.diff(m, axis=0)).mean())


def mel_l2(gen_mel, gt_mel):
    """Mean squared error between length-aligned mels."""
    gen, gt = align_len(np.asarray(gen_mel), np.asarray(gt_mel))
    return float(((gen - gt) ** 2).mean())


def sample_diversity(mels):
    """Mean pairwise L2 across N length-aligned stochastic samples."""
    arrs = align_len(*[np.asarray(m) for m in mels])
    n = len(arrs)
    if n < 2:
        return 0.0
    tot, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += float(np.sqrt(((arrs[i] - arrs[j]) ** 2).mean()))
            cnt += 1
    return tot / cnt


def self_nll(mu, logvar, z):
    """Mean Gaussian NLL of drawn sample z under predicted (mu, logvar)."""
    mu, logvar, z = np.asarray(mu), np.asarray(logvar), np.asarray(z)
    var = np.exp(logvar)
    return float((0.5 * (LOG2PI + logvar + (z - mu) ** 2 / var)).mean())


def _bin_edges(x, n_bins):
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(x, qs)
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    return edges


def reliability_bins(pred_var, sq_err, n_bins=15):
    """Equal-count bins by predicted variance; return (RMV, RMSE, counts) per bin."""
    pv = np.asarray(pred_var).ravel()
    se = np.asarray(sq_err).ravel()
    edges = _bin_edges(pv, n_bins)
    idx = np.digitize(pv, edges) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    rmv, rmse, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        c = int(m.sum())
        counts.append(c)
        if c == 0:
            rmv.append(np.nan); rmse.append(np.nan); continue
        rmv.append(float(np.sqrt(pv[m].mean())))
        rmse.append(float(np.sqrt(se[m].mean())))
    return np.array(rmv), np.array(rmse), np.array(counts)


def ence(pred_var, sq_err, n_bins=15):
    """Expected Normalized Calibration Error (Levi et al. 2019)."""
    rmv, rmse, counts = reliability_bins(pred_var, sq_err, n_bins)
    valid = (counts > 0) & (rmv > 1e-12)
    if not valid.any():
        return float("nan")
    return float((np.abs(rmv[valid] - rmse[valid]) / rmv[valid]).mean())


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])


def _rankdata(x):
    x = np.asarray(x, float)
    order = x.argsort()
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    avg = sums / counts
    return avg[inv]


def spearman(a, b):
    return pearson(_rankdata(a), _rankdata(b))


def bootstrap_ci(a, b, stat_fn=pearson, n=1000, alpha=0.05, seed=0):
    """Bootstrap CI for a paired statistic (e.g. correlation)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    m = len(a)
    stats = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        stats[i] = stat_fn(a[idx], b[idx])
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return float(stat_fn(a, b)), lo, hi
```

- [ ] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_metrics_lib.py -v`
Expected: PASS（11 项）

- [ ] **Step 5: 提交**

```bash
git add eval/metrics_lib.py tests/test_metrics_lib.py
git commit -m "feat: zero-dependency metrics lib (GV-ratio, ENCE, reliability, corr)"
```

---

## Task 2: β-NLL 损失函数(TDD,纯函数)

**Files:**
- Create: `eval/losses.py`
- Test: `tests/test_beta_nll.py`

- [ ] **Step 1: 写失败测试**

`tests/test_beta_nll.py`:
```python
import torch
from eval.losses import beta_nll_loss

def test_beta0_equals_plain_nll_sum():
    torch.manual_seed(0)
    mu = torch.randn(100, 80); y = torch.randn(100, 80)
    logvar = torch.zeros(100, 80)  # var=1
    var = torch.ones_like(logvar)
    plain = (0.5 * (torch.log(2*torch.pi*var) + (y-mu)**2/var)).sum()
    got = beta_nll_loss(mu, logvar, y, beta=0.0)
    assert torch.allclose(got, plain, atol=1e-4)

def test_minimized_when_var_matches_error():
    # logvar = log((y-mu)^2) should give lower loss than logvar=0 when error is large
    torch.manual_seed(1)
    mu = torch.zeros(200, 80); y = 3.0 * torch.ones(200, 80)
    good = beta_nll_loss(mu, torch.log(((y-mu)**2)+1e-6), y, beta=0.5)
    bad = beta_nll_loss(mu, torch.zeros_like(mu), y, beta=0.5)
    assert good < bad

def test_gradient_flows_to_logvar():
    mu = torch.randn(10, 80); y = torch.randn(10, 80)
    logvar = torch.zeros(10, 80, requires_grad=True)
    loss = beta_nll_loss(mu, logvar, y, beta=0.5)
    loss.backward()
    assert logvar.grad is not None and logvar.grad.abs().sum() > 0

def test_beta_weight_is_detached():
    # changing beta must not create a grad path through the weight itself
    mu = torch.randn(10, 80); y = torch.randn(10, 80)
    logvar = torch.zeros(10, 80, requires_grad=True)
    loss = beta_nll_loss(mu, logvar, y, beta=1.0)
    loss.backward()  # must not error; weight var^beta is detached
    assert torch.isfinite(logvar.grad).all()
```

- [ ] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_beta_nll.py -v`
Expected: FAIL（`ModuleNotFoundError: eval.losses`）

- [ ] **Step 3: 实现 `eval/losses.py`**

```python
"""Loss functions for the structural variance-head modification."""
import math
import torch

LOG2PI = math.log(2.0 * math.pi)


def beta_nll_loss(mu, logvar, target, beta=0.5, reduction="sum"):
    """beta-NLL (Seitzer et al. 2022, arXiv:2203.09168).

    Per-element Gaussian NLL reweighted by a DETACHED var**beta so that
    high-variance regions are not down-weighted into collapse.
      beta=0 -> plain Gaussian NLL; beta=1 -> ~MSE-balanced gradient.
    Inputs are [.., D] tensors; returns a scalar (sum to match the repo's
    other losses, which use reduction='sum' and are normalized by frames).
    """
    var = torch.exp(logvar)
    nll = 0.5 * (LOG2PI + logvar + (target - mu) ** 2 / var)
    weight = var.detach() ** beta
    out = weight * nll
    if reduction == "sum":
        return out.sum()
    if reduction == "mean":
        return out.mean()
    return out
```

- [ ] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_beta_nll.py -v`
Expected: PASS（4 项）

- [ ] **Step 5: 提交**

```bash
git add eval/losses.py tests/test_beta_nll.py
git commit -m "feat: beta-NLL heteroscedastic loss (Seitzer 2022)"
```

---

## Task 3: 捕获 baseline 参考输出(改代码前!)

> 用于 Task 5 的逐比特复现门禁。必须在任何代码改动**之前**生成。

**Files:**
- Create: `report/results/ref_local10/`(npy 参考)

- [ ] **Step 1: 用现有未改动代码生成 10 句参考 mel**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_test_clean.py \
  --device cuda:0 --seed 111 \
  --ckpt_path quick_exp/melle_train100_fast/step_50000.pt \
  --prompt_json data/librispeech_testclean_prompt.local10.jsonl \
  --generate_json data/librispeech_testclean_generate.local10.jsonl \
  --generate_save_dir report/results/ref_local10/generate \
  --prompt_save_dir report/results/ref_local10/prompt
```
Expected: `report/results/ref_local10/generate/*.npy` 共 10 个

- [ ] **Step 2: 记录校验和**

Run:
```bash
find report/results/ref_local10/generate -name '*.npy' | sort | xargs md5sum > report/results/ref_local10/REF_MD5.txt
cat report/results/ref_local10/REF_MD5.txt
```
Expected: 10 行 md5

- [ ] **Step 3: 提交参考**

```bash
git add -f report/results/ref_local10/REF_MD5.txt
git commit -m "test: capture pre-change baseline inference reference (md5)"
```

---

## Task 4: A0 管线重构(线程 temp + 捕获 mu/logvar + head_type 脚手架,**不含 dropout 修复**)

> 目标:重构后 baseline(`head_type=gaussian`, temp=1.0)输出与 Task 3 参考**逐比特一致**。dropout 修复留到 Task 6 单独做。

**Files:**
- Modify: `modules/modules.py`(`reparameterize`, `Mel_PostNet`)
- Modify: `MELLE.py`(`__init__`, `forward`, `inference`)

- [ ] **Step 1: `reparameterize` 加 temp/detach_std**

`modules/modules.py` 替换 `reparameterize`(原 86–94 行):
```python
def reparameterize(mu, logvar, temp=1.0, detach_std=False):
    """:param mu: mean; :param logvar: log-variance; temp scales noise; detach_std blocks grad through std."""
    std = torch.exp(0.5 * logvar) * temp
    if detach_std:
        std = std.detach()
    eps = torch.randn_like(std)
    return eps * std + mu
```

- [ ] **Step 2: `Mel_PostNet` 加 head_type / 独立 logvar 头 / clamp / forward 透传**

`modules/modules.py` `Mel_PostNet.__init__` 末尾(`self.postnet` 定义之后)新增:
```python
        # --- structural variance-head switch (A4) ---
        self.head_type = head_type
        self.logvar_min, self.logvar_max = logvar_clamp
        if head_type == "beta_nll":
            # dedicated variance head; mu still comes from before_outs_and_logvar_l[:odim]
            self.logvar_head = nn.Sequential(
                nn.Linear(idim, n_units), nn.SiLU(),
                nn.Linear(n_units, odim),
            )
        else:
            self.logvar_head = None
```
并把 `__init__` 签名改为:
```python
    def __init__(self,
                 idim=1024, odim=80, n_units=256, dropout_rate=0.5,
                 using_postnet=False, activation='relu',
                 head_type='gaussian', logvar_clamp=(-7.0, 2.0),
                 *args, **kwargs):
```
把 `Mel_PostNet.forward` 改为(替换原 157–168 行):
```python
    def forward(self, x, temp=1.0, detach_std=False):
        h = self.before_outs_and_logvar_l(x)
        mu = h[..., :self.odim]
        if self.head_type == "beta_nll":
            logvar = self.logvar_head(x)
        else:
            logvar = h[..., self.odim:]
        logvar = logvar.clamp(self.logvar_min, self.logvar_max)
        reparameterized_outs = reparameterize(mu, logvar, temp=temp, detach_std=detach_std)
        vae_decoder_outs = reparameterized_outs + self.vae_decoder(reparameterized_outs)
        if self.postnet is None:
            return vae_decoder_outs, mu, logvar
        outs = vae_decoder_outs + self.postnet(vae_decoder_outs.transpose(1, 2)).transpose(1, 2)
        return outs, mu, logvar, vae_decoder_outs
```
> 注:`gaussian` 路径仍用 `before_outs_and_logvar_l` 的后 80 维做 logvar,且 clamp(-7,2) 不影响正常范围 → 与原行为一致(参考值落在区间内,Task 5 验证)。

- [ ] **Step 3: `MELLE.__init__` 透传 head 参数**

`MELLE.py` `__init__` 签名加参数(在 `postnet_activation='silu',` 后):
```python
        head_type='gaussian',
        beta=0.5,
        nll_weight=1.0,
        logvar_clamp=(-7.0, 2.0),
```
保存并把 `self.mel_decoder = ...`(原 66 行)改为:
```python
        self.head_type = head_type
        self.beta = beta
        self.nll_weight = nll_weight
        self.mel_decoder = Mel_PostNet(
            odim=self.feature_dim, using_postnet=using_postnet,
            activation=postnet_activation, head_type=head_type, logvar_clamp=logvar_clamp,
        )
```

- [ ] **Step 4: `MELLE.inference` 线程 temp + 捕获 mu/logvar**

`MELLE.py` `inference` 签名(原 213–219 行)改为:
```python
    @torch.no_grad()
    def inference(self, mel=None, txt=None, max_length=1000, temp=1.0, return_uncertainty=False):
```
在 while 循环前加 `mu_list, logvar_list = [], []`。把循环内取 mel_decoder 处(原 246–249 行)改为:
```python
            if self.using_postnet:
                _, mu_t, logvar_t, vae_decoder_outs = self.mel_decoder(encoder_out, temp=temp)
            else:
                vae_decoder_outs, mu_t, logvar_t = self.mel_decoder(encoder_out, temp=temp)
            if return_uncertainty:
                mu_list.append(mu_t); logvar_list.append(logvar_t)
```
在最终 `return mel[:,orig_mel_length:]`(原 256 行)之前加:
```python
        if return_uncertainty:
            mu_all = torch.cat(mu_list, dim=1)[0].cpu()
            logvar_all = torch.cat(logvar_list, dim=1)[0].cpu()
            return mel[:, orig_mel_length:], mu_all, logvar_all
```

- [ ] **Step 5: 重新生成 10 句并与参考比对(复现门禁,见 Task 5 实现测试)**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_test_clean.py \
  --device cuda:0 --seed 111 \
  --ckpt_path quick_exp/melle_train100_fast/step_50000.pt \
  --prompt_json data/librispeech_testclean_prompt.local10.jsonl \
  --generate_json data/librispeech_testclean_generate.local10.jsonl \
  --generate_save_dir report/results/after_a0/generate \
  --prompt_save_dir report/results/after_a0/prompt
```
Expected: 生成 10 个 npy(下一任务验证逐比特一致)

- [ ] **Step 6: 提交**

```bash
git add modules/modules.py MELLE.py
git commit -m "feat(A0): thread temp + capture mu/logvar + head_type scaffold (no behavior change)"
```

---

## Task 5: 逐比特复现门禁(TDD)

**Files:**
- Test: `tests/test_repro_gate.py`

- [ ] **Step 1: 写测试**

`tests/test_repro_gate.py`:
```python
import glob, os, numpy as np

def test_a0_refactor_is_bit_identical_to_reference():
    ref_dir = "report/results/ref_local10/generate"
    new_dir = "report/results/after_a0/generate"
    ref = sorted(glob.glob(os.path.join(ref_dir, "*.npy")))
    assert len(ref) == 10, "run Task 3 first"
    for rp in ref:
        np_ = os.path.join(new_dir, os.path.basename(rp))
        assert os.path.exists(np_), f"missing {np_} (run Task 4 step 5)"
        a = np.load(rp); b = np.load(np_)
        assert a.shape == b.shape, f"shape differs for {rp}"
        assert np.max(np.abs(a - b)) == 0.0, f"NOT bit-identical: {rp}"
```

- [ ] **Step 2: 运行门禁**

Run: `.venv/bin/python -m pytest tests/test_repro_gate.py -v`
Expected: PASS（证明 A0 重构未改变 baseline 行为）

> 若 FAIL:对照 Task 4 各步,常见原因是误改了 mu 来源或 reparameterize 的 RNG 调用顺序。修正后重跑 Task 4 Step 5 再测,直到 max|Δ|=0。

- [ ] **Step 3: 提交**

```bash
git add tests/test_repro_gate.py
git commit -m "test(A0): bit-identical baseline reproduction gate"
```

---

## Task 6: PreNet dropout 修复(单独提交 = 可复现性发现)

**Files:**
- Modify: `modules/modules.py`（`Mel_PreNet.forward` 117,120 行）

- [ ] **Step 1: 修 dropout**

`modules/modules.py` `Mel_PreNet.forward` 两处 `training=True` → `training=self.training`:
```python
        x = self.activation(self.prenet_l1(x))
        x = F.dropout(x, self.dropout_rate, training=self.training)
        x = self.activation(self.prenet_l2(x))
        x = F.dropout(x, self.dropout_rate, training=self.training)
        return self.prenet_lout(x)
```

- [ ] **Step 2: 量化修复前后差异(写进报告的可复现性发现)**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_test_clean.py \
  --device cuda:0 --seed 111 \
  --ckpt_path quick_exp/melle_train100_fast/step_50000.pt \
  --prompt_json data/librispeech_testclean_prompt.local10.jsonl \
  --generate_json data/librispeech_testclean_generate.local10.jsonl \
  --generate_save_dir report/results/after_dropoutfix/generate \
  --prompt_save_dir report/results/after_dropoutfix/prompt
.venv/bin/python - <<'PY'
import glob,os,numpy as np
ref="report/results/after_a0/generate"; new="report/results/after_dropoutfix/generate"
ds=[]
for r in sorted(glob.glob(ref+"/*.npy")):
    a=np.load(r); b=np.load(os.path.join(new,os.path.basename(r)))
    t=min(a.shape[0],b.shape[0]); ds.append(float(np.abs(a[:t]-b[:t]).mean()))
print("mean |delta| dropout ON->OFF:", sum(ds)/len(ds))
import json; json.dump({"mean_abs_delta_dropout_on_off":sum(ds)/len(ds),"per_utt":ds},
                       open("report/results/dropout_effect.json","w"), indent=2)
PY
```
Expected: 打印一个 >0 的均值差(说明 eval 期 dropout 确实在注入噪声);写出 `report/results/dropout_effect.json`

- [ ] **Step 3: 提交**

```bash
git add modules/modules.py report/results/dropout_effect.json
git commit -m "fix: PreNet dropout respects eval mode (+quantify eval-time noise)"
```

---

## Task 7: 经代理预下载可选模型(WER/vocoder)

**Files:**
- Create: `scripts/predownload_models.sh`

- [ ] **Step 1: 写下载脚本**

`scripts/predownload_models.sh`:
```bash
#!/usr/bin/env bash
set -e
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1
export http_proxy=http://127.0.0.1:17899 https_proxy=http://127.0.0.1:17899
.venv/bin/python - <<'PY'
ok = {}
try:
    from transformers import Wav2Vec2Processor, HubertForCTC
    Wav2Vec2Processor.from_pretrained("facebook/hubert-large-ls960-ft")
    HubertForCTC.from_pretrained("facebook/hubert-large-ls960-ft")
    ok["hubert"] = True
except Exception as e:
    ok["hubert"] = f"FAIL: {e}"
try:
    from transformers import SpeechT5HifiGan
    SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
    ok["vocoder"] = True
except Exception as e:
    ok["vocoder"] = f"FAIL: {e}"
import json; print(json.dumps(ok, indent=2))
PY
```

- [ ] **Step 2: 运行(失败不阻塞主轴)**

Run: `bash scripts/predownload_models.sh | tee report/results/download_status.json`
Expected: `{"hubert": true, "vocoder": true}`;若任一 FAIL,记录之并在报告中把 WER/音频标为不可用,继续走零依赖主轴。

- [ ] **Step 3: 提交**

```bash
git add scripts/predownload_models.sh report/results/download_status.json
git commit -m "chore: optional WER/vocoder predownload via proxy"
```

---

## Task 8: A3 校准审计脚本 `eval/calibration.py`

**Files:**
- Create: `MELLE.py` 新方法 `calibration_forward`(改)
- Create: `eval/calibration.py`

- [ ] **Step 1: `MELLE.calibration_forward`(teacher-forced,返回对齐的 mu/logvar/y)**

`MELLE.py` 在 `inference` 方法之后新增:
```python
    @torch.no_grad()
    def calibration_forward(self, mel=None, mel_lengths=None, txt=None, txt_lengths=None, **kw):
        """Teacher-forced pass returning flattened aligned (mu, logvar, target) over valid frames."""
        mel_max_length = mel_lengths.max(); txt_max_length = txt_lengths.max()
        mel_mask = ~make_pad_mask(mel_lengths); txt_mask = ~make_pad_mask(txt_lengths)
        txt_emb = self.text_embedding(txt)
        mel_emb = self.mel_embedding(mel[:, :-1])
        mel_emb = torch.cat([self.mel_bos_embed.expand(mel_emb.shape[0], -1, -1), mel_emb], dim=1)
        src = torch.zeros((mel_emb.shape[0], txt_max_length + mel_max_length, mel_emb.shape[2]),
                          dtype=mel_emb.dtype, device=mel_emb.device)
        if self.using_rope:
            txt_mel_mask = torch.cat([txt_mask, mel_mask], dim=1)
            position_ids = torch.cumsum(txt_mel_mask, dim=-1)
            position_embeddings = self.rotary_emb(src, position_ids)
            position_embeddings[0][~txt_mel_mask] = 0.; position_embeddings[1][~txt_mel_mask] = 0.
        else:
            txt_emb = txt_emb + self.text_position(torch.cumsum(txt_mask, dim=-1))
            mel_emb = mel_emb + self.mel_position(torch.cumsum(mel_mask, dim=-1))
            position_embeddings = None
        src[:, :txt_max_length][txt_mask] = txt_emb[txt_mask]
        src[:, txt_max_length:][mel_mask] = mel_emb[mel_mask]
        src = src.transpose(0, 1)
        attn_mask = torch.triu(torch.zeros([src.shape[0], src.shape[0]], dtype=src.dtype,
                               device=src.device).fill_(float("-inf")), 1)
        for layer in self.encoder_layers:
            src = layer(src, position_embeddings=position_embeddings, attn_mask=attn_mask)
        src = self.layer_norm(src).transpose(0, 1)[:, txt_max_length:]
        if self.using_postnet:
            _, mu, logvar, _ = self.mel_decoder(src)
        else:
            _, mu, logvar = self.mel_decoder(src)
        target_choice = ~make_pad_mask(mel_lengths - 1, max_len=mel_max_length).unsqueeze(-1)
        y = mel.masked_select(target_choice).view(-1, self.feature_dim)
        mu = mu.masked_select(target_choice).view(-1, self.feature_dim)
        logvar = logvar.masked_select(target_choice).view(-1, self.feature_dim)
        return mu.cpu().numpy(), logvar.cpu().numpy(), y.cpu().numpy()
```

- [ ] **Step 2: 写 `eval/calibration.py`**

```python
"""A3: calibration audit of MELLE's predicted per-frame variance (teacher-forced)."""
import argparse, json, os, glob
import numpy as np, torch
from MELLE import MELLE
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.metrics_lib import ence, reliability_bins, pearson, spearman

def load_model(ckpt, device, args_json=None):
    cfg = dict(using_rope=False, using_postnet=True, using_qwen2mlp=False,
               norm='layer', transformer_activation='relu', prenet_activation='relu',
               postnet_activation='tanh', head_type='gaussian')
    if args_json and os.path.exists(args_json):
        a = json.load(open(args_json))
        for k in ('using_rope','using_postnet','using_qwen2mlp','norm','transformer_activation',
                  'prenet_activation','postnet_activation','head_type'):
            if k in a: cfg[k] = a[k]
    m = MELLE(**cfg).to(device)
    m.load_state_dict(torch.load(ckpt, map_location='cpu')['model']); m.eval()
    return m

def read_jsonl(p): return [json.loads(l) for l in open(p, encoding='utf-8')]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); set_seed(111)
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    prompts, gens = read_jsonl(a.prompt_json), read_jsonl(a.generate_json)
    pairs = list(zip(prompts, gens))
    if a.limit: pairs = pairs[:a.limit]
    all_lv, all_se = [], []
    utt_lv, utt_err = [], []
    for p, g in pairs:
        mel = get_fbank_from_wav(g['audio_path'], None).unsqueeze(0).to(a.device)  # [1,T,80]
        ml = torch.tensor([mel.shape[1]], device=a.device)
        txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
        tl = torch.tensor([txt.shape[1]], device=a.device)
        mu, lv, y = m.calibration_forward(mel=mel, mel_lengths=ml, txt=txt, txt_lengths=tl)
        se = (y - mu) ** 2
        all_lv.append(lv.ravel()); all_se.append(se.ravel())
        utt_lv.append(float(lv.mean())); utt_err.append(float(se.mean()))
    lv = np.concatenate(all_lv); se = np.concatenate(all_se); pv = np.exp(lv)
    rmv, rmse, counts = reliability_bins(pv, se, n_bins=15)
    res = dict(
        ckpt=a.ckpt, n_utts=len(pairs), n_frames=int(len(lv)),
        ence=ence(pv, se, 15),
        frame_pearson_logvar_vs_logsqerr=pearson(lv, np.log(se + 1e-8)),
        pred_var_mean=float(pv.mean()), sq_err_mean=float(se.mean()),
        logvar_std=float(lv.std()),
        utt_pearson=pearson(utt_lv, utt_err), utt_spearman=spearman(utt_lv, utt_err),
        reliability=dict(rmv=rmv.tolist(), rmse=rmse.tolist(), counts=counts.tolist()),
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != 'reliability'}, indent=2))

if __name__ == '__main__':
    main()
```

- [ ] **Step 3: 10 句烟测**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.calibration \
  --ckpt quick_exp/melle_train100_fast/step_50000.pt \
  --prompt_json data/librispeech_testclean_prompt.local10.jsonl \
  --generate_json data/librispeech_testclean_generate.local10.jsonl \
  --limit 10 --out report/results/calib_smoke.json
```
Expected: 打印含 `ence`、`utt_spearman` 的 JSON(预期 ENCE 较大、utt_spearman 明显正)

- [ ] **Step 4: 提交**

```bash
git add MELLE.py eval/calibration.py report/results/calib_smoke.json
git commit -m "feat(A3): teacher-forced calibration audit (reliability/ENCE/correlation)"
```

---

## Task 9: A3-baseline 全量 + 4-checkpoint 轨迹

**Files:**
- Create: `report/results/calib_baseline_*.json`

- [ ] **Step 1: baseline 全量校准(step_50000,1234 句)**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.calibration \
  --ckpt quick_exp/melle_train100_fast/step_50000.pt \
  --out report/results/calib_baseline_step50000.json
```
Expected: 写出 JSON;打印 ENCE / utt_spearman(全量更可信)

- [ ] **Step 2: 4-checkpoint 轨迹**

Run:
```bash
for S in 5001 10000 25000 50000; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.calibration \
    --ckpt quick_exp/melle_train100_fast/step_${S}.pt \
    --limit 400 --out report/results/calib_traj_step${S}.json
done
```
Expected: 4 个 JSON;ENCE / logvar_std 随 step 变化(预期 logvar_std 随训练增大)

- [ ] **Step 3: 提交**

```bash
git add report/results/calib_baseline_step50000.json report/results/calib_traj_step*.json
git commit -m "exp(A3): baseline calibration + 5k->50k trajectory"
```

---

## Task 10: A4 训练入口接线(`DDP_main.py` 参数)

**Files:**
- Modify: `DDP_main.py`

- [ ] **Step 1: 加 CLI 参数**

`DDP_main.py` 在 `--using_vad` 那组参数附近新增:
```python
    parser.add_argument("--head_type", type=str, default="gaussian", choices=["gaussian", "beta_nll"])
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--nll_weight", type=float, default=1.0)
    parser.add_argument("--logvar_clamp_min", type=float, default=-7.0)
    parser.add_argument("--logvar_clamp_max", type=float, default=2.0)
```

- [ ] **Step 2: 透传给模型**

`DDP_main.py` 把 `model = MELLE(...)`(原 62–71 行)的构造参数补上:
```python
        head_type=args.head_type,
        beta=args.beta,
        nll_weight=args.nll_weight,
        logvar_clamp=(args.logvar_clamp_min, args.logvar_clamp_max),
```

- [ ] **Step 3: 提交**

```bash
git add DDP_main.py
git commit -m "feat(A4): head_type/beta/nll_weight training args"
```

---

## Task 11: A4 forward 损失切换(β-NLL + 重建 detach)

**Files:**
- Modify: `MELLE.py`（`forward` 损失段 149–170 行）

- [ ] **Step 1: forward 调用 mel_decoder 时按 head 决定 detach**

`MELLE.py` `forward` 中(原 137–140 行)改为:
```python
        _detach = (self.head_type == "beta_nll")
        if self.using_postnet:
            outs, mu, logvar, vae_decoder_outs = self.mel_decoder(encoder_out, detach_std=_detach)
        else:
            vae_decoder_outs, mu, logvar = self.mel_decoder(encoder_out, detach_std=_detach)
```

- [ ] **Step 2: 损失按 head 切换**

`MELLE.py` `forward` 末段(原 161–168 行,`loss_logvar` 到 `loss = ...`)替换为:
```python
        from eval.losses import beta_nll_loss
        if self.head_type == "beta_nll":
            var_term = self.nll_weight * beta_nll_loss(
                mu.view(-1, self.feature_dim), logvar.view(-1, self.feature_dim),
                mel_target.view(-1, self.feature_dim), beta=self.beta, reduction="sum")
        else:
            loss_logvar = (-(1 + logvar - (mu - mel_target).pow(2) - logvar.exp())).sum()
            var_term = 5e-2 * loss_logvar

        stop_choice = mel_mask.unsqueeze(-1)
        stop_target = (~target_choice).type_as(stop_logits).masked_select(stop_choice).view(-1)
        stop_logits = stop_logits.masked_select(stop_choice).view(-1)
        loss_bce = F.binary_cross_entropy_with_logits(stop_logits, stop_target, pos_weight=torch.tensor(100.0), reduction='sum')

        loss = loss_l1 + loss_l2 + var_term - 1.0 * spec_flux_for_loss + loss_bce
        return loss, loss_l1, loss_l2, var_term, loss_bce
```
> 注:返回签名保持 5 元组(第 4 位现在是 `var_term`)。`DDP_main.py` 日志把它当 `loss_logvar` 打印即可,无需改。

- [ ] **Step 3: 单元自检(gaussian 路径数值不变 + beta_nll 可前向)**

Run:
```bash
.venv/bin/python - <<'PY'
import torch; from MELLE import MELLE
torch.manual_seed(0)
B,T,S=2,40,12
mel=torch.randn(B,T,80).cuda(); ml=torch.tensor([T,T-3]).cuda()
txt=torch.randint(1,100,(B,S)).cuda(); tl=torch.tensor([S,S-2]).cuda()
for ht in ['gaussian','beta_nll']:
    m=MELLE(using_postnet=True,norm='layer',transformer_activation='relu',
            prenet_activation='relu',postnet_activation='tanh',head_type=ht).cuda().train()
    out=m(mel=mel,mel_lengths=ml,txt=txt,txt_lengths=tl)
    print(ht, "loss=", float(out[0]), "var_term=", float(out[3]))
    assert torch.isfinite(out[0])
print("OK")
PY
```
Expected: 两种 head 都打印有限 loss;`OK`

- [ ] **Step 4: 提交**

```bash
git add MELLE.py
git commit -m "feat(A4): beta-NLL loss switch + detached-std reconstruction"
```

---

## Task 12: A4 健康检查训练(50 步)

- [ ] **Step 1: 50 步 health check**

Run:
```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache HF_HUB_DISABLE_XET=1
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --nnodes=1 --nproc_per_node=2 --master_port=12351 \
  DDP_main.py --train_json data/librispeech_train100.local.jsonl --batch_frames 15000 \
  --save_dir quick_exp --exp_name melle_train100_betanll_health \
  --using_postnet --norm layer --transformer_activation relu --prenet_activation relu --postnet_activation tanh \
  --head_type beta_nll --beta 0.5 --nll_weight 1.0 \
  --max_update_step 50 --save_interval 25 --log_interval 5 --num_workers 4
```
Expected: 日志持续打印 Loss/L1/L2/LogVar(=var_term)/BCE;不持续 overflow

- [ ] **Step 2: 检查溢出频率**

Run: `grep -c "gradient overflow" quick_exp/melle_train100_betanll_health/logs/training.log`
Expected: 远小于 50(若几乎每步都溢出 → 降 `--nll_weight 0.3` 或 `--batch_frames 8000` 后重试)

- [ ] **Step 3: 提交(仅日志,不提交 ckpt)**

```bash
git add -f quick_exp/melle_train100_betanll_health/logs/training.log
git commit -m "exp(A4): beta-NLL 50-step health check log"
```

---

## Task 13: A4 全量重训(通宵,~10–12h)

> 与 baseline 同配置(`batch_frames` 匹配 baseline 的 `args.json`=50000;若 OOM 降 15000 并在报告注明)。后台运行。

- [ ] **Step 1: 启动 50k 步训练(后台)**

Run:
```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache HF_HUB_DISABLE_XET=1
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --nnodes=1 --nproc_per_node=2 --master_port=12352 \
  DDP_main.py --train_json data/librispeech_train100.local.jsonl --batch_frames 50000 \
  --save_dir quick_exp --exp_name melle_train100_betanll \
  --using_postnet --norm layer --transformer_activation relu --prenet_activation relu --postnet_activation tanh \
  --head_type beta_nll --beta 0.5 --nll_weight 1.0 \
  --max_update_step 50000 --save_interval 10000 --log_interval 50 --num_workers 8
```
（用 run_in_background;OOM 则改 `--batch_frames 15000`）
Expected: 周期保存 `quick_exp/melle_train100_betanll/step_*.pt`,最终 `step_50000.pt`

- [ ] **Step 2: 训练完成核对**

Run: `ls -la quick_exp/melle_train100_betanll/step_50000.pt && tail -5 quick_exp/melle_train100_betanll/logs/training.log`
Expected: ckpt 存在;末尾 Loss 较初期下降

- [ ] **Step 3: 提交训练日志与 args**

```bash
git add -f quick_exp/melle_train100_betanll/logs/training.log quick_exp/melle_train100_betanll/args.json
git commit -m "exp(A4): beta-NLL full 50k training (log+args)"
```

---

## Task 14: A3-after — before/after 校准对比 + 图

**Files:**
- Create: `report/results/calib_betanll_step50000.json`
- Create: `eval/plot_calibration.py`, `report/figs/reliability_before_after.png`, `report/figs/ence_trajectory.png`

- [ ] **Step 1: β-NLL 模型全量校准**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.calibration \
  --ckpt quick_exp/melle_train100_betanll/step_50000.pt \
  --args_json quick_exp/melle_train100_betanll/args.json \
  --out report/results/calib_betanll_step50000.json
```
Expected: 写出 JSON;预期 ENCE 低于 baseline、logvar_std 更大、frame_pearson 上升

- [ ] **Step 2: 写绘图脚本**

`eval/plot_calibration.py`:
```python
import json, sys, argparse
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

def reliability(ax, path, label):
    d = json.load(open(path)); r = d["reliability"]
    rmv = np.array(r["rmv"]); rmse = np.array(r["rmse"])
    ax.plot(rmv, rmse, "o-", label=f'{label} (ENCE={d["ence"]:.3f})')

ap = argparse.ArgumentParser()
ap.add_argument("--baseline", required=True); ap.add_argument("--betanll", required=True)
ap.add_argument("--traj", nargs="+", default=[]); ap.add_argument("--outdir", default="report/figs")
a = ap.parse_args()

fig, ax = plt.subplots(figsize=(5,5))
reliability(ax, a.baseline, "Gaussian (baseline)")
reliability(ax, a.betanll, "beta-NLL (ours)")
lim = max(ax.get_xlim()[1], ax.get_ylim()[1]); ax.plot([0,lim],[0,lim],"k--",alpha=.5,label="ideal")
ax.set_xlabel("RMV  (sqrt predicted variance)"); ax.set_ylabel("RMSE (sqrt observed error)")
ax.set_title("Reliability diagram: before vs after"); ax.legend()
fig.tight_layout(); fig.savefig(f"{a.outdir}/reliability_before_after.png", dpi=160)

if a.traj:
    steps, ences, stds = [], [], []
    for p in a.traj:
        d = json.load(open(p)); import re
        steps.append(int(re.search(r"step(\d+)", p).group(1)))
        ences.append(d["ence"]); stds.append(d["logvar_std"])
    order = np.argsort(steps); steps=np.array(steps)[order]
    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.plot(steps, np.array(ences)[order], "o-", label="ENCE")
    ax2.set_xlabel("training step"); ax2.set_ylabel("ENCE"); ax2.set_title("Calibration trajectory")
    ax2b = ax2.twinx(); ax2b.plot(steps, np.array(stds)[order], "s--", color="tab:red", label="logvar std")
    ax2b.set_ylabel("logvar std")
    fig2.tight_layout(); fig2.savefig(f"{a.outdir}/ence_trajectory.png", dpi=160)
print("figures written")
```

- [ ] **Step 3: 生成图**

Run:
```bash
.venv/bin/python eval/plot_calibration.py \
  --baseline report/results/calib_baseline_step50000.json \
  --betanll report/results/calib_betanll_step50000.json \
  --traj report/results/calib_traj_step5001.json report/results/calib_traj_step10000.json \
         report/results/calib_traj_step25000.json report/results/calib_traj_step50000.json
ls report/figs/reliability_before_after.png report/figs/ence_trajectory.png
```
Expected: 两张 PNG 生成

- [ ] **Step 4: 提交**

```bash
git add eval/plot_calibration.py report/results/calib_betanll_step50000.json report/figs/*.png
git commit -m "exp(A3-after): before/after reliability + ENCE trajectory figures"
```

---

## Task 15: A2 句级自置信度 + best-of-N `eval/selfconf_bestofn.py`

**Files:**
- Create: `eval/selfconf_bestofn.py`, `report/results/a2_*.json`, `report/figs/selfconf_scatter.png`, `report/figs/bestofn_bar.png`

- [ ] **Step 1: 写 A2 脚本**

`eval/selfconf_bestofn.py`:
```python
"""A2: utterance-level self-confidence predicts error + self-NLL best-of-N."""
import argparse, json, os
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from MELLE import MELLE
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.metrics_lib import mel_l2, self_nll, pearson, spearman, bootstrap_ci, align_len
from eval.calibration import load_model, read_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--num_samples', type=int, default=5); ap.add_argument('--tag', default='betanll')
    a = ap.parse_args(); set_seed(111)
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    pairs = list(zip(read_jsonl(a.prompt_json), read_jsonl(a.generate_json)))[:a.limit]
    conf_all, err_all = [], []          # for correlation (best sample's confidence vs its error)
    sel_err, rand_err, oracle_err = [], [], []
    for p, g in pairs:
        gt = get_fbank_from_wav(g['audio_path'], None).numpy()             # [T,80]
        prompt_mel = get_fbank_from_wav(p['audio_path'], None).unsqueeze(0).to(a.device)
        txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
        cand = []
        for s in range(a.num_samples):
            set_seed(1000 + s)
            mel, mu, lv = m.inference(prompt_mel, txt, max_length=2000, temp=1.0, return_uncertainty=True)
            gen = mel[0].cpu().numpy()
            conf = self_nll(mu.numpy(), lv.numpy(), gen[:mu.shape[0]] if gen.shape[0] >= mu.shape[0] else gen)
            err = mel_l2(gen, gt)
            cand.append((conf, err, gen))
        confs = np.array([c[0] for c in cand]); errs = np.array([c[1] for c in cand])
        i_sel = int(confs.argmin()); i_rand = 0; i_oracle = int(errs.argmin())
        sel_err.append(errs[i_sel]); rand_err.append(errs[i_rand]); oracle_err.append(errs[i_oracle])
        conf_all.append(confs[i_sel]); err_all.append(errs[i_sel])
    conf_all, err_all = np.array(conf_all), np.array(err_all)
    r_p, lo_p, hi_p = bootstrap_ci(conf_all, err_all, pearson)
    r_s, lo_s, hi_s = bootstrap_ci(conf_all, err_all, spearman)
    res = dict(tag=a.tag, ckpt=a.ckpt, n=len(pairs), num_samples=a.num_samples,
               pearson=r_p, pearson_ci=[lo_p, hi_p], spearman=r_s, spearman_ci=[lo_s, hi_s],
               mel_l2_selected=float(np.mean(sel_err)), mel_l2_random=float(np.mean(rand_err)),
               mel_l2_oracle=float(np.mean(oracle_err)),
               win_rate_vs_random=float(np.mean(np.array(sel_err) < np.array(rand_err))))
    os.makedirs('report/results', exist_ok=True)
    json.dump(res, open(f'report/results/a2_{a.tag}.json', 'w'), indent=2)
    print(json.dumps(res, indent=2))
    # scatter
    fig, ax = plt.subplots(figsize=(5,4))
    ax.scatter(conf_all, err_all, s=12, alpha=.6)
    ax.set_xlabel('self-NLL (lower = more confident)'); ax.set_ylabel('mel L2 to GT')
    ax.set_title(f'{a.tag}: self-confidence vs error (Spearman {r_s:.3f})')
    fig.tight_layout(); fig.savefig(f'report/figs/selfconf_scatter_{a.tag}.png', dpi=160)
    # bestofn bar
    fig2, ax2 = plt.subplots(figsize=(5,4))
    ax2.bar(['random','self-NLL','oracle(WER/err)'],
            [res['mel_l2_random'], res['mel_l2_selected'], res['mel_l2_oracle']],
            color=['gray','tab:blue','tab:green'])
    ax2.set_ylabel('mean mel L2 (lower better)'); ax2.set_title(f'{a.tag}: best-of-{a.num_samples} selection')
    fig2.tight_layout(); fig2.savefig(f'report/figs/bestofn_bar_{a.tag}.png', dpi=160)

if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 10 句烟测**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.selfconf_bestofn \
  --ckpt quick_exp/melle_train100_fast/step_50000.pt --limit 10 --num_samples 3 --tag smoke
```
Expected: 打印 JSON;生成 `report/figs/*_smoke.png`(确认管线通)

- [ ] **Step 3: baseline 与 β-NLL 各跑 200 句**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.selfconf_bestofn \
  --ckpt quick_exp/melle_train100_fast/step_50000.pt --limit 200 --num_samples 5 --tag baseline &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m eval.selfconf_bestofn \
  --ckpt quick_exp/melle_train100_betanll/step_50000.pt \
  --args_json quick_exp/melle_train100_betanll/args.json --limit 200 --num_samples 5 --tag betanll &
wait
```
Expected: `report/results/a2_baseline.json`、`a2_betanll.json` + 散点/柱状图

- [ ] **Step 4: 提交**

```bash
git add eval/selfconf_bestofn.py report/results/a2_*.json report/figs/selfconf_scatter_*.png report/figs/bestofn_bar_*.png
git commit -m "exp(A2): utterance self-confidence correlation + best-of-N (baseline vs beta-NLL)"
```

---

## Task 16: A1 全局温度特征曲线 `eval/temp_sweep.py`

**Files:**
- Create: `eval/temp_sweep.py`, `report/results/a1_*.json`, `report/figs/temp_sweep.png`

- [ ] **Step 1: 写温度扫描脚本**

`eval/temp_sweep.py`:
```python
"""A1: global sampling-temperature characterization (GV-ratio / diversity)."""
import argparse, json, os
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.metrics_lib import gv_ratio, frame_variability, sample_diversity
from eval.calibration import load_model, read_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--temps', default='0.0,0.3,0.5,0.7,1.0,1.3'); ap.add_argument('--tag', default='betanll')
    ap.add_argument('--div_samples', type=int, default=3)
    a = ap.parse_args(); set_seed(111)
    temps = [float(t) for t in a.temps.split(',')]
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    pairs = list(zip(read_jsonl(a.prompt_json), read_jsonl(a.generate_json)))[:a.limit]
    out = {}
    for tmp in temps:
        gvs, fvs, divs = [], [], []
        for p, g in pairs:
            gt = get_fbank_from_wav(g['audio_path'], None).numpy()
            pm = get_fbank_from_wav(p['audio_path'], None).unsqueeze(0).to(a.device)
            txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
            samples = []
            for s in range(a.div_samples):
                set_seed(2000 + s)
                gen = m.inference(pm, txt, max_length=2000, temp=tmp)[0].cpu().numpy()
                samples.append(gen)
            gvs.append(gv_ratio(samples[0], gt)); fvs.append(frame_variability(samples[0]))
            divs.append(sample_diversity(samples))
        out[str(tmp)] = dict(gv_ratio=float(np.mean(gvs)), frame_var=float(np.mean(fvs)),
                             diversity=float(np.mean(divs)))
        print(tmp, out[str(tmp)])
    os.makedirs('report/results', exist_ok=True)
    json.dump(dict(tag=a.tag, ckpt=a.ckpt, n=len(pairs), temps=out),
              open(f'report/results/a1_{a.tag}.json', 'w'), indent=2)
    xs = temps
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, key in enumerate(['gv_ratio', 'frame_var', 'diversity']):
        ax[i].plot(xs, [out[str(t)][key] for t in temps], 'o-'); ax[i].set_xlabel('temperature')
        ax[i].set_title(key)
    fig.suptitle(f'{a.tag}: global temperature characterization'); fig.tight_layout()
    fig.savefig(f'report/figs/temp_sweep_{a.tag}.png', dpi=160)

if __name__ == '__main__':
    main()
```

- [ ] **Step 2: baseline 与 β-NLL 各扫(200 句)**

Run:
```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.temp_sweep \
  --ckpt quick_exp/melle_train100_fast/step_50000.pt --limit 200 --tag baseline &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m eval.temp_sweep \
  --ckpt quick_exp/melle_train100_betanll/step_50000.pt \
  --args_json quick_exp/melle_train100_betanll/args.json --limit 200 --tag betanll &
wait
```
Expected: `a1_baseline.json`、`a1_betanll.json` + 两张 temp_sweep 图

- [ ] **Step 3: 提交**

```bash
git add eval/temp_sweep.py report/results/a1_*.json report/figs/temp_sweep_*.png
git commit -m "exp(A1): global temperature characterization (baseline vs beta-NLL)"
```

---

## Task 17: 可选 WER 次轴 `eval/wer_eval.py`

> 仅在 Task 7 下载成功时做;失败则跳过,报告注明。

**Files:**
- Create: `eval/wer_eval.py`, `report/results/wer_*.json`

- [ ] **Step 1: 写 WER 脚本(独立,不 import 会崩的旧脚本)**

`eval/wer_eval.py`:
```python
"""Optional secondary axis: HuBERT WER on a small subset (needs proxy download)."""
import argparse, json, os
import numpy as np, torch, torchaudio
from transformers import Wav2Vec2Processor, HubertForCTC, SpeechT5HifiGan
from jiwer import compute_measures
from eval.calibration import read_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mel_dir', required=True)         # dir of generated *.npy mels
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--limit', type=int, default=200); ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    proc = Wav2Vec2Processor.from_pretrained('facebook/hubert-large-ls960-ft')
    asr = HubertForCTC.from_pretrained('facebook/hubert-large-ls960-ft').cuda().eval()
    voc = SpeechT5HifiGan.from_pretrained('microsoft/speecht5_hifigan').cuda().eval()
    gens = read_jsonl(a.generate_json)[:a.limit]
    tot_err = tot_w = 0
    for g in gens:
        key = os.path.splitext(os.path.basename(g['audio_path']))[0]
        mp = os.path.join(a.mel_dir, key + '.npy')
        if not os.path.exists(mp): continue
        mel = torch.from_numpy(np.load(mp)).float().cuda()       # [T,80]
        with torch.no_grad():
            wav = voc(mel).unsqueeze(0)
            logits = asr(wav).logits
            txt = proc.decode(torch.argmax(logits, -1)[0]).lower()
        meas = compute_measures(g['transcription'].lower(), txt)
        tot_err += meas['substitutions'] + meas['deletions'] + meas['insertions']
        tot_w += meas['substitutions'] + meas['deletions'] + meas['hits']
    wer = 100.0 * tot_err / max(tot_w, 1)
    res = dict(tag=a.tag, wer=wer, n_words=tot_w, n_err=tot_err)
    json.dump(res, open(f'report/results/wer_{a.tag}.json', 'w'), indent=2); print(res)

if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 对 A1 各温度生成的 mel 跑 WER(如可用)**

> 需先用 `infer_test_clean.py --save_uncertainty` 或 temp_sweep 保存 mel 目录。最简:对 baseline/β-NLL 的 temp=1.0 子集生成 mel 后:
```bash
export http_proxy=http://127.0.0.1:17899 https_proxy=http://127.0.0.1:17899 HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_test_clean.py --device cuda:0 \
  --ckpt_path quick_exp/melle_train100_betanll/step_50000.pt \
  --generate_save_dir report/results/mel_betanll_t1 --prompt_save_dir report/results/mel_betanll_t1_p \
  --prompt_json data/librispeech_testclean_prompt.local.jsonl \
  --generate_json data/librispeech_testclean_generate.local.jsonl --num_shards 6 --shard_idx 0
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m eval.wer_eval --mel_dir report/results/mel_betanll_t1 --limit 200 --tag betanll_t1
```
Expected: `report/results/wer_betanll_t1.json`（失败则跳过整个 Task 17）

- [ ] **Step 3: 提交**

```bash
git add eval/wer_eval.py report/results/wer_*.json 2>/dev/null || true
git commit -m "exp(optional): HuBERT WER secondary axis" || echo "skipped (download unavailable)"
```

---

## Task 18: 报告文档(首要交付物)`report/report.md`

**Files:**
- Create: `report/report.md`, `report/build_report.sh`, `report/print.css`

- [ ] **Step 1: 写打印 CSS(A4)**

`report/print.css`:
```css
@page { size: A4; margin: 2cm; }
body { font-family: "Noto Sans CJK SC","Source Han Sans SC","Microsoft YaHei",sans-serif; line-height:1.5; font-size:11pt; }
h1,h2,h3 { page-break-after: avoid; } img { max-width: 100%; height:auto; page-break-inside: avoid; }
table { border-collapse: collapse; width:100%; font-size:10pt; } th,td { border:1px solid #999; padding:4px 6px; }
figure { page-break-inside: avoid; text-align:center; } figcaption { font-size:9pt; color:#555; }
```

- [ ] **Step 2: 写报告主文档骨架(填入真实数字前先建结构)**

`report/report.md`:
```markdown
---
title: "Self-aware MELLE:连续自回归 TTS 不确定性头的诊断、结构改造与再验证"
author: "（课程结业报告）"
date: "2026-06"
---

## 摘要
本工作在 MELLE(连续 mel 自回归 TTS)复现基础上,诊断其逐帧高斯方差头的**塌缩/过自信**问题,提出结构改造——**独立方差头 + β-NLL 训练目标 + 重建路径 detach** ——并重训验证。我们给出连续自回归 TTS 的**首个方差校准审计**(reliability/ENCE + 随训练演化),以及**基于模型自身不确定性**的句级 best-of-N。结果表明:<填:ENCE before→after、utt Spearman、best-of-N 增益>。所有结论基于 train-clean-100,只报相对效应。

## 1. 引言与背景
（MELLE 结构、连续 mel AR、逐帧高斯头;为何不确定性值得研究。引用 MELLE 2407.08551。）

## 2. 相关工作与原创点定位
（表:MELLE / GOAT 2508.15442 / BELLE 2510.24372 / β-NLL 2203.09168 / EDT 2403.14541;本工作 delta。）

## 3. 方法:诊断 → 结构改造 → 再验证
### 3.1 诊断:校准审计(A3)
### 3.2 结构改造:β-NLL 异方差方差头(A4)
（公式:L_βNLL = E[ sg(var^β)·0.5(log2π+logvar+(y-mu)²/var) ];独立 logvar 头;detach 解耦。）
### 3.3 再验证:before/after + 句级 best-of-N(A2)

## 4. 实验设置
（数据 train-clean-100;ckpt step_50000;指标:GV-ratio/帧变化/多样性/mel-L2/self-NLL/ENCE;WER 可选;硬件 2×A100。复现门禁 max|Δ|=0。）

## 5. 结果与分析
### 5.1 诊断:baseline 校准（图:reliability;表:ENCE/frame-corr/utt-corr）
### 5.2 结构改造效果:before/after（图 reliability_before_after.png;ENCE↓?）
### 5.3 校准随训练演化（图 ence_trajectory.png）
### 5.4 句级自置信度预测误差（图 selfconf_scatter;Spearman+CI;对标 GOAT 0.636）
### 5.5 best-of-N 选择增益（图 bestofn_bar;baseline vs β-NLL vs oracle）
### 5.6 全局温度特征（图 temp_sweep）
### 5.7 可复现性发现（eval 期 dropout 注入噪声的量化;temp 不可达;logvar 被丢弃）

## 6. 诚实 scope 与局限
（弱 ckpt;相对效应;n 与 CI;β-NLL 为已有技巧之适配。）

## 7. 结论
## 参考文献
- MELLE, arXiv:2407.08551
- BELLE, arXiv:2510.24372
- GOAT, arXiv:2508.15442
- beta-NLL (Seitzer et al. 2022), arXiv:2203.09168
- EDT, arXiv:2403.14541

## 附录 A:复现命令与超参
（贴关键命令、args.json、复现门禁结果。）
```

- [ ] **Step 3: 写构建脚本(必出 HTML,尝试 PDF)**

`report/build_report.sh`:
```bash
#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
command -v pandoc >/dev/null || { echo "need pandoc: sudo apt-get install -y pandoc"; exit 1; }
# 1) self-contained printable HTML (always works for CJK; print to PDF from browser)
pandoc report.md -o report.html --standalone --embed-resources --css print.css --toc --metadata lang=zh
echo "HTML -> report/report.html (open in browser, Ctrl+P -> Save as PDF, A4)"
# 2) try direct PDF via xelatex (CJK) if available
if command -v xelatex >/dev/null; then
  pandoc report.md -o report.pdf --pdf-engine=xelatex \
    -V CJKmainfont="Noto Sans CJK SC" -V geometry:a4paper,margin=2cm --toc 2>/dev/null \
    && echo "PDF -> report/report.pdf" || echo "xelatex PDF failed; use report.html"
else
  echo "xelatex not found; use report.html for printing"
fi
```

- [ ] **Step 4: 安装 pandoc(如缺)并构建**

Run:
```bash
command -v pandoc >/dev/null || sudo apt-get install -y pandoc
bash report/build_report.sh
ls -la report/report.html
```
Expected: 生成 `report/report.html`（PDF 视环境可选）

- [ ] **Step 5: 提交骨架**

```bash
git add report/report.md report/build_report.sh report/print.css
git commit -m "feat: printable report skeleton (Markdown -> HTML/PDF, A4)"
```

---

## Task 19: 把真实数字/图表填入报告 + 文档质量门禁

**Files:**
- Modify: `report/report.md`

- [ ] **Step 1: 汇总所有结果 JSON 为一个表**

Run:
```bash
.venv/bin/python - <<'PY'
import json, glob
rows = {}
for p in sorted(glob.glob("report/results/*.json")):
    try: rows[p] = json.load(open(p))
    except Exception: pass
print(json.dumps({k: (v if isinstance(v, dict) and len(str(v))<400 else "...") for k,v in rows.items()}, indent=2, ensure_ascii=False))
PY
```
Expected: 打印各实验关键数值,供填表

- [ ] **Step 2: 用真实数字替换 report.md 中所有 `<填:...>` 占位**

逐处把摘要/§5 各小节的 `<填:...>` 换成 Step 1 的真实数值;插入图片(Markdown `![图N 说明](figs/xxx.png)`),每图给编号+图注且在正文引用。**不得保留任何占位符或编造数字;未跑成功的项(如 WER)明确写"本环境不可用"。**

- [ ] **Step 3: 重新构建并做打印预览门禁**

Run:
```bash
bash report/build_report.sh
grep -n "填:" report/report.md && echo "FAIL: placeholder remains" || echo "no placeholders"
ls report/figs/*.png
```
Expected: `no placeholders`;HTML 重新生成;所有引用的图片存在

- [ ] **Step 4: 人工检查清单(写入报告末尾或单独 CHECK 文件)**
  - 每张图有编号+图注+正文引用
  - 打印预览(浏览器 Ctrl+P / A4)无图表溢出、无断图
  - 每个结论可追溯到 `report/results/*.json` 与对应脚本
  - 诚实 scope 段落在位

- [ ] **Step 5: 提交最终报告**

```bash
git add report/report.md report/report.html report/figs/*.png report/results/*.json
git commit -m "docs: final printable report with real results and figures"
```

---

## Task 20: 收尾

- [ ] **Step 1: 跑全部单元测试**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: 全绿(metrics / beta_nll / repro_gate)

- [ ] **Step 2: 更新 spec 状态并合回**

```bash
git checkout reproduce-course
git merge --no-ff feat/uncertainty-head -m "merge: self-aware MELLE uncertainty-head study + report"
```
（是否合并/建 PR 由用户决定;默认先停在分支等用户确认。）

- [ ] **Step 3: 交付确认**
  - 首要交付物 `report/report.html`(可打印 PDF)就绪、数字真实
  - 配套:代码 + β-NLL checkpoint + 图表 + results JSON

---

## Self-Review(作者自检)

**Spec 覆盖:** A0(Task 3–6)、A3(Task 8–9,14)、A4 结构改造(Task 10–13)、A2(Task 15)、A1(Task 16)、WER 可选(Task 7,17)、指标库(Task 1)、β-NLL(Task 2)、复现门禁(Task 4–5)、**报告首要交付物(Task 18–19)**、诚实 scope(报告 §6)——均有任务对应。

**占位扫描:** 计划内代码步骤均含完整代码;报告骨架的 `<填:...>` 由 Task 19 强制清除并设门禁。无 TBD/TODO。

**类型一致:** `reparameterize(mu,logvar,temp,detach_std)`、`Mel_PostNet.forward(x,temp,detach_std)`、`MELLE.inference(...,temp,return_uncertainty)`、`MELLE.calibration_forward(...)`、`beta_nll_loss(mu,logvar,target,beta,reduction)`、`load_model/read_jsonl`(供 calibration/selfconf/temp_sweep 复用)、metrics 函数名 全程一致。

**已知风险已在 spec §9 列明并在任务中给出兜底**(OOM→降 batch_frames;β-NLL 溢出→降 nll_weight;WER 下载失败→跳过;校准提升不明显→负结果亦可写)。
