# MELLE 复现实验操作手册

这份文档的目标不是再概括论文，而是告诉你“下一小步要做什么”。当前仓库来自非官方 MELLE 复现，标准 README 使用 conda；本机更适合用 `uv` 管理 Python 环境，并且本机环境与标准配置有几处差异，必须先处理。

## 0. 先判断你现在要做哪一种复现

先在仓库根目录执行：

```bash
pwd
sed -n '1,4p' librispeech_exp/melle/step_400000testclean_results.txt
find librispeech_exp/melle/step_400000testclean_generate_samples -maxdepth 1 -name '*.wav' | head
test -f librispeech_exp/melle/step_400000.pt && echo "checkpoint exists" || echo "checkpoint missing"
```

如果你只是要在课程汇报里展示已有结果，下一步是阅读 `librispeech_exp/melle/step_400000testclean_results.txt` 和抽听 `librispeech_exp/melle/step_400000testclean_generate_samples/*.wav`，不需要重新训练。

如果你要重新跑推理或指标，下一步是准备 `librispeech_exp/melle/step_400000.pt`。当前仓库有 test-clean 的生成样本和指标文件，但没有这个 checkpoint；`.gitignore` 也明确忽略了 `librispeech_exp/melle/step_400000.pt`。

如果你要重新训练，下一步是先把 LibriSpeech 下载并解压到本机固定目录，重新生成本机 JSONL，然后只跑 2 step 的 smoke test，确认 GPU、数据和依赖都通了，再跑 400000 step。

## 1. 当前仓库状态

关键文件：

```text
MELLE.py                         模型定义
DDP_main.py                      DDP 训练入口
DDP_dataset.py                   数据读取、fbank 特征、动态 batch
generate_train_jsonl.py          从 LibriSpeech 目录生成训练 JSONL
infer_test_clean.py              用 checkpoint 生成 test-clean mel
infer_compute_metrics.py         计算 WER 和说话人相似度
train.sh                         训练命令示例，但有硬编码 GPU 和输出目录
data/librispeech_train960.jsonl  训练索引，281241 行
data/librispeech_testclean_*.jsonl test-clean prompt/generate 索引，各 1234 行
librispeech_exp/melle/step_400000testclean_results.txt 已有指标
librispeech_exp/melle/step_400000testclean_*_samples 已有 npy/wav 样本
```

已有指标：

```text
hubert wer: 5.69% | E / N: 1253 / 22015 | S: 595 | I: 159 | D: 499
spk_sim_r: 0.5047 | spk_sim_o: 0.4890
```

要特别注意：`infer_test_clean.py` 只生成 mel 的 `.npy` 文件；`infer_compute_metrics.py` 期望目录里已经有 `.npy_gen.wav`。原始仓库里已有一些 wav 样本，但没有提供独立的 mel-to-wav vocoder 脚本；本复现文档已新增 `vocode_npy.py`，用于把新生成的 mel `.npy` 转成可播放 wav。

术语解释：

```text
mel / mel spectrogram / .npy
  MELLE 模型直接生成的中间声学特征，是一个数值矩阵，不能直接播放。

vocoder / SpeechT5 vocoder
  把 mel spectrogram 转成 .wav 波形音频的模型或脚本。README 只给了 vocoder 模型链接，没有给本仓库内的转换脚本。

.wav / .npy_gen.wav
  可播放音频。当前仓库里的已有 .wav 是原作者已经生成好的样本；重新训练后的 checkpoint 不会自动得到 .wav。

wavlm_large_finetune.pth
  说话人相似度 ASV 评测模型的权重，只用于 infer_compute_metrics.py 里的 speaker similarity，不是 MELLE 推理必需文件。
```

## 2. 本机与标准环境的差异

标准 README 里的环境是：

```text
Python 3.10
PyTorch 2.6.0 + CUDA 11.8 wheel
xformers 0.0.29.post3
conda 环境名 melle
```

本机当前观测到的差异：

```text
uv: 0.6.14
当前 python: /home/dell/anaconda3/bin/python
当前 Python: 3.10.9
当前 base 环境 torch: 2.1.2+cu121
当前 base 环境 numpy: 2.1.3
当前 base 环境缺 torchaudio
导入 torch 时出现 NumPy 1.x/2.x ABI 警告
用户登录 shell 中 nvidia-smi 正常：2 x NVIDIA A100 80GB PCIe，driver 560.35.05，CUDA 12.6
Codex 工具进程当前看不到 /dev/nvidia0、/dev/nvidia1、/dev/nvidiactl，因此工具内 nvidia-smi 会失败
Codex 工具进程内 torch.cuda.is_available() 当前为 False
```

所以不要直接用当前 `python` 或 `bash set_env.sh`。本机推荐单独建 `.venv`，所有命令显式使用 `.venv/bin/python` 或 `.venv/bin/torchrun`。正式训练命令应在你能正常执行 `nvidia-smi` 的登录 shell / GPU shell 中运行，而不是依赖 Codex 工具进程的 CUDA 可见性。

本机训练默认按 2 张 A100 80GB 写命令：

```text
CUDA_VISIBLE_DEVICES=0,1
--nproc_per_node=2
完整 960h 正式训练可尝试 --batch_frames=50000
train-clean-100 快速链路先用 --batch_frames=15000，确认稳定后再提高
```

如果训练出现 CUDA OOM 或持续 AMP overflow，再把 `--batch_frames` 依次降到 `30000`、`15000`、`8000`。smoke test 仍建议先用 `15000`，这样既能验证两卡 DDP，又不会把第一次排错和显存压力混在一起。

## 3. 用 uv 创建隔离环境

在仓库根目录执行：

```bash
uv venv .venv --python 3.10
.venv/bin/python -V
```

安装 PyTorch 和 xformers。为了贴近原复现，默认使用 CUDA 11.8 wheel：

```bash
uv pip install --python .venv/bin/python \
  torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu118

uv pip install --python .venv/bin/python \
  xformers==0.0.29.post3 \
  --index-url https://download.pytorch.org/whl/cu118
```

安装其他依赖。这里把 `numpy` 固定到 1.x，主要是为了避开本机当前 base 环境已经出现的 NumPy 2.x ABI 问题：

```bash
uv pip install --python .venv/bin/python \
  "numpy<2" transformers tqdm jiwer webrtcvad librosa soundfile "setuptools<81" wheel
```

检查环境是否隔离成功：

```bash
.venv/bin/python -c "import sys; print(sys.executable)"
.venv/bin/python -c "import torch, torchaudio, transformers, numpy; print(torch.__version__, torch.version.cuda); print(torchaudio.__version__); print(transformers.__version__); print(numpy.__version__)"
.venv/bin/python -c "import webrtcvad, pkg_resources; print('webrtcvad ok')"
uv pip check --python .venv/bin/python
```

通过标志：

```text
sys.executable 指向当前仓库的 .venv/bin/python
torch 版本是 2.6.0
torchaudio 可以 import
uv pip check 没有依赖冲突
```

## 4. GPU 检查

训练和推理前先执行：

```bash
nvidia-smi
.venv/bin/python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count()); [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
```

通过标志：

```text
nvidia-smi 能显示 GPU
torch.cuda.is_available() 是 True
device_count 大于 0
```

如果你自己的 shell 里 `nvidia-smi` 报 “couldn't communicate with the NVIDIA driver”，先不要跑训练。常见原因是当前在登录节点、容器没有挂 GPU、驱动不可用，或需要通过集群调度命令进入 GPU 节点。

如果只有 Codex 工具进程报这个错误，而你自己的 shell 能看到 A100，则以你自己的 shell 为准。当前就是这种情况：Codex 工具进程没有 `/dev/nvidia*` 设备节点，但用户 shell 已确认有 2 张 A100 80GB。

## 4A. 预下载 Hugging Face tokenizer

训练数据集初始化时会调用：

```python
LlamaTokenizerFast.from_pretrained("hf-internal-testing/llama-tokenizer")
```

不要让两个 DDP rank 在第一次训练时同时下载 tokenizer。否则容易卡在 Hugging Face cache lock、`.incomplete` 文件或 xet 下载路径上，表现为：

```text
tokenizer.model:   0%|...
```

先在单进程里预下载。建议把 Hugging Face 缓存固定到项目外的可写目录：

```bash
cd /home/sungang/xmu-course/MELLE-report/MELLE-course-reproduction

export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1
mkdir -p "$HF_HOME"

.venv/bin/python - <<'PY'
from transformers import LlamaTokenizerFast

tok = LlamaTokenizerFast.from_pretrained(
    "hf-internal-testing/llama-tokenizer",
    add_bos_token=True,
    add_eos_token=True,
)
print("tokenizer ok, vocab_size=", tok.vocab_size)
PY
```

通过标志：

```text
打印 tokenizer ok
后续训练不再下载 tokenizer.model
```

如果之前已经卡在 `tokenizer.model: 0%`，先按 `Ctrl-C` 停掉训练，再确认没有残留进程：

```bash
pgrep -af 'torchrun|DDP_main.py'
```

如果确认没有训练进程，再清理旧的坏 tokenizer 缓存：

```bash
rm -f ~/.cache/huggingface/hub/models--hf-internal-testing--llama-tokenizer/blobs/*.incomplete
rm -f ~/.cache/huggingface/hub/.locks/models--hf-internal-testing--llama-tokenizer/*.lock
```

然后重新执行上面的单进程预下载命令。训练时也保留同样的环境变量：

```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1
```

## 5. 下载并放置 LibriSpeech

当前 `data/*.jsonl` 里的音频路径是原作者机器上的旧路径，例如：

```text
/root/epfs/data/LibriSpeech/LibriSpeech/train-clean-100/...
/root/epfs/data/LibriSpeech/LibriSpeech/test-clean/...
```

这些路径在本机肯定不可用，所以不要直接拿现有 `data/librispeech_train960.jsonl` 开始训练。需要先下载 LibriSpeech ASR corpus，并在本机生成新的 JSONL。

完整 960h 复现需要这些子集：

```text
train-clean-100    训练，100 小时，压缩包约 6.3G
train-clean-360    训练，360 小时，压缩包约 23G
train-other-500    训练，500 小时，压缩包约 30G
test-clean         推理/评测，压缩包约 346M
```

不需要下载 `dev-*`、`test-other`、`original-*`、`raw-metadata`、`intro-disclaimers`。

如果只是想尽快跑通全流程，先不要下载 `train-clean-360` 和 `train-other-500`，直接跳到第 6A 节，只下载 `train-clean-100` 和 `test-clean`。

建议把数据放在仓库外，避免误提交大文件。推荐目录：

```text
/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech
```

预留磁盘：

```text
仅保留解压后数据：建议至少 70G
下载包和解压后数据都保留：建议至少 130G
再加训练 checkpoint 和中间文件：建议整个复现实验目录预留 180G 以上
```

先检查磁盘：

```bash
df -h /home/sungang/xmu-course/MELLE-report
```

下载并解压：

```bash
DATA_PARENT=/home/sungang/xmu-course/MELLE-report/datasets
mkdir -p "$DATA_PARENT"
cd "$DATA_PARENT"

wget -c https://www.openslr.org/resources/12/train-clean-100.tar.gz
wget -c https://www.openslr.org/resources/12/train-clean-360.tar.gz
wget -c https://www.openslr.org/resources/12/train-other-500.tar.gz
wget -c https://www.openslr.org/resources/12/test-clean.tar.gz

tar -xzf train-clean-100.tar.gz
tar -xzf train-clean-360.tar.gz
tar -xzf train-other-500.tar.gz
tar -xzf test-clean.tar.gz
```

如果 `wget` 慢，可以从 OpenSLR 页面选择离你更近的镜像，但解压后的目录结构必须仍然是：

```text
/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech/
├── train-clean-100/
├── train-clean-360/
├── train-other-500/
└── test-clean/
```

解压后回到仓库根目录：

```bash
cd /home/sungang/xmu-course/MELLE-report/MELLE-course-reproduction
DATA_ROOT=/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech

find "$DATA_ROOT" -maxdepth 1 -type d | sort
find "$DATA_ROOT/train-clean-100" -name '*.flac' | head
find "$DATA_ROOT/test-clean" -name '*.flac' | head
```

通过标志：

```text
能看到 train-clean-100、train-clean-360、train-other-500、test-clean 四个目录
find 命令能打印 .flac 文件
```

## 6. 生成本机 JSONL

训练 JSONL 用脚本重新生成：

```bash
DATA_ROOT=/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech

.venv/bin/python generate_train_jsonl.py \
  --librispeech_dir "$DATA_ROOT" \
  --subset train-960 \
  --output_file data/librispeech_train960.local.jsonl
```

通过标志：

```bash
wc -l data/librispeech_train960.local.jsonl
head -1 data/librispeech_train960.local.jsonl
```

预期：

```text
行数约 281241
audio_path 以 /home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech/ 开头
```

test-clean 的 prompt/generate JSONL 不建议重新设计配对；当前仓库已经给好了 1234 对 prompt/generate，只需要把旧路径前缀替换成本机路径：

```bash
.venv/bin/python - <<'PY'
import json

old_root = "/root/epfs/data/LibriSpeech/LibriSpeech"
new_root = "/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech"

for src in [
    "data/librispeech_testclean_prompt.jsonl",
    "data/librispeech_testclean_generate.jsonl",
]:
    dst = src.replace(".jsonl", ".local.jsonl")
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            item = json.loads(line)
            item["audio_path"] = item["audio_path"].replace(old_root, new_root, 1)
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("wrote", dst)
PY
```

检查三个本机 JSONL 的路径是否存在：

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

files = [
    "data/librispeech_train960.local.jsonl",
    "data/librispeech_testclean_prompt.local.jsonl",
    "data/librispeech_testclean_generate.local.jsonl",
]

for path in files:
    bad = 0
    total = 0
    first = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            total += 1
            item = json.loads(line)
            audio = Path(item["audio_path"])
            first = first or audio
            bad += 0 if audio.exists() else 1
    print(path, "total=", total, "missing=", bad, "first=", first)
PY
```

通过标志：

```text
三个文件 missing=0
训练 JSONL total 约 281241
prompt/generate JSONL total 各 1234
```

注意：训练脚本支持通过 `--train_json data/librispeech_train960.local.jsonl` 指定新 JSONL；推理脚本目前硬编码读取 `data/librispeech_testclean_prompt.jsonl` 和 `data/librispeech_testclean_generate.jsonl`，后续真正推理前要么改脚本读取 `.local.jsonl`，要么临时把 `.local.jsonl` 复制到原文件名。

## 6A. 快速全流程 Spec：train-clean-100 临时训练

这个 spec 的目标是尽快确认“下载数据 -> 生成 JSONL -> 训练出 checkpoint -> 用 checkpoint 跑推理”这条链路能走通。它不是正式复现配置，不能拿来和论文或 960h 结果比较音质、WER 或 speaker similarity。

范围：

```text
训练集：LibriSpeech train-clean-100
评测/推理集：LibriSpeech test-clean，先只跑前 10 对样本
训练目标：生成一个可被 infer_test_clean.py 加载的 checkpoint
验收目标：能生成 test-clean 的 mel .npy 文件
不包含：高质量音频、正式 WER、正式 speaker similarity
```

原始仓库缺少新 mel 到 wav 的独立 vocoder 脚本，也缺少 `modules/asv_scripts/wavlm_large_finetune.pth`。当前复现流程已新增 `vocode_npy.py`，因此快速 spec 可以跑到 text/prompt audio -> generated mel `.npy` -> generated wav。`wavlm_large_finetune.pth` 仍然只影响 speaker similarity 指标，不影响听音频。

### 6A.1 只下载快速流程需要的数据

```bash
DATA_PARENT=/home/sungang/xmu-course/MELLE-report/datasets
mkdir -p "$DATA_PARENT"
cd "$DATA_PARENT"

wget -c https://www.openslr.org/resources/12/train-clean-100.tar.gz
wget -c https://www.openslr.org/resources/12/test-clean.tar.gz

tar -xzf train-clean-100.tar.gz
tar -xzf test-clean.tar.gz
```

预期目录：

```text
/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech/
├── train-clean-100/
└── test-clean/
```

### 6A.2 生成 train-clean-100 本机 JSONL

回到仓库根目录：

```bash
cd /home/sungang/xmu-course/MELLE-report/MELLE-course-reproduction
DATA_ROOT=/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech

.venv/bin/python generate_train_jsonl.py \
  --librispeech_dir "$DATA_ROOT" \
  --subset train-clean-100 \
  --output_file data/librispeech_train100.local.jsonl
```

生成 test-clean 本机 JSONL，并额外切出前 10 对样本用于快速推理：

```bash
.venv/bin/python - <<'PY'
import json

old_root = "/root/epfs/data/LibriSpeech/LibriSpeech"
new_root = "/home/sungang/xmu-course/MELLE-report/datasets/LibriSpeech"

for src in [
    "data/librispeech_testclean_prompt.jsonl",
    "data/librispeech_testclean_generate.jsonl",
]:
    dst = src.replace(".jsonl", ".local.jsonl")
    small = src.replace(".jsonl", ".local10.jsonl")
    rows = []
    with open(src, encoding="utf-8") as fin:
        for line in fin:
            item = json.loads(line)
            item["audio_path"] = item["audio_path"].replace(old_root, new_root, 1)
            rows.append(item)
    with open(dst, "w", encoding="utf-8") as fout:
        for item in rows:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(small, "w", encoding="utf-8") as fout:
        for item in rows[:10]:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("wrote", dst, "and", small)
PY
```

检查路径：

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

files = [
    "data/librispeech_train100.local.jsonl",
    "data/librispeech_testclean_prompt.local10.jsonl",
    "data/librispeech_testclean_generate.local10.jsonl",
]

for path in files:
    total = 0
    missing = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            total += 1
            item = json.loads(line)
            missing += 0 if Path(item["audio_path"]).exists() else 1
    print(path, "total=", total, "missing=", missing)
PY
```

通过标志：

```text
data/librispeech_train100.local.jsonl total 约 28539，missing=0
两个 local10 文件 total=10，missing=0
```

### 6A.3 先跑 2 step 两卡 smoke test

```bash
TRAIN_JSON=data/librispeech_train100.local.jsonl
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port=12346 \
  DDP_main.py \
  --train_json "$TRAIN_JSON" \
  --batch_frames 15000 \
  --save_dir smoke_exp \
  --exp_name melle_train100_smoke \
  --using_postnet \
  --norm layer \
  --transformer_activation relu \
  --prenet_activation relu \
  --postnet_activation tanh \
  --max_update_step 2 \
  --save_interval 1 \
  --log_interval 1 \
  --num_workers 0
```

通过标志：

```text
终端打印 Rank 0 / Rank 1 using GPU ...
smoke_exp/melle_train100_smoke/logs/training.log 出现 Loss
smoke_exp/melle_train100_smoke/step_*.pt 被保存
```

如果报 `No module named 'pkg_resources'` 或 `No module named 'setuptools'`，补装或降级：

```bash
uv pip install --python .venv/bin/python "setuptools<81" wheel
```

然后重新运行 smoke test。`A matching Triton is not available` 通常只是 xformers 的性能提示；只要后面没有因为 Triton 退出，一般可以先忽略。

如果 smoke test 日志里出现：

```text
gradient overflow detected, ignoring gradient
梯度全零的参数: [...]
```

这通常不是 DDP 或数据失败，而是 AMP `GradScaler` 在前几个 step 检测到 float16 梯度溢出后跳过了 optimizer step，并降低 loss scale。仓库里的 `check_grad_flow` 随后逐参数检查 `param.grad == 0`，会打印很长的“梯度全零”列表。对 2 step smoke test 来说，只要已经打印 Loss、读取了样本、并保存了 `step_*.pt`，就说明快速链路的基础部分通过。

真正训练前要再做一个 50 step health check：如果 overflow 只出现在前几步，可以继续；如果 50 step 内几乎每步都 overflow，就先降低 `--batch_frames`。

### 6A.4 跑一个快速训练 checkpoint

建议先跑 5000 step。2 张 A100 80GB 上先用 `batch_frames=15000`，这是仓库已有训练日志里实际用过的保守值；如果 50 step health check 没有持续 overflow，再尝试 `30000` 或 `50000`。这个 checkpoint 只用于验证推理链路，音质大概率很粗糙。

```bash
TRAIN_JSON=data/librispeech_train100.local.jsonl
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port=12347 \
  DDP_main.py \
  --train_json "$TRAIN_JSON" \
  --batch_frames 15000 \
  --save_dir quick_exp \
  --exp_name melle_train100_fast \
  --using_postnet \
  --norm layer \
  --transformer_activation relu \
  --prenet_activation relu \
  --postnet_activation tanh \
  --max_update_step 5000 \
  --save_interval 1000 \
  --log_interval 20 \
  --num_workers 8
```

通过标志：

```text
quick_exp/melle_train100_fast/logs/training.log 持续打印 Loss
quick_exp/melle_train100_fast/step_5000.pt 存在
```

50 step health check 可以先把上面的命令临时改成：

```text
--max_update_step 50
--save_interval 25
--log_interval 5
--exp_name melle_train100_health
```

然后查看：

```bash
grep -c "gradient overflow detected" quick_exp/melle_train100_health/logs/training.log
tail -40 quick_exp/melle_train100_health/logs/training.log
```

如果 5000 step 稳定，再尝试把 `--batch_frames 15000` 提高到 `30000` 或 `50000` 来更充分利用 A100。提高后如果出现 CUDA OOM 或持续 AMP overflow，就降回上一个稳定值。

如果 5000 step 成功，再考虑：

```text
20000 step：更适合做一次粗略试听，预计数小时
50000 step：适合隔夜跑，仍然不是正式复现
400000 step on train-clean-100：不建议作为首轮目标，容易浪费时间在小数据过拟合上
```

### 6A.5 用快速 checkpoint 跑 10 条 test-clean 推理

`infer_test_clean.py` 已支持命令行参数，不需要再手工改源码。10 条样本直接用单卡推理即可：

```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_test_clean.py \
  --device cuda:0 \
  --ckpt_path quick_exp/melle_train100_fast/step_5000.pt \
  --prompt_json data/librispeech_testclean_prompt.local10.jsonl \
  --generate_json data/librispeech_testclean_generate.local10.jsonl
```

检查输出：

```bash
find quick_exp/melle_train100_fast/step_5000testclean_prompt_samples -maxdepth 1 -name '*.npy' | wc -l
find quick_exp/melle_train100_fast/step_5000testclean_generate_samples -maxdepth 1 -name '*.npy' | wc -l
```

通过标志：

```text
两个计数都等于 10
```

推理不需要像训练那样用 DDP。当前脚本逐条生成，每个进程加载一份完整模型；10 条样本用单卡最简单。若后续要跑完整 1234 条 test-clean，可以用两张 A100 做分片推理，开两个终端分别执行：

```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_test_clean.py \
  --device cuda:0 \
  --ckpt_path quick_exp/melle_train100_fast/step_5000.pt \
  --prompt_json data/librispeech_testclean_prompt.local.jsonl \
  --generate_json data/librispeech_testclean_generate.local.jsonl \
  --num_shards 2 \
  --shard_idx 0 \
  --skip_existing
```

另一个终端：

```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=1 .venv/bin/python infer_test_clean.py \
  --device cuda:0 \
  --ckpt_path quick_exp/melle_train100_fast/step_5000.pt \
  --prompt_json data/librispeech_testclean_prompt.local.jsonl \
  --generate_json data/librispeech_testclean_generate.local.jsonl \
  --num_shards 2 \
  --shard_idx 1 \
  --skip_existing
```

注意第二个终端里仍然写 `--device cuda:0`，因为 `CUDA_VISIBLE_DEVICES=1` 会把物理 GPU 1 映射成该进程内的 `cuda:0`。

### 6A.6 用 vocoder 把 generated mel 转成 wav

`infer_test_clean.py` 输出的是 mel `.npy`，还不能直接播放。现在用 `vocode_npy.py` 把 generated mel 转成 `.wav`。脚本默认使用 Transformers 可直接加载的 `microsoft/speecht5_hifigan`，输入是形状为 `[T, 80]` 的 log-mel spectrogram，输出采样率为 16 kHz 的 wav。

第一次运行会下载 vocoder 权重，继续使用同一个 HF cache：

```bash
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0 .venv/bin/python vocode_npy.py \
  --device cuda:0 \
  --input_dir quick_exp/melle_train100_fast/step_5000testclean_generate_samples \
  --skip_existing
```

检查输出：

```bash
find quick_exp/melle_train100_fast/step_5000testclean_generate_samples -maxdepth 1 -name '*.npy_gen.wav' | wc -l
find quick_exp/melle_train100_fast/step_5000testclean_generate_samples -maxdepth 1 -name '*.npy_gen.wav' | head
```

通过标志：

```text
wav 数量等于 generated .npy 数量；10 条快速推理时应为 10
```

如果想先只转 1 条确认 vocoder 正常：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python vocode_npy.py \
  --device cuda:0 \
  --input quick_exp/melle_train100_fast/step_5000testclean_generate_samples/1089-134686-0002.npy \
  --skip_existing
```

注意：5000 step 的 `train-clean-100` 快速模型只是为了跑通链路，生成音频可能有明显噪声、断裂或发音错误。这不代表完整 960h 复现的质量。

到这里，快速链路已经跑通到可播放 wav。下一步再决定是扩大到 1234 条 test-clean，还是改用完整 960h 数据重新训练。

## 7. 完整 960h 路线：先跑 2 step 两卡 smoke test

不要一上来跑 400000 step。先用两卡 DDP、极小步数确认 960h JSONL、数据读取、NCCL 和保存 checkpoint 都能通。

```bash
TRAIN_JSON=data/librispeech_train960.local.jsonl
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1
```

然后执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port=12345 \
  DDP_main.py \
  --train_json "$TRAIN_JSON" \
  --batch_frames 15000 \
  --save_dir smoke_exp \
  --exp_name melle_960_smoke \
  --using_postnet \
  --norm layer \
  --transformer_activation relu \
  --prenet_activation relu \
  --postnet_activation tanh \
  --max_update_step 2 \
  --save_interval 1 \
  --log_interval 1 \
  --num_workers 0
```

通过标志：

```text
终端打印 Rank 0 / Rank 1 using GPU ...
smoke_exp/melle_960_smoke/logs/training.log 出现 Loss
smoke_exp/melle_960_smoke/step_*.pt 被保存
```

常见失败：

```text
audio_path 不存在：先回到第 5-6 节下载数据并生成本机 JSONL
CUDA 不可用：先回到第 4 节确认你自己的 shell 能看到 A100
No module named xxx：回到第 3 节补装依赖
端口冲突：把 --master_port=12345 改成别的端口
显存不够：继续降低 --batch_frames，例如 8000 或 4000
```

## 8. 正式训练

标准 README 使用 4 卡和 `batch_frames=50000`。当前机器是 2 张 A100 80GB，默认也用 `batch_frames=50000` 来充分利用显存；如果出现 OOM，再降到 `30000` 或 `15000`。

当前仓库已有训练日志显示，原作者这次复现结果对应的训练配置记录为：

```text
train_json: data/librispeech_train960.jsonl
batch_frames: 15000
max_update_step: 400000
using_postnet: true
norm: layer
transformer_activation: relu
prenet_activation: relu
postnet_activation: tanh
using_vad: false
```

两张 A100 默认正式训练命令：

```bash
TRAIN_JSON=data/librispeech_train960.local.jsonl
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1

CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun \
  --nnodes=1 \
  --nproc_per_node=2 \
  --master_port=12345 \
  DDP_main.py \
  --train_json "$TRAIN_JSON" \
  --batch_frames 50000 \
  --save_dir librispeech_exp \
  --exp_name melle \
  --using_postnet \
  --norm layer \
  --transformer_activation relu \
  --prenet_activation relu \
  --postnet_activation tanh \
  --max_update_step 400000 \
  --save_interval 50000 \
  --log_interval 50
```

如果要严格贴近仓库已有 `args.json`，把 `--batch_frames 50000` 改回 `15000`。如果目标是更充分使用 2 张 A100，先用 `50000`。

训练过程中看日志：

```bash
tail -f librispeech_exp/melle/logs/training.log
```

通过标志：

```text
每 50 step 打印一次 Loss/L1/L2/LogVar/BCE/LR
每 50000 step 保存一次 checkpoint
最终出现 librispeech_exp/melle/step_400000.pt
```

不要盲目执行 `bash train.sh`。当前 `train.sh` 硬编码了 `CUDA_VISIBLE_DEVICES=1,2`、`--nproc_per_node=2`、`--save_dir debug_exp` 和 `--batch_frames 50000`，不一定匹配本机 GPU 编号、显存和你想保存的位置。

## 9. 推理 test-clean

推理前确认 checkpoint 存在：

```bash
test -f librispeech_exp/melle/step_400000.pt && echo OK
```

然后打开 `infer_test_clean.py`，确认两处硬编码：

```python
device = 'cuda:7'
ckpt_path = 'librispeech_exp/melle/step_400000.pt'
```

如果你只有一张可见 GPU，先把 `device` 改成：

```python
device = 'cuda:0'
```

如果 checkpoint 放在别处，把 `ckpt_path` 改成实际路径。

执行：

```bash
.venv/bin/python infer_test_clean.py
```

通过标志：

```text
librispeech_exp/melle/step_400000testclean_prompt_samples/*.npy 被生成
librispeech_exp/melle/step_400000testclean_generate_samples/*.npy 被生成
数量应接近 1234
```

注意：这一步只生成 mel `.npy`，不是最终 wav。

## 10. 指标计算

当前指标脚本需要三类输入：

```text
prompt wav:   step_400000testclean_prompt_samples/*prompt_key*.npy_gen.wav
original wav: step_400000testclean_prompt_samples/*generate_key*.npy_gen.wav
generated wav: step_400000testclean_generate_samples/*generate_key*.npy_gen.wav
ASR model: hubert-large-ls960-ft 或 HuggingFace 可下载
ASV checkpoint: modules/asv_scripts/wavlm_large_finetune.pth
```

当前仓库有 `.wav` 样本，但缺少 `modules/asv_scripts/wavlm_large_finetune.pth`。所以重新跑 `infer_compute_metrics.py` 前，需要先准备这个 ASV checkpoint，或者修改脚本只算 WER。

还要确认 `infer_compute_metrics.py` 里的路径：

```python
test_ckpt_path = 'librispeech_exp/melle/step_400000.pt'
asv_model_cpt = "modules/asv_scripts/wavlm_large_finetune.pth"
```

执行：

```bash
.venv/bin/python infer_compute_metrics.py
```

通过标志：

```text
终端打印 all result
librispeech_exp/melle/step_400000testclean_results.txt 被写出
librispeech_exp/melle/step_400000testclean_results_all.txt 被写出
```

## 11. 汇报时怎么解释结果差距

论文原版训练数据是 LibriHeavy 约 50000 小时；这个非官方复现使用 LibriSpeech 960 小时。因此 WER 不能直接期待接近论文里的 1.47%。当前已有结果是：

```text
WER: 5.69%
spk_sim_r: 0.5047
spk_sim_o: 0.4890
```

可以在汇报中明确说：这个复现实验验证了 MELLE 结构和训练/推理流程，但训练语料规模远小于论文原始设置，性能差距主要来自数据规模和训练资源差异。

## 12. 最小下一步清单

如果你现在的目标是最快跑通自己的训练/推理链路：

```text
1. 第 3 节确认 uv 环境可用
2. 第 4 节确认你自己的 shell 能看到 2 张 A100
3. 第 6A.1 节只下载 train-clean-100 和 test-clean
4. 第 6A.2 节生成 train100/local10 JSONL，并确认 missing=0
5. 第 6A.3 节用 2 张 A100 跑 2 step smoke test
6. 第 6A.4 节用 2 张 A100 跑 5000 step 快速 checkpoint
7. 第 6A.5 节用这个 checkpoint 跑 10 条 test-clean 推理
```

如果你现在还没有 GPU：

```text
1. 用第 3 节创建 uv 环境
2. 如果只走快速链路，用第 6A 节下载 train-clean-100/test-clean 并生成本机 JSONL
3. 先整理已有结果和样本，作为汇报可用材料
4. 等进入 GPU 节点后再做第 6A.3 节 smoke test
```

如果你已经在 GPU 节点：

```text
1. 第 3 节创建 uv 环境
2. 第 4 节确认 CUDA 可用
3. 先走第 6A 节两卡快速链路
4. 快速链路通过后，再决定是否回到第 5-8 节做完整 960h 训练
```

如果你只是要复核已有结果：

```text
1. 打开 librispeech_exp/melle/step_400000testclean_results.txt
2. 抽听 step_400000testclean_generate_samples 里的 wav
3. 在汇报中说明该结果来自 LibriSpeech-960h 非官方复现，不是 LibriHeavy-50K 原论文设置
```
