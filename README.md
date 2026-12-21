# 中文 Transformer Baseline

《计算语言学》课程项目：从随机初始化训练中文 Decoder-only Transformer。课程 5B 数据包的冻结 Tokenizer 由 Baseline 和 Wide-FFN 共用。Baseline 与 Wide-FFN 均已完成 5B tokens 正式训练。实现和运行详情见 [Baseline 报告](reports/baseline.md)、[Baseline 正式训练](reports/baseline-formal.md)、[Wide-FFN 设计与测试](reports/wide-ffn.md)、[Wide-FFN 正式训练](reports/wide-ffn-formal.md) 和 [训练对比](reports/training-comparison.md)。

## 目录

- `model/`：MHA、GELU FFN、Pre-RMSNorm、QK-Norm、RoPE、保存加载与评分接口。
- `training/`：只读 mmap 数据集、训练循环、token 学习率调度、BPB、原子 checkpoint。
- `configs/baseline.yaml`：课程正式配置。
- `train.py`、`scripts/`：训练入口、环境检查、实际日志绘图。
- `tests/`：模型、数据、BPB、梯度累积、恢复与实际 CLI 集成测试。
- `reports/`：数据校验、环境、原始实验日志和图表。
- `data/zh-baseline-5b-data/`：课程原始数据，只读，不提交 Git。
- `outputs/`：运行配置、指标、checkpoint、导出模型，不提交 Git。

## Wide-FFN 变体

变体仅将 GELU FFN intermediate size 从 2688 改为 3200，总参数量为 99,550,336。配置为 `configs/wide_ffn.yaml`，正式运行由 `scripts/train_wide_ffn.sh` 启动并位于 tmux `wide_ffn_formal` 会话。

```bash
# 查看或连接正式任务
tmux attach -t wide_ffn_formal
tail -f outputs/wide-ffn-compiled/metrics.jsonl

# 任务意外中断时，先确认原进程已退出，再指定 last_checkpoint.txt 中的最新保留 checkpoint
bash scripts/train_wide_ffn.sh --gpu 6 \
  --resume outputs/wide-ffn-compiled/checkpoint-00002000.pt
```

两个模型均使用 `model.CausalLM.from_pretrained(<run>/final)` 加载。Baseline 导出目录为 `outputs/baseline-compiled/final/`；Wide-FFN 训练完成后导出到 `outputs/wide-ffn-compiled/final/`。各目录包含模型权重、模型配置和对应冻结 Tokenizer 文件。

## 环境

本机使用 `.venv`（Python 3.12，复用已有环境的 torch 2.14.1+cu126），不修改全局环境。服务器驱动支持 CUDA 12.6；torch、CUDA 与驱动的实际信息见 `reports/environment.json`。CPU 线程默认限制为 4，不启动 DataLoader 工作进程。

```bash
# 仅在需要重建环境时执行；使用服务器已有、可用的 CUDA PyTorch 环境。
/data/users/baijiaqi/miniconda3/envs/conceptdetection/bin/python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/inspect_environment.py
```

安装 torch 时选择与服务器驱动兼容的 CUDA 版本；不要直接安装超过驱动支持范围的 CUDA wheel。Transformers 仅作源码参考，不是模型运行依赖。

## 数据与 Tokenizer

数据包已解压到 `data/zh-baseline-5b-data/`。原始大 parquet 不在包内，已有二进制流只与附带冻结 Tokenizer 对应。经用户最终确认，正式实验直接使用 `tokenizer/tokenizer.model`、`tokenizer/tokenizer.vocab`、`pretrain/train5b.bin` 与固定顺序文件，不重新训练 Tokenizer、不重新进行 Tokenization。报告中记录 PDF 自训要求与数据包复现要求的冲突及采用的版本。

```bash
cd data/zh-baseline-5b-data
sha256sum -c SHA256SUMS
```

`train5b.bin` 为无头 `<u2` 流，共 5,000,000,000 tokens，包含文档 EOS。`global_order5b.npy` 为 uint32，形状 `(4882813,)`。按其存储顺序取序列，不再次 shuffle、不丢弃尾部。启动时实际校验训练文件、顺序文件与 Tokenizer 的 SHA256，并将指纹写入断点；读取约 10GB 的校验过程发生在首条训练日志之前。

序列 `s` 的目标是 `tokens[s*1024+j]`，输入是它的前一个 token，只有全局位置 0 使用 BOS=1；越过 EOF 的 label 为 -100。模型不再次移动 labels。跨文档 attention 按数据包规定保留。最后一个物理序列仅 512 个有效目标，在置乱顺序中位于 1,243,360（从 0 开始）；最后一个全局 batch 为 61 条，均保留。

此前为临时自训方案生成的 `outputs/tokenizer-course-v1/`、`data/tokenized-course-v1/` 和 `reports/archive-self-tokenizer/` 仅供历史审计，不属于正式实验。`scripts/train_tokenizer.py`、`scripts/tokenize_dev.py` 和 `configs/tokenizer.yaml` 保留为可选工具，正式入口不调用它们。

## 配置与运行

默认模型：12 层，hidden 640，10×64 MHA，FFN 2688、GELU，无 bias/dropout，RoPE theta=1e6，RMSNorm eps=1e-6，24k 词表，输入与输出 embedding 不共享。普通权重 N(0,.02)，Attention 输出投影及 FFN 降维投影标准差 .02/√24，Norm 权重为 1。FFN 宽度可配置为 3200，但当前不启动变体训练。

训练使用 BF16（不支持时 FP16+GradScaler）、fused AdamW、梯度裁剪 1、全局 batch 64；micro batch 通过梯度累积组成完整更新。每个更新按有效 token 数汇总损失，因此正确处理短样本。学习率按 5B 总目标、前 1% token warmup 和后续 cosine 调度。

```bash
# 20 步预热 + 100 个完整优化器更新测量；不评估 dev
bash scripts/train_baseline.sh --gpu 1 --run-kind benchmark --max-steps 120 \
  --micro-batch-size 8 --output-dir outputs/benchmark-mb8 --no-validation

# 普通执行的正式训练入口：从随机权重开始，5B tokens
bash scripts/train_baseline.sh --gpu 1 --output-dir outputs/baseline

# 正式训练中断后的恢复（用实际保存的路径替换）
bash scripts/train_baseline.sh --gpu 1 --output-dir outputs/baseline \
  --resume outputs/baseline/checkpoint-00002000.pt
```

可选加速已经过同卡测速与数值检查：`torch.compile` 推荐配置为 micro batch 16、梯度累积 4，约 18.57 万 tokens/s，5B 纯训练外推约 7.48 小时。默认编译关闭；本次正式运行已通过 CLI 显式启用，启动时确认 GPU 2 空闲。首次编译耗时单独计入会话时间，稳定吞吐量排除编译预热。

```bash
# 本次正式运行使用的配置；已在后台运行，请勿重复启动
bash scripts/train_baseline.sh --gpu 2 --compile-mode default \
  --micro-batch-size 16 --output-dir outputs/baseline-compiled

# 本次正式运行中断后的恢复（以实际 latest checkpoint 路径替换）
bash scripts/train_baseline.sh --gpu 2 --compile-mode default \
  --micro-batch-size 16 --precision bf16 --output-dir outputs/baseline-compiled \
  --resume outputs/baseline-compiled/checkpoint-00002000.pt

```

正式训练保持 5B tokens 与全量 dev；性能测量使用独立的 benchmark 运行。`--train-tokens`、`--micro-batch-size`、`--config` 等可覆盖配置，断点恢复会校验实验、数据、Tokenizer、模型、优化器及调度的一致性。Benchmark checkpoint 不能用于正式实验。

`metrics.jsonl` 记录训练与验证指标，`config.json` 记录实际配置和命令；checkpoint 含模型、Adam 状态、scheduler、GradScaler、RNG、token 计数、数据位置和指纹。checkpoint 临时文件完成写入并 fsync 后原子替换，默认保留最近 2 个；`last_checkpoint.txt` 记录最新路径。`final/` 含模型权重、模型配置、冻结 Tokenizer 及其 vocab/settings，不含优化器。

## 测试与曲线

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
# 仅在 GPU 1 空闲时运行 GPU 测试
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m pytest -q tests/test_model.py -k cuda
.venv/bin/python scripts/plot_metrics.py outputs/baseline-compiled/metrics.jsonl --output reports/figures/formal-baseline
```

CPU 测试还通过真实 CLI 检查短物理序列、尾 batch 和断点恢复后的逐元素一致性。正式训练结果见 Baseline 与 Wide-FFN 记录，性能测量见加速报告。

BPB 使用两个 dev 集，分别汇总 NLL / (ln2 × 原文 UTF-8 bytes)，验证 JSON 中的字节数。经确认的协议是每文档加 BOS、不计 EOS，连续按 1024 个目标分块，各块输入为目标的前一 token，块间不保留 attention 状态，位置重置，每个文本 token 计分一次。分母取 Tokenizer 归一化前的原文。FP32 验证，关闭 TF32；当前未使用 test 或下游评测数据。

## 交给评测负责人的接口

```python
import torch
from model import CausalLM, ModelConfig
from training.bpb import load_tokenizer, evaluate_bpb

# 随机构建：CausalLM(ModelConfig(intermediate_size=2688))
# 训练 checkpoint：CausalLM.from_checkpoint(".../checkpoint-00002000.pt", device="cuda")
model = CausalLM.from_pretrained("outputs/baseline/final", device="cuda")
sp = load_tokenizer("outputs/baseline/final")
ids = torch.tensor([[sp.bos_id()] + sp.encode("中文语言模型")], device="cuda")
with torch.inference_mode():
    logits = model(ids).logits  # [batch, length, 24000]
    log_probs = model.token_log_probs(ids)  # [batch, length-1]
    score = model.conditional_log_probability(ids[:, :2], ids[:, 2:])
    generated = model.generate(ids, max_new_tokens=32)
print(sp.decode(generated[0].tolist()))
result = evaluate_bpb(model, sp, "data/zh-baseline-5b-data/eval/bpb/fineweb2_dev.json")
```

评分接口不自动加 BOS/EOS；传入未 padding 序列，总长度不超过 1025。前向长度不超过 1024，labels 已对齐目标、padding 为 -100。不支持 left padding 或 KV cache；基础 greedy generate 每次重算上下文。`from_checkpoint` 只应读取受信任的本地文件。

## 参考与许可

参考 HF Transformers v4.57.3，commit `47b0e478f324b54f177ea7998a0791870fdd0324` 的 Qwen3、RoPE、loss 与 CLM 示例源码；未加载任何预训练语言模型权重。改为课程的 MHA/GELU、独立训练循环与预对齐标签，不采用 Qwen3 的 GQA/SwiGLU。详见 `THIRD_PARTY_NOTICES.md`、`LICENSE-APACHE-2.0.txt` 与 `reports/reference-sources.json`。
