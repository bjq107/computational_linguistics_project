# 中文 Transformer Baseline

《计算语言学》课程项目：从零训练中文语言模型

## 目录

- `configs/`：基准模型和变体的训练配置。
- `data/`：课程提供的数据([清华云盘](https://cloud.tsinghua.edu.cn/d/4280959a8104458babd0/))，未包含在 Git 仓库中。
- `model/`：Transformer 模型定义、权重保存与加载、推理接口。
- `training/`：数据加载、训练循环、学习率调度、断点恢复与 BPB 评测。
- `scripts/`：训练启动、环境检查、结果绘图等辅助脚本。
- `outputs/`：模型权重、训练检查点及训练日志。
- `train.py`：统一训练入口。

## 基准模型配置

| 配置 | 设置 |
|---|---|
| 模型结构 | Decoder-only Transformer |
| 参数量 | 91,686,016（约 92M） |
| Transformer 层数 | 12 |
| Hidden size | 640 |
| Attention | MHA，10 个注意力头，每头 64 维 |
| FFN | 640 → 2688 → 640，GELU 激活函数，线性层无 bias |
| Norm / 位置编码 | Pre-RMSNorm、QK-Norm（eps=1e-6）、RoPE（theta=1e6） |
| Tokenizer | SentencePiece unigram，词表 24,000，byte fallback；输入与输出 embedding 不共享 |
| 序列长度 | 1024 tokens |
| 预训练语料 | 90% 中文 FineWeb2 + 10% 中文 Wikipedia（按 token 数混合） |
| 正式训练量 | 每个模型 5B tokens（50 亿） |
| 全局 batch size | 64 条序列，通常为 65,536 tokens/update |
| 优化器 | AdamW，betas=(0.9, 0.95)，eps=1e-8；矩阵参数 weight decay=0.1，Norm 参数为 0 |
| 学习率 | 默认峰值 1e-3，最低 1e-4；前 1% tokens warmup，之后 cosine 衰减 |
| 训练精度 | BF16 混合精度；不支持 BF16 的 GPU 使用 FP16 + loss scaling |
| 其他设置 | dropout=0，梯度裁剪=1.0 |

## 变体模型配置

Wide-FFN 保持层数、hidden size、Attention、Norm、RoPE、优化器和训练 token 数不变，只改变 FFN 的中间层宽度：

```text
Baseline: 640 → 2688 → 640
Wide-FFN: 640 → 3200 → 640
```

## 环境配置与运行训练

```bash
pip install -r requirements.txt
```

Baseline：

```bash
bash scripts/train_baseline.sh --gpu 0 \
  --compile-mode default \
  --micro-batch-size 16 \
  --output-dir outputs/baseline
```

Wide-FFN：

```bash
bash scripts/train_wide_ffn.sh --gpu 1 \
  --compile-mode default \
  --micro-batch-size 16 \
  --output-dir outputs/wide-ffn
```

训练默认使用全局 batch size 64，micro batch 16 时通过 4 步梯度累积完成一次更新。需要断点恢复时，指定对应运行目录下的 checkpoint：

```bash
bash scripts/train_baseline.sh --gpu 0 \
  --output-dir outputs/baseline \
  --resume outputs/baseline/checkpoint-00002000.pt
```

训练完成后，最终模型位于：

```text
outputs/baseline/final/
outputs/wide-ffn/final/
```

加载模型：

```python
from model import CausalLM

model = CausalLM.from_pretrained("outputs/baseline/final", device="cuda")
```

## 实现说明

本项目用于《计算语言学》课程作业，实现时参考了 Hugging Face Transformers v4.57.3 中的 Qwen3、RoPE、损失计算与语言模型训练示例，并按作业要求使用 MHA、GELU FFN 和独立训练循环。基准模型与 Wide-FFN 变体均从随机初始化开始训练，未加载预训练语言模型权重。
