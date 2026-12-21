# Baseline 与 Wide-FFN 训练对比

两次运行均完成随机初始化的正式 5B-token 训练，使用相同冻结 Tokenizer、训练语料及全局顺序、seed 42、global batch 64、AdamW、学习率调度、BF16、编译模式和完整 dev BPB 协议。结构差异仅为 GELU FFN intermediate size：Baseline 2688，Wide-FFN 3200。

## 课程结果表

训练指标来自两边正式 `summary.json`。test BPB 与下游评测尚未运行，保留待评测状态；Valid BPB 单独列在下一节，不填入 test 栏。

| 指标 | 基准模型 | 变体模型 | 变体模型 − 基准模型 |
|---|---:|---:|---:|
| 实际模型参数量 | 91,686,016 | 99,550,336 | +7,864,320（+8.58%） |
| 训练 token 数 | 5,000,000,000 | 5,000,000,000 | 0（0%） |
| 训练卡时（GPU active） | 7.673 h | 8.408 h | +0.735 h（+9.58%） |
| 训练吞吐 tokens/s（稳定期） | 186,274 | 172,241 | −14,032（−7.53%） |
| FineWeb2 test BPB ↓ | 待评测 | 待评测 | 待评测 |
| Wikipedia test BPB ↓ | 待评测 | 待评测 | 待评测 |
| CLUE 平均准确率 ↑ | 待评测 | 待评测 | 待评测 |
| FewCLUE 九项平均准确率 ↑ | 待评测 | 待评测 | 待评测 |
| ZhoBLiMP 总体准确率 ↑ | 待评测 | 待评测 | 待评测 |

## 训练阶段结果

| 指标 | Baseline | Wide-FFN | Wide-FFN − Baseline |
|---|---:|---:|---:|
| FFN 中间宽度 | 2,688 | 3,200 | +512（+19.05%） |
| FFN 参数量 | 41,287,680 | 49,152,000 | +7,864,320（+19.05%） |
| 最后一条 Training Loss（step 76,290） | 3.292044 | 3.259585 | −0.032459（−0.99%） |
| FineWeb2 **Valid** BPB（最终） ↓ | 1.321275 | 1.533841 | +0.212566（+16.09%） |
| Wikipedia **Valid** BPB（最终） ↓ | 1.251513 | 1.427356 | +0.175843（+14.05%） |
| Peak allocated GPU memory | 11.409 GiB | 11.817 GiB | +0.409 GiB（+3.58%） |
| GPU 活跃训练时间 | 7.673 h | 8.408 h | +0.735 h（+9.58%） |
| 完整运行 wall time | 7.681 h | 8.419 h | +0.739 h（+9.62%） |
| 稳定期吞吐 | 186,274 tokens/s | 172,241 tokens/s | −14,032 tokens/s（−7.53%） |

完整 dev BPB 每 2,000 更新步计算一次，最终各覆盖 FineWeb2 和 Wikipedia 各 64 篇文档；各次 BPB、NLL、UTF-8 原文字节数、计分 token 数和完整性标记均保存在每次运行的 `metrics.jsonl`。以上 dev 指标不是 test BPB。

## 曲线与原始对比数据

图表和数据由 [compare_training.py](../scripts/compare_training.py) 从两次正式训练的实际 JSONL 生成：

- [Training Loss 对比](training-comparison/training-loss.png)
- [FineWeb2 Valid BPB 对比](training-comparison/fineweb2-valid-bpb.png)
- [Wikipedia Valid BPB 对比](training-comparison/wikipedia-valid-bpb.png)
- [Valid BPB 按运行卡时对比](training-comparison/valid-bpb-card-hours.png)
- [逐步训练及验证数据 CSV](training-comparison/actual-series.csv)
- [汇总指标及差值 JSON](training-comparison/comparison.json)

## 初步分析与局限

Wide-FFN 最终训练 loss 略低，但最终 FineWeb2 与 Wikipedia Valid BPB 均高于 Baseline，说明本次结果没有支持“更宽 FFN 改善这两个完整 dev 集语言建模表现”的预期。变体稳定吞吐下降约 7.53%，训练卡时增加约 9.58%，与参数规模增大带来的额外成本方向一致。单个 seed 下的一次训练不足以推断普遍规律或统计显著性。

FFN 加宽同时使总参数量增加 8.58%，因此无法独立区分 FFN 宽度与模型总容量的因果作用。下游中文理解和语法能力仍需组员完成 CLUE、FewCLUE、ZhoBLiMP 等评测后判断；test BPB 也需使用指定 test 集另行评估，不能由 Valid BPB 推断或替代。
