# Wide-FFN 正式训练

## 配置与资源

Wide-FFN 从随机初始化开始，seed 42，目标 5,000,000,000 个有效训练 tokens。除 FFN intermediate size 由 2688 改为 3200 外，其余结构和训练协议沿用 Baseline。参数量为 99,550,336。训练使用 RTX 4090 GPU 6（UUID `GPU-82198a0c-ae57-80c1-12f8-1709b6aba410`）、BF16、torch.compile default、micro batch 16、梯度累积 4、global batch 64。

训练每 2,000 步运行 FineWeb2/Wikipedia 完整 dev BPB 并保存 checkpoint，保留最近两个。测试集及下游任务没有运行。

## 启动与状态

实际启动命令：

```bash
bash scripts/train_wide_ffn.sh --gpu 6
```

正式训练通过 tmux 会话 `wide_ffn_formal` 运行，以支持 SSH 或 Codex 客户端断连。启动 manifest 和实际 PID、会话、时间见 [wide-ffn-formal-launch.json](wide-ffn-formal-launch.json)；终端日志见 [wide-ffn-formal.log](wide-ffn-formal.log)。配置、指标、checkpoint 和最终模型在 `outputs/wide-ffn-compiled/`。

2026-12-21 13:47 曾在空闲 GPU 4 启动约 110 步；另一用户随后启动 VLLM 使用该卡。该次短暂启动已停止，未产生 checkpoint，也不计入正式 token 预算；配置和日志保存在 `outputs/wide-ffn-compiled-gpu4-interrupted/` 与 `reports/wide-ffn-formal-gpu4-interrupted.log`。正式完整训练于 2026-12-21 13:49 在空闲 GPU 6 从随机初始化启动，并于 **2026-12-21 22:13:59（Asia/Shanghai）** 正常完成。

完整运行消耗 **5,000,000,000 tokens**，76,294 个更新步；训练活跃时间 8.41 小时，完整 wall time 8.42 小时，100 步稳定吞吐 172,241 tokens/s，峰值 allocated 显存 11.82 GiB。共保存 39 个 checkpoint 事件，完成 39 次完整 dev 验证。最终 FineWeb2 Valid BPB **1.533841**，Wikipedia Valid BPB **1.427356**。

完整指标及每次验证记录位于 `outputs/wide-ffn-compiled/metrics.jsonl`；最终汇总位于 `summary.json`；最终权重、模型配置和冻结 Tokenizer 在 `final/`。训练运行信息和 tmux session 见 [启动清单](wide-ffn-formal-launch.json)。



查询状态：

```bash
tmux attach -t wide_ffn_formal
tail -f outputs/wide-ffn-compiled/metrics.jsonl
```

完整训练结束后生成两模型比较图表和实际曲线数据：

```bash
.venv/bin/python scripts/compare_training.py
```

## 最终结果

- 模型参数：99,550,336；训练 token：5,000,000,000；更新步：76,294。
- GPU 活跃训练：8.41 小时；完整 wall time：8.42 小时；稳定吞吐：172241 tokens/s。
- Peak allocated memory：11.82 GiB；peak reserved memory：13.05 GiB。
- Final Training Loss：3.259585（step 76,290 最近一条训练日志）。
- FineWeb2 Valid BPB：1.533841；Wikipedia Valid BPB：1.427356（最终完整 64-doc dev）。
- 训练完成：2026-12-21T22:13:59.038648+08:00。checkpoint 保存事件 39 次，完整验证事件 39 次。
- 实际训练指标/验证全记录：`outputs/wide-ffn-compiled/metrics.jsonl`；最终汇总：`outputs/wide-ffn-compiled/summary.json`；模型导出：`outputs/wide-ffn-compiled/final/`。

未运行 Test BPB 或下游评测。
