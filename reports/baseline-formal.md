# 正式 Baseline 训练记录

本次正式 5B Baseline 已于 2026-12-20T21:08:45.757220+08:00 启动。下列为启动核验快照；实时状态以进程与输出日志为准，并不表示训练已完成。

- 后台独立会话 PID：`3063821`，退出对话后继续运行。
- 物理 GPU 2：RTX 4090，UUID `GPU-5fc3a6d0-b259-6dc9-eac7-e8f0f0e41aab`。
- 随机初始化，seed 42，没有加载其他预训练权重。
- `torch.compile` default、micro batch 16、梯度累积 4、global batch 64、BF16。
- 预算与学习率调度均为 5,000,000,000 tokens，无 max_steps 限制。
- 冻结课程 Tokenizer、原始 train5b.bin、global_order5b.npy 固定顺序；启动数据指纹已通过。
- 每 2,000 步运行两个完整 dev 集的 FP32 BPB 验证并保存 checkpoint，保留最近两个；训练结束导出 final。未运行 test 或下游评测。

实际启动命令：

```bash
bash scripts/train_baseline.sh --gpu 2 --compile-mode default \
  --micro-batch-size 16 --precision bf16 --output-dir outputs/baseline-compiled
```

通过 subprocess 的独立 session 启动，stdin 为 DEVNULL，stdout/stderr 写入 [控制台日志](baseline-formal.log)。[启动清单](baseline-formal-launch.json) 记录 PID、完整命令、时间和输出路径。

## 完成结果

- 完成全部 **5,000,000,000 tokens**，共 76,294 个更新步；进程正常退出，最终 checkpoint 与 `final/` 导出均已生成。
- GPU 活跃训练时间 7.67 小时；从程序启动到最终保存约 7.68 小时。稳定测量吞吐 100 步平均 186,274 tokens/s。
- 最终完整 dev BPB（FP32、TF32 关闭）：FineWeb2 **1.321275**；Wikipedia **1.251513**。两项均覆盖完整 64 篇文档。
- 训练期间完成 39 次 checkpoint 保存事件及 39 次完整验证事件；最终 checkpoint 为 `outputs/baseline-compiled/checkpoint-00076294.pt`。

训练指标和最终汇总见 [metrics.jsonl](../outputs/baseline-compiled/metrics.jsonl) 与 [summary.json](../outputs/baseline-compiled/summary.json)。导出模型文件在 [final/](../outputs/baseline-compiled/final/)，包含权重、配置和冻结 Tokenizer。

## 启动核验（历史快照）

截至 2026-12-20T21:10:38.438597+08:00，完成第 220 步，累计 14,417,920 tokens，loss 6.960343，该步吞吐 185,470 tokens/s。已记录的 loss 和梯度范数均有限，token 数、数据游标与 global batch 一致。首步 loss 为 10.198418。首步编译缓存载入及初始化计入该步时间，不用于稳定吞吐估计。

同卡短测外推 5B 纯训练约 7.48 小时，总时长还包含验证、保存、初始化及可能的资源竞争，完成时间不作保证。首次验证和 checkpoint 尚需到第 2,000 步。

实时日志及配置：

```bash
tail -f outputs/baseline-compiled/metrics.jsonl
cat outputs/baseline-compiled/config.json
ps -p 3063821 -o pid,etime,args
```

如训练中断，先确认旧进程已退出并选择空闲 GPU，再查看 `outputs/baseline-compiled/last_checkpoint.txt`，使用记录的实际 checkpoint 路径恢复，保持编译、micro batch、BF16 参数一致：

```bash
bash scripts/train_baseline.sh --gpu 2 --compile-mode default \
  --micro-batch-size 16 --precision bf16 --output-dir outputs/baseline-compiled \
  --resume outputs/baseline-compiled/checkpoint-00002000.pt
```

上面的断点路径仅为首次保存时的示例，实际应采用最新保留断点。正式输出位于 `outputs/baseline-compiled/`，最终模型将保存到该目录的 `final/`。
