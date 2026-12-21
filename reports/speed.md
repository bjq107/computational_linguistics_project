# 单卡训练加速测试

2026-12-20，在保持课程 Baseline、冻结 Tokenizer、数据序列顺序、BF16、全局 batch 64、有效 token 加权 loss、优化器和 5B 学习率调度的条件下，比较普通执行与 `torch.compile`。

本报告记录加速短测；短测完成后，用户已确认推荐配置，正式 5B Baseline 于 2026-12-20 21:08（Asia/Shanghai）启动，见 [正式训练记录](baseline-formal.md)。

## 实现

`training/trainer.py` 增加 `make_training_loss`：只编译返回 NLL sum 的训练函数，使用 `torch.compile(..., fullgraph=True, dynamic=False)`。原始模型对象仍负责 optimizer、checkpoint、导出和 FP32 BPB 验证，不会在权重 key 中引入 `_orig_mod` 前缀，也不编译验证分支。尾部不足 micro batch 的小批次走原始计算，避免仅为最后几个样本编译新图；标签的 -100 掩码和完整 token 计数保持不变。

编译模式通过配置 `training.compile_mode` 或 CLI `--compile-mode` 指定。默认 `none` 兼容此前的运行；`default` 启用本次测试的编译配置。编译模式作为恢复配置的一部分，恢复时必须保持一致；此前缺少该字段的 checkpoint 视为 `none`。

编译器可以融合训练图中的逐元素运算、类型转换和交叉熵计算。未手写 Triton/CUDA loss，没有改变 GELU 为近似算法，也没有开启 TF32 或改变模型参数量。训练参数、Tokenizer 及 bin 的版本指纹都保存在各运行输出中。

`scripts/profile_training.py` 提供原始完整更新算子分析的复现入口。本次已记录算子表（2 次预热后 profile 1 次），见 `speed-profile.txt`；其中存在 Flash Attention 前反向调用，已确认 Attention 无需另行替换为 Flash Attention 库。Profiler 有额外开销，其表格只用于定位算子，不用于吞吐量外推。

## 比较口径

第一轮 `outputs/benchmark-compile-mb8` 在 GPU 1 执行，但途中新出现其他 `/usr/bin/ollama` 进程。这一轮保留原始日志，不纳入最终速度比较。没有终止该进程，后续测试转到空闲的 GPU 2。

最终比较在同一物理 **RTX 4090 GPU 2**（UUID `GPU-5fc3a6d0-b259-6dc9-eac7-e8f0f0e41aab`）上串行进行，编译线程限制为 4，使用相同软件环境、seed42 和实际课程前 7,864,320 tokens。每个配置均为 20 次完整优化器更新预热 + 100 次完整优化器更新计时，共测量 6,553,600 tokens。计时包含数据准备/传输、前反向、梯度累积、clip 与 AdamW，更新前后同步 CUDA；不包含日志、校验、编译预热和最终 checkpoint。详细口径同 `baseline.md`。

`speed-gpu2-monitor.jsonl` 每 5 秒保存 GPU 的进程、利用率、时钟、功耗、温度与显存，用于检查同卡竞争；采样只能排除已观察到的竞争，不能证明两次采样间没有瞬时任务。

## 实测结果

| 执行方式 | Micro batch | 梯度累积 | 稳定 tokens/s | 峰值 allocated GiB | 峰值 reserved GiB | 5B 纯训练小时 |
|---|---:|---:|---:|---:|---:|---:|
| none | 8 | 8 | 109,525 | 7.61 | 7.70 | 12.68 |
| default | 8 | 8 | 177,016 | 4.37 | 4.47 | 7.85 |
| default | 16 | 4 | 185,717 | 7.16 | 7.66 | 7.48 |
| default | 32 | 2 | 188,936 | 12.72 | 13.18 | 7.35 |

建议开启 `--compile-mode default`，micro batch **16**，梯度累积 **4**。相比同卡复测的普通执行，吞吐量为 **1.70 倍（+69.6%）**，纯训练耗时估计减少 **41.0%**；5B 纯训练从 **12.68h** 降到 **7.48h**。这些为正式训练启动前的短测外推；总耗时还需加数据校验、编译、验证、保存及中断时间。

Micro batch 32 的实测速度最高，但只比推荐的 16 快 1.73%，峰值分配显存从 7.16GiB 增至 12.72GiB；推荐值选择了距离最快结果不超过 3% 的配置中显存较低者。单轮短测不足以断言这点速度差能长期保持。

显存为 PyTorch 的进程峰值分配/保留值，不代表整卡驱动占用。较大 micro batch 是否更快以实测为准；没有测试 micro batch 64。

| 配置 | 首个更新耗时（含编译/缓存载入与初始化） | 会话 wall time | 训练循环及保存活跃时间 |
|---|---:|---:|---:|
| none / mb8 | 1.31s | 103.43s | 76.60s |
| default / mb8 | 4.48s | 80.02s | 53.11s |
| default / mb16 | 32.65s | 105.42s | 77.66s |
| default / mb32 | 32.25s | 105.25s | 78.00s |

同形状编译缓存可复用，micro batch 8 的首轮冷编译所在的第一个更新耗时约 41.24s（这轮 GPU 1 有竞争，性能比较已排除）；GPU 2 的复测可能复用该缓存，不能将其首次更新时间当作冷编译成本。编译成本对短测试的影响明显，对数小时训练可被摊薄。没有因开启编译而将前 20 次更新从真实训练 token 计数中移除。

原始 `speed-*-summary.json` 保存全部 100 个计时样本，`speed-*-metrics.jsonl` 保存训练记录，`speed-*-config.json` 保存实际配置与命令；对应 `.log` 保存终端输出。`speed-comparison.json` 提供汇总。

## 正确性核验

CPU 原有 13 项回归测试通过，2 项 GPU 测试在 CPU 运行中跳过，见 `tests-speed-cpu.txt`。

`scripts/check_compiled_training.py` 对实际课程前 8 条序列的完整 Baseline 比较 eager 与编译执行，在最后一条屏蔽 512 个目标，验证 loss、全部参数的有限梯度、整体梯度误差与相同 LR 下的一次 AdamW 更新；再在小模型 FP32 下对 loss 和每个参数的梯度进行严格近似比较。测试边界预先写在脚本中，原始数值见 `compiled-correctness.json`：

- BF16 平均 loss 绝对差：`3.6239624e-05`（界限 .005）。
- 全部 BF16 梯度的相对 L2 差：`0.00332384514`（界限 .03）。
- 一次 AdamW 更新后最大绝对权重差：`2.60723755e-06`（界限 5e-6）。
- FP32 小模型 loss 及全部参数梯度通过 `torch.testing.assert_close`；有限精度融合不保证 BF16 与 eager 位级一致。

GPU 2 监控共保存 123 次采样，没有观察到其他 GPU 计算进程；记录摘要见 `speed-monitor-summary.json`。

## 运行方式

用户已确认并启动正式训练，实际命令另加 `--precision bf16`。下列为本次配置入口，请勿重复启动：

```bash
bash scripts/train_baseline.sh --gpu 2 --compile-mode default \
  --micro-batch-size 16 --output-dir outputs/baseline-compiled
```

恢复时使用相同的 `--compile-mode` 和 micro batch，并传入对应 checkpoint；`none` 与编译实验在恢复时不会混用。启动前会检查所选 GPU 是否空闲，GPU 2 是测试时使用的设备，正式运行时应重新检查。

```bash
.venv/bin/python scripts/check_compiled_training.py --gpu 2
bash scripts/train_baseline.sh --gpu 2 --run-kind benchmark --max-steps 120 \
  --compile-mode default --micro-batch-size 8 \
  --output-dir outputs/benchmark-compiled-new --no-validation
```

`configs/baseline.yaml` 默认保留 `compile_mode: none`，加速通过明确参数启用。未安装额外 Flash Attention/Liger 等库、未开展多卡训练，也未使用 test 数据。本报告验证了短时吞吐量与编译数值正确性，不等价于长程收敛或下游质量评测。
