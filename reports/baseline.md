# Baseline 实现与测试记录

后续加速实测及最新推荐配置见 [单卡加速报告](speed.md)，本报告保留初次实现与普通执行测试结果。

日期：2026-12-20；项目目录：`/data/users/baijiaqi/cl`。本阶段仅完成模型、训练框架、小规模验证与单卡测速。正式 5B 训练、Wide-FFN 训练、最终 test BPB 和下游评测均未启动。

## 课程配置与实现

| 项目 | 实现 |
|---|---|
| 模型 | 随机初始化的 Decoder-only Transformer，12 层 |
| Hidden / Attention | 640 / MHA，10 头，每头 64 维 |
| FFN | 640 → 2688 → 640，精确 GELU，无 bias |
| Norm | Pre-RMSNorm；Q/K 各有一个 64 维 RMSNorm 权重向量，各头共用；eps=1e-6 |
| RoPE | theta=1e6，rotate-half 约定，FP32 计算频率 |
| Embedding / LM head | 24000×640，各自独立 |
| Attention | PyTorch SDPA，is_causal=True；无 dropout |
| 序列 | 1024 目标位置；模型 loss 不重复移动 labels |
| 初始化 | 普通权重 N(0,.02)，Attention 输出投影及 FFN down 为 .02/√24，Norm 为 1 |
| 精度 | 训练 BF16 autocast、FP32 主参数与 Adam 状态；验证 FP32、禁用 TF32 |

| 参数分组 | 参数数 |
|---|---:|
| Token embedding | 15,360,000 |
| Attention 投影 | 19,660,800 |
| FFN | 41,287,680 |
| Normalization（含 QK-Norm） | 17,536 |
| LM head | 15,360,000 |
| 总计 | **91,686,016** |

FFN 维度可配置；3200 对应 99,550,336 参数，仅检查参数量，未训练该变体。所有本项目实验从随机初始化开始，没有下载或加载预训练语言模型权重。

## 参考源码与改动

实际阅读 Transformers **v4.57.3**，commit `47b0e478f324b54f177ea7998a0791870fdd0324` 的 `modeling_qwen3.py`、`configuration_qwen3.py`、`modeling_rope_utils.py`、`loss_utils.py` 和 CLM 示例 `run_clm.py`。源码保存在项目外 `/tmp/cl-transformers-v4.57.3`，文件哈希见 `reference-sources.json`；运行环境安装的 Transformers 版本不同，模型不依赖它运行。

借鉴 RMSNorm、QK-Norm、RoPE、Pre-Norm 残差布局与权重接口。根据课程要求将 GQA 改为标准 MHA，将 SwiGLU 改为 GELU 双线性层；本数据集已经对齐 next-token labels，因此不复用 HF 默认的内部 label shift，也不丢弃不足整批的数据。训练循环独立实现。署名与 Apache-2.0 许可见根目录 `THIRD_PARTY_NOTICES.md` 和 `LICENSE-APACHE-2.0.txt`。

## 数据版本、Tokenizer 与读取协议

课程数据包 `zh-baseline-5b-data`，版本 **5B**。`SHA256SUMS` 中的文件均已通过校验，日志见 `data-checksums.txt`；只读数据检查见 `provided-data-inspection.json`。未修改课程数据、Tokenizer 或作业 PDF。

PDF 要求各组自行训练 Tokenizer，数据包 README 则要求复现 Baseline 时使用冻结 Tokenizer。由于包内已有训练 token 流且不含对应完整原始 parquet，用户最终明确选择遵循数据包说明：使用附带 `tokenizer.model`、`tokenizer.vocab` 与 `train5b.bin`，不重新训练正式实验 Tokenizer，不重新进行 Tokenization。此前自训产物仅保存在独立目录，历史报告移至 `archive-self-tokenizer/`，不混入当前实验。

冻结 Tokenizer 为 SentencePiece unigram，24,000 词，character_coverage=.9995、byte fallback，unk/BOS/EOS/PAD=0/1/2/3，使用其原有归一化规则。两个模型必须使用相同文件与训练序列顺序。

| 文件 | SHA256 |
|---|---|
| tokenizer.model | `caa6d1a4674e5422560245ded6f33f178179fb4b47e2779529e29708969cb57c` |
| train5b.bin | `5a5354092cf504a28eee7019e98b336ef4e75664456b1e26660aac8b211e0bd7` |
| global_order5b.npy | `fc59ab5ba8b2306b63f9db4c3c6d89092edbec89d46e65630e4c6e208917a828` |

`train5b.bin` 无头、小端 uint16，10,000,000,000 bytes，共 **5,000,000,000 tokens**，其中 FineWeb2 4.5B、Wikipedia 0.5B，已包含文档 EOS。顺序文件 uint32，形状 `(4882813,)`，独立验证其与 PCG64(seed=42) 全排列完全一致。数据集通过只读 mmap 按这个文件的既有顺序取序列，不再 shuffle，也不做 token 重排。

对序列 s，第 j 个 label 为 `tokens[s*1024+j]`，input 为前一个 token。只有全局 token 位置 0 的 input 替为 BOS；超出文件的 label=-100，input 索引夹到最后一个有效 token。跨文档 attention 按数据包规定允许。最后一个物理序列有 512 个有效目标，位于置乱数组的第 1,243,360 项（0-based），因此不能假设部分序列在训练末尾。共 76,294 次完整预算更新，其中最后一个 batch 只有 61 条，实际总训练量精确为 5B。

启动时根据顶层 MANIFEST 实际计算 Tokenizer、bin、order 和预训练 manifest 的校验值；将数据指纹与已提交的读取位置保存在 checkpoint。校验过程约读取 10GB，包含在会话 wall time 中，发生在模型训练日志之前。

## 优化、训练日志与断点

全局 batch=64，学习率峰值 .001、最低 .0001，5B token 的前 1% warmup，之后 cosine；首更新学习率使用该更新结束后的累计 token 数，避免首步为零。短训和测速保持同一 5B 调度时间尺度，不能以短训结果估计收敛质量。

AdamW betas=(.9,.95)，eps=1e-8，矩阵参数 weight_decay=.1，Norm 向量为 0；单卡 fused AdamW，梯度裁剪 1。累积时每个 micro batch 的 NLL sum 除以本次完整更新的有效 token 总数，避免物理短序列造成错误权重。只有优化器成功更新后才提交数据位置、step 和 token 计数；FP16 溢出保留数据位置并降低 loss scale 重试。

记录 step、实际 token 数、有效目标数、loss、LR、裁剪前梯度范数、吞吐量、显存、GPU 型号、参数量、运行命令、开始与结束时间。JSONL 与导出 summary 保留原始测量，曲线直接读取日志绘制。

Checkpoint 含模型、Adam、scheduler、GradScaler、Python/NumPy/PyTorch/CUDA RNG、数据位置及指纹、实际配置、累计活跃时间；使用临时文件+fsync+原子替换，默认保留最近 2 份。恢复时拒绝模型、Tokenizer、训练数据、优化器、总预算、seed 或实验类型变化。最终导出单独模型配置、权重与冻结 Tokenizer/vocab/settings；下游接口见根目录 README。

## BPB 协议

仅使用 `fineweb2_dev.json` 和 `wikipedia_dev.json`，每个来源 64 篇。分母是 Tokenizer 归一化前的原始 `len(text.encode('utf-8'))`，逐条验证 JSON 的 utf8_bytes；汇总 NLL / (ln2 × bytes)，不对各篇 BPB 简单平均。

数据包未完整规定特殊 token 和长文窗口，已由用户确认采用：每篇文档以 BOS 开始，BOS 自身不计分，不加/计 EOS；按 1024 个目标分为连续、不重叠的块，每个目标的输入是其前一 token，首目标的输入才是 BOS；块间不保留 attention 状态，position IDs 重置，每个文本 token 恰好计分一次。日志记录协议标识 `document_bos_no_eos_nonoverlap_v1`。FP32 验证，关闭 TF32。

完整 dev 的固定统计：FineWeb2 207,189 原文字节、49,948 个计分 tokens；Wikipedia 290,983 字节、74,546 tokens。未读取 test 进行训练、调参或模型选择。

## 环境与执行范围

Python 3.12.16、torch 2.14.1+cu126、NumPy 2.5.4、SentencePiece .2.1、protobuf 6.33.2，环境完整快照见 `environment.json`。使用项目 `.venv` 复用已有 CUDA PyTorch，仅安装项目缺失依赖。

服务器 8×RTX 4090（24GB），驱动 560.28.03，CUDA 12.6；支持 BF16/FP16。112 CPU 核心，系统内存约 313GiB，初检可用约 221GiB，CPU 大部分空闲，项目将 OMP/MKL/PyTorch 线程限制为 4，无额外数据加载 worker。初检 GPU 0、4 有其他任务，所有当前 GPU 测试仅使用空闲的物理 GPU 1，每次启动前检查其计算进程，未终止其他进程。测试前磁盘约有 164GiB 可用；使用单卡，未启用分布式或 torch.compile。

## 实际正确性测试

CPU 回归测试：**13 passed，2 CUDA cases skipped**，含真实 CLI 子进程连续训练与断点训练比较；日志 `tests-current-cpu.txt`。覆盖参数量、初始化、因果约束、RoPE/QK-Norm、对齐标签 loss、有限梯度、有效 token 加权累积、模型保存加载、条件概率与生成、BPB 分母/分块/尾 padding、置乱读取/部分序列、精确预算/尾 batch、scheduler/RNG 恢复、manifest 绑定和错误 Tokenizer 拒绝。

合成 CLI 测试使用 129 条序列，将物理短序列安排在首批，最后一个 batch 只有一条；连续 3 次更新与 1+恢复至 3 的模型和 Adam 状态逐元素相等，数据位置与实际 token 计数一致，并验证 checkpoint 保留策略。

GPU BF16、FP16 前反向测试：**2 passed**，见 `tests-current-gpu.txt`。编译训练的 GPU 数值核验见加速报告；不能将 CPU 的逐元素一致性结论推广到默认 GPU 后端。

## 单卡性能实测（首轮普通执行）

同一物理 RTX 4090 上分别从随机初始化运行 micro batch 8 与 16；全局 batch 均为 64、序列长 1024、BF16、fused AdamW、SDPA。每个配置均完整执行 **120 个优化器更新**，前 20 个更新用于设备预热，仅统计 step21–120 的 **100 个完整更新、6,553,600 tokens**，总训练 token 数为每次 7,864,320。计时包括 mmap/CPU 组 batch、传输、forward/backward、梯度累积、clip 和 optimizer step，更新前后同步 CUDA，排除该更新后的日志、验证和保存。

这里的 20 步设备预热与学习率的前 50M tokens warmup 含义不同；测速仍处于课程学习率 warmup 区间，没有缩短学习率调度。

| Micro batch | 梯度累积 | Global batch | 稳定 tokens/s | 峰值 allocated GiB | 峰值 reserved GiB | 5B 纯训练小时 / 单卡卡时 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 64 | 110,867 | 7.98 | 8.43 | 12.53 |
| 16 | 4 | 64 | 100,344 | 14.40 | 14.91 | 13.84 |

建议并已将正式配置设为 **micro batch 8、梯度累积 8**：本次测量吞吐量较高且显存占用更低。两个配置都成功运行，无 OOM；未测试更大的 micro batch。这里只是同一设备上的一次短测比较，长期运行和其他负载可能改变吞吐量。

外推公式为 `5,000,000,000 / measured_tokens_per_second / 3600`，单卡 GPU 小时与此相同。它是稳定训练吞吐量外推，未完成 5B 训练；不包含启动、数据校验、验证、checkpoint、故障和中断。

- Micro 8：训练循环及保存等活跃时间 75.75s，单卡活跃时间 0.021042 GPUh；本次 `run()` 会话 wall time 104.10s（含数据校验、初始化和导出，不含 CLI 导入）。
- Micro 16：训练循环及保存等活跃时间 83.00s，单卡活跃时间 0.023054 GPUh；本次 `run()` 会话 wall time 110.71s（含数据校验、初始化和导出，不含 CLI 导入）。

`active_seconds` 从模型/断点初始化结束开始，含训练、验证、日志及保存，不含两次会话之间的停机时间；checkpoint 内的该值在序列化前采样，因此多会话累计会略少计中断前最后一次 checkpoint 自身的保存耗时。单次测速 summary 的最终 active time 包含保存和导出。跨会话的真实审计时间应结合各 session 时间戳与 wall time；不能直接把首末时间戳相减作为纯训练耗时。

显存为 PyTorch 峰值 allocated/reserved，不是整卡 `nvidia-smi` 的驱动占用。原始计时数组完整保存在 `benchmark-mb8-summary.json` 和 `benchmark-mb16-summary.json`，训练事件保存在对应 metrics JSONL 和终端 log。

单个实际 checkpoint 为 **1,100,401,763 bytes（1.025GiB）**，final 含冻结 Tokenizer 等为 **367,736,943 bytes（0.342GiB）**。保留 2 份 checkpoint，加原子保存时的第 3 份临时文件与已有 final，增量峰值约 **3.42GiB**；建议每个正式模型输出目录至少预留 5GiB，若额外归档关键 checkpoint 需逐份增加约 1.02GiB。课程解压数据约 9.5GiB，原压缩包约 7.0GiB，已有文件无需重复准备。

## 正式训练与交付

推荐命令（**尚未执行，等待用户确认 GPU 与测试结果**）：

```bash
bash scripts/train_baseline.sh --gpu 1 --output-dir outputs/baseline
```

该命令使用最终 `configs/baseline.yaml`，从随机初始化开始、保持 5B tokens，完整 dev 验证和 checkpoint 默认每 2000 步，最近 2 份。启动时若 GPU 1 有其他计算进程会拒绝占用；若正式训练时环境发生变化，应重新选空闲 GPU。Benchmark checkpoint 不能作为正式训练起点。

恢复正式训练：

```bash
bash scripts/train_baseline.sh --gpu 1 --output-dir outputs/baseline   --resume outputs/baseline/checkpoint-00002000.pt
```

模型加载、条件概率、基础生成及 BPB 复用接口见根目录 README。最终 test 与下游评测由另一位组员负责；当前没有完整训练收敛结论，默认 GPU 后端也不保证跨运行的位级确定性。不存在原始 parquet 缺失导致的当前冻结方案阻塞项。环境、实际运行配置、数据指纹和原始日志均已保存，正式训练仍需用户确认后启动。
