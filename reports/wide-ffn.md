# Wide-FFN 变体设计与启动前验证

## 研究问题与假设

本实验仅将 GELU FFN 中间层从 2688 加宽至 3200，研究增加非线性变换容量对固定 5B token 训练下语言建模表现和计算成本的影响。研究假设是更宽的 FFN 可能降低训练 loss 和 dev BPB，同时增加参数、显存与计算量；这些是待验证假设，不预设变体优于 Baseline。

## 结构与参数量

保持 hidden size 640、12 层、10 头 MHA、Pre-RMSNorm、QK-Norm、RoPE theta=1e6、无 bias GELU FFN、独立 embedding/LM head 等设置不变。FFN expansion ratio 从 4.2 增至 5.0。

实际模型代码统计如下：

| 模块 | Baseline | Wide-FFN | 变化 |
|---|---:|---:|---:|
| Token Embedding | 15,360,000 | 15,360,000 | 0 |
| Attention | 19,660,800 | 19,660,800 | 0 |
| FFN | 41,287,680 | 49,152,000 | +7,864,320 |
| Normalization | 17,536 | 17,536 | 0 |
| LM Head | 15,360,000 | 15,360,000 | 0 |
| Total | 91,686,016 | 99,550,336 | +7,864,320 (+8.58%) |

增量与 `12 * 2 * 640 * (3200 - 2688)` 一致。实际配置为 [wide_ffn.yaml](../configs/wide_ffn.yaml)。

## 控制变量

Baseline 正式运行保存的实际配置和汇总文件已核对。Wide-FFN 使用 seed 42、相同冻结 Tokenizer、训练 bin 和固定全局顺序，5B tokens、global batch 64、micro batch 16、梯度累积 4、BF16、torch.compile default、AdamW、warmup/cosine schedule、每 2,000 步完整 dev 验证和 checkpoint。Wide-FFN 从随机初始化开始，不加载 Baseline 权重。

两次训练使用相同的数据指纹：train bin `5a5354092cf504a28eee7019e98b336ef4e75664456b1e26660aac8b211e0bd7`，global order `fc59ab5ba8b2306b63f9db4c3c6d89092edbec89d46e65630e4c6e208917a828`，Tokenizer `caa6d1a4674e5422560245ded6f33f178179fb4b47e2779529e29708969cb57c`。实际启动日志会再次写入检查结果。

## 正确性和性能检查

- 参数量实际统计为 99,550,336，各非 FFN 模块和 Baseline 完全相同。
- RTX 4090 GPU 4 上完成 20 步预热和 100 步实测。micro batch 16、累积 4、global batch 64，吞吐 174,566 tokens/s，峰值 allocated 显存 7.65 GiB，5B 纯训练外推 7.96 小时。外推不含保存、验证、启动和中断时间。
- Baseline 的对应短测是 186,274 tokens/s、约 11.40 GiB 峰值 allocated 显存；跨时段短测仅作参考。GPU 4 后来被另一用户的 VLLM 任务占用，正式训练已迁移至空闲的同型号 RTX 4090 GPU 6。

完整正式训练及完整 dev 指标以 [wide-ffn-formal.md](wide-ffn-formal.md) 和正式输出为准；性能测量见 [加速报告](speed.md)。

## 局限

Wide-FFN 同时增加 FFN 宽度和模型总参数量，不能将宽度效应与总容量效应完全分离。当前只有 seed 42 的单次训练，微小差异不能解释为统计显著或普遍成立。下游能力、test BPB 和生成评测由组员后续完成。
