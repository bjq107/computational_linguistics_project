# 临时自训 Tokenizer 方案的历史记录

这些记录来自用户最终决定之前的临时方案，不属于当前冻结 Tokenizer 的基准实验。此前的缺少原始语料检查失败不再是当前方案的阻塞项。

正式实验入口为 `configs/baseline.yaml`，使用课程原始 `tokenizer.model`、`tokenizer.vocab`、`train5b.bin` 和 `global_order5b.npy`。请以 `../baseline-formal.md`、`../wide-ffn-formal.md` 和 `../training-comparison.md` 的正式结果为准。
