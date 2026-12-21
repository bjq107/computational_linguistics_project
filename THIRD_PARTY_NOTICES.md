# External references and attribution

`model/transformer.py` adapts the RMSNorm computation, `rotate_half`, rotary
position embeddings, head-dimension Q/K normalization and pre-norm residual
layout from Hugging Face Transformers **v4.57.3**, Git commit
`47b0e478f324b54f177ea7998a0791870fdd0324`:

- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py
- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/configuration_qwen3.py
- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py
- https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py
- https://github.com/huggingface/transformers/blob/v4.57.3/examples/pytorch/language-modeling/run_clm.py

Copyright 2024–2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
Licensed under the Apache License, Version 2.0; the license text is included in
`LICENSE-APACHE-2.0.txt`. The reference files were read in an external temporary
directory, `/tmp/cl-transformers-v4.57.3`; no third-party repository is vendored.

Changes: independently implemented course-sized MHA, 10 Q/K/V heads of 64
dimensions, a two-projection GELU FFN, no gating/bias/dropout, untied embeddings,
course-specific residual-output initialization, plain PyTorch SDPA, explicit
pre-aligned labels, lightweight local persistence and greedy generation.
No Qwen model weights were downloaded or loaded. RMSNorm output is cast back to
input dtype after its FP32 computation; RoPE cos/sin are cast to Q/K dtype before
SDPA. GQA, SwiGLU, dynamic RoPE scaling, KV cache, HF inheritance and distributed
training are omitted. Training/accumulation and checkpoint code are independent
implementations; the HF loss reference helped identify the label-shifting
difference with this course's prepared sequence convention.
The CLM example was read for random initialization, configuration, grouping,
resume and persistence. Its `labels=input_ids` with internal shifting and its
remainder-dropping grouping are not used: the course requires pre-aligned targets
and retaining every valid training token.

Tokenizer tools use the public API of **SentencePiece 0.2.1**:
https://github.com/google/sentencepiece/tree/v0.2.1. The tokenizer is trained
locally from the course's dedicated corpus, not loaded from a pretrained LM.
