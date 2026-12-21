"""Course MHA/GELU LM. Adapted from HF Transformers Qwen3 v4.57.3.

RMSNorm, rotate_half, QK normalization, RoPE and pre-norm residual layout
follow modeling_qwen3.py (Apache-2.0, Qwen/Alibaba/Hugging Face, 2025).
See THIRD_PARTY_NOTICES.md for attribution and the actual architectural changes.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 24000
    hidden_size: int = 640
    intermediate_size: int = 2688
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    head_dim: int = 64
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    initializer_range: float = 0.02
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 3

    def __post_init__(self):
        if self.hidden_size != self.num_attention_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("MHA requires hidden_size = heads * even head_dim")
        if min(self.vocab_size, self.hidden_size, self.intermediate_size,
               self.num_hidden_layers, self.max_position_embeddings) <= 0:
            raise ValueError("Model dimensions must be positive")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Accumulate the variance and weight product in FP32, cast back for SDPA.
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(x.dtype)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.theta = config.rope_theta

    @torch.no_grad()
    def forward(self, position_ids, dtype):
        # Compute frequencies in FP32, including under mixed precision.
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            inv = self.theta ** (-torch.arange(0, self.head_dim, 2,
                                               device=position_ids.device).float() / self.head_dim)
            freq = position_ids.float().unsqueeze(-1) * inv
            angles = torch.cat((freq, freq), dim=-1).unsqueeze(1)
            return angles.cos().to(dtype), angles.sin().to(dtype)


class CausalAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.head_dim = c.num_attention_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.o_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        # One learned vector per Q/K head dimension, shared across the heads.
        self.q_norm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.k_norm = RMSNorm(c.head_dim, c.rms_norm_eps)

    def forward(self, x, cos, sin):
        batch, length, width = x.shape
        shape = (batch, length, self.heads, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.o_proj(attn.transpose(1, 2).contiguous().view(batch, length, width))


class GELUFFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x), approximate="none"))


class DecoderBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.self_attn = CausalAttention(c)
        self.post_attention_norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mlp = GELUFFN(c)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_norm(x), cos, sin)
        return x + self.mlp(self.post_attention_norm(x))


@dataclass
class LMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class CausalLM(nn.Module):
    """No internal label shift: labels[b,t] is the target for input_ids[b,t].

    Unlike default HF causal LM loss, labels are already aligned by our dataset.
    Inputs have shape (batch, length); logits have shape (batch, length, vocab).
    Right padded positions need labels=-100. No KV cache or left padding support.
    """
    def __init__(self, config: ModelConfig, initialize=True):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if initialize:
            self.initialize_weights()

    def initialize_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                std = self.config.initializer_range
                if name.endswith(("self_attn.o_proj", "mlp.down_proj")):
                    std /= math.sqrt(2 * self.config.num_hidden_layers)
                nn.init.normal_(module.weight, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, input_ids, labels=None, position_ids=None, loss_reduction="mean"):
        if input_ids.ndim != 2 or not 0 < input_ids.shape[1] <= self.config.max_position_embeddings:
            raise ValueError("input_ids must be [batch, length], 0 < length <= context length")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, cos, sin)
        logits = self.lm_head(self.norm(hidden))
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must match inputs and already be next-token aligned")
            loss = F.cross_entropy(logits.float().reshape(-1, self.config.vocab_size),
                                   labels.reshape(-1), ignore_index=-100, reduction=loss_reduction)
        return LMOutput(logits, loss)

    def parameter_counts(self):
        counts = {"token_embedding": self.embed_tokens.weight.numel(), "attention": 0,
                  "ffn": 0, "normalization": 0, "lm_head": self.lm_head.weight.numel()}
        for name, p in self.named_parameters():
            if "norm" in name:
                counts["normalization"] += p.numel()
            elif "self_attn" in name:
                counts["attention"] += p.numel()
            elif ".mlp." in name:
                counts["ffn"] += p.numel()
        counts["total"] = sum(counts.values())
        assert counts["total"] == sum(p.numel() for p in self.parameters())
        return counts

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        torch.save(self.state_dict(), directory / "model.pt")

    @classmethod
    def from_pretrained(cls, directory, device="cpu"):
        directory = Path(directory)
        model = cls(ModelConfig(**json.loads((directory / "config.json").read_text())), initialize=False)
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
        return model.to(device).eval()

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(ModelConfig(**state["config"]["model"]), initialize=False)
        model.load_state_dict(state["model"])
        return model.to(device).eval()

    @torch.inference_mode()
    def token_log_probs(self, input_ids):
        """Log P(token[t] | token[:t]) for t=1..T-1, including a supplied BOS.

        Supply an unpadded sequence; maximum T is context_length+1.
        """
        if input_ids.shape[1] < 2:
            raise ValueError("Supply at least one context and one target token")
        logits = self(input_ids[:, :-1]).logits.float()
        return F.log_softmax(logits, -1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)

    @torch.inference_mode()
    def conditional_log_probability(self, prefix_ids, continuation_ids):
        """Per-sequence summed continuation log likelihood. No added EOS/BOS."""
        if prefix_ids.shape[1] == 0 or continuation_ids.shape[1] == 0:
            raise ValueError("Both prefix and continuation must be nonempty")
        ids = torch.cat((prefix_ids, continuation_ids), dim=1)
        return self.token_log_probs(ids)[:, prefix_ids.shape[1] - 1:].sum(-1)

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens=64, eos_token_id=None):
        """Simple greedy generation; recomputes the last context, without KV cache."""
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Nonempty [batch,length] prompt required")
        eos = self.config.eos_token_id if eos_token_id is None else eos_token_id
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            ids = input_ids[:, -self.config.max_position_embeddings:]
            next_id = self(ids).logits[:, -1].argmax(-1)
            next_id = torch.where(finished, eos, next_id)
            input_ids = torch.cat((input_ids, next_id[:, None]), dim=1)
            finished |= next_id.eq(eos)
            if finished.all():
                break
        return input_ids
