import math

import pytest
import torch
from torch.nn import functional as F

from model import CausalLM, ModelConfig
from model.transformer import RMSNorm, RotaryEmbedding, rotate_half


def tiny():
    return CausalLM(ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=80,
                               num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                               max_position_embeddings=16))


def test_course_parameter_counts_and_initialization():
    torch.manual_seed(42)
    model = CausalLM(ModelConfig())
    assert model.parameter_counts() == {
        "token_embedding": 15360000, "attention": 19660800,
        "ffn": 41287680, "normalization": 17536,
        "lm_head": 15360000, "total": 91686016}
    assert model.embed_tokens.weight.data_ptr() != model.lm_head.weight.data_ptr()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            assert module.bias is None
            expected = 0.02 / math.sqrt(24) if name.endswith(("o_proj", "down_proj")) else 0.02
            assert module.weight.std().item() == pytest.approx(expected, rel=0.01)
        elif isinstance(module, RMSNorm):
            assert torch.equal(module.weight, torch.ones_like(module.weight))
    assert model.layers[0].self_attn.q_norm.weight.shape == (64,)
    assert model.layers[0].mlp.up_proj.weight.shape == (2688, 640)
    wide = ModelConfig(intermediate_size=3200)
    with torch.device("meta"):
        variant = CausalLM(wide, initialize=False)
    assert variant.parameter_counts()["total"] == 99550336


def test_shape_causality_and_pre_aligned_labels():
    torch.manual_seed(7)
    model = tiny().eval()
    ids = torch.randint(0, 64, (2, 12))
    labels = torch.randint(0, 64, ids.shape)
    labels[-1, -3:] = -100
    output = model(ids, labels)
    assert output.logits.shape == (2, 12, 64)
    assert torch.equal(output.loss, F.cross_entropy(output.logits.flatten(0, 1), labels.flatten()))
    alternate = ids.clone()
    alternate[:, 7:] = (alternate[:, 7:] + 13) % 64
    torch.testing.assert_close(model(ids).logits[:, :7], model(alternate).logits[:, :7], rtol=0, atol=0)
    output.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError):
        model(torch.zeros((1, 17), dtype=torch.long))


def test_norm_rope_against_direct_reference():
    torch.manual_seed(3)
    norm = RMSNorm(8)
    x = torch.randn(2, 5, 8)
    expected = x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(norm(x), expected)
    pos = torch.tensor([[0, 1, 1000]])
    cos, sin = RotaryEmbedding(ModelConfig(head_dim=8, hidden_size=32, num_attention_heads=4))(pos, torch.float32)
    angles = pos.double()[..., None] / (1e6 ** (torch.arange(0, 8, 2).double() / 8))
    expected_cos = torch.cat((angles.cos(), angles.cos()), -1).unsqueeze(1).float()
    torch.testing.assert_close(cos, expected_cos, rtol=1e-5, atol=1e-5)
    q = torch.randn(1, 4, 3, 8)
    rotated = q * cos + rotate_half(q) * sin
    torch.testing.assert_close(rotated.square().sum(-1), q.square().sum(-1))
    torch.testing.assert_close(rotated[:, :, 0], q[:, :, 0])


def test_accumulation_weights_valid_tokens_including_short_samples():
    import copy
    torch.manual_seed(42)
    full = tiny()
    accumulated = copy.deepcopy(full)
    x, y = torch.randint(0, 64, (5, 8)), torch.randint(0, 64, (5, 8))
    y[-1, 3:] = -100
    count = y.ne(-100).sum()
    (full(x, y, loss_reduction="sum").loss / count).backward()
    for start in range(0, 5, 2):
        (accumulated(x[start:start+2], y[start:start+2], loss_reduction="sum").loss / count).backward()
    for a, b in zip(full.parameters(), accumulated.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)


def test_save_load_log_probability_and_greedy_generation(tmp_path):
    model = tiny().eval()
    x = torch.tensor([[1, 10, 11, 12]])
    expected = model(x).logits
    model.save_pretrained(tmp_path)
    loaded = CausalLM.from_pretrained(tmp_path)
    torch.testing.assert_close(expected, loaded(x).logits, rtol=0, atol=0)
    lp = loaded.token_log_probs(x)
    direct = F.log_softmax(loaded(x[:, :-1]).logits, -1).gather(-1, x[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(lp, direct)
    torch.testing.assert_close(loaded.conditional_log_probability(x[:, :2], x[:, 2:]), lp[:, 1:].sum(-1))
    generated = loaded.generate(x, max_new_tokens=2)
    assert generated.shape[1] in (5, 6)
    assert torch.equal(generated[:, :4], x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No selected CUDA device")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_mixed_precision(dtype):
    model = tiny().cuda()
    ids = torch.randint(0, 64, (2, 12), device="cuda")
    with torch.autocast("cuda", dtype=dtype):
        output = model(ids, ids)
    output.loss.backward()
    assert output.logits.dtype == dtype
    assert torch.isfinite(output.loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
