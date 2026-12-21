import copy
import json
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model import CausalLM, ModelConfig
from training.bpb import document_chunks, evaluate_bpb
from training.checkpoint import atomic_save, restore_rng, rng_state, save_checkpoint
from training.dataset import OrderedTokenDataset
from training.scheduler import TokenCosineScheduler
from training.config import load_config, resume_contract
from training.trainer import make_optimizer


def fixture_data(root):
    (root / "pretrain").mkdir()
    np.arange(10, 24, dtype="<u2").tofile(root / "pretrain/train5b.bin")
    np.save(root / "pretrain/global_order5b.npy", np.array([3, 0, 2, 1], dtype="uint32"))
    (root / "pretrain/manifest.json").write_text(json.dumps({
        "context_length": 4, "token_file_bytes": 28, "training_tokens": 14, "sequence_count": 4}))
    return OrderedTokenDataset(root, context_length=4)


def test_data_boundaries_order_eof_and_restore(tmp_path):
    dataset = fixture_data(tmp_path)
    x, y = dataset[0]
    assert x.tolist() == [21, 22, 23, 23]
    assert y.tolist() == [22, 23, -100, -100]
    x, y = dataset[1]
    assert x.tolist() == [1, 10, 11, 12]
    assert y.tolist() == [10, 11, 12, 13]
    assert dataset[3][0].tolist() == [13, 14, 15, 16]
    assert dataset[3][1].tolist() == [14, 15, 16, 17]
    assert dataset.plan_update(64, 14) == ([0, 1, 2, 3], 14)
    indices, count = dataset.plan_update(64, 5)
    assert indices == [0, 1] and count == 5
    _, labels = dataset.batch(indices, 5)
    assert labels.ne(-100).sum() == 5
    dataset.position = 2
    state = dataset.state_dict()
    reloaded = OrderedTokenDataset(tmp_path, 4)
    reloaded.load_state_dict(state)
    assert reloaded.plan_update(64, 8) == ([2, 3], 8)
    assert sum(dataset.valid_tokens(i) for i in range(len(dataset))) == 14


def test_new_tokenizer_cannot_read_old_token_ids(tmp_path):
    fixture_data(tmp_path)
    tokenizer = tmp_path / "new.model"
    tokenizer.write_bytes(b"a-different-tokenizer")
    with pytest.raises(ValueError, match="Tokenizer SHA256"):
        OrderedTokenDataset(tmp_path, 4, tokenizer)


def test_cosine_token_endpoints_and_resume():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter])
    scheduler = TokenCosineScheduler(optimizer, 5_000_000_000)
    assert scheduler.lr_at(0) == 0
    assert scheduler.lr_at(50_000_000) == 1e-3
    assert scheduler.lr_at(5_000_000_000) == 1e-4
    assert 0 < scheduler.lr_at(65536) < 1e-3
    assert scheduler.lr_at(2_525_000_000) == pytest.approx(0.00055)
    scheduler.consumed_tokens = 123456
    state = scheduler.state_dict()
    restored = TokenCosineScheduler(optimizer, 5_000_000_000)
    restored.load_state_dict(state)
    assert restored.state_dict() == state


def test_checkpoint_restore_matches_uninterrupted_update(tmp_path):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    c = ModelConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
                    num_hidden_layers=1, num_attention_heads=2, head_dim=8,
                    max_position_embeddings=4)
    model = CausalLM(c)
    config = load_config("configs/baseline.yaml")["training"]
    optimizer = make_optimizer(model, config, torch.device("cpu"))
    scheduler = TokenCosineScheduler(optimizer, 5_000_000_000)
    dataset = fixture_data(tmp_path)

    def update(m, opt, sched, data, consumed):
        indices, count = data.plan_update(2, 14 - consumed)
        x, y = data.batch(indices)
        opt.zero_grad(set_to_none=True)
        loss = m(x, y).loss
        loss.backward()
        sched.set_for_update(consumed + count)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.consumed_tokens = consumed + count
        data.position += len(indices)
        return loss.detach(), consumed + count

    _, consumed = update(model, optimizer, scheduler, dataset, 0)
    state = {"global_step": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "dataset": dataset.state_dict(), "rng": rng_state()}
    path = save_checkpoint(tmp_path, state, keep=1)
    expected_rng = (random.random(), np.random.random(), torch.rand(2))
    expected_loss, total = update(model, optimizer, scheduler, dataset, consumed)
    loaded = torch.load(path, weights_only=False)
    restored = CausalLM(c)
    opt = make_optimizer(restored, config, torch.device("cpu"))
    sched = TokenCosineScheduler(opt, 5_000_000_000)
    restored.load_state_dict(loaded["model"])
    opt.load_state_dict(loaded["optimizer"])
    sched.load_state_dict(loaded["scheduler"])
    data = OrderedTokenDataset(tmp_path, 4)
    data.load_state_dict(loaded["dataset"])
    restore_rng(loaded["rng"])
    actual_rng = (random.random(), np.random.random(), torch.rand(2))
    assert expected_rng[:2] == actual_rng[:2]
    assert torch.equal(expected_rng[2], actual_rng[2])
    loss, actual_total = update(restored, opt, sched, data, consumed)
    assert actual_total == total == 14
    torch.testing.assert_close(expected_loss, loss, rtol=0, atol=0)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


class FakeTokenizer:
    def bos_id(self): return 1
    def pad_id(self): return 3
    def encode(self, text, **kwargs): return [4 + ord(t) % 4 for t in text]


class UniformLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(max_position_embeddings=2)

    def forward(self, x):
        return SimpleNamespace(logits=torch.zeros(*x.shape, 8, device=x.device) + self.weight)


def test_bpb_denominator_chunk_boundaries_and_padding(tmp_path):
    tokenizer = FakeTokenizer()
    text = "中文a"
    chunks = list(document_chunks(tokenizer, text, context_length=2))
    ids = tokenizer.encode(text)
    assert chunks == [([1, ids[0]], ids[:2]), ([ids[1]], ids[2:])]
    path = tmp_path / "dev.json"
    docs = [{"text": text, "utf8_bytes": 7}, {"text": "a", "utf8_bytes": 1}]
    path.write_text(json.dumps(docs))
    model = UniformLM().train()
    result = evaluate_bpb(model, tokenizer, path, batch_size=2)
    assert result["bpb"] == pytest.approx(4 * 3 / 8, rel=1e-6)
    assert result["scored_tokens"] == 4 and result["utf8_bytes"] == 8
    assert result["complete"] and model.training
    partial = evaluate_bpb(model, tokenizer, path, max_documents=1)
    assert partial["documents"] == 1 and not partial["complete"]
    docs[0]["utf8_bytes"] = 3
    path.write_text(json.dumps(docs))
    with pytest.raises(ValueError, match="UTF-8"):
        evaluate_bpb(model, tokenizer, path)


def test_resume_contract_rejects_run_kind_tokenizer_and_compile_changes():
    c = load_config("configs/baseline.yaml")
    changed = copy.deepcopy(c)
    changed["training"]["max_steps"] = 8
    assert resume_contract(c) == resume_contract(changed)
    changed["run_kind"] = "benchmark"
    assert resume_contract(c) != resume_contract(changed)
    changed = copy.deepcopy(c)
    changed["data"]["tokenizer_model"] = "different.model"
    assert resume_contract(c) != resume_contract(changed)
    changed = copy.deepcopy(c)
    changed["training"]["compile_mode"] = "default"
    assert resume_contract(c) != resume_contract(changed)
    legacy = copy.deepcopy(c)
    legacy["training"].pop("compile_mode")
    assert resume_contract(c) == resume_contract(legacy)


def test_package_manifest_binding_and_resume_identity(tmp_path):
    from training.dataset import sha256_file
    fixture_data(tmp_path)
    tokenizer = tmp_path / 'tokenizer.model'
    tokenizer.write_bytes(b'frozen-tokenizer')
    files = []
    for relative in ('pretrain/train5b.bin', 'pretrain/global_order5b.npy', 'pretrain/manifest.json'):
        path = tmp_path / relative
        files.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    files.append({'path': 'tokenizer/tokenizer.model', 'bytes': tokenizer.stat().st_size,
                  'sha256': sha256_file(tokenizer)})
    (tmp_path / 'MANIFEST.json').write_text(json.dumps({'files': files}))
    dataset = OrderedTokenDataset(tmp_path, 4, tokenizer)
    state = dataset.state_dict()
    assert state['identity']['tokenizer_sha256'] == sha256_file(tokenizer)
    altered_state = copy.deepcopy(state)
    altered_state['identity']['tokenizer_sha256'] = 'different'
    with pytest.raises(ValueError, match='identity'):
        dataset.load_state_dict(altered_state)
    tokenizer.write_bytes(b'new-tokenizer')
    with pytest.raises(ValueError, match='Tokenizer SHA256'):
        OrderedTokenDataset(tmp_path, 4, tokenizer)
    tokenizer.write_bytes(b'frozen-tokenizer')
    with (tmp_path / 'pretrain/train5b.bin').open('r+b') as f:
        f.write(b'\x00\x00')
    with pytest.raises(ValueError, match='checksum'):
        OrderedTokenDataset(tmp_path, 4, tokenizer)
