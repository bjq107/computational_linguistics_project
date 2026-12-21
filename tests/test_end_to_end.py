"""Synthetic fixture only: exercises the actual CLI/trainer, not course pretraining."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml

from training.config import load_config


def test_actual_trainer_resume_equals_uninterrupted_including_partial_final_batch(tmp_path):
    root = tmp_path / "fixture"
    (root / "pretrain").mkdir(parents=True)
    # Two complete 64-sequence updates, then one sequence with 512 valid targets.
    token_count = 2 * 64 * 1024 + 512
    (np.arange(token_count) % 64).astype("<u2").tofile(root / "pretrain/train5b.bin")
    # Put the short sequence in the first update to test valid-token weighting too.
    order = np.roll(np.arange(129, dtype="uint32"), 1)
    np.save(root / "pretrain/global_order5b.npy", order)
    tokenizer = root / "fixture.model"
    tokenizer.write_bytes(b"synthetic test identity marker; not a real tokenizer")
    (root / "pretrain/manifest.json").write_text(json.dumps({
        "context_length": 1024, "token_file_bytes": token_count * 2,
        "training_tokens": token_count, "sequence_count": 129,
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()}))
    config = load_config("configs/baseline.yaml")
    config["run_kind"] = "benchmark"
    config["model"].update(vocab_size=64, hidden_size=16, intermediate_size=24,
                            num_hidden_layers=1, num_attention_heads=2, head_dim=8)
    config["data"].update(root=str(root), tokenizer_model=str(tokenizer))
    config["training"].update(train_tokens=token_count, micro_batch_size=16,
                               precision="fp32", cpu_threads=2, log_every=1)
    config["validation"]["enabled"] = False
    config["checkpoint"].update(every_steps=1, keep=2)
    config_path = tmp_path / "fixture.yaml"
    config_path.write_text(yaml.safe_dump(config))
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

    def execute(output, *extra):
        result = subprocess.run([sys.executable, "train.py", "--device", "cpu", "--config", str(config_path),
                                 "--output-dir", str(output), *extra],
                                env=environment, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + "\n" + result.stderr

    reference, interrupted = tmp_path / "reference", tmp_path / "interrupted"
    execute(reference)
    execute(interrupted, "--max-steps", "1")
    resume = interrupted / "checkpoint-00000001.pt"
    execute(interrupted, "--resume", str(resume))
    left = torch.load(reference / "checkpoint-00000003.pt", map_location="cpu", weights_only=False)
    right = torch.load(interrupted / "checkpoint-00000003.pt", map_location="cpu", weights_only=False)
    assert left["consumed_tokens"] == right["consumed_tokens"] == token_count
    assert left["dataset"] == right["dataset"]
    assert left["dataset"]["position"] == 129
    assert left["scheduler"] == right["scheduler"]
    for name in left["model"]:
        torch.testing.assert_close(left["model"][name], right["model"][name], rtol=0, atol=0)
    for index in left["optimizer"]["state"]:
        for name in left["optimizer"]["state"][index]:
            a, b = left["optimizer"]["state"][index][name], right["optimizer"]["state"][index][name]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(list(interrupted.glob("checkpoint-*.pt"))) == 2
    assert (interrupted / "final/config.json").exists()
    summary = json.loads((interrupted / "summary.json").read_text())
    assert summary["complete_token_budget"] and summary["global_step"] == 3
