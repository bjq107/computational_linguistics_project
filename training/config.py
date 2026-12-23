import copy
from pathlib import Path

import yaml

from model import ModelConfig


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    config["model"] = vars(ModelConfig(**config["model"]))
    config["training"].setdefault("compile_mode", "none")
    return config


def validate_config(c):
    t = c["training"]
    if t["global_batch_size"] != 64:
        raise ValueError("Course global batch size must be 64")
    if not 0 < t["micro_batch_size"] <= 64 or 64 % t["micro_batch_size"]:
        raise ValueError("micro_batch_size must divide 64")
    if not 0 < t["train_tokens"] <= 5_000_000_000:
        raise ValueError("Token budget must be in (0, 5B]")
    if t["schedule_tokens"] != 5_000_000_000:
        raise ValueError("Preserve the course 5B schedule, including abbreviated runs")
    if t["precision"] not in ("bf16", "fp16", "fp32", "auto"):
        raise ValueError("Invalid precision")
    if t.get("compile_mode", "none") not in ("none", "default"):
        raise ValueError("Invalid compile_mode")
    if c["run_kind"] not in ("formal", "benchmark"):
        raise ValueError("Invalid run_kind")
    if c["run_kind"] == "formal":
        if t["train_tokens"] != 5_000_000_000 or t["max_steps"] is not None:
            raise ValueError("Use --run-kind benchmark for abbreviated training")
        if c["validation"]["max_documents"] is not None:
            raise ValueError("Formal validation must use all dev documents")
    if c["validation"].get("prefix", "bos") not in ("bos", "eos", "none"):
        raise ValueError("validation.prefix must be one of: bos, eos, none")
    if c["model"]["max_position_embeddings"] != 1024:
        raise ValueError("Course sequence length must be 1024")
    if c["checkpoint"]["keep"] < 1:
        raise ValueError("Retain at least one resumable checkpoint")
    if min(t["cpu_threads"], t["log_every"], c["validation"]["every_steps"],
           c["checkpoint"]["every_steps"]) < 1:
        raise ValueError("Threads and intervals must be positive")
    if t["max_steps"] is not None and t["max_steps"] < 1:
        raise ValueError("max_steps must be positive")


def resume_contract(config):
    """Only runtime limits, output location and logging frequency may change."""
    c = copy.deepcopy(config)
    c["training"].setdefault("compile_mode", "none")
    for key in ("output_dir", "command", "config_path"):
        c.pop(key, None)
    for key in ("max_steps", "log_every", "cpu_threads"):
        c["training"].pop(key, None)
    c.pop("checkpoint", None)
    c.pop("validation", None)
    c.pop("benchmark", None)
    return c
