"""Single-device pretraining with exact token-weighted accumulation and resume."""
from contextlib import nullcontext
from datetime import datetime
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from model import CausalLM, ModelConfig
from .bpb import evaluate_bpb, load_tokenizer
from .checkpoint import restore_rng, rng_state, save_checkpoint
from .config import resume_contract, validate_config
from .dataset import OrderedTokenDataset
from .scheduler import TokenCosineScheduler


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def ensure_gpu_available(selector):
    """Fail before allocation if the explicitly selected physical GPU is in use."""
    result = subprocess.run(["nvidia-smi", "-i", str(selector), "--query-compute-apps=pid",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    pids = [p.strip() for p in result.stdout.splitlines() if p.strip().isdigit()]
    if pids:
        raise RuntimeError(f"Selected GPU {selector} has compute processes {pids}; choose an idle GPU")


def make_optimizer(model, config, device):
    matrices, norms = [], []
    for p in model.parameters():
        (matrices if p.ndim >= 2 else norms).append(p)
    return torch.optim.AdamW([
        {"params": matrices, "weight_decay": config["weight_decay"]},
        {"params": norms, "weight_decay": 0.0}], lr=config["peak_lr"],
        betas=tuple(config["betas"]), eps=config["adam_eps"],
        fused=bool(config["fused_adamw"] and device.type == "cuda"))


def append_log(path, event):
    line = json.dumps({"timestamp": now(), **event}, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with Path(path).open("a") as f:
        f.write(line + "\n")


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_training_loss(model, compile_mode="none"):
    """Compile only training loss; keep the original model for state I/O and FP32 eval.

    Returning just loss lets Inductor fuse cross entropy without returning a full
    vocabulary-sized logits tensor. Labels remain aligned by OrderedTokenDataset.
    """
    def loss_sum(input_ids, labels):
        return model(input_ids, labels, loss_reduction="sum").loss

    if compile_mode == "none":
        return loss_sum
    return torch.compile(loss_sum, mode=compile_mode, fullgraph=True, dynamic=False)


def run(config, resume=None, device_name="cuda"):
    process_started = time.perf_counter()
    validate_config(config)
    t, v = config["training"], config["validation"]
    if v["enabled"] and not v["protocol_confirmed"]:
        raise ValueError("Confirm the documented BPB special-token/window protocol first")
    # Fail on missing/mismatched data BEFORE allocating any model/GPU resources.
    dataset = OrderedTokenDataset(config["data"]["root"], config["model"]["max_position_embeddings"],
                                  config["data"]["tokenizer_model"])
    tokenizer = load_tokenizer(config["data"]["tokenizer_model"]) if v["enabled"] else None
    device = torch.device(device_name)
    torch.set_num_threads(t["cpu_threads"])
    torch.set_num_interop_threads(1)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    precision = t["precision"]
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Selected GPU has no BF16 support; use FP16")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU execution uses FP32")
    autocast = (lambda: torch.autocast("cuda", dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[precision])) \
        if precision != "fp32" else nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if resume is None and any(output.iterdir()):
        raise FileExistsError("A new run requires an empty output directory; use --resume for existing runs")
    log = output / "metrics.jsonl"
    config_path = output / ("config.json" if resume is None else "resume-config.json")
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    rng_before_model = rng_state()
    model = CausalLM(ModelConfig(**config["model"])).to(device)
    if resume is None:
        tokenizer_path = Path(config["data"]["tokenizer_model"])
        init_state = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "rng_before_model": rng_before_model,
            "rng_after_model": rng_state(),
            "config": config,
            "created_at": now(),
            "device": str(device),
        }
        torch.save(init_state, output / "initialization.pt")
        metadata = {
            "created_at": init_state["created_at"],
            "command": config.get("command"),
            "seed": config["seed"],
            "config_path": config.get("config_path"),
            "model": config["model"],
            "data_root": config["data"]["root"],
            "tokenizer_model": str(tokenizer_path),
            "tokenizer_sha256": _sha256(tokenizer_path),
            "torch_version": torch.__version__,
            "numpy_version": importlib.metadata.version("numpy"),
            "python_version": sys.version,
            "device": str(device),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "parameter_counts": model.parameter_counts(),
            "state_file": "initialization.pt",
        }
        (output / "initialization.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        )
    optimizer = make_optimizer(model, t, device)
    scheduler = TokenCosineScheduler(optimizer, t["schedule_tokens"], t["peak_lr"], t["min_lr"], t["warmup_fraction"])
    step, consumed, previous_seconds = 0, 0, 0.0
    measurements, latest_validation = [], {}
    first_started = now()
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if resume_contract(config) != resume_contract(state["config"]):
            raise ValueError("Resume changed model/data/tokenizer/optimizer/schedule/experiment identity")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["grad_scaler"])
        dataset.load_state_dict(state["dataset"])
        restore_rng(state["rng"])
        step, consumed = state["global_step"], state["consumed_tokens"]
        previous_seconds, first_started = state["active_seconds"], state["first_started"]
        measurements, latest_validation = state["measurements"], state["latest_validation"]
        if scheduler.consumed_tokens != consumed:
            raise ValueError("Corrupt checkpoint token/scheduler state")
    compile_mode = t.get("compile_mode", "none")
    training_loss = make_training_loss(model, compile_mode)
    eager_training_loss = make_training_loss(model)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started_clock, session_started = time.perf_counter(), now()

    def active_seconds():
        return previous_seconds + time.perf_counter() - started_clock

    def memory():
        return torch.cuda.max_memory_allocated() if device.type == "cuda" else 0

    def checkpoint():
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "grad_scaler": scaler.state_dict(),
                 "global_step": step, "consumed_tokens": consumed, "dataset": dataset.state_dict(),
                 "rng": rng_state(), "config": config, "active_seconds": active_seconds(),
                 "first_started": first_started, "measurements": measurements,
                 "latest_validation": latest_validation}
        path = save_checkpoint(output, state, config["checkpoint"]["keep"])
        append_log(log, {"event": "checkpoint", "global_step": step, "path": str(path)})

    def validate():
        nonlocal latest_validation
        latest_validation = {}
        for source in ("fineweb2", "wikipedia"):
            path = Path(config["data"]["dev_root"]) / f"eval/bpb/{source}_dev.json"
            latest_validation[source] = evaluate_bpb(model, tokenizer, path,
                                                     v["batch_size"], v["max_documents"],
                                                     v.get("prefix", "bos"))
        append_log(log, {"event": "validation", "global_step": step,
                         "consumed_tokens": consumed, "results": latest_validation})

    append_log(log, {"event": "start", "session_started": session_started, "first_started": first_started,
                     "resume": str(resume) if resume else None, "precision": precision,
                     "compile_mode": compile_mode,
                     "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                     "gpu_count": 1 if device.type == "cuda" else 0,
                     "parameter_counts": model.parameter_counts(), "dataset": dataset.state_dict(),
                     "versions": {n: importlib.metadata.version(n) for n in ("torch", "numpy", "sentencepiece")}})
    last_validation_step = last_checkpoint_step = None
    skipped = 0
    while consumed < t["train_tokens"] and (t["max_steps"] is None or step < t["max_steps"]):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        update_start = time.perf_counter()
        indices, update_tokens = dataset.plan_update(t["global_batch_size"], t["train_tokens"] - consumed)
        if not update_tokens:
            raise RuntimeError("Dataset exhausted before requested token budget")
        optimizer.zero_grad(set_to_none=True)
        lr = scheduler.set_for_update(consumed + update_tokens)
        remaining, nll_sum = update_tokens, torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, len(indices), t["micro_batch_size"]):
            group = indices[start:start + t["micro_batch_size"]]
            x, y = dataset.batch(group, remaining)
            n = int(y.ne(-100).sum())
            remaining -= n
            x, y = x.to(device), y.to(device)
            with autocast():
                # The final global batch can have a smaller micro batch. Avoid
                # compiling a second graph solely for that once-per-run tail.
                loss_function = (training_loss if len(group) == t["micro_batch_size"]
                                 else eager_training_loss)
                summed_loss = loss_function(x, y)
                loss = summed_loss / update_tokens
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError("Nonfinite loss; no training position committed")
            nll_sum += summed_loss.detach().double()
            scaler.scale(loss).backward()
            del summed_loss, loss, x, y
        assert remaining == 0
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"],
                                                  error_if_nonfinite=precision != "fp16")
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.is_enabled() and scaler.get_scale() < previous_scale:
            skipped += 1
            append_log(log, {"event": "fp16_overflow_retry", "global_step": step,
                             "consumed_tokens": consumed, "scale": scaler.get_scale()})
            if skipped >= 10:
                raise FloatingPointError("Ten consecutive FP16 overflows")
            continue
        skipped = 0
        step += 1
        consumed += update_tokens
        scheduler.consumed_tokens = consumed
        dataset.position += len(indices)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - update_start
        b = config["benchmark"]
        if b["warmup_steps"] < step <= b["warmup_steps"] + b["measure_steps"]:
            measurements.append({"global_step": step, "tokens": update_tokens, "seconds": elapsed})
        if step == 1 or step % t["log_every"] == 0:
            append_log(log, {"event": "train", "global_step": step, "consumed_tokens": consumed,
                             "train_loss": nll_sum.item() / update_tokens, "learning_rate": lr,
                             "gradient_norm": grad_norm.item(), "update_tokens": update_tokens,
                             "sequences": len(indices), "dataset_position": dataset.position,
                             "tokens_per_second": update_tokens / elapsed,
                             "gpu_hours": active_seconds() / 3600 if device.type == "cuda" else 0,
                             "peak_gpu_memory_bytes": memory(), "update_seconds": elapsed})
        if v["enabled"] and step % v["every_steps"] == 0:
            validate()
            last_validation_step = step
        if step % config["checkpoint"]["every_steps"] == 0:
            checkpoint()
            last_checkpoint_step = step
    if v["enabled"] and last_validation_step != step:
        validate()
    if last_checkpoint_step != step:
        checkpoint()
    model.save_pretrained(output / "final")
    tokenizer_path = Path(config["data"]["tokenizer_model"])
    shutil.copyfile(tokenizer_path, output / "final/tokenizer.model")
    for filename in ("tokenizer.vocab", "settings.json"):
        companion = tokenizer_path.with_name(filename)
        if companion.exists():
            shutil.copyfile(companion, output / "final" / filename)
    total_measure_tokens = sum(m["tokens"] for m in measurements)
    total_measure_seconds = sum(m["seconds"] for m in measurements)
    throughput = total_measure_tokens / total_measure_seconds if total_measure_seconds else None
    summary = {"event": "end", "run_kind": config["run_kind"], "first_started": first_started,
               "session_started": session_started, "ended": now(), "global_step": step,
               "consumed_tokens": consumed, "complete_token_budget": consumed == t["train_tokens"],
               "active_seconds": active_seconds(),
               "session_wall_seconds": time.perf_counter() - process_started,
               "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
               "gpu_count": 1 if device.type == "cuda" else 0,
               "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0,
               "gpu_hours": active_seconds() / 3600 if device.type == "cuda" else 0,
               "peak_gpu_memory_bytes": memory(), "parameter_counts": model.parameter_counts(),
               "micro_batch_size": t["micro_batch_size"], "gradient_accumulation_steps": 64 // t["micro_batch_size"],
               "global_batch_size": 64, "precision": precision, "validation": latest_validation,
               "compile_mode": compile_mode,
               "stable_measurement_steps": len(measurements), "stable_tokens_per_second": throughput,
               "estimated_5b_training_hours": 5e9 / throughput / 3600 if throughput else None,
               "estimate_excludes": "initialization, warmup, validation, checkpoints, interruptions",
               "measurements": measurements}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    append_log(log, {k: value for k, value in summary.items() if k != "measurements"})
    return summary
