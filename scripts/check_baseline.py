"""Synthetic baseline correctness check. This is NOT a course training experiment.

Two random-input optimizer updates, BF16, export/reload and two-doc dev BPB
sanity checks. Does not read old train5b.bin and never trains on dev documents.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--output", default="outputs/synthetic-baseline-check")
    parser.add_argument("--tokenizer", default="data/zh-baseline-5b-data/tokenizer/tokenizer.model")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import torch
    from model import CausalLM, ModelConfig
    from training.bpb import evaluate_bpb, load_tokenizer
    from training.config import load_config
    from training.trainer import ensure_gpu_available, make_optimizer, now
    ensure_gpu_available(args.gpu)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Choose an empty synthetic check output directory")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This check expects an idle BF16 GPU")
    started, clock = now(), time.perf_counter()
    model = CausalLM(ModelConfig()).cuda()
    config = load_config("configs/baseline.yaml")
    optimizer = make_optimizer(model, config["training"], torch.device("cuda"))
    torch.cuda.reset_peak_memory_stats()
    steps = []
    # A dedicated generator keeps input fixtures independent of model size/RNG.
    generator = torch.Generator().manual_seed(314159)
    x = torch.randint(0, 24000, (2, 1024), generator=generator).cuda()
    y = torch.randint(0, 24000, (2, 1024), generator=generator).cuda()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(x, y)
        result.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps.append({"synthetic_step": step + 1, "loss": result.loss.item(), "gradient_norm": grad_norm.item()})
        del result
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    before = model(x[:, :8]).logits.cpu()
    model.save_pretrained(output / "model")
    reloaded = CausalLM.from_pretrained(output / "model", device="cuda")
    torch.testing.assert_close(before, reloaded(x[:, :8]).logits.cpu(), rtol=0, atol=0)
    del reloaded, optimizer
    tokenizer = load_tokenizer(args.tokenizer)
    bpbs = {}
    for source in ("fineweb2", "wikipedia"):
        bpbs[source] = evaluate_bpb(model, tokenizer,
                                    f"data/zh-baseline-5b-data/eval/bpb/{source}_dev.json",
                                    batch_size=1, max_documents=2)
    report = {"kind": "synthetic_correctness_only", "not_course_pretraining": True,
              "synthetic_global_batch_size": 2,
              "note": "Two synthetic updates verify full-size forward/backward/optimizer only. "
                      "Dev BPB covers 2 docs/source and is a sanity check, not trained-model validation.",
              "started_at": started, "ended_at": now(), "elapsed_seconds": time.perf_counter() - clock,
              "gpu": torch.cuda.get_device_name(), "gpu_count": 1, "physical_gpu": args.gpu,
              "precision": "bf16", "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
              "parameter_counts": model.parameter_counts(), "model_config": asdict(model.config),
              "steps": steps, "reload_logits_exact_match": True, "partial_dev_bpb": bpbs,
              "formal_training_time_estimate": None}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
