"""Course baseline training entrypoint. A formal run always starts at random init."""
import argparse
import os
from pathlib import Path
import shlex
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--gpu", default="1", help="Explicit physical GPU index or UUID; must be idle")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir")
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--train-tokens", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--run-kind", choices=("formal", "benchmark"))
    parser.add_argument("--resume", help="Path to a trusted local training checkpoint")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--compile-mode", choices=("none", "default"),
                        help="Optional training-loss compilation; first step includes compile time")
    parser.add_argument("--validation-max-documents", type=int)
    parser.add_argument("--validation-prefix", choices=("bos", "eos", "none"),
                        help="Document prefix for BPB validation")
    parser.add_argument("--no-validation", action="store_true", help="For compute benchmarking only")
    args = parser.parse_args()
    if "," in args.gpu:
        parser.error("Only one GPU is supported")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu if args.device == "cuda" else ""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    from training.config import load_config
    from training.trainer import ensure_gpu_available, run
    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.run_kind:
        config["run_kind"] = args.run_kind
    for arg in ("micro_batch_size", "train_tokens", "max_steps", "precision", "compile_mode"):
        value = getattr(args, arg)
        if value is not None:
            config["training"][arg] = value
    if args.validation_max_documents is not None:
        config["validation"]["max_documents"] = args.validation_max_documents
    if args.validation_prefix is not None:
        config["validation"]["prefix"] = args.validation_prefix
    if args.no_validation:
        if config["run_kind"] != "benchmark":
            parser.error("--no-validation is only supported for benchmarks")
        config["validation"]["enabled"] = False
    config["config_path"] = str(Path(args.config).resolve())
    config["command"] = shlex.join(sys.argv)
    if args.device == "cuda":
        ensure_gpu_available(args.gpu)
    run(config, resume=args.resume, device_name=args.device)


if __name__ == "__main__":
    main()
