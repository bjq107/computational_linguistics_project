"""Train a course tokenizer from scratch; never change the provided package."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
import yaml


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inference_proto(path):
    proto = pb.ModelProto()
    proto.ParseFromString(Path(path).read_bytes())
    # Input/model output paths and training threads are not inference parameters.
    proto.ClearField("trainer_spec")
    return proto


def compare_models(trained, reference):
    new, old = inference_proto(trained), inference_proto(reference)
    pieces_differ = sum(a != b for a, b in zip(new.pieces, old.pieces))
    pieces_differ += abs(len(new.pieces) - len(old.pieces))
    text_id_differ = sum(a.piece != b.piece for a, b in zip(new.pieces, old.pieces))
    text_id_differ += abs(len(new.pieces) - len(old.pieces))
    fields = ("name", "precompiled_charsmap", "add_dummy_prefix", "remove_extra_whitespaces",
              "escape_whitespaces", "normalization_rule_tsv")
    return {
        "reference_sha256": sha256(reference),
        "identical_inference_proto": new == old,
        "different_piece_records": pieces_differ,
        "different_piece_text_at_same_id": text_id_differ,
        "normalizer_serialized_identical": new.normalizer_spec == old.normalizer_spec,
        "normalizer_effective_fields_identical": all(getattr(new.normalizer_spec, f) ==
                                                     getattr(old.normalizer_spec, f) for f in fields),
        "note": "Do not pair a newly trained tokenizer with old binary tokens. Reprocess the course raw training texts.",
    }


def train(config_path):
    config = yaml.safe_load(Path(config_path).read_text())
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output must be empty to preserve tokenizer versions: {output}")
    corpus = Path(config["input"])
    start = time.perf_counter()
    started = datetime.now().astimezone().isoformat()
    options = dict(config["trainer"])
    spm.SentencePieceTrainer.train(input=str(corpus.resolve()),
                                  model_prefix=str(output.resolve() / "tokenizer"), **options)
    path = output / "tokenizer.model"
    tokenizer = spm.SentencePieceProcessor(model_file=str(path))
    assert tokenizer.vocab_size() == 24000
    assert (tokenizer.unk_id(), tokenizer.bos_id(), tokenizer.eos_id(), tokenizer.pad_id()) == (0, 1, 2, 3)
    probe_texts = ["计算语言学课程：从零训练中文语言模型。", "Hello，世界！", "𠀀🦄\U0010ffff"]
    probes = [{"text": t, "ids": tokenizer.encode(t, out_type=int),
               "decoded": tokenizer.decode(tokenizer.encode(t, out_type=int))} for t in probe_texts]
    if any(0 in p["ids"] for p in probes):
        raise ValueError("Byte fallback probe unexpectedly produced UNK")
    report = {
        "status": "trained_from_scratch", "started_at": started,
        "ended_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": time.perf_counter() - start,
        "command": sys.argv, "python": platform.python_version(),
        "sentencepiece_version": spm.__version__, "config": config,
        "corpus_bytes": corpus.stat().st_size, "corpus_sha256": sha256(corpus),
        "tokenizer_sha256": sha256(path), "vocab_sha256": sha256(output / "tokenizer.vocab"),
        "probes": probes,
        "seed_policy": "No sampling; fixed input order, input_sentence_size=0, one training thread. SentencePiece trainer exposes no random_seed option in this version.",
    }
    if config.get("reference_model"):
        report["comparison_with_provided"] = compare_models(path, config["reference_model"])
    (output / "training-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (output / "settings.json").write_text(json.dumps(options, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tokenizer.yaml")
    args = parser.parse_args()
    train(args.config)
