"""Retokenize only the two dev corpora; preserve raw UTF-8 byte denominators."""
import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm


def prepare(model_path, data_root, output):
    model_path, data_root, output = Path(model_path), Path(data_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite tokenized dev data: {output}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(model_path))
    manifest = {"tokenizer_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "bos_id": tokenizer.bos_id(), "eos_added": False,
                "byte_normalization": "original UTF-8, before SentencePiece normalization",
                "files": {}}
    for source in ("fineweb2", "wikipedia"):
        path = data_root / f"eval/bpb/{source}_dev.json"
        documents = json.loads(path.read_text())
        rows = []
        for index, document in enumerate(documents):
            size = len(document["text"].encode("utf-8"))
            if size != document["utf8_bytes"]:
                raise ValueError(f"Invalid raw byte count at {path}:{index}")
            rows.append({"document_id": index, "utf8_bytes": size,
                         "ids": tokenizer.encode(document["text"], out_type=int,
                                                 add_bos=False, add_eos=False)})
        destination = output / f"{source}_dev.json"
        destination.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["files"][destination.name] = {
            "documents": len(rows), "tokens": sum(len(r["ids"]) for r in rows),
            "utf8_bytes": sum(r["utf8_bytes"] for r in rows),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="outputs/tokenizer-course-v1/tokenizer.model")
    parser.add_argument("--data-root", default="data/zh-baseline-5b-data")
    parser.add_argument("--output", default="data/tokenized-course-v1/dev")
    args = parser.parse_args()
    prepare(args.tokenizer, args.data_root, args.output)
