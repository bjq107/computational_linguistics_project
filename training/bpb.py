"""Document BPB scoring with an explicit, recorded prefix protocol."""
import json
import math
from pathlib import Path

import sentencepiece as spm
import torch


BPB_PROTOCOL = {
    "name": "document_prefix_no_eos_nonoverlap_v2",
    "prefix": "bos",
    "prefix_per_document": True,
    "score_eos": False,
    "target_stride": 1024,
    "context_across_chunks": False,
    "chunk_input": "previous token for every target; BOS only at document start",
    "denominator": "original text.encode('utf-8') length, before tokenizer normalization",
    "position_ids": "reset to 0 at each chunk",
}


def load_tokenizer(root):
    root = Path(root)
    path = root if root.is_file() else (root / "tokenizer.model" if (root / "tokenizer.model").exists()
                                        else root / "tokenizer/tokenizer.model")
    tokenizer = spm.SentencePieceProcessor(model_file=str(path))
    if (tokenizer.vocab_size(), tokenizer.unk_id(), tokenizer.bos_id(),
            tokenizer.eos_id(), tokenizer.pad_id()) != (24000, 0, 1, 2, 3):
        raise ValueError("Tokenizer does not match the frozen course vocabulary")
    return tokenizer


def document_chunks(tokenizer, text, context_length=1024, prefix="bos"):
    """Yield aligned chunks using a BOS, EOS, or no synthetic prefix."""
    if prefix not in ("bos", "eos", "none"):
        raise ValueError("prefix must be one of: bos, eos, none")
    targets = tokenizer.encode(text, out_type=int, add_bos=False, add_eos=False)
    if prefix == "none":
        if len(targets) < 2:
            return
        inputs, targets = targets[:-1], targets[1:]
    else:
        first = tokenizer.bos_id() if prefix == "bos" else tokenizer.eos_id()
        inputs = [first] + targets[:-1]
    for start in range(0, len(targets), context_length):
        yield inputs[start:start + context_length], targets[start:start + context_length]


@torch.inference_mode()
def evaluate_bpb(model, tokenizer, path, batch_size=2, max_documents=None, prefix="bos"):
    """FP32 scoring, TF32 disabled; right padding excluded by labels=-100.

    max_documents supports partial development scoring; the result records coverage.
    Explicit paths make the interface reusable by the separate final evaluator.
    """
    if batch_size < 1 or (max_documents is not None and max_documents < 1):
        raise ValueError("Positive batch/document limits required")
    if prefix not in ("bos", "eos", "none"):
        raise ValueError("prefix must be one of: bos, eos, none")
    documents = json.loads(Path(path).read_text())
    total_documents = len(documents)
    documents = documents if max_documents is None else documents[:max_documents]
    device = next(model.parameters()).device
    chunks, total_bytes, total_tokens = [], 0, 0
    for document in documents:
        size = len(document["text"].encode("utf-8"))
        if size != document["utf8_bytes"]:
            raise ValueError("BPB UTF-8 byte count mismatch")
        total_bytes += size
        for x, y in document_chunks(tokenizer, document["text"],
                                    model.config.max_position_embeddings, prefix):
            chunks.append((x, y))
            total_tokens += len(y)
    if not total_bytes or not total_tokens:
        raise ValueError("Empty BPB corpus")
    was_training = model.training
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    nll = 0.0
    try:
        model.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(chunks), batch_size):
                group = chunks[start:start + batch_size]
                length = max(len(x) for x, _ in group)
                x = torch.full((len(group), length), tokenizer.pad_id(), dtype=torch.long, device=device)
                y = torch.full_like(x, -100)
                for row, (inputs, labels) in enumerate(group):
                    x[row, :len(inputs)] = torch.tensor(inputs, device=device)
                    y[row, :len(labels)] = torch.tensor(labels, device=device)
                logits = model(x).logits.float()
                losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                                           ignore_index=-100, reduction="none")
                nll += losses.double().sum().item()
    finally:
        model.train(was_training)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    return {"bpb": nll / (math.log(2) * total_bytes), "nll": nll,
            "utf8_bytes": total_bytes, "scored_tokens": total_tokens,
            "documents": len(documents), "total_documents": total_documents,
            "complete": len(documents) == total_documents,
            "protocol": {**BPB_PROTOCOL, "prefix": prefix,
                          "prefix_per_document": prefix != "none",
                          "name": f"document_{prefix}_no_eos_nonoverlap_v2",
                          "target_stride": model.config.max_position_embeddings},
            "precision": "fp32_tf32_disabled"}
