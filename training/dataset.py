from pathlib import Path
import hashlib
import json

import numpy as np
import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class OrderedTokenDataset:
    """Read-only mmap. Index is a position IN the frozen permutation, not a sequence ID."""
    def __init__(self, root, context_length=1024, tokenizer_model=None):
        self.root = Path(root)
        manifest_path = self.root / "pretrain/manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Course training manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        # Bind the actual bytes to the package manifest; never modify course files.
        self.identity = {"manifest_sha256": sha256_file(manifest_path)}
        package_path = self.root / "MANIFEST.json"
        entries = {}
        if package_path.exists():
            package = json.loads(package_path.read_text())
            entries = {entry["path"]: entry for entry in package["files"]}
            self.identity["package_manifest_sha256"] = sha256_file(package_path)
        for relative in ("pretrain/train5b.bin", "pretrain/global_order5b.npy"):
            actual = sha256_file(self.root / relative)
            if entries:
                expected = entries.get(relative, {})
                if (expected.get("sha256") != actual or
                        expected.get("bytes") != (self.root / relative).stat().st_size):
                    raise ValueError(f"Course package checksum mismatch: {relative}")
            self.identity[relative] = actual
        if entries and entries.get("pretrain/manifest.json", {}).get("sha256") != self.identity["manifest_sha256"]:
            raise ValueError("Course package checksum mismatch: pretrain/manifest.json")
        if tokenizer_model is not None:
            actual = sha256_file(tokenizer_model)
            expected = self.manifest.get("tokenizer_sha256")
            if entries:
                expected = entries.get("tokenizer/tokenizer.model", {}).get("sha256")
            if expected != actual:
                raise ValueError("Tokenizer SHA256 missing/mismatched in training manifest. "
                                 "Do not pair a new tokenizer with old token IDs.")
            self.identity["tokenizer_sha256"] = actual
        if context_length != self.manifest["context_length"]:
            raise ValueError("Do not change the frozen sequence boundaries")
        self.context_length = context_length
        path = self.root / "pretrain/train5b.bin"
        if path.stat().st_size != self.manifest["token_file_bytes"]:
            raise ValueError("Training file size does not match manifest")
        self.tokens = np.memmap(path, mode="r", dtype="<u2")
        self.order = np.load(self.root / "pretrain/global_order5b.npy", mmap_mode="r", allow_pickle=False)
        self.num_tokens = len(self.tokens)
        if (self.num_tokens != self.manifest["training_tokens"] or self.order.dtype != np.dtype("uint32")
                or self.order.shape != (self.manifest["sequence_count"],)):
            raise ValueError("Token/order shape or dtype differs from manifest")
        self.position = 0  # committed samples, independent of any model RNG

    def __len__(self):
        return len(self.order)

    def valid_tokens(self, index):
        start = int(self.order[index]) * self.context_length
        return min(self.context_length, self.num_tokens - start)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = int(self.order[index]) * self.context_length
        if not 0 <= start < self.num_tokens:
            raise ValueError("Invalid sequence ID in order file")
        n = min(self.context_length, self.num_tokens - start)
        labels = np.full(self.context_length, -100, dtype=np.int64)
        labels[:n] = self.tokens[start:start + n]
        indices = np.clip(np.arange(start - 1, start + self.context_length - 1), 0, self.num_tokens - 1)
        inputs = np.asarray(self.tokens[indices], dtype=np.int64)
        if start == 0:
            inputs[0] = 1
        return torch.from_numpy(inputs), torch.from_numpy(labels)

    def plan_update(self, global_batch_size, remaining_tokens):
        """Plan <=64 samples and an exact valid-token budget, without mutating state."""
        indices, tokens = [], 0
        for index in range(self.position, min(self.position + global_batch_size, len(self))):
            if tokens >= remaining_tokens:
                break
            indices.append(index)
            tokens += min(self.valid_tokens(index), remaining_tokens - tokens)
        return indices, tokens

    def batch(self, indices, token_budget=None):
        items = [self[i] for i in indices]
        x, y = torch.stack([v[0] for v in items]), torch.stack([v[1] for v in items])
        if token_budget is not None:
            # Exact short test budget. Full 5B run never masks non-EOF targets.
            valid = y.ne(-100).flatten().nonzero().flatten()
            y.view(-1)[valid[token_budget:]] = -100
        return x, y

    def state_dict(self):
        return {"position": self.position, "num_tokens": self.num_tokens,
                "num_sequences": len(self), "context_length": self.context_length,
                "identity": self.identity}

    def load_state_dict(self, state):
        for key in ("num_tokens", "num_sequences", "context_length", "identity"):
            if state[key] != self.state_dict()[key]:
                raise ValueError(f"Dataset differs at {key}")
        if not 0 <= state["position"] <= len(self):
            raise ValueError("Invalid resume position")
        self.position = state["position"]
