import math


class TokenCosineScheduler:
    """LR for the update ENDING at end_tokens (first update is nonzero).

    Warmup duration and decay horizon always refer to the configured full 5B
    schedule, even in --max-steps smoke/benchmark runs.
    """
    def __init__(self, optimizer, total_tokens, peak_lr=1e-3, min_lr=1e-4, warmup_fraction=0.01):
        if total_tokens <= 0 or not 0 < warmup_fraction < 1 or not 0 <= min_lr <= peak_lr:
            raise ValueError("Invalid token schedule")
        self.optimizer = optimizer
        self.total_tokens = total_tokens
        self.peak_lr, self.min_lr = peak_lr, min_lr
        self.warmup_fraction = warmup_fraction
        self.consumed_tokens = 0

    def lr_at(self, end_tokens):
        warmup = self.total_tokens * self.warmup_fraction
        if end_tokens <= warmup:
            return self.peak_lr * end_tokens / warmup
        progress = min(1.0, (end_tokens - warmup) / (self.total_tokens - warmup))
        return self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def set_for_update(self, end_tokens):
        lr = self.lr_at(end_tokens)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def state_dict(self):
        return {key: getattr(self, key) for key in ("total_tokens", "peak_lr", "min_lr",
                                                   "warmup_fraction", "consumed_tokens")}

    def load_state_dict(self, state):
        for key in ("total_tokens", "peak_lr", "min_lr", "warmup_fraction"):
            if state[key] != getattr(self, key):
                raise ValueError(f"Resume schedule mismatch: {key}")
        self.consumed_tokens = state["consumed_tokens"]
