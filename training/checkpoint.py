import os
from pathlib import Path
import random

import numpy as np
import torch


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(state, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_checkpoint(output, state, keep=2):
    output = Path(output)
    path = output / f"checkpoint-{state['global_step']:08d}.pt"
    atomic_save(state, path)
    (output / "last_checkpoint.txt").write_text(path.name + "\n")
    for old in sorted(output.glob("checkpoint-*.pt"))[:-keep]:
        old.unlink()
    return path
