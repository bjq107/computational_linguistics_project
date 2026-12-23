"""Plot training loss and valid BPB from JSONL logs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(log, output):
    rows = [json.loads(line) for line in Path(log).read_text().splitlines() if line.strip()]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    training = [r for r in rows if r.get("event") == "train"]
    validation = [r for r in rows if r.get("event") == "validation"]
    starts = [r for r in rows if r.get("event") == "start"]
    ends = [r for r in rows if r.get("event") == "end"]
    if starts and starts[0].get("resume") is not None:
        raise ValueError("Expected an independent formal run, not a resumed run")
    if ends and (ends[-1].get("consumed_tokens") != 5_000_000_000 or
                 not ends[-1].get("complete_token_budget")):
        raise ValueError("Run is not a complete formal 5B-token experiment")
    if validation:
        protocols = {result["protocol"].get("prefix")
                     for event in validation for result in event.get("results", {}).values()}
        if protocols != {"eos"}:
            raise ValueError(f"Expected EOS BPB validation, found {protocols}")
    if training:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([r["consumed_tokens"] for r in training], [r["train_loss"] for r in training])
        ax.set(xlabel="Consumed training tokens", ylabel="Training loss (nats)")
        fig.tight_layout()
        fig.savefig(output / "loss.png", dpi=200)
        fig.savefig(output / "loss.pdf")
        plt.close(fig)
    if validation:
        fig, ax = plt.subplots(figsize=(7, 4))
        for source in ("fineweb2", "wikipedia"):
            records = [r for r in validation if source in r["results"]]
            if records:
                complete = all(r["results"][source]["complete"] for r in records)
                ax.plot([r["consumed_tokens"] for r in records],
                        [r["results"][source]["bpb"] for r in records], marker="o",
                        label=source + ("" if complete else " (partial dev)"))
        ax.set(xlabel="Consumed training tokens", ylabel="Dev bits per byte")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "valid_bpb.png", dpi=200)
        fig.savefig(output / "valid_bpb.pdf")
        plt.close(fig)
    if not training and not validation:
        raise ValueError("No actual training or validation records found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--output", default="reports/figures")
    args = parser.parse_args()
    plot(args.log, args.output)
