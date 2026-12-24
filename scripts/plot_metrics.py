"""Plot training loss and valid BPB from JSONL logs."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(log, output, prefix="eos"):
    log = Path(log)
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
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
        protocols = set()
        for event in validation:
            for result in event.get("results", {}).values():
                protocol = result["protocol"]
                recorded_prefix = protocol.get("prefix")
                # Original BOS logs predate the explicit prefix field.
                if (recorded_prefix is None and
                        protocol.get("name") == "document_bos_no_eos_nonoverlap_v1" and
                        protocol.get("bos_per_document") is True):
                    recorded_prefix = "bos"
                protocols.add(recorded_prefix)
        if protocols != {prefix}:
            raise ValueError(f"Expected {prefix} BPB validation, found {protocols}")
    start = next((r for r in starts if r.get("session_started")), None)

    def elapsed_hours(event):
        if start is None:
            return ""
        return (datetime.fromisoformat(event["timestamp"])
                - datetime.fromisoformat(start["session_started"])).total_seconds() / 3600

    run_name = log.parent.name
    if training:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([r["consumed_tokens"] for r in training], [r["train_loss"] for r in training])
        ax.set(xlabel="Consumed training tokens", ylabel="Training loss (nats)", title=run_name)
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
        ax.set(xlabel="Consumed training tokens", ylabel="Dev bits per byte",
               title=f"{run_name} — {prefix.upper()} prefix")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "valid_bpb.png", dpi=200)
        fig.savefig(output / "valid_bpb.pdf")
        plt.close(fig)

        for source in ("fineweb2", "wikipedia"):
            records = [r for r in validation if source in r.get("results", {})]
            if not records:
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot([r["consumed_tokens"] for r in records],
                    [r["results"][source]["bpb"] for r in records], marker="o")
            ax.set(xlabel="Consumed training tokens", ylabel="Dev bits per byte",
                   title=f"{run_name} — {source} — {prefix.upper()} prefix")
            fig.tight_layout()
            for extension in ("png", "pdf"):
                fig.savefig(output / f"{source}-valid-bpb.{extension}",
                            dpi=200 if extension == "png" else None)
            plt.close(fig)

        if start is not None:
            fig, ax = plt.subplots(figsize=(7, 4))
            for source in ("fineweb2", "wikipedia"):
                records = [r for r in validation if source in r.get("results", {})]
                if records:
                    ax.plot([elapsed_hours(r) for r in records],
                            [r["results"][source]["bpb"] for r in records], marker="o",
                            label=source)
            ax.set(xlabel="Elapsed run time (hours)", ylabel="Dev bits per byte",
                   title=f"{run_name} — {prefix.upper()} prefix")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / "valid-bpb-card-hours.png", dpi=200)
            fig.savefig(output / "valid-bpb-card-hours.pdf")
            plt.close(fig)

    if training or validation:
        fields = ["event", "global_step", "consumed_tokens", "gpu_hours", "train_loss",
                  "fineweb2_valid_bpb", "wikipedia_valid_bpb", "complete"]
        with (output / "actual-series.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for event in rows:
                if event.get("event") not in ("train", "validation"):
                    continue
                results = event.get("results", {})
                complete_values = [results[source].get("complete", False)
                                   for source in ("fineweb2", "wikipedia") if source in results]
                writer.writerow({
                    "event": event.get("event"),
                    "global_step": event.get("global_step", ""),
                    "consumed_tokens": event.get("consumed_tokens", ""),
                    "gpu_hours": elapsed_hours(event),
                    "train_loss": event.get("train_loss", ""),
                    "fineweb2_valid_bpb": results.get("fineweb2", {}).get("bpb", ""),
                    "wikipedia_valid_bpb": results.get("wikipedia", {}).get("bpb", ""),
                    "complete": all(complete_values) if complete_values else "",
                })

        summary_path = log.parent / "summary.json"
        end = next((r for r in reversed(ends)), None)
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
        else:
            summary = end
        if summary is not None:
            summary = dict(summary)
            summary.pop("measurements", None)
            (output / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if not training and not validation:
        raise ValueError("No actual training or validation records found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--output", default="reports/figures")
    parser.add_argument("--prefix", choices=("bos", "eos", "none"), default="eos",
                        help="Expected prefix in existing logs; does not recompute BPB")
    args = parser.parse_args()
    plot(args.log, args.output, args.prefix)
    print(f"Wrote plots and run data to {args.output}")
