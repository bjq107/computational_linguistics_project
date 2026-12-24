"""Create Baseline/Wide-FFN comparisons from completed formal JSONL runs."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read_run(name, metrics_path, summary_path, prefix="eos"):
    events = [json.loads(line) for line in Path(metrics_path).read_text().splitlines() if line.strip()]
    summary = json.loads(Path(summary_path).read_text())
    if summary.get("run_kind") != "formal" or not summary.get("complete_token_budget"):
        raise ValueError(f"{name} is not a completed formal 5B run")
    start = next((e for e in events if e.get("event") == "start"), None)
    if start is None:
        raise ValueError(f"Missing start event in {metrics_path}")
    start_time = datetime.fromisoformat(start["session_started"])
    train = [e for e in events if e.get("event") == "train"]
    validation = [e for e in events if e.get("event") == "validation"]
    if not train or not validation:
        raise ValueError(f"Missing training or validation records for {name}")
    protocols = set()
    for event in validation:
        for result in event["results"].values():
            protocol = result["protocol"]
            recorded = protocol.get("prefix")
            if (recorded is None and protocol["name"] == "document_bos_no_eos_nonoverlap_v1"
                    and protocol.get("bos_per_document") is True):
                recorded = "bos"
            protocols.add((protocol["name"], recorded))
    version = "v1" if prefix == "bos" else "v2"
    if protocols != {(f"document_{prefix}_no_eos_nonoverlap_{version}", prefix)}:
        raise ValueError(f"{name} does not contain the required {prefix.upper()} BPB protocol")
    if summary.get("consumed_tokens") != 5_000_000_000:
        raise ValueError(f"{name} is not a complete 5B-token run")
    return {"name": name, "events": events, "summary": summary, "train": train,
            "validation": validation, "start_time": start_time}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", choices=("bos", "eos"), default="eos",
                        help="Expected BPB prefix in both logs; does not recompute BPB")
    parser.add_argument("--baseline-metrics", default="outputs/baseline/metrics.jsonl")
    parser.add_argument("--baseline-summary", default="outputs/baseline/summary.json")
    parser.add_argument("--wide-metrics", default="outputs/wide-ffn/metrics.jsonl")
    parser.add_argument("--wide-summary", default="outputs/wide-ffn/summary.json")
    parser.add_argument("--output", default="reports/training-comparison")
    args = parser.parse_args()

    runs = [read_run("Baseline", args.baseline_metrics, args.baseline_summary, args.prefix),
            read_run("Wide-FFN", args.wide_metrics, args.wide_summary, args.prefix)]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    with (output / "actual-series.csv").open("w", newline="") as stream:
        fields = ["model", "event", "global_step", "consumed_tokens", "gpu_hours",
                  "train_loss", "fineweb2_bpb", "wikipedia_bpb", "complete"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            for event in run["events"]:
                if event.get("event") not in ("train", "validation"):
                    continue
                elapsed = (datetime.fromisoformat(event["timestamp"]) - run["start_time"]).total_seconds() / 3600
                results = event.get("results", {})
                writer.writerow({"model": run["name"], "event": event["event"],
                                 "global_step": event["global_step"],
                                 "consumed_tokens": event["consumed_tokens"], "gpu_hours": elapsed,
                                 "train_loss": event.get("train_loss", ""),
                                 "fineweb2_bpb": results.get("fineweb2", {}).get("bpb", ""),
                                 "wikipedia_bpb": results.get("wikipedia", {}).get("bpb", ""),
                                 "complete": all(results.get(s, {}).get("complete", False)
                                                 for s in ("fineweb2", "wikipedia")) if results else ""})

    for key, label, filename in (("train", "Training loss (nats)", "training-loss.png"),
                                 ("fineweb2", "FineWeb2 dev BPB", "fineweb2-valid-bpb.png"),
                                 ("wikipedia", "Wikipedia dev BPB", "wikipedia-valid-bpb.png")):
        fig, ax = plt.subplots(figsize=(7, 4))
        for run in runs:
            if key == "train":
                rows = run["train"]
                x = [r["consumed_tokens"] for r in rows]
                y = [r["train_loss"] for r in rows]
            else:
                rows = [r for r in run["validation"] if key in r["results"]]
                x = [r["consumed_tokens"] for r in rows]
                y = [r["results"][key]["bpb"] for r in rows]
            ax.plot(x, y, label=run["name"], marker="." if key != "train" else None,
                    markersize=3)
        ax.set(xlabel="Consumed training tokens", ylabel=label)
        if key != "train":
            ax.set_title(f"{args.prefix.upper()} prefix")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / filename, dpi=200)
        fig.savefig(output / filename.replace(".png", ".pdf"))
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for run in runs:
        for source, label in (("fineweb2", "FineWeb2"), ("wikipedia", "Wikipedia")):
            rows = [r for r in run["validation"] if source in r["results"]]
            x = [(datetime.fromisoformat(r["timestamp"]) - run["start_time"]).total_seconds() / 3600
                 for r in rows]
            y = [r["results"][source]["bpb"] for r in rows]
            ax.plot(x, y, label=f"{run['name']} {label}", marker=".", markersize=3)
    ax.set(xlabel="Elapsed training card time (hours)", ylabel="Dev bits per byte")
    ax.set_title(f"{args.prefix.upper()} prefix")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "valid-bpb-card-hours.png", dpi=200)
    fig.savefig(output / "valid-bpb-card-hours.pdf")
    plt.close(fig)

    baseline, wide = runs
    metrics = {
        "parameter_count": (baseline["summary"]["parameter_counts"]["total"],
                            wide["summary"]["parameter_counts"]["total"]),
        "training_tokens": (baseline["summary"]["consumed_tokens"], wide["summary"]["consumed_tokens"]),
        "gpu_active_hours": (baseline["summary"]["gpu_hours"], wide["summary"]["gpu_hours"]),
        "stable_tokens_per_second": (baseline["summary"]["stable_tokens_per_second"],
                                     wide["summary"]["stable_tokens_per_second"]),
        "peak_allocated_gib": (baseline["summary"]["peak_gpu_memory_bytes"] / 2**30,
                                wide["summary"]["peak_gpu_memory_bytes"] / 2**30),
        "fineweb2_valid_bpb": (baseline["summary"]["validation"]["fineweb2"]["bpb"],
                               wide["summary"]["validation"]["fineweb2"]["bpb"]),
        "wikipedia_valid_bpb": (baseline["summary"]["validation"]["wikipedia"]["bpb"],
                                wide["summary"]["validation"]["wikipedia"]["bpb"]),
        "last_logged_training_loss": (baseline["train"][-1]["train_loss"], wide["train"][-1]["train_loss"]),
    }
    comparison = {}
    for name, (base, variant) in metrics.items():
        change = variant - base
        comparison[name] = {"baseline": base, "wide_ffn": variant, "absolute_change": change,
                            "relative_change_percent": (100 * change / base) if base else None}
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(f"Wrote actual-series.csv, comparison.json and four PNGs to {output}")


if __name__ == "__main__":
    main()
