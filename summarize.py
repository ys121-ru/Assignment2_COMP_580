"""summarize.py -- turn results/<dataset>/<config>.jsonl into one table for the report.

    python3 summarize.py                 # prints a markdown table, writes results/summary.csv
"""

import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ["baseline", "task", "content", "both"]
FIELDS = ["dataset", "config", "tasks", "accuracy", "reused", "tool_calls", "requests",
          "input_tokens", "seconds", "overhead_s", "token_saving_vs_baseline"]


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def summarize(rows):
    n = len(rows)
    return {"tasks": n,
            "accuracy": sum(r["pass"] for r in rows) / n,
            "reused": sum(r["reused"] for r in rows),
            "tool_calls": sum(r["tool_calls"] for r in rows),
            "requests": sum(r["requests"] for r in rows),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "seconds": sum(r["seconds"] for r in rows),
            "overhead_s": sum(r["lookup_s"] + r["content_s"] for r in rows)}


def main():
    table = []
    for folder in sorted(glob.glob(os.path.join(ROOT, "results", "*"))):
        if not os.path.isdir(folder):
            continue
        dataset, base_tokens = os.path.basename(folder), None
        runs = {c: load(os.path.join(folder, c + ".jsonl")) for c in CONFIGS
                if os.path.exists(os.path.join(folder, c + ".jsonl"))}
        if not runs:
            continue
        # fair comparison: only tasks that every config of this dataset has finished
        common = set.intersection(*({r["tid"] for r in rows} for rows in runs.values()))
        if not common:
            continue
        for config, rows in runs.items():
            s = summarize([r for r in rows if r["tid"] in common])
            if config == "baseline":
                base_tokens = s["input_tokens"]
            s["token_saving_vs_baseline"] = (1 - s["input_tokens"] / base_tokens) if base_tokens else None
            table.append({"dataset": dataset, "config": config, **s})

    out = os.path.join(ROOT, "results", "summary.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(table)

    print("| dataset | config | acc | reused | tool calls | requests | input tokens | time (s) | overhead (s) | token saving |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in table:
        saving = "-" if r["token_saving_vs_baseline"] is None else "%.0f%%" % (100 * r["token_saving_vs_baseline"])
        print("| %s | %s | %.1f%% | %d/%d | %d | %d | %d | %.0f | %.2f | %s |" % (
            r["dataset"], r["config"], 100 * r["accuracy"], r["reused"], r["tasks"], r["tool_calls"],
            r["requests"], r["input_tokens"], r["seconds"], r["overhead_s"], saving))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
