# COMP 480/580 Assignment 2: MinHash for Efficient Agent Trajectories

Yu-Ching Shen

This repository adds MinHash-based reuse to the [Spartacus](https://github.com/sahiljoshi515/Spartacus)
agent on the ten Assignment 2 datasets. The harness, datasets and verifiers are unchanged.

## Files

| File | What it does |
|---|---|
| `minhash.py` | Three-word shingles, 128 MurmurHash3 hash functions (seeds 0–127), estimated Jaccard, and LSH banding (32 bands × 4 rows). |
| `policy.py` | Task-level reuse: before the agent runs, look up a verified answer for an equivalent earlier task. |
| `content.py` | Content-level reuse: replace a near-duplicate tool output with the exact line differences from an earlier one. |
| `run.py` | Runs one dataset under one configuration and writes per-task metrics. |
| `summarize.py` | Collects all results into one table (`results/summary.csv`). |

## Method

**Task-level reuse (`policy.py`).** History records (and later, every agent answer that passed the
verifier) are indexed by the MinHash signature of the dataset's similarity text (the
`text_for_similarity` field in each `MANIFEST.json`). For an incoming task, LSH returns candidates,
and an answer is reused only if both hold:

1. estimated Jaccard ≥ threshold (default 0.8), and
2. the key fields match after normalisation, following the "Validation" section of each
   dataset's `INSTRUCTIONS.md`:

| Dataset | Fields that must match |
|---|---|
| tickets | product, error code, platform |
| bugs | exception, top frame, version series (major.minor) |
| docs | identifier in the title and status class in the body |
| citations | DOI, title, authors (in order), venue, year |
| hosts, configs, code, threads, revisions, logs | scenario, kind, target |

Similarity alone is not enough: hard negatives look almost the same but have a different answer.
When in doubt the policy declines, which costs only an agent run, never accuracy.
`hidden/` is never read by `policy.py` or `content.py`.

**Content-level reuse (`content.py`).** The `read_file`, `grep` and `bash` tools are replaced (through
`Harness(extra_tools=...)`, with no change to Spartacus) by wrappers that pass each output through
`process()`:

1. Outputs under 500 characters are returned unchanged.
2. The output's signature (digits masked, so changed numbers don't hide a near-duplicate) is
   looked up in LSH among earlier outputs of the same task that the model saw in full.
3. For the most similar one (estimated Jaccard ≥ 0.7), `difflib` computes the exact changed, added
   and removed lines. If that `[reuse]` message is under 50% of the original, it is sent instead;
   otherwise the original output is sent.

Every differing line is kept verbatim, so numbers, identifiers and configuration values are
preserved. Diffs are only made against outputs sent in full, so the model never has to chain
two diffs.

## Setup

Linux, macOS or WSL (the agent's `bash` tool needs a Unix shell). Python 3.9+.

```sh
git clone https://github.com/sahiljoshi515/Spartacus
pip install -e Spartacus mmh3
mkdir -p ~/.config/spartacus
echo "GEMINI_API_KEY=<your key>" > ~/.config/spartacus/env
```

## Reproducing the experiments

All commands run from the repository root. Model: `gemini-3.5-flash-lite`, the same prompt for all
configurations, at most 30 turns per task.

```sh
# one dataset, one configuration (baseline | task | content | both)
python3 run.py --dataset tickets --config baseline

# all experiments
for d in tickets bugs docs citations hosts configs code logs; do
  for c in baseline task content both; do
    python3 run.py --dataset $d --config $c
  done
done

# results table
python3 summarize.py
```

- `--limit N` runs only the first N tasks (for a quick test).
- `--rpm N` keeps model calls under N requests per minute (free tier). A rate-limit error waits 60 s
  and retries; that waiting is recorded as `wait_s` and excluded from `seconds`.
- Tasks run in stream order (`seq`), so a task can reuse the verified answer of an earlier task.
- If the API fails (for example a free-tier quota limit), `run.py` stops instead of recording a fake
  failure. Rerunning the same command resumes after the last recorded task (the task-reuse index is
  rebuilt from the recorded verified answers); `--fresh` starts that configuration over.

Each run writes `results/<dataset>/<config>.jsonl`, one line per task: `pass`, `reused`,
`tool_calls`, `requests`, `input_tokens`, `output_tokens`, `seconds` (end to end, including
MinHash), `lookup_s` (task-reuse overhead) and `content_s` (content-reuse overhead).

## Randomness

MinHash uses MurmurHash3 with fixed seeds 0–127, so signatures are identical on every run. The
only nondeterminism is the model's own output.
