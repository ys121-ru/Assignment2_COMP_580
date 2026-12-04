"""run.py -- drive Spartacus over one dataset under one of the four configurations.

    python3 run.py --dataset tickets --config baseline
    python3 run.py --dataset hosts   --config both --limit 5

Configs: baseline | task | content | both.  Results go to results/<dataset>/<config>.jsonl,
one line per task (pass, tool calls, model requests, input tokens, seconds, overhead).

Spartacus must be importable: `pip install -e /path/to/Spartacus`, or set SPARTACUS_HOME.
The key lives in ~/.config/spartacus/env as GEMINI_API_KEY=...
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(ROOT, "assignment2", "datasets")
sys.path.insert(0, ROOT)
if os.environ.get("SPARTACUS_HOME"):
    sys.path.insert(0, os.environ["SPARTACUS_HOME"])

from spartacus import Harness, provider  # noqa: E402

import content  # noqa: E402  (your content.py)
import policy   # noqa: E402  (your policy.py)

MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Follow INSTRUCTIONS.md in this directory. Solve the task in task.json "
          "and write answer.json. Do not write any other file.")
ENV_FILES = ("INSTRUCTIONS.md", "history.jsonl", "db.json")  # db.json: citations only


# --- rate limiting (free tier) -----------------------------------------------------------
# Wraps provider.complete from the outside (Spartacus itself is unchanged). Time spent
# waiting is collected in WAITED and subtracted from each task's measured seconds.
WAITED = [0.0]
_complete = provider.complete
_last_call = [0.0]


def throttled(min_interval, retries=10, pause=60):
    def complete(*args, **kwargs):
        gap = min_interval - (time.perf_counter() - _last_call[0])
        if gap > 0:                                   # stay under the requests-per-minute cap
            time.sleep(gap)
            WAITED[0] += gap
        for attempt in range(retries):
            _last_call[0] = time.perf_counter()
            try:
                return _complete(*args, **kwargs)
            except RuntimeError as error:
                if "HTTP 429" not in str(error) or attempt == retries - 1:
                    raise                             # not a rate limit, or a daily quota: give up
                print("  rate limited; waiting %ds (retry %d/%d)" % (pause, attempt + 1, retries - 1))
                time.sleep(pause)
                WAITED[0] += pause
    return complete


def load_verifier(dataset):
    """Import <dataset>/verify.py as a module; we call its grade(tid, answer)."""
    path = os.path.join(DATASETS, dataset, "verify.py")
    spec = importlib.util.spec_from_file_location("verify_" + dataset, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tasks(env):
    """Incoming tasks in stream order (seq), so 'duplicate of an earlier task' is meaningful."""
    folder = os.path.join(env, "incoming")
    tasks = [json.load(open(os.path.join(folder, f))) for f in os.listdir(folder) if f.endswith(".json")]
    return sorted(tasks, key=lambda t: t.get("seq", 0))


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def make_workdir(env, task):
    """A fresh directory holding exactly what the agent may see. Never hidden/."""
    work = tempfile.mkdtemp(prefix="a2-%s-" % task["tid"])
    for name in ENV_FILES:
        if os.path.exists(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), work)
    json.dump(task, open(os.path.join(work, "task.json"), "w"), indent=2)
    scenarios = os.path.join(env, "scenarios")
    if "scenario" in task and os.path.isdir(scenarios):  # corpus datasets: FLT1646 -> FLT-1646/
        match = [d for d in os.listdir(scenarios) if norm(d) == norm(task["scenario"])]
        if match:
            shutil.copytree(os.path.join(scenarios, match[0]), work, dirs_exist_ok=True)
    return work


def run_agent(work, use_content, max_turns):
    """Run Spartacus once in `work`; return (answer, metrics, content_overhead_s)."""
    stats = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def on_event(kind, payload):
        if kind == "assistant":
            stats["requests"] += 1
            stats["input_tokens"] += payload.get("usage", {}).get("input", 0)
            stats["output_tokens"] += payload.get("usage", {}).get("output", 0)
        elif kind == "tool_start":
            stats["tool_calls"] += 1

    reuse = content.ContentReuse() if use_content else None
    extra = reuse.wrap_tools(work) if reuse else None  # same names -> they replace the core tools
    agent = Harness(work, model=MODEL, extra_tools=extra, on_event=on_event,
                    max_turns=max_turns, persist=False, enable_subagents=False)
    try:
        agent.run(PROMPT)
    except Exception as error:  # an API failure is a failed task, not a dead run
        stats["error"] = "%s: %s" % (type(error).__name__, error)
    try:
        answer = json.load(open(os.path.join(work, "answer.json")))
    except Exception:
        answer = None
    return answer, stats, (reuse.overhead if reuse else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", choices=["baseline", "task", "content", "both"], default="baseline")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (0 = all)")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--rpm", type=float, default=0,
                    help="max model requests per minute (free tier); 0 = no pacing")
    ap.add_argument("--fresh", action="store_true",
                    help="discard this config's earlier results instead of resuming them")
    args = ap.parse_args(argv)

    provider.complete = throttled(60.0 / args.rpm if args.rpm else 0.0)
    env = os.path.join(DATASETS, args.dataset, "env")
    verifier = load_verifier(args.dataset)
    tasks = load_tasks(env)[: args.limit or None]
    use_task = args.config in ("task", "both")
    use_content = args.config in ("content", "both")
    reuse = policy.TaskReusePolicy(args.dataset, env) if use_task else None

    os.makedirs(os.path.join(args.out, args.dataset), exist_ok=True)
    out_path = os.path.join(args.out, args.dataset, args.config + ".jsonl")
    # Resume: keep tasks already recorded (e.g. before a quota stop) and skip them.
    done = {}
    if os.path.exists(out_path) and not args.fresh:
        done = {r["tid"]: r for r in map(json.loads, open(out_path)) if "tid" in r}
        for task in tasks:  # rebuild the reuse index exactly as the first run had it
            r = done.get(task["tid"])
            if reuse and r and r["pass"] and not r["reused"] and r.get("answer") is not None:
                reuse.add(task, r["answer"])
        if done:
            print("resuming: %d tasks already in %s (use --fresh to start over)" % (len(done), out_path))
    passed = sum(r["pass"] for r in done.values())
    with open(out_path, "a" if done else "w") as out:
        for i, task in enumerate(tasks, 1):
            if task["tid"] in done:
                continue
            start, waited0 = time.perf_counter(), WAITED[0]
            row = {"tid": task["tid"], "reused": False, "requests": 0, "tool_calls": 0,
                   "input_tokens": 0, "output_tokens": 0, "lookup_s": 0.0, "content_s": 0.0}

            answer = None
            if reuse:                                   # 1. task-level reuse
                t = time.perf_counter()
                answer = reuse.lookup(task)
                row["lookup_s"] = time.perf_counter() - t
                row["reused"] = answer is not None

            if answer is None:                          # 2. otherwise run the agent
                work = make_workdir(env, task)
                answer, stats, row["content_s"] = run_agent(work, use_content, args.max_turns)
                shutil.rmtree(work, ignore_errors=True)
                if "error" in stats:  # quota / network / key problem: not a real FAIL, stop here
                    print("API error on %s, stopping (task not recorded): %s" % (task["tid"], stats["error"]))
                    print("Results so far are kept in %s; rerun the same command later to resume."
                          % out_path)
                    return
                row.update(stats)

            checks = verifier.grade(task["tid"], answer)  # 3. verify
            row["pass"] = all(ok for ok, _ in checks.values())
            row["answer"] = answer
            if reuse and row["pass"] and not row["reused"]:
                reuse.add(task, answer)                 # 4. index only verified answers

            row["wait_s"] = WAITED[0] - waited0           # rate-limit pauses, excluded below
            row["seconds"] = time.perf_counter() - start - row["wait_s"]
            passed += row["pass"]
            out.write(json.dumps(row) + "\n")
            out.flush()
            print("[%d/%d] %s %s%s tools=%d req=%d in_tok=%d %.1fs" % (
                i, len(tasks), task["tid"], "PASS" if row["pass"] else "FAIL",
                " (reused)" if row["reused"] else "", row["tool_calls"], row["requests"],
                row["input_tokens"], row["seconds"]))
    print("accuracy %d/%d -> %s" % (passed, len(tasks), out_path))


if __name__ == "__main__":
    main()
