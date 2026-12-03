"""content.py -- content-level reuse within one agent trajectory.

Harness(extra_tools=...) lets a tool with the same name as a core tool replace it, so we wrap
the core read_file/grep/bash and pass every output through process() before the model sees it.
A fresh ContentReuse is created per task.

process(): MinHash + LSH pick the most similar earlier output that the model saw IN FULL;
difflib computes the EXACT line differences; if that diff is much shorter, the model gets
    [reuse] <this output> = <earlier output> with these changes: ...
otherwise it gets the original output. No line is ever dropped: every changed, added and
removed line appears verbatim, so numbers, identifiers and config values are preserved.
"""

import difflib
import re
import time

from spartacus.tools import Tool, core_tools
from minhash import LSH, Jaccard_sim, signature

WRAPPED = ("read_file", "grep", "bash")
MIN_CHARS = 500        # shorter outputs are not worth folding
THRESHOLD = 0.7        # estimated Jaccard (numbers masked) to consider an earlier output
MAX_RATIO = 0.5        # fold only if the [reuse] message is < 50% of the original
NUMBERED = re.compile(r"^\d+\t")   # read_file prefixes every line with "N<TAB>"


def mask(text):
    """For similarity only: 'used_pct=46' and 'used_pct=87' shingle the same."""
    return re.sub(r"\d+", "0", text)


def strip_numbers(text):
    """read_file lines without their 'N\\t' prefix, so one inserted line doesn't shift them all."""
    return [NUMBERED.sub("", line) for line in text.splitlines()]


class ContentReuse:
    def __init__(self):
        self.seen = []        # dicts: label, text, sig, full (did the model see it complete?)
        self.overhead = 0.0   # seconds spent in process(); run.py reports it
        self.lsh = LSH(bands=32, rows=4)
        self.folded = 0       # how many outputs were replaced by a [reuse] diff
        self.saved_chars = 0

    def wrap_tools(self, workdir):
        wrapped = []
        for t in core_tools(workdir):
            if t.name in WRAPPED:
                wrapped.append(Tool(t.name, t.spec, self._wrap(t)))
        return wrapped

    def _wrap(self, t):
        def run(**kwargs):
            output = t.run(**kwargs)
            start = time.perf_counter()
            try:
                return self.process(t.name, kwargs, str(output))
            finally:
                self.overhead += time.perf_counter() - start
        return run

    def process(self, tool_name, args, output):
        """Return what the model should see instead of `output`."""
        if len(output) < MIN_CHARS:
            return output

        label = "%s %s" % (tool_name, " ".join("%s=%s" % kv for kv in sorted(args.items())))
        sig = signature(mask(output))

        # 1. most similar earlier output that the model saw in full
        best, best_sim = None, 0.0
        for i in self.lsh.query(sig):
            sim = Jaccard_sim(sig, self.seen[i]["sig"])
            if sim >= THRESHOLD and sim > best_sim:
                best, best_sim = i, sim

        # 2. exact diff against it; use it only if it is much shorter
        if best is not None:
            message = self._diff_message(label, self.seen[best], output)
            if len(message) < MAX_RATIO * len(output):
                self.seen.append({"label": label, "text": output, "sig": sig, "full": False})
                # not inserted into LSH: later outputs must not reference a folded one
                self.folded += 1
                self.saved_chars += len(output) - len(message)
                return message

        # 3. fallback: send in full, and make it available as a future reference
        self.seen.append({"label": label, "text": output, "sig": sig, "full": True})
        self.lsh.insert(len(self.seen) - 1, sig)
        return output

    def _diff_message(self, label, base, output):
        """'[reuse]' header + every line that differs, verbatim, with this output's line numbers."""
        old, new = strip_numbers(base["text"]), strip_numbers(output)
        lines = ["[reuse] `%s` = earlier output of `%s` with these line changes "
                 "(N: new text of line N; N<M: line N replaces earlier line M; +N: added line N; "
                 "-M: earlier line M is absent here):" % (label, base["label"])]
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == "equal":
                continue
            pairs = min(i2 - i1, j2 - j1)          # old lines rewritten in place
            for k in range(pairs):
                j, i = j1 + k + 1, i1 + k + 1
                lines.append("%d: %s" % (j, new[j - 1]) if i == j else "%d<%d: %s" % (j, i, new[j - 1]))
            for j in range(j1 + pairs, j2):         # extra new lines
                lines.append("+%d: %s" % (j + 1, new[j]))
            for i in range(i1 + pairs, i2):         # extra old lines: gone in this output
                lines.append("-%d: %s" % (i + 1, old[i]))
        lines.append("[end reuse] every other line is exactly as in `%s`." % base["label"])
        return "\n".join(lines)
