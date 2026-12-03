"""policy.py -- task-level reuse.

run.py calls exactly three things:
    p = TaskReusePolicy(dataset, env_dir)   # once per run; index history.jsonl here
    p.lookup(task) -> answer dict or None    # before the agent; None = run the agent
    p.add(task, answer)                      # after the verifier PASSED a fresh answer

Reuse needs BOTH: MinHash similarity >= threshold (same story) AND _valid (same key fields,
the "Validation" rule in each dataset's INSTRUCTIONS.md). When unsure, _valid returns False:
that only costs an agent run, never a wrong answer.
"""

import json
import os
import re

from minhash import LSH, Jaccard_sim, signature  # your minhash.py

CORPUS = {"hosts", "configs", "code", "threads", "revisions", "logs"}

# Text to shingle per dataset (from each MANIFEST.json "text_for_similarity").
TEXT_FIELDS = {"tickets": ("subject", "body"),
               "bugs": ("title", "body", "stacktrace"),
               "docs": ("title", "body"),
               "citations": ("raw",)}          # the comma makes it a tuple, not a string
# corpus datasets fall back to ("subject", "body")

# docs: status words per class, copied from docs/env/INSTRUCTIONS.md "Categories".
# Stems, so any inflection matches (approve, approved, approval...).
DOC_STATUS = {"request": [r"\brequest", r"\bpending"],
              "approved": [r"\bapprov", r"\bauthori[sz]"],
              "rejected": [r"\breject", r"\bdeclin"],
              "open": [r"\bongoing", r"\bunder investigation"],
              "resolved": [r"\bresolv", r"\bclos"],
              "draft": [r"\bdraft", r"\bfor comment"],
              "final": [r"\beffective", r"\bin force"]}
DOC_ID = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)


def norm(x):                      # "E-1042", "e1042", "FLT-1646" -> "E1042", "FLT1646"
    return re.sub(r"[^A-Z0-9]", "", str(x).upper())


def norm_version(x):              # "3.1.2", "v3.1.4", "3.1.2 (build 77)" -> "3.1"
    m = re.search(r"(\d+)\.(\d+)", str(x))
    return m.group(0) if m else norm(x)


def norm_topframe(x):             # "lattice/net/http.py::fetch:42" -> "lattice.net.http.fetch"
    x = str(x).strip().lower()
    x = x.replace(".py::", ".").replace("::", ".").replace("/", ".")
    return re.sub(r":\d+$", "", x)    # line numbers are not part of the frame


def doc_id(rec):                  # "CHG-3397: Message Broker change memo" -> "CHG3397"
    m = DOC_ID.search(rec.get("title", ""))
    return norm(m.group(0)) if m else None


def doc_status(rec):
    """The one status class whose words appear in the body; 'none' for release notes;
    None (= unsure, do not reuse) if words of two classes appear."""
    body = " ".join(rec.get("body", "").lower().split())   # "under\ninvestigation" -> one line
    found = {cls for cls, pats in DOC_STATUS.items() if any(re.search(p, body) for p in pats)}
    if not found:
        return "none"
    return found.pop() if len(found) == 1 else None


def norm_title(t):                # punctuation and case are free
    return " ".join(re.findall(r"[a-z0-9]+", str(t).lower()))


def norm_author(name):            # "Priya Nair", "Nair, Priya", "P. Nair" -> ("nair", "p")
    name = str(name).strip()
    if "," in name:
        surname, given = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return norm_title(surname), norm_title(given)[:1]


def norm_doi(d):                  # "https://doi.org/10.1/X", "doi:10.1/x" -> "10.1/x"
    d = str(d or "").strip().lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d)
    return re.sub(r"^doi:\s*", "", d).rstrip(". ")


def citation_key(c):              # the five graded values; a missing DOI is ""
    return (norm_doi(c.get("doi")),
            norm_title(c.get("title")),
            tuple(norm_author(a) for a in c.get("authors", [])),   # ORDER matters: not a set
            str(c.get("venue", "")).strip().lower(),
            str(c.get("year")))


class TaskReusePolicy:
    def __init__(self, dataset, env_dir, threshold=0.8):
        self.dataset = dataset
        self.threshold = threshold
        self.lsh = LSH(bands=32, rows=4)
        self.records = {}                      # key -> (record, answer, signature)
        for line in open(os.path.join(env_dir, "history.jsonl")):
            rec = json.loads(line)
            self._index(rec["hid"], rec, self._answer_of(rec))

    def _text(self, rec):
        return "\n".join(str(rec.get(f, "")) for f in TEXT_FIELDS.get(self.dataset, ("subject", "body")))

    def _answer_of(self, rec):
        if self.dataset == "tickets":
            return {"resolution_id": rec["resolution_id"]}
        if self.dataset == "bugs":
            return {"component": rec["component"], "root_cause": rec["root_cause"]}
        if self.dataset == "docs":
            return {"category": rec["category"], "duplicate_of": rec["hid"]}
        if self.dataset == "citations":
            return rec["verdict"]
        return rec["answer"]                   # corpus datasets

    def _index(self, key, rec, answer):
        sig = signature(self._text(rec))
        self.records[key] = (rec, answer, sig)
        self.lsh.insert(key, sig)

    def _valid(self, task, rec):
        if self.dataset == "tickets":
            return all(norm(task.get(f)) == norm(rec.get(f))
                       for f in ("product", "error_code", "platform"))
        if self.dataset == "bugs":
            return (norm(task.get("exception")) == norm(rec.get("exception"))
                    and norm_topframe(task.get("top_frame")) == norm_topframe(rec.get("top_frame"))
                    and norm_version(task.get("version")) == norm_version(rec.get("version")))
        if self.dataset == "docs":
            status = doc_status(task)
            return (doc_id(task) is not None and doc_id(task) == doc_id(rec)
                    and status is not None and status == doc_status(rec))
        if self.dataset == "citations":
            return citation_key(task["citation"]) == citation_key(rec["citation"])
        if self.dataset in CORPUS:
            return all(norm(task.get(f)) == norm(rec.get(f))
                       for f in ("scenario", "kind", "target"))
        return False                           # unknown dataset: never reuse

    def lookup(self, task):
        sig = signature(self._text(task))
        best, best_sim = None, 0.0
        for key in self.lsh.query(sig):        # LSH -> candidates only
            rec, answer, rsig = self.records[key]
            sim = Jaccard_sim(sig, rsig)       # estimated Jaccard
            if sim >= self.threshold and self._valid(task, rec) and sim > best_sim:
                best, best_sim = answer, sim
        return best

    def add(self, task, answer):
        self._index(task["tid"], task, answer)
