"""Calibration Label Records (CLR v0): one record per human label, in a form other tools can read and check.

A CLR says which item was labelled (by digest, with the arm hidden from the annotator), what the grader said,
what the person said (pass, fail, indeterminate, or a set of acceptable responses), with which inclusion probability
the sampler drew it and from which seed, who labelled it and whether that person wrote the change, and it chains to
the previous label so a label history cannot be edited silently.

`export` turns a CalibraGate labels file into CLRs; `validate` checks CLRs against `schemas/clr-v0.schema.json`
(with jsonschema if installed, else with the built-in checks below, which cover every required field and enum).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

CLR_VERSION = "0"
SCHEMA = Path(__file__).resolve().parent / "schemas" / "clr-v0.schema.json"  # shipped copy of schemas/
REQUIRED = ("clr_version", "item_id", "trace_digest", "arm", "judge_verdict", "human_label", "rubric_version",
            "inclusion_prob", "sampling_seed", "drawn_by", "annotator", "is_change_author", "anchor", "labelled_at",
            "time_spent_s", "surface", "prev_label_digest")
HUMAN = ("pass", "fail", "indeterminate")
SURFACES = ("cli", "web", "pr_comment", "csv", "langfuse", "langsmith", "import")


def _digest(obj: Any) -> str:
    from .gvr import canonicalize

    return "sha256:" + hashlib.sha256(canonicalize(obj).encode("utf-8")).hexdigest()


def record_digest(rec: dict[str, Any]) -> str:
    return _digest({k: v for k, v in rec.items() if k not in ("signature", "digest")})


def from_label(lab: Any, judge_verdict: bool | None, prev: str | None, rubric_version: str | None = None,
               drawn_by: str = "calibragate.sample", surface: str = "cli", change_author: str | None = None,
               anchor: bool = False, time_spent_s: float | None = None) -> dict[str, Any]:
    if lab.human is None:
        human: Any = "indeterminate"
    else:
        human = "pass" if lab.human else "fail"
    rec = {
        "clr_version": CLR_VERSION,
        "item_id": lab.key,
        "trace_digest": _digest({"case": lab.case_id, "repeat": lab.repeat, "run": lab.run_id, "output": lab.output}),
        "arm": "hidden",  # the annotator never saw which version produced the answer
        "judge_verdict": None if judge_verdict is None else ("pass" if judge_verdict else "fail"),
        "human_label": human,
        "rubric_version": rubric_version,
        "inclusion_prob": lab.pi,
        "sampling_seed": lab.seed,
        "drawn_by": drawn_by,
        "annotator": lab.by or "unknown",
        "is_change_author": bool(change_author) and lab.by == change_author,
        "anchor": anchor,
        "labelled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(lab.ts or time.time())),
        "time_spent_s": time_spent_s,
        "surface": surface,
        "prev_label_digest": prev,
    }
    rec["digest"] = record_digest(rec)
    return rec


def export(labels_path: str | Path, out: str | Path, verdicts: dict[str, bool] | None = None,
           rubric_version: str | None = None, surface: str = "cli", change_author: str | None = None) -> int:
    """Write the labels file as a chained CLR JSONL; returns the number of records."""
    from .labels import load_labels

    prev: str | None = None
    n = 0
    with Path(out).open("w", encoding="utf-8") as f:
        for lab in load_labels(labels_path):
            rec = from_label(lab, (verdicts or {}).get(lab.key), prev, rubric_version, surface=surface,
                             change_author=change_author)
            prev = rec["digest"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def _check(rec: dict[str, Any]) -> list[str]:
    errs = [f"missing {k}" for k in REQUIRED if k not in rec]
    if rec.get("clr_version") != CLR_VERSION:
        errs.append("clr_version must be '0'")
    hl = rec.get("human_label")
    if not (hl in HUMAN or (isinstance(hl, dict) and isinstance(hl.get("response_set"), list))):
        errs.append("human_label must be pass, fail, indeterminate or {response_set: [...]}")
    if rec.get("arm") not in ("hidden", "base", "cand"):
        errs.append("arm must be hidden (or base/cand after unblinding)")
    if rec.get("judge_verdict") not in ("pass", "fail", None):
        errs.append("judge_verdict must be pass, fail or null")
    p = rec.get("inclusion_prob")
    if p is not None and not (isinstance(p, (int, float)) and 0 < p <= 1):
        errs.append("inclusion_prob must be in (0, 1]")
    if rec.get("surface") not in SURFACES:
        errs.append(f"surface must be one of {', '.join(SURFACES)}")
    if "digest" in rec and rec["digest"] != record_digest(rec):
        errs.append("digest does not match the record (edited?)")
    return errs


def validate(path: str | Path) -> list[str]:
    """Problems in a CLR JSONL file: schema errors per line, and breaks in the label chain."""
    problems: list[str] = []
    schema = json.loads(SCHEMA.read_text(encoding="utf-8")) if SCHEMA.exists() else None
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    prev: str | None = None
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as exc:
            problems.append(f"{path}:{i}: not JSON ({exc})")
            continue
        problems += [f"{path}:{i}: {e}" for e in _check(rec)]
        if jsonschema is not None and schema is not None:
            for e in jsonschema.Draft202012Validator(schema).iter_errors(rec):
                problems.append(f"{path}:{i}: schema: {e.message}")
        if rec.get("prev_label_digest") != prev:
            problems.append(f"{path}:{i}: prev_label_digest does not name the record before it")
        prev = rec.get("digest")
    return problems
