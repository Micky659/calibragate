"""Human labels: calibration sets, active label sampling for a run, a blind terminal labeller, CSV round-trips.

Two kinds of label live in one JSONL file:

* calibration labels (`run_id` empty): any judged items, used to measure the judge's sensitivity and specificity.
* sample labels (`run_id` set, `pi` set): items drawn from one specific run with known inclusion probability.
  Only these feed the PPI estimator, because only they make it unbiased for that run.

Labels are keyed by `item_key` = hash(case input, final output): a label is about what the agent said, so it
applies wherever the same output appears again.
"""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model import RunSet, Trace, iter_jsonl
from .stats import inclusion_probabilities


@dataclass
class Label:
    key: str
    human: int
    case_id: str = ""
    repeat: int = 0
    run_id: str = ""
    pi: float | None = None
    input: Any = None
    output: str = ""
    expected: Any = None
    note: str = ""
    by: str = ""
    ts: float = 0.0


def load_labels(path: str | Path | None) -> list[Label]:
    if not path:
        return []
    out = []
    for d in iter_jsonl(path):
        if d.get("human") in (0, 1):
            out.append(Label(**{k: v for k, v in d.items() if k in Label.__dataclass_fields__}))
    return out


def append_labels(path: str | Path, labels: list[Label]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for lab in labels:
            f.write(json.dumps(asdict(lab), ensure_ascii=False) + "\n")


def sample_items(base: RunSet, cand: RunSet, verdicts: dict[str, Any], budget: int, quality: Any = None,
                 seed: int = 0, which: str = "both") -> list[dict[str, Any]]:
    """Draw a Poisson sample from each run with Neyman-allocated inclusion probabilities.

    Disagreements between the versions on the same case carry the information about the difference, so their
    weight is doubled. Returns queue entries with the probability each item had of being drawn."""
    e_pass = e_fail = 0.12
    if quality is not None and quality.m0 and quality.m1:
        e_pass = max(0.02, 1 - quality.q1)
        e_fail = max(0.02, 1 - quality.q0)
    rng = random.Random(seed or 1)
    queue = []
    runs = [r for r, name in ((base, "base"), (cand, "cand")) if which in ("both", name)]
    per_run = max(1, budget // len(runs))
    other = {id(base): cand, id(cand): base}
    for run in runs:
        traces = run.traces
        f = np.array([1.0 if verdicts[t.trace_id].passed else 0.0 for t in traces])
        boost = np.ones(len(traces))
        for i, t in enumerate(traces):
            o = other[id(run)].get(t.case_id, t.repeat) or other[id(run)].get(t.case_id, 0)
            if o is not None and verdicts.get(o.trace_id) and verdicts[o.trace_id].passed != verdicts[t.trace_id].passed:
                boost[i] = 2.0
        # stratum error: for a pass verdict the residual is wrong when truth is fail, i.e. 1 - precision
        pi = inclusion_probabilities(f, per_run, error_given_pass=e_fail, error_given_fail=e_pass, boost=boost)
        for t, p in zip(traces, pi, strict=False):
            if rng.random() < p:
                queue.append({"run_id": run.run_id, "run_label": run.label, "trace": t, "pi": float(p)})
    rng.shuffle(queue)  # blind: no grouping by version
    return queue


def label_interactively(queue: list[dict[str, Any]], out_path: str | Path, show_judge: bool = False,
                        verdicts: dict[str, Any] | None = None, by: str = "") -> int:
    """Blind labelling in the terminal: the version and (by default) the judge's verdict are hidden."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt

    console = Console()
    done = 0
    for i, item in enumerate(queue, 1):
        t: Trace = item["trace"]
        console.rule(f"[bold]item {i} of {len(queue)}[/]  ·  case {t.case_id}")
        console.print(Panel(str(t.input), title="task", border_style="cyan"))
        if t.expected is not None:
            console.print(Panel(str(t.expected), title="reference", border_style="blue"))
        console.print(Panel(t.output_text or f"(no output) {t.error or ''}", title="agent response",
                            border_style="white"))
        if show_judge and verdicts:
            v = verdicts[t.trace_id]
            console.print(f"[dim]judge: {'pass' if v.passed else 'fail'} — {v.reason}[/]")
        choice = Prompt.ask("[b]p[/]ass / [b]f[/]ail / [b]s[/]kip / [b]q[/]uit", choices=["p", "f", "s", "q"],
                            default="s")
        if choice == "q":
            break
        if choice == "s":
            continue
        note = Prompt.ask("note (optional)", default="")
        append_labels(out_path, [Label(key=t.item_key, human=1 if choice == "p" else 0, case_id=t.case_id,
                                       repeat=t.repeat, run_id=item["run_id"], pi=item["pi"], input=t.input,
                                       output=t.output_text, expected=t.expected, note=note, by=by, ts=time.time())])
        done += 1
    return done


def export_csv(queue: list[dict[str, Any]], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "run_id", "pi", "case_id", "repeat", "input", "reference", "response", "human (1=pass,0=fail)",
                    "note"])
        for item in queue:
            t: Trace = item["trace"]
            w.writerow([t.item_key, item["run_id"], f"{item['pi']:.6f}", t.case_id, t.repeat,
                        t.input if isinstance(t.input, str) else json.dumps(t.input),
                        "" if t.expected is None else str(t.expected), t.output_text, "", ""])


def import_csv(path: str | Path, out_path: str | Path, by: str = "") -> int:
    labels = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = (row.get("human (1=pass,0=fail)") or row.get("human") or "").strip().lower()
            if value not in ("1", "0", "pass", "fail"):
                continue
            labels.append(Label(key=row["key"], human=1 if value in ("1", "pass") else 0, case_id=row.get("case_id", ""),
                                repeat=int(row.get("repeat") or 0), run_id=row.get("run_id", ""),
                                pi=float(row["pi"]) if row.get("pi") else None, input=row.get("input"),
                                output=row.get("response", ""), note=row.get("note", ""), by=by, ts=time.time()))
    append_labels(out_path, labels)
    return len(labels)
