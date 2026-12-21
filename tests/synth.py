"""Synthetic runs for statistical tests: each trace's final answer is 'ok' (truly passes) or 'bad'."""

from __future__ import annotations

from typing import Any

from calibragate.model import OP, OUTPUT_MESSAGES, RunSet, Span, Trace


def grade(input: Any = None, output: str = "", expected: Any = None) -> dict[str, Any]:
    """A perfect grader for synthetic answers."""
    return {"pass": output.strip().endswith("ok"), "reason": "synthetic"}


def run(label: str, outcomes: dict[str, list[bool]]) -> RunSet:
    traces = []
    for case, reps in outcomes.items():
        for r, ok in enumerate(reps):
            tid = f"{label}-{case}-{r}"
            # distinct text per version and repeat so labels are keyed to one item
            text = f"{label} {case} {r} {'ok' if ok else 'bad'}"
            root = Span(span_id=f"{tid}-s", trace_id=tid, parent_id=None, name="agent",
                        attributes={OP: "invoke_agent", OUTPUT_MESSAGES: text}, start_ns=0, end_ns=1_000_000)
            traces.append(Trace(trace_id=tid, case_id=case, repeat=r, spans=[root], input={"case": case}))
    return RunSet(label=label, traces=traces)
