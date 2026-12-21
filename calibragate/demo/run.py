"""Build the complete demo: two recorded versions, a mined contract, a calibration set, sampled labels,
counterfactual blame, and the report. Labels come from a simulated annotator (the ground-truth function)."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import contract as contract_mod
from ..blame import counterfactual_blame, judge_all
from ..evaluate import Config, calibrate, evaluate
from ..judge import Judge
from ..labels import Label, append_labels, load_labels, sample_items
from ..model import canonical_json, read_json
from ..runner import record
from . import agent as A

CONFIG = """# CalibraGate grading rules for the demo. Paths are relative to this file (evals/).
title = "Acme support agent · PR #142 “Cut token cost ~30%”"
profile = "dangerous"            # 3-point tolerance, one-sided α = 2.5%; NOT_ENOUGH_EVIDENCE blocks
estimand = "suite"               # the change on these 60 cases; repeats sharpen it
floor = 80                       # the PR's true pass rate must also stay above 80%
cases = "cases.jsonl"
contract = "contract.yaml"
labels = "labels.jsonl"
judgments = "judgments.jsonl"
calibration = "calibration.json"
agent = "calibragate.demo.agent:support_v2"

[grader]
type = "python"                  # the demo's simulated LLM grader; use type = "llm" for a real one
function = "calibragate.demo.agent:grade"
probes = { sample = 12, max_flip_rate = 0.10 }

[pricing]                        # USD per million tokens
"acme-large-4" = { input = 3.0, output = 15.0 }
"acme-small-2" = { input = 0.25, output = 1.25 }
"""


def build_demo(out: str | Path, repeats: int = 3, label_budget: int = 48, calib_items: int = 90,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    evals = out / "evals"
    evals.mkdir(exist_ok=True)
    for stale in ("labels.jsonl", "judgments.jsonl", "calibration.json", "probes.json"):
        p = evals / stale
        if p.exists():
            p.unlink()
    cases = A.make_cases()
    (evals / "cases.jsonl").write_text("\n".join(canonical_json(c) for c in cases) + "\n", encoding="utf-8")
    (evals / "gate.toml").write_text(CONFIG, encoding="utf-8")
    cfg = Config.load(evals / "gate.toml")

    log(f"recording main (v1): {len(cases)} cases x {repeats} repeats")
    base = record(A.support_v1, cases, "main", repeats)
    base.meta.update(agent="calibragate.demo.agent:support_v1", git_branch="main", git_sha="9c1e4fa")
    log("recording the pull request (v2)")
    cand = record(A.support_v2, cases, "pr-142", repeats)
    cand.meta.update(agent="calibragate.demo.agent:support_v2", git_branch="pr-142-cut-token-cost", git_sha="f3b7d20")
    base.save(out / "baseline.jsonl")
    cand.save(out / "candidate.jsonl")

    judge = Judge(cfg.judge, cfg.judgments)
    verdicts = judge_all(judge, [base, cand])

    log("mining the behavioural contract from main's passing runs")
    passed = {(t.case_id, t.repeat) for t in base.traces if verdicts[t.trace_id].passed}
    contract = contract_mod.mine(base, passed)
    assert cfg.contract and cfg.labels and cfg.calibration  # set by the demo's gate.toml
    Path(cfg.contract).write_text(contract_mod.dump(contract), encoding="utf-8")

    log(f"simulated annotator labels {calib_items} historical items for calibration")
    rng = random.Random(5)
    items = rng.sample(base.traces, min(calib_items, len(base.traces)))
    append_labels(cfg.labels, [Label(key=t.item_key, human=int(A.truth(t.input, t.output_text, t.expected)),
                                     case_id=t.case_id, repeat=t.repeat, input=t.input, output=t.output_text,
                                     expected=t.expected, by="simulated-annotator", ts=time.time()) for t in items])
    calibrate(judge, load_labels(cfg.labels), cfg.calibration)

    log(f"active sampling: {label_budget} items across both runs (Neyman allocation, blind)")
    quality_doc = read_json(cfg.calibration)
    from ..evaluate import _quality_from

    queue = sample_items(base, cand, verdicts, label_budget, _quality_from(quality_doc), seed=42)
    append_labels(cfg.labels, [Label(key=q["trace"].item_key,
                                     human=int(A.truth(q["trace"].input, q["trace"].output_text, q["trace"].expected)),
                                     case_id=q["trace"].case_id, repeat=q["trace"].repeat, run_id=q["run_id"],
                                     pi=q["pi"], input=q["trace"].input, output=q["trace"].output_text,
                                     expected=q["trace"].expected, by="simulated-annotator", ts=time.time())
                               for q in queue])

    log("counterfactual blame: replaying the PR with each changed step restored to main's output")
    blame = counterfactual_blame(base, cand, A.support_v2, {c["id"]: c for c in cases}, judge, verdicts,
                                 allow_live=True)

    log("evaluating")
    result = evaluate(base, cand, cfg, judge, load_labels(cfg.labels), blame=blame)
    # ground truth is known in the demo: show it next to every estimator
    truth = {}
    for run, key in ((base, "base"), (cand, "cand")):
        by = run.by_case()
        rates = [sum(A.truth(t.input, t.output_text, t.expected) for t in ts) / len(ts) for ts in by.values()]
        truth[key] = sum(rates) / len(rates)
    result["ground_truth"] = {"base": truth["base"], "cand": truth["cand"], "delta": truth["cand"] - truth["base"],
                              "note": "known only because the demo's annotator is simulated"}
    from ..gvr import build_record

    gvr_record = build_record(result, kind="demo", command=["calibragate", "demo"])
    result["gvr"] = {"id": gvr_record["id"], "digest": gvr_record["integrity"]["digest"]}
    (out / "gvr.json").write_text(json.dumps(gvr_record, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    from ..report import render_html, render_markdown

    (out / "report.html").write_text(render_html(result), encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(result), encoding="utf-8")
    log(f"done in {time.time() - t0:.1f}s")
    return result
