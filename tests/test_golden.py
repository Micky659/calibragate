"""Golden path: framework detection, grader choice and grader.lock, suite importers, `check --model`, the `cg x` alias."""

from __future__ import annotations

import json
from pathlib import Path

from calibragate import golden
from calibragate.cli import main
from calibragate.protocol import ProtocolDiff


def test_detects_framework_and_entry_point(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["langgraph>=0.3", "openai"]\n')
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "graph.py").write_text("from langgraph.graph import StateGraph\n\ndef run_agent(q):\n"
                                               "    return q\n")
    d = golden.detect(tmp_path)
    assert d.framework == "langgraph" and d.agent == "app.graph:run_agent" and "openai" in d.providers


def test_draft_cases_are_skipped_until_written(tmp_path: Path):
    import yaml

    from calibragate.model import load_cases

    text = golden.draft_cases()
    assert len(yaml.safe_load(text)["cases"]) == 10
    (tmp_path / "cases.yaml").write_text(text, encoding="utf-8")
    assert load_cases(tmp_path / "cases.yaml") == []


def test_grader_choice_prefers_cheapest_effective_label():
    best, table = golden.choose_grader(n_items=200, n_labels=30)
    assert table == sorted(table, key=lambda r: r["usd_per_effective_label"])
    assert best["model"] == table[0]["model"]
    # a grader that is right more often is worth more labels: n_eff grows with accuracy
    lo, hi = golden.DEFAULT_GRADERS[-1], golden.DEFAULT_GRADERS[0]
    assert golden.grader_correlation(0.85, hi.sensitivity, hi.specificity) > \
        golden.grader_correlation(0.85, lo.sensitivity, lo.specificity)


def test_grader_lock_round_trip_and_swap_is_not_a_rule_change(tmp_path: Path):
    lock = tmp_path / "grader.lock"
    golden.write_lock(lock, {"provider": "anthropic", "model": "claude-haiku-5-5", "temperature": 0})
    got = golden.read_lock(lock)
    assert got and got["model"] == "claude-haiku-5-5" and golden.apply_lock({"model": "x"}, got)["model"] == \
        "claude-haiku-5-5"
    changes = golden.diff_lock(got, {**got, "model": "claude-sonnet-5-5"})
    assert changes and "model" in changes[0]
    d = ProtocolDiff(ref="main", commit="abc")
    d.add("judge_swap", changes)
    assert d.judge_swap and not d.changed  # a grader swap needs an anchor audit, not a protocol approval


def test_importers(tmp_path: Path):
    pf = tmp_path / "promptfooconfig.yaml"
    pf.write_text("defaultTest:\n  vars: {lang: en}\ntests:\n  - description: refund\n    vars: {q: 'refund?'}\n"
                  "    assert:\n      - type: contains\n        value: EUR\n", encoding="utf-8")
    cases = golden.import_promptfoo(pf)
    assert cases[0]["id"] == "refund" and cases[0]["input"] == {"lang": "en", "q": "refund?"} and \
        "EUR" in cases[0]["expected"]
    oe = tmp_path / "samples.jsonl"
    oe.write_text(json.dumps({"input": [{"role": "system", "content": "s"}, {"role": "user", "content": "2+2?"}],
                              "ideal": ["4", "four"]}) + "\n", encoding="utf-8")
    c = golden.import_openai_evals(oe)[0]
    assert c["input"] == "2+2?" and c["expected"] == "4 | four"
    assert golden.detect_suite(pf) == "promptfoo" and golden.detect_suite(oe) == "openai-evals"
    import yaml

    out = tmp_path / "cases.yaml"
    assert main(["add", str(pf), "--from", "promptfoo", "--cases", str(out)]) == 0
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["cases"][0]["id"] == "refund"


def test_model_check_refuses_replay_and_gates_spend(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cases.jsonl").write_text('{"id": "a", "input": "q"}\n', encoding="utf-8")
    (tmp_path / "run.jsonl").write_text("", encoding="utf-8")
    base = ["check", "--model", "claude-sonnet-5-5", "--cases", "cases.jsonl", "--agent", "x:y"]
    assert main([*base, "run.jsonl", "run.jsonl"]) == 64  # a model switch can't be judged from a replay
    assert main(base) == 64  # current model unknown
    assert main([*base, "--current-model", "claude-haiku-5-5", "--max-usd", "0"]) == 64  # spend not confirmed


def test_expert_commands_live_under_x():
    assert main(["x", "power", "--base", "0.9", "--drop", "0.1"]) == 0
