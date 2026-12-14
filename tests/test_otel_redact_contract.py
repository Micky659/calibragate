import json

import toy_agent as T

from calibragate import contract as C
from calibragate.align import align, first_divergence
from calibragate.model import RunSet
from calibragate.otel import export_otlp, import_span_lines, lint
from calibragate.redact import Redactor
from calibragate.runner import record


def test_otlp_round_trip(tmp_path):
    run = record(T.agent, T.CASES, "base")
    doc = export_otlp(run)
    (tmp_path / "o.json").write_text(json.dumps(doc), encoding="utf-8")
    again = RunSet.load(tmp_path / "o.json")
    assert sorted(again.case_ids) == sorted(run.case_ids)
    assert sorted(t.output_text for t in again.traces) == sorted(t.output_text for t in run.traces)
    assert not [f for f in lint(again) if f.severity == "error"]


def test_openinference_spans_are_normalised():
    lines = [{"trace_id": "t1", "span_id": "a", "name": "agent", "start_time_unix_nano": 0, "end_time_unix_nano": 10,
              "attributes": {"openinference.span.kind": "AGENT", "session.id": "case-1", "input.value": "hi",
                             "output.value": "hello"}},
             {"trace_id": "t1", "span_id": "b", "parent_span_id": "a", "name": "search",
              "start_time_unix_nano": 1, "end_time_unix_nano": 5,
              "attributes": {"openinference.span.kind": "TOOL", "tool.name": "search", "input.value": "{\"q\":1}",
                             "output.value": "[]"}}]
    traces = import_span_lines(lines)
    ops = {s.op for s in traces[0].spans}
    assert {"invoke_agent", "execute_tool"} <= ops


def test_lint_flags_spans_without_operation():
    run = record(T.agent, T.CASES[:1], "base")
    for s in run.traces[0].spans:
        s.attributes.pop("gen_ai.operation.name", None)
    assert any(f.rule == "missing-operation" for f in lint(run))


def test_redaction_is_deterministic_and_luhn_aware():
    r = Redactor()
    text = ("key sk-ant-api03-" + "x" * 30 + " mail jo@example.com card 4111 1111 1111 1111 "
            "not-a-card 1234 5678 9012 3456")
    out = r.value(text)
    assert "sk-ant" not in out and "jo@example.com" not in out and "4111" not in out
    assert "1234 5678 9012 3456" in out  # fails the Luhn check, so it is not a card
    assert Redactor().value(text) == out
    assert r.value({"api_key": "plain-value"})["api_key"] != "plain-value"


def test_contract_mining_and_violation():
    run = record(T.agent, T.CASES, "base", repeats=2)
    doc = C.mine(run, min_runs=1)
    assert "lookup" in doc["tools"]["allowed"]
    assert not any(C.check(t, doc) for t in run.traces if any(v.severity == "error" for v in C.check(t, doc)))
    t = run.traces[0]
    t.spans = [s for s in t.spans if s.op != "execute_tool"]
    t.invalidate()
    rules = {v.rule for v in C.check(t, doc)}
    assert "tools.required" in rules


def test_schema_validation():
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert C.validate({"a": 1}, schema) == []
    assert C.validate({"a": "x"}, schema)
    assert C.validate({}, schema)


def test_alignment_finds_the_changed_leaf():
    base = record(T.agent, T.CASES[:1], "b").traces[0]
    T.PROMPT = "Different prompt"
    try:
        cand = record(T.agent, T.CASES[:1], "c").traces[0]
    finally:
        T.PROMPT = "Answer briefly."
    pairs = align(base, cand)
    assert {p.status for p in pairs} <= {"same", "changed", "added", "removed"}
    fd = first_divergence(pairs)
    assert fd is not None and fd.label.startswith("chat")


def test_label_csv_round_trip_survives_spreadsheet_quirks(tmp_path):
    from calibragate.labels import export_csv, import_csv, load_labels

    run = record(T.agent, [{"id": "c0", "input": {"q": "Weather in Oslo?"}, "expected": {"sky": "clear"}}], "r")
    t = run.traces[0]
    q = [{"run_id": run.run_id, "trace": t, "pi": 0.123456789}]
    export_csv(q, tmp_path / "q.csv")
    import csv

    with open(tmp_path / "q.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[1][7] == f"k:{t.item_key}"
    rows[1][5] = "1"  # the human fills the label column
    with open(tmp_path / "q.csv", "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    out = tmp_path / "labels.jsonl"
    assert import_csv(tmp_path / "q.csv", out) == 1
    assert import_csv(tmp_path / "q.csv", out) == 1  # imported twice ...
    labs = load_labels(out)
    assert len(labs) == 1  # ... counted once
    lab = labs[0]
    assert lab.key == t.item_key and lab.run_id == run.run_id and lab.human == 1
    assert lab.input == {"q": "Weather in Oslo?"} and lab.expected == {"sky": "clear"}
    assert abs(lab.pi - 0.123456789) < 1e-9


def test_offline_judge_refuses_uncached_verdicts(tmp_path):
    import pytest

    from calibragate.judge import Judge, JudgeConfig, JudgeError

    cfg = JudgeConfig(type="python", function="calibragate.demo.agent:grade")
    online = Judge(cfg, tmp_path / "j.jsonl")
    online.judge("q", "a", "a")
    offline = Judge(cfg, tmp_path / "j.jsonl", offline=True)
    assert offline.judge("q", "a", "a").cached
    with pytest.raises(JudgeError):
        offline.judge("q", "other answer", "a")
