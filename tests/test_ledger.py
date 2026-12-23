"""Phase 2.5: ledger (ULID files, per-system chains, label batches, events), GVR v0, CLR, in-toto, OTel span,
assurance levels, evidence pack, control arm, and the six-tool MCP server."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from calibragate import assurance, clr, control, gvr, ledger
from calibragate.cli import main
from calibragate.labels import Label, append_labels
from calibragate.mcp_server import serve
from tests import synth

ROOT = Path(__file__).resolve().parents[1]


def test_ulids_sort_in_creation_order_and_carry_time():
    ids = [ledger.new_ulid() for _ in range(200)]
    assert ids == sorted(ids) and len(set(ids)) == 200 and all(ledger.is_ulid(i) for i in ids)
    assert abs(ledger.ulid_time(ledger.new_ulid(1_700_000_000_000)) - 1_700_000_000) < 1e-6


def test_gvr_v0_has_every_field_and_validates(demo):
    _, r = demo
    rec = gvr.build_record(r, system="acme/agent")
    for k in ("gvr_version", "id", "kind", "created_at", "producer", "assurance_level", "subject", "protocol",
              "estimand", "decision_rule", "estimate", "secondary_endpoints", "verdict", "evidence",
              "reproducibility", "oversight", "compliance_refs", "integrity"):
        assert k in rec, k
    for k in ("completeness", "traces", "judge", "labels", "contract", "attribution", "controls", "agent_queries",
              "adequacy"):
        assert k in rec["evidence"], k
    assert set(rec["estimate"]["arms"]) == {"base", "cand"} and "verdict_under_base_protocol" in rec["verdict"]
    assert ledger.is_ulid(rec["id"]) and rec["assurance_level"] in assurance.LEVELS
    assert all("compliant" not in json.dumps(x).lower() for x in rec["compliance_refs"])
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(rec, json.loads((ROOT / "schemas" / "gvr-v0.schema.json").read_text(encoding="utf-8")))


def test_ledger_chains_per_system_and_orders_labels_before_verdicts(demo, tmp_path):
    _, r = demo
    led = tmp_path / "ledger"
    labels = tmp_path / "labels.jsonl"
    append_labels(labels, [Label(key="k1", human=1, case_id="c1", run_id="r", by="ann"),
                           Label(key="k2", human=0, case_id="c2", run_id="r", by="ann")])
    batch = ledger.record_labels(led, "a", labels)["body"]["batch_digest"]
    assert ledger.record_labels(led, "a", labels)["body"]["batch_digest"] == batch  # same labels: no new batch
    gvr.append(led, gvr.build_record(r, previous=ledger.head(led, "a"), system="a", labels_batch=batch))
    gvr.append(led, gvr.build_record(r, previous=ledger.head(led, "b"), system="b"))  # an independent chain
    ledger.override(led, "a", "v1", "REGRESSION", "ev", "maintainer", "known flaky upstream")
    ledger.protocol_change(led, "a", "sha256:old", "sha256:new", ["tolerance 5 → 15"], "owner", "agreed in review")
    assert ledger.verify(led) == []
    assert all(p.stem == json.loads(p.read_text(encoding="utf-8"))["id"] for p in led.glob("*.json"))
    assert [x["kind"] for x in ledger.records(led, "a")] == ["label_batch", "pull_request", "oversight.override",
                                                              "protocol_change"]
    # a verdict that names a label batch recorded later (or never) is flagged
    gvr.append(led, gvr.build_record(r, previous=ledger.head(led, "a"), system="a", labels_batch="sha256:" + "0" * 64))
    assert any("not recorded before it" in p for p in ledger.verify(led))
    with pytest.raises(FileExistsError):
        ledger.write(led, ledger.records(led, "a")[0])


def test_ledger_detects_edits_and_deletions(demo, tmp_path):
    _, r = demo
    led = tmp_path / "ledger"
    paths = [gvr.append(led, gvr.build_record(r, previous=ledger.head(led, "s"), system="s")) for _ in range(3)]
    paths[1].unlink()  # prune the middle record
    assert any("previous_record_digest" in p for p in ledger.verify(led))
    assert main(["verify", str(led)]) == 65


def test_signing_reports_why_it_cannot_run(monkeypatch, tmp_path):
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_URL", raising=False)
    monkeypatch.delenv("SIGSTORE_ID_TOKEN", raising=False)
    assert ledger.signing_available() is not None
    rec, path = ledger.event(tmp_path, "control_arm", "s", {"drift": False}, sign="sigstore")
    assert rec["integrity"]["signatures"] == [] and not path.with_suffix(".sigstore.json").exists()


def test_clr_export_and_validate(tmp_path):
    labels = tmp_path / "labels.jsonl"
    append_labels(labels, [Label(key="a", human=1, case_id="c1", run_id="r", by="ann", pi=0.4, seed=3),
                           Label(key="b", human=None, case_id="c2", run_id="r", by="pr-author", status="unsure"),
                           Label(key="c", human=0, case_id="c3", run_id="r", by="ann", pi=1.0)])
    out = tmp_path / "labels.clr.jsonl"
    assert clr.export(labels, out, {"a": True, "c": True}, change_author="pr-author") == 3
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [x["human_label"] for x in recs] == ["pass", "indeterminate", "fail"]
    assert recs[1]["is_change_author"] and recs[0]["arm"] == "hidden" and recs[2]["judge_verdict"] == "pass"
    assert clr.validate(out) == []
    recs[2]["human_label"] = "pass"  # edit a label after the fact
    out.write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")
    assert any("digest" in p for p in clr.validate(out))
    assert main(["clr", "validate", str(out)]) == 65


def test_clr_export_says_when_no_change_author_is_known(tmp_path, capsys):
    labels, out = tmp_path / "labels.jsonl", tmp_path / "out.jsonl"
    append_labels(labels, [Label(key="a", human=1, case_id="c1", run_id="r", by="ann", pi=0.4, seed=3)])
    export = ["clr", "export", str(labels), "--out", str(out), "--surface", "csv"]
    assert main(export) == 0 and "--change-author" in capsys.readouterr().err
    assert main([*export, "--change-author", "ann"]) == 0 and "--change-author" not in capsys.readouterr().err
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["is_change_author"] is True and rec["surface"] == "csv"


def test_intoto_statement_and_gate_span(demo):
    _, r = demo
    rec = gvr.build_record(r)
    st = gvr.to_intoto(rec, {"dist/agent.whl": "sha256:" + "ab" * 32})
    assert st["_type"] == "https://in-toto.io/Statement/v1" and st["predicate"]["id"] == rec["id"]
    assert st["subject"][0] == {"name": "dist/agent.whl", "digest": {"sha256": "ab" * 32}}
    span = gvr.to_otel_span(r, rec)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    keys = {a["key"] for a in span["attributes"]}
    assert span["name"] == "calibragate.gate" and "gen_ai.evaluation.ci.verdict" in keys
    assert {"gen_ai.evaluation.ci.lower", "gen_ai.evaluation.ci.record_digest"} <= keys


def test_assurance_levels_and_evidence_pack(demo, tmp_path):
    _, r = demo
    rec = gvr.build_record(r)
    assert assurance.level(rec) == "AAL-0" or rec["evidence"]["completeness"]["calibrated"]
    governed = json.loads(json.dumps(rec))
    governed["evidence"]["completeness"]["calibrated"] = True
    governed["protocol"]["read_from"] = "merge-base abc"
    assert assurance.level(governed) == "AAL-1"
    governed["protocol"]["codeowners"] = True
    governed["integrity"]["signatures"] = [{"type": "sigstore-bundle"}]
    assert assurance.level(governed) == "AAL-2"
    led = tmp_path / "ledger"
    gvr.append(led, rec)
    md = assurance.evidence_pack(led, tmp_path / "pack.md").read_text(encoding="utf-8")
    assert "Art. 9(8)" in md and "A.6.2.5" in md and "not a statement that the system complies" in md


def test_control_arm_flags_drift_only_when_it_is_there():
    rec = {f"c{i}": 1.0 for i in range(20)}
    same = control.compare(rec, {f"c{i}": 1.0 if i % 10 else 0.67 for i in range(20)})
    moved = control.compare(rec, {f"c{i}": 0.0 if i % 2 else 0.33 for i in range(20)})
    assert not same["drift"] and moved["drift"] and "refresh" in moved["plain"]
    assert control.sample_cases([f"c{i}" for i in range(200)], 0.075, seed=1) == \
        control.sample_cases([f"c{i}" for i in range(200)], 0.075, seed=1)
    assert len(control.sample_cases([f"c{i}" for i in range(200)], 0.075)) == 15
    old = synth.run("base", {"c1": [True]})
    for t in old.traces:
        for s in t.spans:
            s.start_ns = 1  # 1970
    assert any("days old" in x for x in control.reasons_to_check(old))


def test_control_command_exits_7_on_drift(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}"}) + "\n" for i in range(12)),
                     encoding="utf-8")
    assert main(["record", "tests.agents_for_tests:always_ok", "--cases", str(cases), "--out",
                 str(tmp_path / "base.jsonl")]) == 0
    cfg = tmp_path / "gate.toml"
    cfg.write_text('[grader]\ntype = "python"\nfunction = "tests.synth:grade"\n', encoding="utf-8")
    common = ["control", str(tmp_path / "base.jsonl"), "--cases", str(cases), "--config", str(cfg), "--force",
              "--share", "1.0", "--ledger", str(tmp_path / "ledger")]
    assert main([*common, "--agent", "tests.agents_for_tests:always_ok"]) == 0
    assert main([*common, "--agent", "tests.agents_for_tests:always_bad"]) == 7
    assert [r["kind"] for r in ledger.records(tmp_path / "ledger")] == ["control_arm", "control_arm"]


def _mcp(result_path, state, msgs):
    stdin = io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n")
    stdout = io.StringIO()
    serve(str(result_path), stdin=stdin, stdout=stdout, state_dir=str(state))
    return [json.loads(x) for x in stdout.getvalue().splitlines()]


def test_mcp_six_tools_and_tamper_block(demo, tmp_path):
    _, r = demo
    res = tmp_path / "result.json"
    res.write_text(json.dumps(r, default=str), encoding="utf-8")
    call = lambda i, name, args: {"jsonrpc": "2.0", "id": i, "method": "tools/call",  # noqa: E731
                                  "params": {"name": name, "arguments": args}}
    replies = _mcp(res, tmp_path / "st", [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        call(2, "check_change", {}), call(3, "explain", {}), call(4, "what_would_decide", {}),
        call(5, "rerecord", {}), call(6, "request_labels", {"n": 3}), call(7, "status", {}),
        call(8, "write_file", {"path": "evals/gate.toml"}), call(9, "explain", {"case_id": "../evals/gate.toml"}),
        call(10, "rerecord", {"execute": True}),
    ])
    names = [t["name"] for t in replies[0]["result"]["tools"]]
    assert names == ["check_change", "explain", "what_would_decide", "rerecord", "request_labels", "status"]
    assert "advisory" in replies[1]["result"]["content"][0]["text"]
    assert replies[1]["result"]["structuredContent"]["advisory"] is True
    assert "Run: calibragate replay" in replies[4]["result"]["content"][0]["text"]
    assert "A person (not the agent)" in replies[5]["result"]["content"][0]["text"]
    for tampered in (replies[7], replies[8]):
        assert tampered["result"]["isError"] and "BLOCKED: tamper" in tampered["result"]["content"][0]["text"]
        assert tampered["result"]["structuredContent"]["outcome"] == "PROTOCOL_CHANGE"
    assert "--allow-rerecord" in replies[9]["result"]["content"][0]["text"]


def test_mcp_warns_from_ten_queries_on_a_branch(demo, tmp_path):
    _, r = demo
    res = tmp_path / "result.json"
    res.write_text(json.dumps(r, default=str), encoding="utf-8")
    msgs = [{"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "check_change", "arguments": {}}}
            for i in range(1, 11)]
    replies = _mcp(res, tmp_path / "st", msgs)
    assert not replies[8]["result"]["structuredContent"]["query_warning"]
    last = replies[9]["result"]
    assert last["structuredContent"]["query_warning"] and "10 verdict queries" in last["content"][0]["text"]


def test_signatures_are_not_records_and_are_checked_against_a_signer(tmp_path, monkeypatch, capsys):
    """Found with the real sigstore 4.6 client: `verify github` without a repository is a usage error, so every signed
    record counted as forged; and the bundles were read as ledger records."""
    calls = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **k):
        calls.append(cmd)
        if "sign" in cmd:
            open(cmd[cmd.index("--bundle") + 1], "w").write("{}")
        return Done()

    monkeypatch.setattr(ledger, "_has_module", lambda n: True)
    monkeypatch.setattr(ledger.shutil, "which", lambda n: None)
    monkeypatch.setattr(ledger.subprocess, "run", fake_run)
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_URL", "https://example.invalid")
    for n in (1, 2):
        ledger.event(tmp_path, "oversight.override", "owner/repo", {"n": n}, sign="sigstore")
    assert len(list(tmp_path.glob("*.sigstore.json"))) == 2 and len(ledger.records(tmp_path)) == 2
    calls.clear()
    assert ledger.verify(tmp_path) == []
    assert calls[0][calls[0].index("verify"):][:4] == ["verify", "github", "--repository", "owner/repo"]
    calls.clear()
    who = "https://github.com/owner/repo/.github/workflows/gate.yml@refs/pull/7/merge"
    assert ledger.verify(tmp_path, who) == []
    assert calls[0][calls[0].index("--cert-identity") + 1] == who
    assert calls[0][calls[0].index("--cert-oidc-issuer") + 1] == "https://token.actions.githubusercontent.com"
    Done.returncode = 1
    assert len(ledger.verify(tmp_path)) == 2
    monkeypatch.setattr(ledger, "_has_module", lambda n: False)
    from calibragate.cli import main

    capsys.readouterr()
    assert main(["verify", str(tmp_path)]) == 0
    assert "2 signature(s) not checked" in " ".join("".join(capsys.readouterr()).split())  # said, not assumed


def test_agent_query_count_reaches_the_record_and_the_comment(tmp_path):
    """`check --agent-queries 12` used to crash while writing the comment (found by running the Action's script)."""
    base = synth.run("base", {f"c{i}": [True, True] for i in range(12)}).save(tmp_path / "b.jsonl")
    cand = synth.run("cand", {f"c{i}": [True, True] for i in range(12)}).save(tmp_path / "c.jsonl")
    cfg = tmp_path / "gate.toml"
    cfg.write_text('[grader]\ntype = "python"\nfunction = "tests.synth:grade"\n', encoding="utf-8")
    md, rec = tmp_path / "s.md", tmp_path / "g.json"
    assert main(["check", str(base), str(cand), "--config", str(cfg), "--agent-queries", "12", "--md", str(md),
                 "--gvr", str(rec), "--no-fail"]) == 0
    assert "12 times on this branch" in md.read_text(encoding="utf-8")
    assert json.loads(rec.read_text(encoding="utf-8"))["evidence"]["agent_queries"]["count"] == 12


def test_records_do_not_carry_home_directories(demo, tmp_path, monkeypatch):
    _, r = demo
    monkeypatch.chdir(tmp_path)
    rec = gvr.build_record({**r, "protocol": {**r["protocol"], "source": str(tmp_path / "evals" / "gate.toml")}},
                           command=["calibragate", "check", "C:\\Users\\jo\\runs\\b.jsonl", "/home/jo/c.jsonl",
                                    str(tmp_path / "x.jsonl"), "--offline", "runs/rel.jsonl",
                                    str(tmp_path.parent / "elsewhere" / "z.jsonl")])
    assert rec["protocol"]["source"] == "evals/gate.toml"
    assert rec["reproducibility"]["command"] == ["calibragate", "check", "b.jsonl", "c.jsonl", "x.jsonl", "--offline",
                                                 "runs/rel.jsonl", "z.jsonl"]
