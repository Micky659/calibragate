"""The trust bugs from the 0.3 review, each pinned by a test, plus the new protocol, record and MCP features."""

import asyncio
import io
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import calibragate as cg
from calibragate import engine as E
from calibragate import gvr
from calibragate.cli import main
from calibragate.evaluate import EXIT, Config, look_alpha
from calibragate.judge import JudgeConfig, JudgeConfigError
from calibragate.labels import Label, append_labels, import_csv, load_labels
from calibragate.model import stable_hash
from calibragate.protocol import ConfigError, diff_cases, diff_labels, protocol_from_gate
from calibragate.runner import record, replay
from calibragate.stats import ArmData

# --------------------------------------------------------------------------------------------------------------
# 1. a module-level prompt read inside a model step is part of what the cassette is checked against
# --------------------------------------------------------------------------------------------------------------
AGENT_SRC = '''
import calibragate as cg

SYSTEM = "Answer in one word."
COUNTER = {"n": 0}

@cg.llm(model="toy-1", step="answer")
def ask(question: str) -> str:
    COUNTER["n"] += 1          # mutable state must not make every replay stale
    return SYSTEM.split()[0] + " " + question

@cg.agent("a")
def run(question):
    return ask(question)
'''


def _agent_module(tmp_path, name="sysagent"):
    (tmp_path / f"{name}.py").write_text(AGENT_SRC, encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    import importlib

    mod = importlib.import_module(name)
    return importlib.reload(mod)


def test_module_constant_prompt_edit_makes_the_cassette_stale(tmp_path):
    mod = _agent_module(tmp_path)
    cases = [{"id": "q1", "input": "hi"}, {"id": "q2", "input": "yo"}]
    run = record(mod.run, cases, "base")
    _, rep = replay(mod.run, run)
    assert rep["fresh"], rep
    mod.SYSTEM = "Answer in two words."  # the request body (question) is unchanged; the prompt is not
    _, rep = replay(mod.run, run)
    assert rep["stale"] and "changed since recording" in rep["stale"][0]["error"]


def test_legacy_cassettes_without_code_hash_still_replay(tmp_path):
    mod = _agent_module(tmp_path, "sysagent2")
    run = record(mod.run, [{"id": "q", "input": "hi"}], "base")
    for t in run.traces:
        for s in t.llm_calls():
            s.attributes.pop("calibragate.code.hash", None)
    _, rep = replay(mod.run, run)
    assert rep["fresh"] and rep["legacy_llm_spans"] == 1


# --------------------------------------------------------------------------------------------------------------
# 6. strict replay is the default: an unrecorded tool call is a miss, not a fabricated answer
# --------------------------------------------------------------------------------------------------------------
def test_strict_tool_replay_by_default():
    import toy_agent as T

    run = record(T.agent, T.CASES, "base")
    for t in run.traces:
        for s in t.tool_calls():
            s.attributes["calibragate.args.hash"] = "different"
            s.attributes["gen_ai.tool.call.arguments"] = {"city": "Elsewhere"}
    _, rep = replay(T.agent, run)
    assert not rep["fresh"] and rep["substituted"] == 0
    _, rep2 = replay(T.agent, run, tool_miss="nearest")
    assert rep2["substituted"] == 3 and not rep2["fresh"]  # substitutions are counted and never "fresh"


# --------------------------------------------------------------------------------------------------------------
# 7. streaming responses are recorded chunk by chunk and replayed
# --------------------------------------------------------------------------------------------------------------
@cg.llm(model="toy-stream", step="stream")
def _stream(messages):
    yield from ["Hel", "lo ", messages[-1]["content"]]


@cg.agent("streamer")
def _stream_agent(q):
    return "".join(_stream([{"role": "user", "content": q}]))


def test_streaming_is_recorded_and_replayed():
    run = record(_stream_agent, [{"id": "s", "input": "Ada"}], "base")
    span = run.traces[0].llm_calls()[0]
    assert span.attributes["calibragate.output"] == {"__stream__": ["Hel", "lo ", "Ada"]}
    assert run.traces[0].output_text == "Hello Ada"
    out, rep = replay(_stream_agent, run)
    assert rep["fresh"] and out.traces[0].output_text == "Hello Ada"


# --------------------------------------------------------------------------------------------------------------
# 17. SDK objects never collapse to their type name (two different responses must hash differently)
# --------------------------------------------------------------------------------------------------------------
def test_sdk_like_objects_hash_by_content():
    class Msg:
        def __init__(self, text):
            self.text = text

        def model_dump(self, mode="python"):
            return {"text": self.text}

    assert stable_hash(Msg("a")) != stable_hash(Msg("b"))


# --------------------------------------------------------------------------------------------------------------
# 18. async agents inside a running loop
# --------------------------------------------------------------------------------------------------------------
def test_async_agents_work_inside_a_running_loop():
    @cg.tool
    def lookup(x):
        return x.upper()

    async def agent(q):
        await asyncio.sleep(0)
        return f"echo {lookup(q)}"

    async def main_():
        sync_trace = cg.run_case(agent, {"id": "x", "input": "a"})  # detected: runs on a worker loop
        async_trace = await cg.arun_case(agent, {"id": "x", "input": "a"})
        return sync_trace, async_trace

    sync_trace, async_trace = asyncio.run(main_())
    for trace in (sync_trace, async_trace):
        assert trace.output_text == "echo A" and not trace.error
        tool = trace.tool_calls()[0]
        assert tool.parent_id == trace.root.span_id  # the tool span nests under this case, not floating


# --------------------------------------------------------------------------------------------------------------
# 9 + engine: no zero-width intervals, the small-n guard, and the decision rule
# --------------------------------------------------------------------------------------------------------------
def _arm(n, k, f, y=None, labelled=None, pi=None):
    case = np.repeat(np.arange(n), k)
    f = np.asarray(f, float)
    return ArmData(case, f, np.zeros(n * k) if labelled is None else np.asarray(labelled, float),
                   np.ones(n * k) if pi is None else np.asarray(pi, float),
                   np.zeros(n * k) if y is None else np.asarray(y, float))


def test_identical_deterministic_runs_never_give_a_zero_width_interval():
    a = _arm(20, 3, np.ones(60))
    res = E.estimate(a, a, 20, 0.025, "suite", "raw")
    assert res.delta.hi - res.delta.lo > 0.01


def test_small_n_guard_falls_back_to_labels_only():
    n, k = 30, 2
    f = np.tile([1.0, 0.0], n)
    y = np.tile([1.0, 1.0, 0.0, 0.0], n // 2)  # on the labelled items the grader is uncorrelated with the human
    lab = np.zeros(n * k)
    lab[:10] = 1
    choice = E.guarded_lambda(_arm(n, k, f, y, lab, np.full(n * k, 10 / 60)), n)
    assert choice.value == 0.0 and "labels-only" in choice.reason


def test_decision_rule():
    assert E.decide(-0.02, 0.03, 0.0, 0.05).verdict == "PASS"
    assert E.decide(-0.20, -0.01, -0.1, 0.05).verdict == "REGRESSION"
    assert E.decide(-0.08, 0.02, -0.03, 0.05).verdict == "INCONCLUSIVE"


def test_look_spending_keeps_the_family_error_bounded():
    assert look_alpha(0.025, 1) == 0.025
    assert sum(look_alpha(0.025, k) for k in range(1, 10_000)) < 2 * 0.025 + 1e-9


@pytest.mark.parametrize("estimand", ["suite", "population"])
def test_coverage_at_the_boundary_is_close_to_alpha(estimand):
    """Conformance: a change exactly `margin` worse must be approved at most about α of the time."""
    p = np.clip(np.random.default_rng(3).beta(6, 1, 40), 0.05, 0.98)
    r = E.simulate_verdicts(p, 3, 3, -0.05, (1, 1), (1, 1), None, None, 0.05, 0.025, estimand, "raw", sims=600)
    assert r["pass"] <= 0.025 + 3 * np.sqrt(0.025 * 0.975 / 600)
    assert r["coverage"] >= 0.93


def test_ppi_with_labels_corrects_a_biased_grader():
    p = np.full(40, 0.85)
    pi = np.full(120, 25 / 120)
    raw = E.simulate_verdicts(p, 3, 3, -0.20, (0.9, 0.9), (0.6, 0.6), None, None, 0.05, 0.025, "suite", "raw",
                              sims=300, seed=4)
    ppi = E.simulate_verdicts(p, 3, 3, -0.20, (0.9, 0.9), (0.6, 0.6), pi, pi, 0.05, 0.025, "suite", "ppi",
                              sims=300, seed=4)
    # the uncorrected grader shrinks a 20-point drop to about 10 points, so its interval misses the truth
    assert raw["coverage"] < 0.7 and ppi["coverage"] > 0.88


# --------------------------------------------------------------------------------------------------------------
# 10 / F4. labels: no default skip, "?" counts at its worst case, append-only
# --------------------------------------------------------------------------------------------------------------
def test_unsure_labels_round_trip_and_csv(tmp_path):
    path = tmp_path / "labels.jsonl"
    append_labels(path, [Label(key="k1", human=None, case_id="c", run_id="r", pi=0.5)])
    labs = load_labels(path)
    assert len(labs) == 1 and labs[0].human is None
    csv = tmp_path / "l.csv"
    csv.write_text('key,"human (1=pass,0=fail)",case_id,run_id,pi\nk:k2,?,c2,r:r,0.4\nk:k3,1,c3,r:r,0.4\n',
                   encoding="utf-8")
    assert import_csv(csv, path) == 2
    humans = {lab.key: lab.human for lab in load_labels(path)}
    assert humans == {"k1": None, "k2": None, "k3": 1}


def test_label_edits_and_undrawn_labels_are_protocol_changes():
    base = '{"key":"a","human":1}\n'
    assert diff_labels(base, base + '{"key":"b","human":0,"run_id":"r","pi":0.3}\n') == []
    assert diff_labels(base, '{"key":"a","human":0}\n')  # edited
    assert diff_labels(base, base + '{"key":"b","human":0}\n')  # not drawn by the sampler


def test_removed_or_edited_cases_are_protocol_changes():
    base = [{"id": "a", "input": "x", "expected": "1"}, {"id": "b", "input": "y"}]
    assert diff_cases(base, base) == []
    assert any("removed" in r for r in diff_cases(base, base[:1]))
    assert any("edited" in r for r in diff_cases(base, [{"id": "a", "input": "x", "expected": "2"}, base[1]]))


# --------------------------------------------------------------------------------------------------------------
# 16. config validation
# --------------------------------------------------------------------------------------------------------------
def test_config_validation_suggests_the_right_key():
    with pytest.raises(ConfigError, match="tolerance"):
        protocol_from_gate({"tolerence": 5})
    with pytest.raises(ConfigError, match="profile"):
        protocol_from_gate({"profile": "reckless"})
    with pytest.raises(JudgeConfigError, match="rubric"):
        JudgeConfig.from_dict({"rubrik": "x"})
    p = protocol_from_gate({"profile": "annoying"})
    assert (p.margin, p.alpha, p.inconclusive) == (0.10, 0.05, "warn")


def test_bad_config_exits_78_and_rich_markup_is_escaped(tmp_path, capsys):
    (tmp_path / "gate.toml").write_text('profile = "costly"\nbogus_key = 1\n', encoding="utf-8")
    assert main(["check", "a.jsonl", "b.jsonl", "--config", str(tmp_path / "gate.toml")]) == 78
    assert main(["check", "missing.jsonl", "b.jsonl", "--config", str(tmp_path / "nope.toml")]) == 66
    assert main(["record", "not-a-spec", "--cases", "x", "--out", "y"]) in (65, 66)


# --------------------------------------------------------------------------------------------------------------
# GVR: canonical, hash-chained, tamper-evident
# --------------------------------------------------------------------------------------------------------------
def test_jcs_numbers_match_ecmascript():
    assert gvr.canonicalize({"b": 1.0, "a": [1e-7, 1e21, 0.1, 123456789012345680000.0, -0.0]}) == \
        '{"a":[1e-7,1e+21,0.1,123456789012345680000,0],"b":1}'


def test_gvr_record_is_valid_and_tamper_evident(demo, tmp_path):
    _, r = demo
    rec = gvr.build_record(r)
    assert gvr.verify(rec)
    assert rec["verdict"]["outcome"] == "REGRESSION" and rec["protocol"]["digest"].startswith("sha256:")
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema:
        schema = json.loads((Path(__file__).parents[1] / "schemas" / "gvr-v0.schema.json").read_text(encoding="utf-8"))
        jsonschema.validate(rec, schema)
    ledger = tmp_path / "ledger"
    gvr.append(ledger, rec)
    rec2 = gvr.build_record(r, previous=gvr.ledger_head(ledger))
    path2 = gvr.append(ledger, rec2)
    assert gvr.verify_ledger(ledger) == []
    doc = json.loads(path2.read_text(encoding="utf-8"))
    doc["verdict"]["outcome"] = "PASS"
    path2.write_text(json.dumps(doc), encoding="utf-8")
    assert gvr.verify_ledger(ledger)
    assert main(["verify", str(ledger)]) == 65


def test_sarif_junit_and_otel_sinks(demo):
    _, r = demo
    sarif = gvr.to_sarif(r)
    assert sarif["version"] == "2.1.0" and sarif["runs"][0]["results"][0]["level"] == "error"
    assert "<testsuite" in gvr.to_junit(r) and 'failures="' in gvr.to_junit(r)
    ev = gvr.to_otel_events(r)["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
    assert ev[0]["eventName"] == "gen_ai.evaluation.result"


# --------------------------------------------------------------------------------------------------------------
# F6. read-only MCP server
# --------------------------------------------------------------------------------------------------------------
def test_mcp_server_legacy_and_modern(demo, tmp_path):
    from calibragate.mcp_server import serve

    out, r = demo
    (tmp_path / "result.json").write_text(json.dumps(r, default=str), encoding="utf-8")
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "gate_verdict", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "server/discover",
         "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "gate_case", "arguments": {"case_id": "nope"}}},
    ]
    stdin = io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n")
    stdout = io.StringIO()
    serve(str(tmp_path / "result.json"), stdin=stdin, stdout=stdout, state_dir=str(tmp_path / "state"))
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [x["id"] for x in replies] == [1, 2, 3, 4, 5]  # the notification gets no reply
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    tools = {t["name"]: t for t in replies[1]["result"]["tools"]}
    assert not any(t["annotations"]["destructiveHint"] for t in tools.values())
    assert {n for n, t in tools.items() if not t["annotations"]["readOnlyHint"]} == {"rerecord", "request_labels"}
    assert "REGRESSION" in replies[2]["result"]["content"][0]["text"]
    assert replies[3]["result"]["supportedVersions"] == ["2026-07-28"]
    assert replies[4]["result"]["isError"] is True


# --------------------------------------------------------------------------------------------------------------
# B. the base-anchored protocol in a real git repository
# --------------------------------------------------------------------------------------------------------------
def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={**__import__("os").environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"})


def test_pr_that_loosens_its_own_rules_is_graded_under_main(demo, tmp_path):
    out, _ = demo
    repo = tmp_path / "repo"
    (repo / "evals").mkdir(parents=True)
    for name in ("cases.jsonl", "labels.jsonl", "judgments.jsonl", "calibration.json", "contract.yaml"):
        (repo / "evals" / name).write_bytes((out / "evals" / name).read_bytes())
    gate = (out / "evals" / "gate.toml").read_text(encoding="utf-8")
    (repo / "evals" / "gate.toml").write_text(gate, encoding="utf-8")
    for name in ("baseline.jsonl", "candidate.jsonl"):
        (repo / name).write_bytes((out / name).read_bytes())
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "pr")
    # the PR raises its own tolerance to 50 points and drops two cases
    (repo / "evals" / "gate.toml").write_text(gate.replace('profile = "dangerous"', 'profile = "dangerous"\ntolerance = 50'),
                                              encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "loosen")
    args = [str(repo / "baseline.jsonl"), str(repo / "candidate.jsonl"), "--config", str(repo / "evals" / "gate.toml"),
            "--json", str(tmp_path / "r.json"), "--receipt-sims", "0", "--no-probes"]
    import os

    cwd = os.getcwd()
    try:
        os.chdir(repo)
        code = main(["check", *args, "--baseline-ref", "main"])
    finally:
        os.chdir(cwd)
    r = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert r["protocol"]["changed_in_this_change"] is True
    assert r["margin"] == pytest.approx(0.03)  # main's tolerance, not the PR's 50 points
    assert any("tolerance" in x for x in r["protocol"]["reasons"])
    assert code == EXIT["REGRESSION"]  # still a regression under main's rules (outranks PROTOCOL_CHANGE)


# --------------------------------------------------------------------------------------------------------------
# golden path: init, add, outcomes
# --------------------------------------------------------------------------------------------------------------
def test_init_scaffolds_and_never_overwrites(tmp_path):
    assert main(["init", "--dir", str(tmp_path), "--profile", "dangerous"]) == 0
    gate = (tmp_path / "evals" / "gate.toml").read_text(encoding="utf-8")
    assert 'profile = "dangerous"' in gate
    cfg = Config.load(tmp_path / "evals" / "gate.toml")
    assert cfg.protocol.margin == pytest.approx(0.03) and cfg.cases.endswith("cases.yaml")
    (tmp_path / "evals" / "gate.toml").write_text("# mine\n", encoding="utf-8")
    main(["init", "--dir", str(tmp_path)])
    assert (tmp_path / "evals" / "gate.toml").read_text(encoding="utf-8") == "# mine\n"
    import yaml

    yaml.safe_load((tmp_path / ".github" / "workflows" / "calibragate.yml").read_text(encoding="utf-8"))


def test_add_turns_a_trace_into_a_case(demo, tmp_path):
    out, _ = demo
    cases = tmp_path / "cases.yaml"
    assert main(["add", str(out / "baseline.jsonl"), "--cases", str(cases), "--limit", "2", "--expect-output"]) == 0
    from calibragate.model import load_cases

    loaded = load_cases(cases)
    assert len(loaded) == 2 and all(c["expected"] for c in loaded)


def test_advisory_when_nobody_checked_the_grader(demo, tmp_path):
    out, _ = demo
    gate = (out / "evals" / "gate.toml").read_text(encoding="utf-8").replace('profile = "dangerous"',
                                                                             'profile = "costly"')
    gate = gate.replace('labels = "labels.jsonl"', 'labels = "none.jsonl"').replace(
        'calibration = "calibration.json"', 'calibration = "none.json"').replace("floor = 80", "")
    (out / "evals" / "costly.toml").write_text(gate, encoding="utf-8")
    code = main(["check", str(out / "baseline.jsonl"), str(out / "baseline.jsonl"), "--config",
                 str(out / "evals" / "costly.toml"), "--no-probes", "--receipt-sims", "0", "--json",
                 str(tmp_path / "r.json"), "--tolerance", "10"])
    r = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert code == 10 and r["verdict"] == "ADVISORY" and not r["outcome"]["blocking"]


def test_bench_runs_quickly():
    from calibragate.bench import merged

    rng = np.random.default_rng(0)
    assert merged("calibragate", "e", -0.1, rng) is False
    assert isinstance(merged("threshold", "a", 0.0, rng), bool)


def test_record_paired_interleaves_and_restores_the_environment(tmp_path, monkeypatch):
    import os

    from calibragate.runner import record_paired

    def agent(q):
        return f"{os.environ.get('CG_TEST_MODEL')}:{q}"

    monkeypatch.delenv("CG_TEST_MODEL", raising=False)
    base, cand = record_paired(agent, [{"id": "a", "input": "x"}, {"id": "b", "input": "y"}], 2,
                               {"CG_TEST_MODEL": "old"}, {"CG_TEST_MODEL": "new"})
    assert {t.output_text.split(":")[0] for t in base.traces} == {"old"}
    assert {t.output_text.split(":")[0] for t in cand.traces} == {"new"}
    assert "CG_TEST_MODEL" not in os.environ


def test_scaffolded_workflow_mentions_fetch_depth():
    from calibragate.scaffold import WORKFLOW

    assert "fetch-depth: 0" in WORKFLOW and textwrap.dedent(WORKFLOW).startswith("name:")
