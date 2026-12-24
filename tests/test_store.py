"""Content-addressed store: directory and orphan-branch backends, fingerprints, and replay straight from the store."""

from __future__ import annotations

import json
import subprocess

import pytest

from calibragate import capture
from calibragate.cli import main
from calibragate.model import RunSet
from calibragate.runner import record, replay
from calibragate.store import BranchBackend, DirBackend, Store, agent_fingerprint
from tests import test_capture as tc


@pytest.fixture(autouse=True)
def _capture():
    tc.CALLS.clear()
    tc.STATE.update(handler=tc._handler, prompt2="summarise")
    capture.install(capture.CaptureConfig())
    yield
    capture.uninstall()


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_dir_store_round_trip_and_replay(tmp_path):
    run = record(tc.agent, tc.CASES[::-1], "main", repeats=2)  # not in alphabetical order
    store = Store(DirBackend(tmp_path / "store"))
    idx = store.put_run(run, "af_test0000000001")
    assert idx["cases"] == {"a": [0, 1], "b": [0, 1]}
    objects = list((tmp_path / "store" / "objects" / "sha256").iterdir())
    assert objects and all(len(p.name) == 64 for p in objects)
    doc = json.loads((tmp_path / "store/runs/af_test0000000001/a/0.otlp.json").read_text(encoding="utf-8"))
    assert doc["calibragate"]["profile"] == "calibragate.cassette/2" and "resourceSpans" in doc
    back = RunSet.load(f"store://af_test0000000001?backend=dir:{(tmp_path / 'store').as_posix()}")
    assert len(back.traces) == 4 and back.meta["agent_fingerprint"] == "af_test0000000001"
    assert back.run_id == run.run_id  # human labels carry the run id: another one would drop them all
    tc.STATE["handler"] = tc._offline
    again, report = replay(tc.agent, back)
    assert report["fresh"], report
    assert sorted(t.output_text for t in again.traces) == sorted(t.output_text for t in run.traces)


def test_objects_are_verified_on_read(tmp_path):
    run = record(tc.agent, tc.CASES[:1], "main")
    store = Store(DirBackend(tmp_path))
    store.put_run(run, "af_x")
    for obj in (tmp_path / "objects" / "sha256").iterdir():
        obj.write_bytes(b"tampered")
    with pytest.raises(Exception, match="corrupt"):
        store.get_run("af_x")


def test_branch_backend_writes_an_orphan_branch_without_touching_the_checkout(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "agent.py").write_text("PROMPT = 'v1'\n", encoding="utf-8")
    _git(repo, "add", "agent.py")
    _git(repo, "commit", "-q", "-m", "init")
    fp1 = agent_fingerprint(["agent.py"], ["gpt-test"], repo=repo)
    run = record(tc.agent, tc.CASES, "main")
    store = Store(BranchBackend(repo))
    store.put_run(run, fp1)
    store.put_run(run, "af_second")  # a second write is a second commit on the same branch
    head = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True, text=True)
    assert head.stdout.strip() == "main"
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True)
    assert status.stdout.strip() == ""  # working tree untouched
    log = subprocess.run(["git", "log", "--oneline", "calibragate/data"], cwd=repo, capture_output=True, text=True)
    assert len(log.stdout.splitlines()) == 2
    assert set(store.fingerprints()) == {fp1, "af_second"}
    assert len(store.get_run(fp1).traces) == 2
    (repo / "agent.py").write_text("PROMPT = 'v2'\n", encoding="utf-8")
    assert agent_fingerprint(["agent.py"], ["gpt-test"], repo=repo) != fp1  # an edit is a new agent
    assert agent_fingerprint(["agent.py"], ["gpt-other"], repo=repo) != agent_fingerprint(["agent.py"], ["gpt-test"],
                                                                                          repo=repo)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clone with an `origin`, as on a developer's machine."""
    _git(tmp_path, "init", "-q", "--bare", "origin.git")
    _git(tmp_path, "clone", "-q", "origin.git", "repo")
    r = tmp_path / "repo"
    _git(r, "config", "user.name", "Test")
    _git(r, "config", "user.email", "test@example.com")
    (r / "agent.py").write_text("PROMPT = 'v1'\n", encoding="utf-8")
    _git(r, "add", "agent.py")
    _git(r, "commit", "-q", "-m", "init")
    monkeypatch.chdir(r)
    return r


def test_fingerprint_survives_the_commit(repo):
    (repo / "agent.py").write_text("PROMPT = 'v2'\n", encoding="utf-8")
    (repo / "new_tool.py").write_text("X = 1\n", encoding="utf-8")
    before = agent_fingerprint(["."])
    _git(repo, "add", "agent.py")
    assert agent_fingerprint(["."]) == before  # recording first and committing later is the normal order
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v2")
    assert agent_fingerprint(["."]) == before
    (repo / "agent.py").write_text("PROMPT = 'v3'\n", encoding="utf-8")
    assert agent_fingerprint(["."]) != before


def test_fingerprint_sees_an_edit_in_the_second_of_the_commit(repo):
    """Git trusts size and mtime unless the index is as old as the file; a copy of the index with a new mtime hid it."""
    import os
    import time

    agent, then = repo / "agent.py", int(time.time()) - 100
    agent.write_text("PROMPT = 'v1'\n", encoding="utf-8")
    os.utime(agent, (then, then))
    _git(repo, "add", "-A")
    os.utime(repo / ".git" / "index", (then, then))
    before = agent_fingerprint(["."])
    agent.write_text("PROMPT = 'v2'\n", encoding="utf-8")  # same size, same second
    os.utime(agent, (then, then))
    assert agent_fingerprint(["."]) != before


def test_pointer_file_pins_one_recording(repo, capsys):
    run = record(tc.agent, tc.CASES, "main")
    run.save("run.jsonl")
    assert main(["store", "put", "run.jsonl", "--paths", "agent.py", "--ref", "run.ref"]) == 0
    old = (repo / "run.ref").read_text(encoding="utf-8")
    assert old.startswith("store://af_") and "?digest=sha256:" in old
    assert [t.output_text for t in RunSet.load("run.ref").traces] == [t.output_text for t in run.traces]
    for t in run.traces:  # the same agent recorded again, with other answers
        t.root.attributes["gen_ai.output.messages"] = [{"role": "assistant", "parts": [
            {"type": "text", "content": "changed"}]}]
    run.save("run2.jsonl")
    assert main(["store", "put", "run2.jsonl", "--paths", "agent.py"]) == 0
    fp = old.split("store://")[1].split("?")[0]
    assert RunSet.load(f"store://{fp}").traces[0].output_text == "changed"
    assert RunSet.load("run.ref").traces[0].output_text != "changed"  # the pinned recording is still the old one
    (repo / "run.ref").write_text(old.replace("store://af_", "store://af_0"), encoding="utf-8")
    assert main(["replay", "tests.test_capture:agent", "run.ref"]) == 66
    (repo / "run.ref").write_text(old[:-9] + "00000000\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["replay", "tests.test_capture:agent", "run.ref"]) == 66
    assert "store push" in " ".join(capsys.readouterr().err.split())


def test_push_conflict_pull_and_ledger_sync(repo, tmp_path):
    """Two CI jobs append to the ledger at once: the second push is refused (75), never merged into a broken chain."""
    from calibragate import ledger

    _git(tmp_path, "clone", "-q", "origin.git", "other")
    assert main(["store", "pull"]) == 0  # nothing there yet
    ledger.event("ledger", "oversight.override", "o/r", {"n": 1})
    assert main(["store", "ledger-put", "ledger"]) == 0 and main(["store", "push"]) == 0
    other = BranchBackend(tmp_path / "other")
    assert other.pull() and Store(other).ledger_out(tmp_path / "led2") == 1
    ledger.event(tmp_path / "led2", "oversight.override", "o/r", {"n": 2})
    assert Store(other).ledger_in(tmp_path / "led2") == 1
    other.push()
    ledger.event("ledger", "oversight.override", "o/r", {"n": 3})
    assert main(["store", "ledger-put", "ledger"]) == 0
    assert main(["store", "push"]) == 75
    assert main(["store", "pull"]) == 66  # both moved on: an unpushed local commit is never dropped silently
    assert main(["store", "pull", "--reset"]) == 0
    assert main(["store", "ledger-get", "fresh"]) == 0
    assert [r["body"]["n"] for r in ledger.records("fresh")] == [1, 2] and ledger.verify("fresh") == []


def test_ci_checkout_reads_the_remote_tracking_branch(repo, tmp_path):
    run = record(tc.agent, tc.CASES, "main")
    Store(BranchBackend(repo)).put_run(run, "af_ci")
    BranchBackend(repo).push()
    _git(tmp_path, "clone", "-q", "origin.git", "ci")
    store = Store(BranchBackend(tmp_path / "ci"))
    assert len(store.get_run("af_ci").traces) == 2  # no local branch, as after actions/checkout
    store.put_run(run, "af_ci2")  # a first local write continues the remote history
    assert set(store.fingerprints()) == {"af_ci", "af_ci2"}


def test_case_ids_that_look_alike_do_not_share_a_file():
    from calibragate.store import _safe

    assert _safe("a/b") != _safe("a_b") and _safe("late-3d") == "late-3d"


def test_semconv_generations_normalise_to_one_shape():
    from calibragate.otel import detect_generation, import_otlp, lint

    def span(attrs, events=(), sid="1"):
        return {"traceId": "t1", "spanId": sid, "name": "chat", "attributes": [
            {"key": k, "value": {"intValue": v} if isinstance(v, int) else {"stringValue": v}} for k, v in attrs.items()],
            "events": [{"name": n, "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in a.items()]}
                       for n, a in events]}

    old = span({"gen_ai.system": "openai", "gen_ai.request.model": "gpt-4o", "gen_ai.usage.prompt_tokens": 9,
                "gen_ai.usage.completion_tokens": 2},
               [("gen_ai.user.message", {"content": "hi"}), ("gen_ai.choice", {"message": '{"content": "hello"}'})])
    new = span({"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai", "gen_ai.request.model": "gpt-5",
                "gen_ai.usage.input_tokens": 9, "gen_ai.usage.output_tokens": 2,
                "gen_ai.output.messages": '[{"role":"assistant","parts":[{"type":"text","content":"hello"}]}]'}, sid="2")
    ret = span({"gen_ai.operation.name": "retrieval", "gen_ai.data_source.id": "kb"}, sid="3")
    run = import_otlp({"resourceSpans": [{"scopeSpans": [{"spans": [old, new]}]},
                                         {"scopeSpans": [{"schemaUrl": "https://opentelemetry.io/schemas/semconv-genai/0.1.0",
                                                          "spans": [ret]}]}]}, "x")
    by = {s.span_id: s.attributes for t in run.traces for s in t.spans}
    a_old, a_new = by["01"] if "01" in by else by["1"], by["02"] if "02" in by else by["2"]
    assert a_old["calibragate.semconv"] == "1.36" and a_new["calibragate.semconv"] == "1.41"
    for a in (a_old, a_new):
        assert a["gen_ai.provider.name"] == "openai" and a["gen_ai.usage.input_tokens"] == 9
        assert a["gen_ai.output.messages"][0]["parts"][0]["content"] == "hello"
    a_ret = by.get("03") or by["3"]
    assert a_ret["gen_ai.operation.name"] == "execute_tool" and a_ret["gen_ai.tool.name"] == "retrieval:kb"
    assert detect_generation({"openinference.span.kind": "LLM"}) == "openinference"
    rules = {f.rule for f in lint(run, semconv="1.41")}
    assert "semconv-pin" in rules
    assert "semconv-mixed" in {f.rule for f in lint(run)}
