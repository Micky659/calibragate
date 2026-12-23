"""Phase 2.5: annotation-queue round trips (fake transports), importers, GateBench v1."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from calibragate import adapters, gatebench
from calibragate.cli import main
from calibragate.labels import load_labels
from tests import synth

FIXTURES = Path(__file__).parent / "fixtures"
ITEMS = [{"key": f"k{i}", "case_id": f"c{i}", "repeat": 0, "run_id": "r1", "pi": 0.5, "seed": 4,
          "input": f"question {i}", "expected": "ref", "output": f"answer {i}"} for i in range(3)]


class FakeLangfuse:
    """The real API's behaviour, as seen live on 2026-12-22: OTLP in, metadata and trace ids back unchanged."""

    def __init__(self, drop_metadata=False):
        self.calls, self.queued, self.meta, self.drop = [], [], {}, drop_metadata
        self.names = ["pass or fail"]

    def __call__(self, method, url, headers, body):
        doc = json.loads(body) if body else None
        self.calls.append((method, url, doc))
        assert headers["Authorization"].startswith("Basic ")
        if url.endswith("/api/public/otel/v1/traces"):
            assert headers["x-langfuse-ingestion-version"] == "4"
            for sp in doc["resourceSpans"][0]["scopeSpans"][0]["spans"]:
                assert len(sp["traceId"]) == 32 and len(sp["spanId"]) == 16
                a = {x["key"]: x["value"]["stringValue"] for x in sp["attributes"]}
                self.meta[sp["traceId"]] = a["langfuse.trace.metadata.calibragate_commitment"]
            return 200, {}
        if "/annotation-queues/q1/items" in url:
            self.queued.append(doc["objectId"])
            return 200, {"id": "item"}
        if "/api/public/v2/observations" in url:
            tid = url.split("traceId=")[1].split("&")[0]
            meta = {} if self.drop else {"calibragate_commitment": self.meta[tid]}
            return 200, {"data": [{"traceId": tid, "metadata": meta}], "meta": {}}
        if "/api/public/v3/scores" in url:
            def row(value, sid, at, by="ann", name=self.names[0]):
                return {"name": name, "dataType": "CATEGORICAL", "value": value, "updatedAt": at, "authorUserId": by,
                        "subject": {"kind": "trace", "id": sid}}
            data = [row("Pass", self.queued[0], "2026-12-22T10:02"), row("Fail", self.queued[0], "2026-12-22T10:01"),
                    row("Fail", self.queued[1], "2026-12-22T10:03"), row("Pass", "someone-elses-trace", "2026-12-22T10"),
                    {"name": "open coding", "dataType": "TEXT", "value": "hm", "subject": {"kind": "trace"}}]
            data += [row("Pass", self.queued[2], "2026-12-22T11", name=n) for n in self.names[1:]]
            return 200, {"data": data, "meta": {}}
        return 404, "no"


def _langfuse(fake):
    return adapters.Langfuse("q1", public_key="pk", secret_key="sk", transport=fake)


def test_langfuse_round_trip_is_blind_and_reads_back_drawn_items_only():
    fake = FakeLangfuse()
    lf = _langfuse(fake)
    manifest = lf.push(ITEMS)
    payload = json.dumps(next(c for c in fake.calls if c[1].endswith("/otel/v1/traces"))[2])
    assert "r1" not in payload and "0.5" not in payload and '"pi"' not in payload  # no run id, no π
    assert not any("/ingestion" in c[1] for c in fake.calls)  # closed to traces on Langfuse Cloud
    assert [m["pi"] for m in manifest] == [0.5, 0.5, 0.5]
    labels, other = lf.pull(manifest)
    assert [(lab.key, lab.human) for lab in labels] == [("k0", 1), ("k1", 0)]  # the later answer for k0 wins
    assert labels[0].pi == 0.5 and labels[0].seed == 4 and labels[0].note == "via langfuse"
    assert len(other) == 1  # a label on an item we did not draw: diagnostics only


def test_labels_without_a_verified_pi_are_diagnostics_only():
    fake = FakeLangfuse(drop_metadata=True)  # Ruling H2: a platform that loses the sampling record
    lf = _langfuse(fake)
    labels, other = lf.pull(lf.push(ITEMS))
    assert labels == [] and len(other) == 3 and "could not be verified" in other[-1]["reason"]
    fake = FakeLangfuse()
    lf = _langfuse(fake)
    manifest = lf.push(ITEMS)
    manifest[0]["pi"] = 0.9  # edited after the draw
    labels, _ = lf.pull(manifest)
    assert [lab.key for lab in labels] == ["k1"]


def test_same_answer_in_both_versions_stays_two_items():
    twice = [ITEMS[0], {**ITEMS[0], "run_id": "r2"}]
    assert len({m["remote_id"] for m in _langfuse(FakeLangfuse()).push(twice)}) == 2


def test_several_score_names_need_a_choice():
    fake = FakeLangfuse()
    fake.names = ["pass or fail", "tone"]
    lf = _langfuse(fake)
    with pytest.raises(adapters.AdapterError, match="--score-name"):
        lf.pull(lf.push(ITEMS))


def test_langfuse_host_prefers_base_url(monkeypatch):
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.setenv("LANGFUSE_HOST", "https://old.example.com/")
    assert _langfuse(None).host == "https://old.example.com"
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://new.example.com/")
    assert _langfuse(None).host == "https://new.example.com"
    monkeypatch.setenv("LANGFUSE_ANNOTATION_QUEUE_ID", "from-env")
    assert adapters.Langfuse(public_key="p", secret_key="s").queue_id == "from-env"


def test_langsmith_round_trip(monkeypatch):
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    monkeypatch.setattr(adapters.LangSmith, "INGEST_WAITS", (0, 0))
    calls, runs, state = [], {}, {"queue_tries": 0}

    def fake(method, url, headers, body):
        doc = json.loads(body) if body else None
        calls.append((method, url, doc))
        assert headers["x-api-key"] == "ls"
        if url.startswith(adapters.LangSmith.US):  # an EU key on the US host
            return 403, {"title": "Forbidden"}
        if "/api/v1/sessions?" in url:
            return 200, [{"id": "sess-1"}]
        if url.endswith("/api/v1/runs"):
            runs[doc["id"]] = doc
            return 202, {}
        if url.endswith("/runs/by-key"):
            state["queue_tries"] += 1  # runs are ingested asynchronously: the first try is too early
            return (404, {"title": "Not Found"}) if state["queue_tries"] == 1 else (200, None)
        if "/api/v1/feedback?" in url:
            if list(runs)[0] in url:  # newest first, as the API returns them, plus a bare comment
                return 200, [{"key": "correct", "score": None, "value": None, "modified_at": "2026-12-22T13"},
                             {"key": "correct", "score": 1.0, "modified_at": "2026-12-22T12",
                              "feedback_source": {"user_id": "ann"}},
                             {"key": "correct", "score": 0.0, "modified_at": "2026-12-22T11"}]
            return 200, []
        if "/api/v1/runs/" in url:
            return 200, runs[url.split("/runs/")[1].split("?")[0]]
        return 404, "no"

    ls = adapters.LangSmith("q2", api_key="ls", transport=fake)
    manifest = ls.push(ITEMS)
    keyed = next(c for c in calls if c[1].endswith("/runs/by-key"))[2]
    assert all(k["session_id"] == "sess-1" and "start_time" in k for k in keyed) and state["queue_tries"] == 2
    assert all('"pi"' not in json.dumps(r) and "r1" not in json.dumps(r["inputs"]) for r in runs.values())
    labels, _ = ls.pull(manifest)
    assert [(lab.key, lab.human, lab.by, lab.pi) for lab in labels] == [("k0", 1, "ann", 0.5)]


def test_queue_pull_counts_unanswered_draws(monkeypatch, tmp_path):
    fake = FakeLangfuse()
    monkeypatch.setattr(adapters, "http_transport", fake)
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.setenv(k, "x")
    monkeypatch.chdir(tmp_path)
    adapters.write_manifest("m.json", _langfuse(fake).push(ITEMS))
    assert main(["queue", "pull", "--to", "langfuse", "--queue", "q1", "--manifest", "m.json", "--labels", "l.jsonl"]) == 0
    assert [(lab.key, lab.human, lab.status) for lab in load_labels("l.jsonl")] == [
        ("k0", 1, "labelled"), ("k1", 0, "labelled"), ("k2", None, "skipped")]


def test_queue_cli_needs_keys(monkeypatch, tmp_path):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(adapters.AdapterError):
        adapters.Langfuse("q")


def test_import_inspect_json_and_eval_zip(tmp_path):
    log = {"version": 2, "status": "success", "eval": {"task": "claims", "model": "m"},
           "samples": [{"id": 1, "epoch": 1, "input": "q1", "target": "a", "output": {"completion": "a"},
                        "scores": {"match": {"value": "C", "explanation": "exact"}}},
                       {"id": 2, "epoch": 1, "input": "q2", "target": "b",
                        "output": {"choices": [{"message": {"content": "x"}}]},
                        "scores": {"match": {"value": "I"}}}]}
    (tmp_path / "log.json").write_text(json.dumps(log), encoding="utf-8")
    run = adapters.import_inspect(tmp_path / "log.json")
    assert run.label == "claims" and [t.output_text for t in run.traces] == ["a", "x"]
    with zipfile.ZipFile(tmp_path / "log.eval", "w") as z:
        z.writestr("header.json", json.dumps({"eval": log["eval"]}))
        for s in log["samples"]:
            z.writestr(f"samples/sample_{s['id']}_1.json", json.dumps(s))
    assert len(adapters.import_inspect(tmp_path / "log.eval").traces) == 2
    out = tmp_path / "run.jsonl"
    assert main(["import-graded", "inspect", str(tmp_path / "log.json"), "--out", str(out)]) == 0
    from calibragate.judge import Judge, JudgeConfig
    from calibragate.model import RunSet

    j = Judge(JudgeConfig.from_dict({"type": "python", "function": "calibragate.adapters:imported_score"}), None)
    assert [j.judge_trace(t).passed for t in RunSet.load(out).traces] == [True, False]


def test_real_inspect_log_with_two_epochs():
    """A real `.eval` from inspect_ai 0.3.298 on deepseek-flash: a Zstandard ZIP, which `zipfile` alone cannot read."""
    run = adapters.import_inspect(FIXTURES / "inspect_refund_mini.eval")
    got = {(t.case_id, t.repeat): (t.output_text, t.root.attributes[adapters.IMPORTED]) for t in run.traces}
    assert got == {("hard-word", 0): ("blue", False), ("hard-word", 1): ("blue", False),
                   ("late-3d", 0): ("4.80 EUR", True), ("late-3d", 1): ("75.20 EUR", False)}


def test_inspect_log_without_zstandard_says_what_to_install(monkeypatch, capsys, tmp_path):
    def unsupported(self, name, pwd=None):
        raise NotImplementedError("That compression method is not supported")

    monkeypatch.setattr(zipfile.ZipFile, "read", unsupported)
    monkeypatch.setitem(sys.modules, "zstandard", None)
    assert main(["import-graded", "inspect", str(FIXTURES / "inspect_refund_mini.eval"), "--out",
                 str(tmp_path / "x.jsonl")]) == 65
    assert "calibragate[inspect]" in "".join("".join(capsys.readouterr()).split())


def test_real_evalshift_run(tmp_path):
    """A real run of evalshift 1.8.1 (deepseek-flash against deepseek-v4-pro, two samples per example)."""
    src = adapters.import_evalshift(FIXTURES / "evalshift", role="source")
    tgt = adapters.import_evalshift(FIXTURES / "evalshift" / "raw.jsonl")  # the target arm is the default
    assert src.meta["model"].endswith("deepseek-flash") and tgt.meta["model"].endswith("deepseek-v4-pro")
    for run in (src, tgt):
        assert [(t.case_id, t.repeat) for t in run.traces] == [
            (c, r) for c in ("colour", "late-10d", "late-3d") for r in (0, 1)]
        assert all(t.root.attributes[adapters.IMPORTED] is True for t in run.traces)
    # evalshift stores the suite next to the project, not in the run folder; here it sits beside raw.jsonl
    assert src.traces[0].input.startswith("Reply with exactly one word") and src.traces[0].expected == {"answer": "blue"}
    with pytest.raises(adapters.AdapterError, match="compares the two arms"):
        adapters.import_evalshift(FIXTURES / "evalshift", scorer="llm_judge.equivalence")
    assert main(["import-graded", "evalshift", str(FIXTURES / "evalshift"), "--role", "source", "--out",
                 str(tmp_path / "s.jsonl")]) == 0


def test_evalshift_per_sample_scores_and_missing_scores(tmp_path):
    rows = [json.loads(x) for x in (FIXTURES / "evalshift" / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    score = json.loads((FIXTURES / "evalshift" / "scores.jsonl").read_text(encoding="utf-8").splitlines()[0])
    score["metadata"]["samples"]["target_scores"] = [1.0, 0.0]
    (tmp_path / "raw.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    (tmp_path / "scores.jsonl").write_text(json.dumps(score), encoding="utf-8")
    run = adapters.import_evalshift(tmp_path)
    got = {(t.case_id, t.repeat): t.root.attributes[adapters.IMPORTED] for t in run.traces}
    assert got[("colour", 0)] is True and got[("colour", 1)] is False  # not the mean, 0.5
    assert got[("late-3d", 0)] is None  # no score is not a fail


def test_mutation_operators_on_a_real_cassette():
    run = synth.run("base", {f"c{i}": [True, True] for i in range(20)})
    mutated, hit = gatebench.mutate_run(run, "prompt_injection", seed=1)
    assert hit and len(hit) == 2 and run.traces[0].output_text != "" and mutated is not run
    assert all(s.attributes.get("calibragate.source") == "live" for t in mutated.traces if t.case_id in hit
               for s in t.spans)
    assert gatebench.mutate_run(run, "noop")[1] == []
    with pytest.raises(ValueError):
        gatebench.mutate_run(run, "vibes")


def test_gatebench_quick_shape_and_track_e(tmp_path):
    doc = gatebench.run(reps=6, seed=3)
    assert len(doc["scores"]) == len(gatebench.GATES) * len(gatebench.TRACKS)
    e = doc["scores"][("e", "calibragate_0_4")]
    assert e["false_merge"] == 0 and e["override_proxy"] == 0  # PROTOCOL_CHANGE: blocked, approved not overridden
    md = gatebench.render_markdown(doc)
    assert "Track f" in md and "CalibraGate 0.4" in md
    real = gatebench.track_f(pairs=[({"estimate": {"delta": {"estimate": 0.0, "lo": -0.02, "hi": 0.02}}},
                                     {"estimate": {"delta": {"estimate": -0.1, "lo": -0.15, "hi": -0.05}}})])
    assert real["replay_pass_live_regression"] == 1.0


def test_queue_cli_round_trip_with_a_fake_langfuse(tmp_path, monkeypatch):
    fake = FakeLangfuse()
    monkeypatch.setattr(adapters, "http_transport", fake)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    base = synth.run("base", {f"c{i}": [True, i % 5 != 0] for i in range(12)})
    cand = synth.run("cand", {f"c{i}": [i % 4 != 0, True] for i in range(12)})
    b, c = base.save(tmp_path / "b.jsonl"), cand.save(tmp_path / "c.jsonl")
    cfg = tmp_path / "gate.toml"
    cfg.write_text('[grader]\ntype = "python"\nfunction = "tests.synth:grade"\n', encoding="utf-8")
    man, labs = tmp_path / "manifest.json", tmp_path / "labels.jsonl"
    common = ["--to", "langfuse", "--queue", "q1", "--manifest", str(man), "--config", str(cfg)]
    assert main(["queue", "push", str(b), str(c), "--budget", "4", *common]) == 0
    assert len(json.loads(man.read_text(encoding="utf-8"))) == len(fake.queued) > 0
    assert main(["queue", "pull", "--labels", str(labs), *common]) == 0
    pulled = load_labels(labs)
    assert len(pulled) == len(fake.queued) and sum(x.status == "labelled" for x in pulled) == 2
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    assert main(["queue", "pull", *common]) == 69


@pytest.mark.parametrize("platform", ["langfuse", "langsmith"])
def test_pull_on_real_responses(platform, monkeypatch):
    """Three items pushed, graded by a person in the web UI and pulled on 2026-12-23. Account ids are replaced."""
    for k in ("LANGSMITH_ENDPOINT", "LANGFUSE_HOST"):
        monkeypatch.delenv(k, raising=False)
    fx = json.loads((FIXTURES / "queues" / f"{platform}.json").read_text(encoding="utf-8"))
    seen = {e["url"]: (e["status"], e["body"]) for e in fx["exchanges"]}

    def replay(method, url, headers, body):
        assert method == "GET" and body is None
        return seen[url]

    def client():
        if platform == "langfuse":
            return adapters.Langfuse("queue-1", host="https://cloud.langfuse.com", public_key="pk", secret_key="sk",
                                     transport=replay)
        return adapters.LangSmith("queue-1", api_key="ls", transport=replay)

    labels, other = client().pull(fx["manifest"])
    assert {x.case_id: (x.human, x.pi, x.seed) for x in labels} == {
        "late-3d": (1, 0.62, 7), "late-20d": (0, 0.37, 7), "no-delay": (1, 0.51, 7)}
    assert other == []
    edited = [{**m, "pi": 0.99} if m["case_id"] == "late-3d" else m for m in fx["manifest"]]
    labels, other = client().pull(edited)  # π changed after the draw: that label is for diagnostics only
    assert {x.case_id for x in labels} == {"late-20d", "no-delay"} and len(other) == 1
