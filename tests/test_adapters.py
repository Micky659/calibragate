"""Phase 2.5: annotation-queue round trips (fake transports), importers, GateBench v1."""

from __future__ import annotations

import json
import zipfile

import pytest

from calibragate import adapters, gatebench
from calibragate.cli import main
from calibragate.labels import load_labels
from tests import synth

ITEMS = [{"key": f"k{i}", "case_id": f"c{i}", "repeat": 0, "run_id": "r1", "pi": 0.5, "seed": 4,
          "input": f"question {i}", "expected": "ref", "output": f"answer {i}"} for i in range(3)]


class FakeLangfuse:
    def __init__(self):
        self.calls = []
        self.queued = []

    def __call__(self, method, url, headers, body):
        doc = json.loads(body) if body else None
        self.calls.append((method, url, doc))
        assert headers["Authorization"].startswith("Basic ")
        if url.endswith("/api/public/ingestion"):
            return 207, {"successes": [], "errors": []}
        if "/annotation-queues/q1/items" in url:
            self.queued.append(doc["objectId"])
            return 200, {"id": "item"}
        if "/api/public/v3/scores" in url:
            data = [{"value": 1, "subject": {"kind": "trace", "id": self.queued[0]}, "authorUserId": "ann"},
                    {"value": 0, "subject": {"kind": "trace", "id": self.queued[1]}, "authorUserId": "ann"},
                    {"value": 1, "subject": {"kind": "trace", "id": "someone-elses-trace"}, "authorUserId": "x"}]
            return 200, {"data": data, "meta": {}}
        return 404, "no"


def test_langfuse_round_trip_is_blind_and_reads_back_drawn_items_only():
    fake = FakeLangfuse()
    lf = adapters.Langfuse("q1", public_key="pk", secret_key="sk", transport=fake)
    manifest = lf.push(ITEMS)
    ingest = next(c for c in fake.calls if c[1].endswith("/ingestion"))[2]
    payload = json.dumps(ingest)
    assert "r1" not in payload and "pi" not in json.dumps(ingest["batch"][0]["body"])  # no run id, no π
    assert [m["pi"] for m in manifest] == [0.5, 0.5, 0.5]
    labels, other = lf.pull(manifest)
    assert [(lab.key, lab.human) for lab in labels] == [("k0", 1), ("k1", 0)]
    assert labels[0].pi == 0.5 and labels[0].seed == 4 and labels[0].note == "via langfuse"
    assert len(other) == 1  # a label on an item we did not draw: diagnostics only


def test_langsmith_round_trip():
    calls = []

    def fake(method, url, headers, body):
        calls.append((method, url, json.loads(body) if body else None))
        assert headers["x-api-key"] == "ls"
        if "/api/v1/sessions?" in url:
            return 200, [{"id": "sess-1"}]
        if url.endswith("/api/v1/runs"):
            return 200, {}
        if url.endswith("/runs/by-key"):
            return 200, None
        if "/api/v1/feedback?" in url:
            return 200, [{"score": 1.0, "created_by": "ann"}] if ITEMS_ID[0] in url else []
        return 404, "no"

    ls = adapters.LangSmith("q2", api_key="ls", transport=fake)
    ITEMS_ID = [str(adapters.uuid.uuid5(adapters.uuid.NAMESPACE_URL, "calibragate:k0"))]
    manifest = ls.push(ITEMS)
    keyed = next(c for c in calls if c[1].endswith("/runs/by-key"))[2]
    assert all(k["session_id"] == "sess-1" and "start_time" in k for k in keyed)
    labels, _ = ls.pull(manifest)
    assert len(labels) == 1 and labels[0].key == "k0" and labels[0].human == 1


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


def test_import_evalshift_accepts_common_field_names(tmp_path):
    p = tmp_path / "raw.jsonl"
    p.write_text(json.dumps({"item_id": "a", "prompt": "q", "response": "r", "correct": True}) + "\n"
                 + json.dumps({"id": "b", "epoch": 1, "input": "q", "output": "r", "score": 0.0}) + "\n",
                 encoding="utf-8")
    run = adapters.import_evalshift(p)
    assert [(t.case_id, t.repeat) for t in run.traces] == [("a", 0), ("b", 1)]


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
    assert len(load_labels(labs)) == 2
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    assert main(["queue", "pull", *common]) == 69
