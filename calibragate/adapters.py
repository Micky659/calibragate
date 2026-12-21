"""Adapters: label in the tools teams already use, and import runs graded elsewhere.

**Annotation-queue round trip (Langfuse, LangSmith).** CalibraGate draws the items (with known inclusion
probabilities), pushes each one as a *blind* object (input, reference and answer only: no version, no grader
verdict, no trace that would reveal either) into an annotation queue, records π, and later pulls back labels **only
for the drawn items**. Labels people gave to anything else in the queue are kept apart: they feed the κ agreement
diagnostic, never the estimate, because design-based inference is only valid for items the sampler chose.

**Importers.** `import_inspect` reads an Inspect AI eval log (`.json`, or the `.eval` ZIP) and `import_evalshift`
reads an EvalShift `raw.jsonl`; both produce a CalibraGate run whose root spans carry the external score, gradable
with the `calibragate.adapters:imported_score` grader.

The HTTP clients use only the standard library; tests inject a fake transport. Nothing here has been run against
the live services yet (see BLOCKED_ON_HUMAN.md).
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .model import OUTPUT_MESSAGES, RunSet, Span, Trace

Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, Any]]


def http_transport(method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed https endpoints
            raw = r.read()
            return r.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode("utf-8", "replace")


class AdapterError(RuntimeError):
    pass


def _blind(item: dict[str, Any]) -> dict[str, Any]:
    """Only what a person needs to grade: never the version, run id or grader verdict."""
    return {"input": item.get("input"), "expected": item.get("expected"), "answer": item.get("output")}


# ------------------------------------------------------------------------------------------------------------
# Langfuse
# ------------------------------------------------------------------------------------------------------------
class Langfuse:
    """Langfuse public API: blind traces via /api/public/ingestion, queue items via
    /api/public/annotation-queues/{queueId}/items, labels via /api/public/v3/scores."""

    def __init__(self, queue_id: str, host: str | None = None, public_key: str | None = None,
                 secret_key: str | None = None, score_name: str = "correct", transport: Transport | None = None):
        self.queue_id = queue_id
        self.host = (host or os.environ.get("LANGFUSE_HOST") or "https://cloud.langfuse.com").rstrip("/")
        pk = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
        sk = secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
        if not (pk and sk):
            raise AdapterError("set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
        self.auth = "Basic " + base64.b64encode(f"{pk}:{sk}".encode()).decode()
        self.score_name = score_name
        self.t = transport or http_transport

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        status, data = self.t(method, self.host + path, {"Authorization": self.auth, "Content-Type": "application/json"},
                              None if body is None else json.dumps(body).encode())
        if status >= 300 and status != 207:
            raise AdapterError(f"Langfuse {method} {path}: HTTP {status}: {str(data)[:200]}")
        return data

    @staticmethod
    def trace_id(item: dict[str, Any]) -> str:
        return "cg-" + uuid.uuid5(uuid.NAMESPACE_URL, "calibragate:" + str(item["key"])).hex

    def push(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Create one blind trace per drawn item and add it to the queue. Returns the push manifest (trace id,
        item key, π, seed), which `pull` needs: only these ids are ever read back as labels."""
        now = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        batch = [{"id": str(uuid.uuid4()), "type": "trace-create", "timestamp": now,
                  "body": {"id": self.trace_id(it), "name": "calibragate-blind-item", "timestamp": now,
                           "input": {"question": _blind(it)["input"], "reference": _blind(it)["expected"]},
                           "output": _blind(it)["answer"], "tags": ["calibragate", "blind"]}} for it in items]
        if batch:
            self._call("POST", "/api/public/ingestion", {"batch": batch})
        manifest = []
        for it in items:
            tid = self.trace_id(it)
            self._call("POST", f"/api/public/annotation-queues/{self.queue_id}/items",
                       {"objectId": tid, "objectType": "TRACE"})
            manifest.append({"remote_id": tid, "key": it["key"], "case_id": it.get("case_id"),
                             "repeat": it.get("repeat", 0), "run_id": it.get("run_id", ""), "pi": it.get("pi"),
                             "seed": it.get("seed")})
        return manifest

    def _scores(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cursor = None
        while True:
            q = {"queueId": self.queue_id, "name": self.score_name, "fields": "subject,annotation", "limit": 100}
            if cursor:
                q["cursor"] = cursor
            data = self._call("GET", "/api/public/v3/scores?" + urllib.parse.urlencode(q)) or {}
            out += data.get("data") or []
            cursor = (data.get("meta") or {}).get("cursor")
            if not cursor:
                return out

    def pull(self, manifest: list[dict[str, Any]]) -> tuple[list[Any], list[dict[str, Any]]]:
        """(labels for drawn items, other labels in the queue for κ diagnostics only)."""
        scores = self._scores()
        by_id = {m["remote_id"]: m for m in manifest}
        drawn: list[dict[str, Any]] = []
        other: list[dict[str, Any]] = []
        for s in scores:
            subj = s.get("subject") or {}
            sid = subj.get("id") if subj.get("kind") == "trace" else subj.get("traceId")
            row = {"remote_id": sid, "value": s.get("value"), "by": s.get("authorUserId") or "langfuse"}
            (drawn if sid in by_id else other).append(row)
        return [_to_label(by_id[r["remote_id"]], r["value"], r["by"], "langfuse") for r in drawn], other


# ------------------------------------------------------------------------------------------------------------
# LangSmith
# ------------------------------------------------------------------------------------------------------------
class LangSmith:
    """LangSmith API: blind runs via POST /api/v1/runs, queue membership via
    /api/v1/annotation-queues/{id}/runs/by-key, labels via GET /api/v1/feedback."""

    def __init__(self, queue_id: str, project: str = "calibragate-blind", api_key: str | None = None,
                 endpoint: str | None = None, feedback_key: str = "correct", transport: Transport | None = None):
        self.queue_id = queue_id
        self.project = project
        key = api_key or os.environ.get("LANGSMITH_API_KEY")
        if not key:
            raise AdapterError("set LANGSMITH_API_KEY")
        self.key = key
        self.endpoint = (endpoint or os.environ.get("LANGSMITH_ENDPOINT") or "https://api.smith.langchain.com").rstrip("/")
        self.feedback_key = feedback_key
        self.t = transport or http_transport

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        status, data = self.t(method, self.endpoint + path, {"x-api-key": self.key, "Content-Type": "application/json"},
                              None if body is None else json.dumps(body).encode())
        if status >= 300:
            raise AdapterError(f"LangSmith {method} {path}: HTTP {status}: {str(data)[:200]}")
        return data

    def _session_id(self) -> str:
        found = self._call("GET", "/api/v1/sessions?" + urllib.parse.urlencode({"name": self.project})) or []
        if found:
            return str(found[0]["id"])
        return str(self._call("POST", "/api/v1/sessions", {"name": self.project})["id"])

    def push(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        session = self._session_id()
        now = time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime())
        keys, manifest = [], []
        for it in items:
            rid = str(uuid.uuid5(uuid.NAMESPACE_URL, "calibragate:" + str(it["key"])))
            b = _blind(it)
            self._call("POST", "/api/v1/runs", {"id": rid, "name": "calibragate-blind-item", "run_type": "chain",
                                                "session_name": self.project, "start_time": now, "end_time": now,
                                                "inputs": {"question": b["input"], "reference": b["expected"]},
                                                "outputs": {"answer": b["answer"]}})
            keys.append({"run_id": rid, "session_id": session, "start_time": now})
            manifest.append({"remote_id": rid, "key": it["key"], "case_id": it.get("case_id"),
                             "repeat": it.get("repeat", 0), "run_id": it.get("run_id", ""), "pi": it.get("pi"),
                             "seed": it.get("seed")})
        if keys:
            self._call("POST", f"/api/v1/annotation-queues/{self.queue_id}/runs/by-key", keys)
        return manifest

    def pull(self, manifest: list[dict[str, Any]]) -> tuple[list[Any], list[dict[str, Any]]]:
        by_id = {m["remote_id"]: m for m in manifest}
        drawn = []
        for rid, m in by_id.items():
            fb = self._call("GET", "/api/v1/feedback?" + urllib.parse.urlencode(
                {"run": rid, "key": self.feedback_key})) or []
            for f in fb[-1:]:  # the latest label for the item
                drawn.append(_to_label(m, f.get("score", f.get("value")), str(f.get("created_by") or "langsmith"),
                                       "langsmith"))
        return drawn, []  # LangSmith feedback is fetched per drawn run, so no other items are ever read


def _to_label(m: dict[str, Any], value: Any, by: str, surface: str) -> Any:
    from .labels import Label

    if isinstance(value, str):
        v = value.strip().lower()
        human: int | None = 1 if v in ("1", "true", "pass", "correct", "yes", "c") else (
            0 if v in ("0", "false", "fail", "incorrect", "no", "i") else None)
    elif isinstance(value, bool):
        human = int(value)
    elif isinstance(value, (int, float)):
        human = 1 if value >= 0.5 else 0
    else:
        human = None
    return Label(key=str(m["key"]), human=human, case_id=str(m.get("case_id") or ""), repeat=int(m.get("repeat") or 0),
                 run_id=str(m.get("run_id") or ""), pi=m.get("pi"), by=by, ts=time.time(),
                 status="labelled" if human is not None else "unsure", seed=m.get("seed"),
                 note=f"via {surface}")


def write_manifest(path: str | Path, manifest: list[dict[str, Any]]) -> None:
    Path(path).write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data)


# ------------------------------------------------------------------------------------------------------------
# importers
# ------------------------------------------------------------------------------------------------------------
IMPORTED = "calibragate.import.score"


def _trace(case_id: str, repeat: int, label: str, inp: Any, target: Any, output: str, score: Any,
           explanation: str = "") -> Trace:
    tid = f"{label}-{case_id}-{repeat}"
    root = Span(span_id=f"{tid}-root", trace_id=tid, parent_id=None, name="imported",
                attributes={"gen_ai.operation.name": "invoke_agent", OUTPUT_MESSAGES: output,
                            IMPORTED: score, "calibragate.import.explanation": explanation})
    return Trace(trace_id=tid, case_id=str(case_id), repeat=repeat, spans=[root], input=inp, expected=target)


def _score_value(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v >= 0.5
    if isinstance(v, str):
        s = v.strip().upper()
        return True if s in ("C", "CORRECT", "PASS", "TRUE", "1") else (False if s in ("I", "INCORRECT", "FAIL",
                                                                                         "FALSE", "0", "N") else None)
    return None


def import_inspect(path: str | Path, label: str | None = None, scorer: str | None = None) -> RunSet:
    """An Inspect AI eval log (.json EvalLog or .eval ZIP) as a run. Score values C/I, booleans or numbers ≥ 0.5."""
    p = Path(path)
    samples: list[dict[str, Any]] = []
    header: dict[str, Any] = {}
    if p.suffix == ".eval" or zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
            if "header.json" in names:
                header = json.loads(z.read("header.json"))
            elif "_journal/start.json" in names:
                header = json.loads(z.read("_journal/start.json"))
            for n in sorted(names):
                if n.startswith("samples/") and n.endswith(".json"):
                    samples.append(json.loads(z.read(n)))
    else:
        doc = json.loads(p.read_text(encoding="utf-8"))
        header, samples = doc, doc.get("samples") or []
    ev = header.get("eval") or {}
    run = RunSet(label=label or str(ev.get("task") or p.stem),
                 meta={"imported_from": "inspect_ai", "model": ev.get("model"), "task": ev.get("task")})
    for s in samples:
        scores = s.get("scores") or {}
        name = scorer or next(iter(scores), None)
        sc = scores.get(name) if name else None
        out = s.get("output") or {}
        text = out.get("completion") or ""
        if not text and out.get("choices"):
            msg = (out["choices"][0] or {}).get("message") or {}
            c = msg.get("content")
            text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
        run.traces.append(_trace(str(s.get("id")), int(s.get("epoch", 1)) - 1, run.label, s.get("input"),
                                 s.get("target"), text, _score_value((sc or {}).get("value")),
                                 str((sc or {}).get("explanation") or "")))
    return run


def import_evalshift(path: str | Path, label: str | None = None) -> RunSet:
    """An EvalShift `raw.jsonl`: one JSON object per graded sample. Field names vary between versions, so the
    common spellings are accepted: id/item_id/sample_id, repeat/epoch/seed_index, input/prompt/question,
    reference/target/expected, output/response/completion, and score/correct/passed/label."""
    p = Path(path)
    run = RunSet(label=label or p.parent.name or p.stem, meta={"imported_from": "evalshift"})

    def first(d: dict[str, Any], *keys: str) -> Any:
        return next((d[k] for k in keys if k in d and d[k] is not None), None)

    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        cid = str(first(d, "id", "item_id", "sample_id") or i)
        rep = int(first(d, "repeat", "epoch", "seed_index") or 0)
        run.traces.append(_trace(cid, rep, run.label, first(d, "input", "prompt", "question"),
                                 first(d, "reference", "target", "expected"),
                                 str(first(d, "output", "response", "completion") or ""),
                                 _score_value(first(d, "score", "correct", "passed", "label"))))
    return run


def imported_score(input: Any = None, output: str = "", expected: Any = None, trace: Any = None) -> dict[str, Any]:
    """Grader that returns the score the run was imported with (`[grader] function =
    "calibragate.adapters:imported_score"`)."""
    root = getattr(trace, "root", None)
    if root is None or root.attributes.get(IMPORTED) is None:
        return {"pass": False, "reason": "no imported score on this trace"}
    v = root.attributes[IMPORTED]
    return {"pass": bool(v), "reason": str(root.attributes.get("calibragate.import.explanation") or "imported score")}
