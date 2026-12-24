"""Adapters: label in the tools teams already use, and import runs graded elsewhere.

**Annotation-queue round trip (Langfuse, LangSmith).** CalibraGate draws the items (with known inclusion
probabilities), pushes each one as a *blind* object (input, reference and answer only: no version, no grader
verdict, no trace that would reveal either) into an annotation queue, records π in a local manifest, and later pulls
back labels **only for the drawn items**. Each item carries a salted commitment to its π; a label whose item comes back
without the matching commitment is diagnostics only. Labels people gave to anything else in the queue are kept apart: they feed the κ agreement
diagnostic, never the estimate, because design-based inference is only valid for items the sampler chose.

**Importers.** `import_inspect` reads an Inspect AI eval log (`.json`, or the `.eval` ZIP) and `import_evalshift`
reads an EvalShift run (`raw.jsonl` + `scores.jsonl`); both produce a CalibraGate run whose root spans carry the external score, gradable
with the `calibragate.adapters:imported_score` grader.

The HTTP clients use only the standard library; tests inject a fake transport. The importers are tested on real
Inspect and EvalShift output (`tests/fixtures/`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .model import OUTPUT_MESSAGES, RunSet, Span, Trace, stable_hash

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


def _new_entry(it: dict[str, Any], remote_id: str) -> dict[str, Any]:
    """Manifest row for one drawn item. π stays here, never on the platform (it is a function of the grader's
    verdict, so showing it would unblind the reviewer); the platform only gets the salted `commitment`."""
    row = {"remote_id": remote_id, "key": it["key"], "case_id": it.get("case_id"), "repeat": it.get("repeat", 0),
           "run_id": it.get("run_id", ""), "pi": it.get("pi"), "seed": it.get("seed"), "salt": uuid.uuid4().hex}
    row["commitment"] = commitment(row)
    return row


def commitment(m: dict[str, Any]) -> str:
    """Binds a drawn item to the inclusion probability it was drawn with. Stored with the item on the platform at
    push time and compared at pull time: a match proves the platform returned the same item and that nobody changed
    π after seeing the label. The salt keeps reviewers from recovering π by guessing."""
    body = json.dumps([m.get("salt"), m.get("key"), m.get("case_id"), m.get("repeat"), m.get("run_id"),
                       m.get("pi"), m.get("seed")])
    return hashlib.sha256(body.encode()).hexdigest()


def _sort_labels(manifest: list[dict[str, Any]], answers: dict[str, dict[str, Any]],
                 remote: Callable[[str], str | None], surface: str) -> tuple[list[Any], list[dict[str, Any]]]:
    """Labels that may enter the estimate, and those that may not. A label counts only when the item came back with
    the commitment it was pushed with; otherwise π cannot be trusted and the label is diagnostics only."""
    labels, other = [], []
    for m in manifest:
        a = answers.get(m["remote_id"])
        if a is None:
            continue
        if m.get("salt") and m.get("commitment") == commitment(m) and remote(m["remote_id"]) == m["commitment"]:
            labels.append(_to_label(m, a["value"], a["by"], surface))
        else:
            other.append({**a, "key": m["key"], "reason": "the item's sampling record (π) could not be verified"})
    return labels, other


# ------------------------------------------------------------------------------------------------------------
# Langfuse
# ------------------------------------------------------------------------------------------------------------
class Langfuse:
    """Langfuse public API: blind traces via OTLP (/api/public/otel/v1/traces; Langfuse Cloud no longer accepts
    traces on /api/public/ingestion), queue items via /api/public/annotation-queues/{queueId}/items, labels via
    /api/public/v3/scores, item metadata via /api/public/v2/observations."""

    def __init__(self, queue_id: str | None = None, host: str | None = None, public_key: str | None = None,
                 secret_key: str | None = None, score_name: str | None = None, transport: Transport | None = None):
        self.queue_id = queue_id or os.environ.get("LANGFUSE_ANNOTATION_QUEUE_ID") or ""
        if not self.queue_id:
            raise AdapterError("which queue? pass --queue or set LANGFUSE_ANNOTATION_QUEUE_ID")
        self.host = (host or os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
                     or "https://cloud.langfuse.com").rstrip("/")
        pk = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
        sk = secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
        if not (pk and sk):
            raise AdapterError("set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
        self.auth = "Basic " + base64.b64encode(f"{pk}:{sk}".encode()).decode()
        self.score_name = score_name
        self.t = transport or http_transport

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        status, data = self.t(method, self.host + path, {"Authorization": self.auth, "Content-Type": "application/json",
                                                         "x-langfuse-ingestion-version": "4"},
                              None if body is None else json.dumps(body).encode())
        if status >= 300:
            raise AdapterError(f"Langfuse {method} {path.split('?')[0]}: HTTP {status}: {str(data)[:200]}")
        return data

    def push(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Create one blind trace per drawn item and add it to the queue. Returns the push manifest (trace id,
        item key, π, seed), which `pull` needs: only these ids are ever read back as labels."""
        now = time.time_ns()
        manifest, spans = [], []
        for it in items:
            m = _new_entry(it, uuid.uuid4().hex)  # an OTLP trace id: 32 hex characters
            b = _blind(it)
            inp = json.dumps({"question": b["input"], "reference": b["expected"]}, ensure_ascii=False, default=str)
            attrs = {"langfuse.trace.name": "calibragate-blind-item", "langfuse.trace.input": inp,
                     "langfuse.trace.output": str(b["answer"]), "langfuse.observation.input": inp,
                     "langfuse.observation.output": str(b["answer"]),
                     "langfuse.trace.metadata.calibragate_commitment": m["commitment"],
                     "langfuse.observation.metadata.calibragate_commitment": m["commitment"]}
            spans.append({"traceId": m["remote_id"], "spanId": uuid.uuid4().hex[:16], "name": "calibragate-blind-item",
                          "kind": 1, "startTimeUnixNano": str(now), "endTimeUnixNano": str(now),
                          "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()]})
            manifest.append(m)
        if spans:
            res = self._call("POST", "/api/public/otel/v1/traces", {"resourceSpans": [{
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "calibragate"}}]},
                "scopeSpans": [{"scope": {"name": "calibragate"}, "spans": spans}]}]}) or {}
            rejected = int((res.get("partialSuccess") or {}).get("rejectedSpans") or 0) if isinstance(res, dict) else 0
            if rejected:
                raise AdapterError(f"Langfuse rejected {rejected} of {len(spans)} blind items")
        for m in manifest:
            self._call("POST", f"/api/public/annotation-queues/{self.queue_id}/items",
                       {"objectId": m["remote_id"], "objectType": "TRACE"})
        return manifest

    def _pages(self, path: str, q: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while True:
            data = self._call("GET", f"{path}?" + urllib.parse.urlencode(q)) or {}
            out += data.get("data") or []
            cursor = (data.get("meta") or {}).get("cursor")
            if not cursor:
                return out
            q = {**q, "cursor": cursor}

    def _remote_commitment(self, trace_id: str) -> str | None:
        rows = self._pages("/api/public/v2/observations", {"traceId": trace_id, "fields": "core,metadata", "limit": 10})
        for r in rows:
            c = (r.get("metadata") or {}).get("calibragate_commitment")
            if c:
                return str(c)
        return None

    def pull(self, manifest: list[dict[str, Any]]) -> tuple[list[Any], list[dict[str, Any]]]:
        """(labels for drawn items, other labels in the queue for κ diagnostics only)."""
        q: dict[str, Any] = {"queueId": self.queue_id, "fields": "subject,annotation", "limit": 100}
        if self.score_name:
            q["name"] = self.score_name
        scores = [s for s in self._pages("/api/public/v3/scores", q) if s.get("dataType") not in ("TEXT", "CORRECTION")]
        _one_name({str(s["name"]) for s in scores if s.get("name")}, "Langfuse")
        ids = {m["remote_id"] for m in manifest}
        answers: dict[str, dict[str, Any]] = {}
        other: list[dict[str, Any]] = []
        for s in sorted(scores, key=lambda s: str(s.get("updatedAt") or s.get("timestamp") or "")):  # latest wins
            subj = s.get("subject") or {}
            sid = subj.get("id") if subj.get("kind") == "trace" else subj.get("traceId")
            row = {"remote_id": sid, "value": s.get("value"), "by": s.get("authorUserId") or "langfuse"}
            if sid in ids:
                answers[str(sid)] = row
            else:
                other.append(row)
        labels, unverified = _sort_labels(manifest, answers, self._remote_commitment, "langfuse")
        return labels, other + unverified


def _one_name(names: set[str], tool: str) -> None:
    if len(names) > 1:
        raise AdapterError(f"{tool} returned several score names ({', '.join(sorted(names))}): "
                           "say which one is the pass/fail label with --score-name")


# ------------------------------------------------------------------------------------------------------------
# LangSmith
# ------------------------------------------------------------------------------------------------------------
class LangSmith:
    """LangSmith API: blind runs via POST /api/v1/runs, queue membership via
    /api/v1/annotation-queues/{id}/runs/by-key, labels via GET /api/v1/feedback, item metadata via
    GET /api/v1/runs/{id}."""

    US, EU = "https://api.smith.langchain.com", "https://eu.api.smith.langchain.com"
    INGEST_WAITS: tuple[float, ...] = (1, 2, 4, 8, 15, 30)

    def __init__(self, queue_id: str | None = None, project: str = "calibragate-blind", api_key: str | None = None,
                 endpoint: str | None = None, feedback_key: str | None = None, transport: Transport | None = None):
        self.queue_id = queue_id or os.environ.get("LANGSMITH_ANNOTATION_QUEUE_ID") or ""
        if not self.queue_id:
            raise AdapterError("which queue? pass --queue or set LANGSMITH_ANNOTATION_QUEUE_ID")
        self.project = project
        key = api_key or os.environ.get("LANGSMITH_API_KEY")
        if not key:
            raise AdapterError("set LANGSMITH_API_KEY")
        self.key = key
        given = endpoint or os.environ.get("LANGSMITH_ENDPOINT")
        self.endpoint = (given or self.US).rstrip("/")
        self._try_eu = not given  # keys belong to one region; the US API answers 401/403 to an EU key
        self.feedback_key = feedback_key
        self.t = transport or http_transport

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        head = {"x-api-key": self.key, "Content-Type": "application/json"}
        raw = None if body is None else json.dumps(body, default=str).encode()
        status, data = self.t(method, self.endpoint + path, head, raw)
        if status in (401, 403) and self._try_eu:
            status_eu, data_eu = self.t(method, self.EU + path, head, raw)
            if status_eu < 300:
                self.endpoint, status, data = self.EU, status_eu, data_eu
        self._try_eu = False
        if status >= 300:
            raise AdapterError(f"LangSmith {method} {path.split('?')[0]}: HTTP {status}: {str(data)[:200]}")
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
            m = _new_entry(it, str(uuid.uuid4()))
            m.update(session_id=session, start_time=now)
            b = _blind(it)
            self._call("POST", "/api/v1/runs", {"id": m["remote_id"], "name": "calibragate-blind-item",
                                                "run_type": "chain", "session_name": self.project,
                                                "start_time": now, "end_time": now,
                                                "inputs": {"question": b["input"], "reference": b["expected"]},
                                                "outputs": {"answer": b["answer"]},
                                                "extra": {"metadata": {"calibragate_commitment": m["commitment"]}}})
            keys.append({"run_id": m["remote_id"], "session_id": session, "start_time": now})
            manifest.append(m)
        if keys:  # runs are ingested asynchronously (HTTP 202); until they are, queueing them answers 404
            for wait in (*self.INGEST_WAITS, None):
                try:
                    self._call("POST", f"/api/v1/annotation-queues/{self.queue_id}/runs/by-key", keys)
                    break
                except AdapterError as e:
                    if wait is None or "HTTP 404" not in str(e):
                        raise
                    time.sleep(wait)
        return manifest

    def pull(self, manifest: list[dict[str, Any]]) -> tuple[list[Any], list[dict[str, Any]]]:
        by_id = {m["remote_id"]: m for m in manifest}
        answers: dict[str, dict[str, Any]] = {}
        names: set[str] = set()
        for rid in by_id:
            q = {"run": rid, **({"key": self.feedback_key} if self.feedback_key else {})}
            fb = [f for f in self._call("GET", "/api/v1/feedback?" + urllib.parse.urlencode(q)) or []
                  if f.get("score") is not None or f.get("value") is not None]  # a bare comment is not a label
            names |= {str(f["key"]) for f in fb if f.get("key")}
            if fb:
                f = max(fb, key=lambda f: str(f.get("modified_at") or f.get("created_at") or ""))  # the latest label
                src = f.get("feedback_source") or {}
                score = f.get("score")
                answers[rid] = {"remote_id": rid, "value": f.get("value") if score is None else score,
                                "by": str(src.get("user_id") or "langsmith")}
        _one_name(names, "LangSmith")

        def remote(rid: str) -> str | None:
            m = by_id[rid]
            q = {k: m[k] for k in ("session_id", "start_time") if m.get(k)}
            run = self._call("GET", f"/api/v1/runs/{rid}?" + urllib.parse.urlencode(q)) or {}
            return ((run.get("extra") or {}).get("metadata") or {}).get("calibragate_commitment")

        # LangSmith feedback is fetched per drawn run, so labels on other queue items are never even read
        return _sort_labels(manifest, answers, remote, "langsmith")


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
    # two runs of the same task share label, case and repeat: without the content in the id, the verdicts of one would
    # overwrite the other's when both are graded together
    tid = f"{label}-{case_id}-{repeat}-{stable_hash([output, score, explanation], 8)}"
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


def _zip_read(z: zipfile.ZipFile, name: str) -> bytes:
    """A ZIP member, including Zstandard ones (method 93), which Inspect writes and `zipfile` reads only from 3.14."""
    try:
        return z.read(name)
    except NotImplementedError:
        info = z.getinfo(name)
        if info.compress_type != 93:
            raise
    try:
        import zstandard
    except ImportError as exc:
        raise AdapterError("this .eval log is Zstandard-compressed: pip install 'calibragate[inspect]' "
                           "(or convert it: inspect log convert --to json)") from exc
    assert z.filename is not None
    with open(z.filename, "rb") as f:
        f.seek(info.header_offset)
        n_name, n_extra = struct.unpack("<HH", f.read(30)[26:30])  # the local header's own name/extra lengths
        f.seek(n_name + n_extra, 1)
        return zstandard.ZstdDecompressor().decompressobj().decompress(f.read(info.compress_size))


def import_inspect(path: str | Path, label: str | None = None, scorer: str | None = None) -> RunSet:
    """An Inspect AI eval log (.json EvalLog or .eval ZIP) as a run. Score values C/I, booleans or numbers ≥ 0.5."""
    p = Path(path)
    samples: list[dict[str, Any]] = []
    header: dict[str, Any] = {}
    if p.suffix == ".eval" or zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
            if "header.json" in names:
                header = json.loads(_zip_read(z, "header.json"))
            elif "_journal/start.json" in names:
                header = json.loads(_zip_read(z, "_journal/start.json"))
            for n in sorted(names):
                if n.startswith("samples/") and n.endswith(".json"):
                    samples.append(json.loads(_zip_read(z, n)))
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


def import_evalshift(path: str | Path, label: str | None = None, role: str = "target",
                     scorer: str | None = None) -> RunSet:
    """One arm of an EvalShift run: `raw.jsonl` (one row per prompt, example, role and sample) joined with
    `scores.jsonl` next to it, plus the suite's inputs and expected answers when the suite file is still there.

    EvalShift's scores are per example, with the per-sample values in `metadata.samples`. Its `semantic` and
    `llm_judge` evaluators compare the two arms with each other, so they are not a pass/fail for one arm and are
    refused; by default the first evaluator that scores an arm on its own is used."""
    p = Path(path)
    raw = p / "raw.jsonl" if p.is_dir() else p
    if role not in ("source", "target"):
        raise AdapterError("role must be source or target")

    def rows(f: Path) -> list[dict[str, Any]]:
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.is_file() else []

    calls = [r for r in rows(raw) if r.get("role") == role]
    if not calls:
        raise AdapterError(f"{raw}: no rows with role {role!r}; is this an EvalShift raw.jsonl?")
    scores = rows(raw.parent / "scores.jsonl")
    absolute = [s for s in scores if s.get("kind") not in ("semantic", "llm_judge")]
    if scorer and any(s["evaluator_name"] == scorer for s in scores) and \
            not any(s["evaluator_name"] == scorer for s in absolute):
        raise AdapterError(f"{scorer} compares the two arms with each other; it is not a pass/fail score for one arm")
    names = list(dict.fromkeys(s["evaluator_name"] for s in absolute))
    if scorer and scorer not in names:
        raise AdapterError(f"no evaluator {scorer!r} in scores.jsonl (have: {', '.join(names) or 'none'})")
    name = scorer or next(iter(names), None)
    by = {(s["prompt_id"], s["example_id"]): s for s in absolute if s["evaluator_name"] == name}

    def value(c: dict[str, Any]) -> float | None:
        s = by.get((c["prompt_id"], c["example_id"]))
        if s is None or s.get("error"):
            return None
        smp = (s.get("metadata") or {}).get("samples") or {}
        each = smp.get(f"{role}_scores") or []
        if smp and int(smp.get("n") or 0) > 1:  # which sample failed to score is not recorded, so do not guess
            return each[c.get("sample_index", 0)] if len(each) == smp["n"] else None
        return s.get(f"{role}_score")

    state_file = raw.parent / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    suite: dict[str, dict[str, Any]] = {}
    if state.get("suite_path"):  # relative to the project, three levels above .evalshift/runs/<id>
        for root in (raw.parent, raw.parent.parent.parent.parent):
            suite = suite or {str(r.get("id")): r for r in rows(root / state["suite_path"])}
    many = len({c["prompt_id"] for c in calls}) > 1
    run = RunSet(label=label or role, meta={"imported_from": "evalshift", "run_id": calls[0].get("run_id"),
                                            "model": calls[0].get("model_id"), "role": role, "evaluator": name})
    for c in calls:
        ex = suite.get(str(c["example_id"]), {})
        inputs, expected = ex.get("inputs"), ex.get("expected")
        if isinstance(inputs, dict) and list(inputs) == ["input"]:
            inputs = inputs["input"]
        cid = f"{c['prompt_id']}/{c['example_id']}" if many else str(c["example_id"])
        t = _trace(cid, int(c.get("sample_index") or 0), run.label, inputs, expected, str(c.get("text") or ""),
                   _score_value(value(c)))
        t.error = c.get("error")
        run.traces.append(t)
    run.traces.sort(key=lambda t: (t.case_id, t.repeat))
    return run


def imported_score(input: Any = None, output: str = "", expected: Any = None, trace: Any = None) -> dict[str, Any]:
    """Grader that returns the score the run was imported with (`[grader] function =
    "calibragate.adapters:imported_score"`)."""
    root = getattr(trace, "root", None)
    if root is None or root.attributes.get(IMPORTED) is None:
        return {"pass": False, "reason": "no imported score on this trace"}
    v = root.attributes[IMPORTED]
    return {"pass": bool(v), "reason": str(root.attributes.get("calibragate.import.explanation") or "imported score")}
