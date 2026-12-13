"""OpenTelemetry interop: import OTLP JSON and span-per-line JSONL, normalise other conventions to GenAI
semconv, export cassettes back to OTLP JSON, and lint traces against the conventions.

Supported inputs
* OTLP/JSON (`{"resourceSpans": [...]}`), as written by the OTel Collector file exporter or any OTLP SDK.
* One span per line (flattened attributes), as written by many in-process exporters.
* OpenInference attributes (Arize Phoenix, LangChain/LlamaIndex instrumentors) and the older
  OpenLLMetry `gen_ai.prompt.N` / `traceloop.*` attributes are mapped onto GenAI semconv.
"""

from __future__ import annotations

import base64
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .model import (
    AGENT_NAME,
    CASE_ID,
    INPUT_MESSAGES,
    INPUT_TOKENS,
    OP,
    OUTPUT_MESSAGES,
    OUTPUT_TOKENS,
    PROVIDER,
    REPEAT,
    REQUEST_MODEL,
    TOOL_ARGS,
    TOOL_NAME,
    TOOL_RESULT,
    RunSet,
    Span,
    Trace,
    messages,
)

WELL_KNOWN_OPS = {
    "chat", "create_agent", "create_memory", "create_memory_store", "delete_memory", "delete_memory_store",
    "embeddings", "execute_tool", "fetch_response", "generate_content", "invoke_agent", "invoke_runner",
    "invoke_workflow", "plan", "realtime_inference", "retrieval", "search_memory", "text_completion",
    "update_memory", "upsert_memory", "user_speech",
}
_KIND = {0: "UNSPECIFIED", 1: "INTERNAL", 2: "SERVER", 3: "CLIENT", 4: "PRODUCER", 5: "CONSUMER"}


# --------------------------------------------------------------------------------------------------------
# OTLP AnyValue <-> python
# --------------------------------------------------------------------------------------------------------
def _from_any(v: dict[str, Any]) -> Any:
    if not isinstance(v, dict):
        return v
    if "stringValue" in v:
        s = v["stringValue"]
        if s[:1] in "[{":
            try:
                return json.loads(s)
            except ValueError:
                return s
        return s
    if "intValue" in v:
        return int(v["intValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "arrayValue" in v:
        return [_from_any(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return {kv["key"]: _from_any(kv.get("value", {})) for kv in v["kvlistValue"].get("values", [])}
    if "bytesValue" in v:
        return base64.b64decode(v["bytesValue"]).decode("utf-8", "replace")
    return None


def _to_any(v: Any) -> dict[str, Any]:
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, str):
        return {"stringValue": v}
    if isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v):
        return {"arrayValue": {"values": [_to_any(x) for x in v]}}
    return {"stringValue": json.dumps(v, ensure_ascii=False, default=str)}


def _attrs(items: Any) -> dict[str, Any]:
    if isinstance(items, dict):
        return dict(items)
    return {kv["key"]: _from_any(kv.get("value", {})) for kv in items or []}


def _hex(v: Any) -> str:
    if not v:
        return ""
    s = str(v)
    try:  # protobuf-JSON encodes ids as base64
        if len(s) in (12, 24) and not all(c in "0123456789abcdef" for c in s.lower()):
            return base64.b64decode(s).hex()
    except ValueError:
        pass
    return s.lower()


# --------------------------------------------------------------------------------------------------------
# Normalisation of other conventions onto GenAI semconv
# --------------------------------------------------------------------------------------------------------
def _flat_messages(a: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """OpenInference `llm.input_messages.0.message.role` / OpenLLMetry `gen_ai.prompt.0.role` flattening."""
    rows: dict[int, dict[str, Any]] = defaultdict(dict)
    for k, v in a.items():
        if not k.startswith(prefix):
            continue
        rest = k[len(prefix):].split(".")
        if not rest or not rest[0].isdigit():
            continue
        field = rest[-1]
        rows[int(rest[0])][field] = v
    out = []
    for i in sorted(rows):
        r = rows[i]
        out.append({"role": r.get("role", "user"), "parts": [{"type": "text", "content": str(r.get("content", ""))}]})
    return out


def normalise(a: dict[str, Any], name: str) -> dict[str, Any]:
    a = dict(a)
    if OP in a:
        if a[OP] == "execute_tool" and TOOL_NAME not in a:
            a[TOOL_NAME] = name.replace("execute_tool", "").strip() or name
        return a
    kind = str(a.get("openinference.span.kind", a.get("traceloop.span.kind", ""))).upper()
    if kind in ("LLM", "CHAT"):
        a[OP] = "chat"
        a.setdefault(REQUEST_MODEL, a.get("llm.model_name") or a.get("gen_ai.request.model", ""))
        if "llm.provider" in a or "llm.system" in a:
            a.setdefault(PROVIDER, a.get("llm.provider") or a.get("llm.system"))
        if "gen_ai.system" in a:
            a.setdefault(PROVIDER, a["gen_ai.system"])
        a.setdefault(INPUT_TOKENS, a.get("llm.token_count.prompt", a.get("gen_ai.usage.prompt_tokens", 0)))
        a.setdefault(OUTPUT_TOKENS, a.get("llm.token_count.completion", a.get("gen_ai.usage.completion_tokens", 0)))
        msgs_in = _flat_messages(a, "llm.input_messages.") or _flat_messages(a, "gen_ai.prompt.")
        msgs_out = _flat_messages(a, "llm.output_messages.") or _flat_messages(a, "gen_ai.completion.")
        a.setdefault(INPUT_MESSAGES, msgs_in or messages("user", a.get("input.value", "")))
        a.setdefault(OUTPUT_MESSAGES, msgs_out or messages("assistant", a.get("output.value", "")))
    elif kind in ("TOOL", "RETRIEVER"):
        a[OP] = "execute_tool"
        a.setdefault(TOOL_NAME, a.get("tool.name") or a.get("traceloop.entity.name") or name)
        if kind == "RETRIEVER":
            a.setdefault("gen_ai.tool.type", "datastore")
        raw_in = a.get("input.value", a.get("traceloop.entity.input", a.get("tool.parameters")))
        a.setdefault(TOOL_ARGS, _maybe_json(raw_in))
        a.setdefault(TOOL_RESULT, _maybe_json(a.get("output.value", a.get("traceloop.entity.output"))))
    elif kind in ("AGENT", "CHAIN", "WORKFLOW", "TASK"):
        a[OP] = "invoke_agent" if kind == "AGENT" else ("invoke_workflow" if kind in ("CHAIN", "WORKFLOW") else "plan")
        a.setdefault(AGENT_NAME, a.get("traceloop.entity.name") or name)
        a.setdefault(INPUT_MESSAGES, messages("user", _maybe_json(a.get("input.value", a.get("traceloop.entity.input", "")))))
        a.setdefault(OUTPUT_MESSAGES, messages("assistant", _maybe_json(a.get("output.value", a.get("traceloop.entity.output", "")))))
    return a


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


# --------------------------------------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------------------------------------
def _span_from_otlp(d: dict[str, Any]) -> Span:
    a = normalise(_attrs(d.get("attributes")), d.get("name", ""))
    status = d.get("status") or {}
    code = status.get("code", 0)
    kind = d.get("kind", 1)
    return Span(
        span_id=_hex(d.get("spanId") or d.get("span_id")),
        trace_id=_hex(d.get("traceId") or d.get("trace_id")),
        parent_id=_hex(d.get("parentSpanId") or d.get("parent_span_id") or d.get("parent_id")) or None,
        name=d.get("name", ""),
        start_ns=int(d.get("startTimeUnixNano") or d.get("start_ns") or 0),
        end_ns=int(d.get("endTimeUnixNano") or d.get("end_ns") or 0),
        attributes=a,
        status="error" if code in (2, "STATUS_CODE_ERROR", "ERROR", "error") else "ok",
        kind=_KIND.get(kind, str(kind).replace("SPAN_KIND_", "")) if not isinstance(kind, str) else
        kind.replace("SPAN_KIND_", ""),
        events=[{"name": e.get("name"), "attributes": _attrs(e.get("attributes"))} for e in d.get("events", [])],
    )


def _group(spans: list[Span]) -> list[Trace]:
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for s in spans:
        by_trace[s.trace_id].append(s)
    traces = []
    for tid, group in by_trace.items():
        t = Trace(trace_id=tid, case_id=tid, spans=group)
        root = t.root
        if root is not None:
            ra = root.attributes
            t.case_id = str(ra.get(CASE_ID) or ra.get("gen_ai.conversation.id") or ra.get("session.id") or tid)
            t.repeat = int(ra.get(REPEAT, 0))
            t.input = ra.get("calibragate.input") or _first_text(ra.get(INPUT_MESSAGES))
            if root.status == "error":
                t.error = str(ra.get("error.type", "error"))
        traces.append(t)
    # same case seen several times without explicit repeats: number them
    counts: dict[str, int] = defaultdict(int)
    for t in sorted(traces, key=lambda t: (t.case_id, min((s.start_ns for s in t.spans), default=0))):
        if t.repeat == 0:
            t.repeat = counts[t.case_id]
        counts[t.case_id] = max(counts[t.case_id], t.repeat) + 1
    return traces


def _first_text(msgs: Any) -> Any:
    from .model import text_of

    if isinstance(msgs, list):
        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        if users:
            return text_of([users[-1]])
    return msgs


def import_otlp(doc: dict[str, Any], label: str) -> RunSet:
    spans: list[Span] = []
    for rs in doc.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", rs.get("instrumentationLibrarySpans", [])):
            for d in ss.get("spans", []):
                spans.append(_span_from_otlp(d))
    return RunSet(label=label, traces=_group(spans))


def import_span_lines(lines: list[dict[str, Any]]) -> list[Trace]:
    spans = []
    for d in lines:
        if "context" in d:  # opentelemetry-python ConsoleSpanExporter JSON
            ctx = d["context"]
            d = {**d, "traceId": ctx.get("trace_id", "").removeprefix("0x"),
                 "spanId": ctx.get("span_id", "").removeprefix("0x"),
                 "parentSpanId": (d.get("parent_id") or "").removeprefix("0x"),
                 "kind": d.get("kind", "SPAN_KIND_INTERNAL")}
        spans.append(_span_from_otlp(d))
    return _group(spans)


# --------------------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------------------
def export_otlp(run: RunSet, service: str = "calibragate") -> dict[str, Any]:
    kind_code = {v: k for k, v in _KIND.items()}
    out_spans = []
    for t in run.traces:
        tid = (t.trace_id + "0" * 32)[:32]
        for s in t.spans:
            attrs = dict(s.attributes)
            if s.parent_id is None:
                attrs.setdefault(CASE_ID, t.case_id)
                attrs.setdefault(REPEAT, t.repeat)
            out_spans.append({
                "traceId": tid, "spanId": (s.span_id + "0" * 16)[:16],
                "parentSpanId": (s.parent_id + "0" * 16)[:16] if s.parent_id else "",
                "name": s.name, "kind": kind_code.get(s.kind, 1),
                "startTimeUnixNano": str(s.start_ns), "endTimeUnixNano": str(s.end_ns),
                "attributes": [{"key": k, "value": _to_any(v)} for k, v in attrs.items()],
                "status": {"code": 2 if s.status == "error" else 1},
                "events": [{"name": e.get("name"), "attributes": [{"key": k, "value": _to_any(v)}
                                                                  for k, v in (e.get("attributes") or {}).items()]}
                           for e in s.events],
            })
    return {"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": service}}]},
        "scopeSpans": [{"scope": {"name": "calibragate"}, "spans": out_spans}],
    }]}


# --------------------------------------------------------------------------------------------------------
# Lint against GenAI semconv
# --------------------------------------------------------------------------------------------------------
@dataclass
class Finding:
    severity: str  # error | warn | info
    rule: str
    message: str
    span: str = ""
    trace: str = ""


def lint(run: RunSet, max_findings: int = 200) -> list[Finding]:
    """Check what CalibraGate needs from a trace (and what the GenAI conventions ask for)."""
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()

    def add(sev: str, rule: str, msg: str, span: Span, trace: Trace) -> None:
        key = (rule, span.label)
        if key in seen:
            return
        seen.add(key)
        findings.append(Finding(sev, rule, msg, span.label, trace.case_id))

    for t in run.traces:
        if not t.spans:
            findings.append(Finding("error", "empty-trace", "trace has no spans", trace=t.case_id))
            continue
        if len(t.roots) > 1:
            add("warn", "multiple-roots", f"{len(t.roots)} root spans; the first is treated as the agent run",
                t.roots[1], t)
        for s in t.spans:
            a = s.attributes
            op = a.get(OP)
            if not op:
                add("error", "missing-operation", "span has no gen_ai.operation.name", s, t)
                continue
            if op not in WELL_KNOWN_OPS:
                add("warn", "unknown-operation", f"gen_ai.operation.name={op!r} is not a well-known value", s, t)
            if op == "execute_tool":
                if not a.get(TOOL_NAME):
                    add("error", "tool-name", "execute_tool span without gen_ai.tool.name", s, t)
                if TOOL_ARGS not in a or TOOL_RESULT not in a:
                    add("warn", "tool-content", "tool arguments/result not recorded (opt-in attributes); "
                        "this tool cannot be replayed", s, t)
                if s.kind not in ("INTERNAL", "UNSPECIFIED"):
                    add("info", "tool-kind", f"execute_tool spans SHOULD be INTERNAL (got {s.kind})", s, t)
            if op in ("chat", "text_completion", "generate_content"):
                if not a.get(REQUEST_MODEL):
                    add("warn", "request-model", "model call without gen_ai.request.model", s, t)
                if not a.get(PROVIDER):
                    add("info", "provider-name", "gen_ai.provider.name is required by the conventions", s, t)
                if INPUT_TOKENS not in a or OUTPUT_TOKENS not in a:
                    add("warn", "usage", "no gen_ai.usage.* tokens: token budgets will read zero", s, t)
                if OUTPUT_MESSAGES not in a:
                    add("warn", "output-content", "no gen_ai.output.messages: the step cannot be judged or replayed",
                        s, t)
            if op == "invoke_agent" and not a.get(AGENT_NAME):
                add("warn", "agent-name", "invoke_agent span without gen_ai.agent.name", s, t)
            for key in (INPUT_TOKENS, OUTPUT_TOKENS):
                if key in a and not isinstance(a[key], int):
                    add("error", "usage-type", f"{key} must be an int", s, t)
        if t.root is not None and t.root.output is None:
            findings.append(Finding("warn", "no-final-output", "root span has no output; the run cannot be judged",
                                    t.root.label, t.case_id))
        if len(findings) >= max_findings:
            break
    return findings
