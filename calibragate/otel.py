"""OpenTelemetry interop: import OTLP JSON and span-per-line JSONL, normalise other conventions to GenAI
semconv, export cassettes back to OTLP JSON, and lint traces against the conventions.

Supported inputs
* OTLP/JSON (`{"resourceSpans": [...]}`), as written by the OTel Collector file exporter or any OTLP SDK.
* One span per line (flattened attributes), as written by many in-process exporters.
* OpenInference attributes (Arize Phoenix, LangChain/LlamaIndex instrumentors) and the older
  OpenLLMetry `gen_ai.prompt.N` / `traceloop.*` attributes are mapped onto GenAI semconv.

GenAI semantic-convention generations (each span records the one it was written in as `calibragate.semconv`):
* `1.36`: semconv v1.30-v1.36 era. `gen_ai.system`, `gen_ai.usage.prompt_tokens` / `completion_tokens` (older
  still), message content as span *events* (`gen_ai.user.message`, `gen_ai.choice`, ...).
* `1.41`: semconv v1.37-v1.41. `gen_ai.provider.name`, content as the structured attributes
  `gen_ai.input.messages` / `gen_ai.output.messages` / `gen_ai.system_instructions`.
* `genai-0.1`: the standalone GenAI conventions (v0.1.0), recognised by schema URL; the 1.41 attribute names,
  plus `retrieval` operations, which are treated as data-store tool calls.
* `openinference` / `openllmetry`: the vendor conventions above.
Everything is normalised to the 1.41 attribute names internally; `calibragate lint --semconv 1.41` pins the
generation a project emits and flags spans written in another.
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
SEMCONV_GENERATIONS = ("1.36", "1.41", "genai-0.1", "openinference", "openllmetry")
SEMCONV = "calibragate.semconv"
_EVENT_ROLES = {"gen_ai.system.message": "system", "gen_ai.user.message": "user",
                "gen_ai.assistant.message": "assistant", "gen_ai.tool.message": "tool"}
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


def detect_generation(a: dict[str, Any], events: list[dict[str, Any]] | None = None,
                      schema_url: str = "") -> str | None:
    """Which convention a span was written in (None for spans with no GenAI attributes at all)."""
    if "openinference.span.kind" in a:
        return "openinference"
    if "traceloop.span.kind" in a or any(k.startswith("traceloop.") for k in a):
        return "openllmetry"
    if "semconv-genai" in schema_url or "/genai/" in schema_url:
        return "genai-0.1"
    if any(k in a for k in ("gen_ai.provider.name", "gen_ai.input.messages", "gen_ai.output.messages",
                            "gen_ai.system_instructions")):
        return "1.41"
    names = {e.get("name") for e in events or []}
    if "gen_ai.system" in a or "gen_ai.usage.prompt_tokens" in a or names & {*_EVENT_ROLES, "gen_ai.choice"} or \
            any(k.startswith(("gen_ai.prompt", "gen_ai.completion")) for k in a):
        return "1.36"
    if any(k.startswith("gen_ai.") for k in a):
        return "1.41"
    return None


def _event_messages(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Semconv <= 1.36 content events -> structured input / output messages."""
    ins, outs = [], []
    for e in events:
        ea = e.get("attributes") or {}
        if e.get("name") in _EVENT_ROLES:
            content = _maybe_json(ea.get("content", ea.get("gen_ai.event.content", "")))
            ins.append({"role": ea.get("role", _EVENT_ROLES[e["name"]]), "parts": [{"type": "text", "content": content}]})
        elif e.get("name") == "gen_ai.choice":
            msg = _maybe_json(ea.get("message", ea.get("content", "")))
            text = msg.get("content") if isinstance(msg, dict) else msg
            outs.append({"role": "assistant", "parts": [{"type": "text", "content": text}],
                         "finish_reason": ea.get("finish_reason")})
    return ins, outs


def normalise(a: dict[str, Any], name: str, events: list[dict[str, Any]] | None = None,
              schema_url: str = "") -> dict[str, Any]:
    a = dict(a)
    gen = detect_generation(a, events, schema_url)
    if gen:
        a.setdefault(SEMCONV, gen)
    if gen == "1.36":
        if "gen_ai.system" in a:
            a.setdefault(PROVIDER, a["gen_ai.system"])
        if "gen_ai.usage.prompt_tokens" in a:
            a.setdefault(INPUT_TOKENS, a["gen_ai.usage.prompt_tokens"])
        if "gen_ai.usage.completion_tokens" in a:
            a.setdefault(OUTPUT_TOKENS, a["gen_ai.usage.completion_tokens"])
        ins, outs = _event_messages(events or [])
        if ins:
            a.setdefault(INPUT_MESSAGES, ins)
        if outs:
            a.setdefault(OUTPUT_MESSAGES, outs)
        if OP not in a and (ins or outs or a.get(REQUEST_MODEL)):
            a[OP] = "chat"
    if a.get(OP) == "retrieval":  # genai-0.1 and later: a data-store lookup is a tool call for replay and blame
        a["calibragate.original_operation"] = "retrieval"
        a[OP] = "execute_tool"
        a.setdefault(TOOL_NAME, "retrieval:" + str(a.get("gen_ai.data_source.id") or name or "datastore"))
        a.setdefault("gen_ai.tool.type", "datastore")
    if OP in a:
        if a[OP] == "execute_tool" and TOOL_NAME not in a:
            a[TOOL_NAME] = name.replace("execute_tool", "").strip() or name
        if a[OP] == "invoke_agent":  # PydanticAI puts the conversation and answer in its own attributes
            if a.get("pydantic_ai.all_messages"):
                a.setdefault(INPUT_MESSAGES, _maybe_json(a["pydantic_ai.all_messages"]))
            if a.get("final_result") is not None:
                a.setdefault(OUTPUT_MESSAGES, messages("assistant", _maybe_json(a["final_result"])))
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
def _span_from_otlp(d: dict[str, Any], schema_url: str = "") -> Span:
    events = [{"name": e.get("name"), "attributes": _attrs(e.get("attributes"))} for e in d.get("events", [])]
    a = normalise(_attrs(d.get("attributes")), d.get("name", ""), events, schema_url)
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
        events=events,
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
            _borrow_messages(t, root)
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


def _borrow_messages(t: Trace, root: Span) -> None:
    """A root span without content: the agent's input is its first model call's, its answer the last one's. Without
    this the answer would be read as empty, and an empty answer is graded as a failure."""
    chats = [s for s in t.llm_calls() if s is not root]
    if root.op != "invoke_agent" or not chats:
        return
    if not root.attributes.get(INPUT_MESSAGES) and chats[0].attributes.get(INPUT_MESSAGES):
        root.attributes[INPUT_MESSAGES] = chats[0].attributes[INPUT_MESSAGES]
    if root.output is None and root.status != "error" and chats[-1].attributes.get(OUTPUT_MESSAGES):
        root.attributes[OUTPUT_MESSAGES] = chats[-1].attributes[OUTPUT_MESSAGES]


def _first_text(msgs: Any) -> Any:
    from .model import text_of

    if isinstance(msgs, list):
        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        # some frameworks send tool results as user messages; the person's request is the last one with text in it
        users = [m for m in users if any(isinstance(p, dict) and p.get("type") == "text"
                                         for p in m.get("parts") or [])] or users
        if users:
            return text_of([users[-1]])
    return msgs


def import_otlp(doc: dict[str, Any], label: str) -> RunSet:
    spans: list[Span] = []
    for rs in doc.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", rs.get("instrumentationLibrarySpans", [])):
            url = ss.get("schemaUrl") or rs.get("schemaUrl") or ""
            for d in ss.get("spans", []):
                spans.append(_span_from_otlp(d, url))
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


def lint(run: RunSet, max_findings: int = 200, semconv: str | None = None) -> list[Finding]:
    """Check what CalibraGate needs from a trace (and what the GenAI conventions ask for). `semconv` pins the
    convention generation the project emits (see SEMCONV_GENERATIONS)."""
    findings: list[Finding] = []
    gens = {str(s.attributes[SEMCONV]) for t in run.traces for s in t.spans if s.attributes.get(SEMCONV)}
    if semconv and semconv not in SEMCONV_GENERATIONS:
        findings.append(Finding("error", "semconv-pin", f"unknown semconv generation {semconv!r}; use one of "
                                + ", ".join(SEMCONV_GENERATIONS)))
    elif semconv and gens - {semconv}:
        findings.append(Finding("error", "semconv-pin", f"spans written in {', '.join(sorted(gens - {semconv}))}, "
                                f"but the project pins {semconv}: upgrade the instrumentation or the pin"))
    elif len(gens - {"openinference", "openllmetry"}) > 1:
        findings.append(Finding("warn", "semconv-mixed", f"one run mixes GenAI convention generations "
                                f"({', '.join(sorted(gens))}); pin one with --semconv"))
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
