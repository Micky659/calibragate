"""Trace model shared by every module.

A *cassette* is a JSONL file: one header line, then one line per trace. Each trace holds the spans of one
agent run on one test case, stored with OpenTelemetry GenAI semantic-convention attribute names
(`gen_ai.operation.name`, `gen_ai.tool.call.arguments`, `gen_ai.output.messages`, ...), so a cassette is
plain OTel data that any OTel tool can read, and any OTel GenAI trace can become a cassette.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "calibragate.cassette/1"

# Semantic-convention attribute names (OpenTelemetry GenAI, status: Development).
OP = "gen_ai.operation.name"
AGENT_NAME = "gen_ai.agent.name"
TOOL_NAME = "gen_ai.tool.name"
TOOL_ARGS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"
TOOL_CALL_ID = "gen_ai.tool.call.id"
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"
SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
PROVIDER = "gen_ai.provider.name"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
FINISH_REASONS = "gen_ai.response.finish_reasons"
ERROR_TYPE = "error.type"
# Our own namespace for things the conventions do not cover.
CASE_ID = "calibragate.case.id"
REPEAT = "calibragate.case.repeat"
REQUEST_HASH = "calibragate.request.hash"
ARGS_HASH = "calibragate.args.hash"
CODE_HASH = "calibragate.code.hash"  # code + module constants a model step depends on (see sdk.code_fingerprint)
REPLAY = "calibragate.replay"  # how a span was produced in replay: recorded | nearest | live | patched | fault
FAULT = "calibragate.fault"

AGENTIC_OPS = ("invoke_agent", "invoke_workflow", "plan")


def json_default(value: Any) -> Any:
    """Fallback for objects JSON cannot encode. SDK objects (pydantic models, dataclasses, objects with
    to_dict()) become their data, so two different responses never hash alike. Reprs with a memory address
    (clients, sessions) would make every hash differ between runs, so those become their type name."""
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        try:
            return dump(mode="json")
        except Exception:  # noqa: BLE001 - fall through to the next form
            pass
    for attr in ("to_dict", "dict"):
        fn = getattr(value, attr, None)
        if callable(fn) and not isinstance(value, type):
            try:
                out = fn()
                if isinstance(out, dict):
                    return out
            except Exception:  # noqa: BLE001
                pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, bytes):
        return {"__bytes__": hashlib.sha256(value).hexdigest()}
    text = str(value)
    if " at 0x" in text or " object at " in text:
        return f"<{type(value).__qualname__}>"
    return text


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=json_default)


def stable_hash(value: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:length]


def text_of(value: Any) -> str:
    """Readable text from a message list, a parts list, or any JSON value."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[0], dict) and "parts" in value[0]:
        return "\n".join(text_of(m.get("parts")) for m in value)
    if isinstance(value, list) and value and isinstance(value[0], dict) and "type" in value[0]:
        out = []
        for part in value:
            kind = part.get("type")
            if kind in ("text", "reasoning", "transcription"):
                out.append(str(part.get("content", "")))
            elif kind == "tool_call":
                out.append(f"[tool_call {part.get('name')}] {canonical_json(part.get('arguments'))}")
            elif kind == "tool_call_response":
                out.append(f"[tool_result] {text_of(part.get('response', part.get('result')))}")
        return "\n".join(out)
    return canonical_json(value)


def messages(role: str, content: Any) -> list[dict[str, Any]]:
    """Wrap a value as a one-message semconv message list."""
    if isinstance(content, list) and content and isinstance(content[0], dict) and "role" in content[0]:
        return content
    if isinstance(content, str):
        return [{"role": role, "parts": [{"type": "text", "content": content}]}]
    return [{"role": role, "parts": [{"type": "text", "content": canonical_json(content)}]}]


@dataclass
class Span:
    span_id: str
    trace_id: str
    parent_id: str | None
    name: str
    start_ns: int = 0
    end_ns: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"  # ok | error
    kind: str = "INTERNAL"
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def op(self) -> str:
        return str(self.attributes.get(OP, "")) or "unknown"

    @property
    def label(self) -> str:
        """Low-cardinality identity: operation plus agent or tool name (or model for chat spans)."""
        a = self.attributes
        if self.op == "execute_tool":
            return f"execute_tool:{a.get(TOOL_NAME, self.name)}"
        if self.op in AGENTIC_OPS:
            return f"{self.op}:{a.get(AGENT_NAME) or self.name}"
        if self.op in ("chat", "text_completion", "generate_content"):
            return f"{self.op}:{a.get('calibragate.step') or a.get(AGENT_NAME) or 'llm'}"
        return f"{self.op}:{self.name}"

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_ns - self.start_ns) / 1e6)

    @property
    def input(self) -> Any:
        a = self.attributes
        if self.op == "execute_tool":
            return a.get(TOOL_ARGS)
        return a.get(INPUT_MESSAGES, a.get("calibragate.input"))

    @property
    def output(self) -> Any:
        a = self.attributes
        if self.op == "execute_tool":
            return a.get(TOOL_RESULT)
        return a.get(OUTPUT_MESSAGES, a.get("calibragate.output"))

    @property
    def tokens(self) -> tuple[int, int]:
        a = self.attributes
        return int(a.get(INPUT_TOKENS) or 0), int(a.get(OUTPUT_TOKENS) or 0)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "status": self.status,
            "attributes": self.attributes,
        }
        if self.events:
            d["events"] = self.events
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any], trace_id: str) -> Span:
        return cls(
            span_id=str(d["span_id"]),
            trace_id=trace_id,
            parent_id=d.get("parent_id"),
            name=d.get("name", ""),
            start_ns=int(d.get("start_ns", 0)),
            end_ns=int(d.get("end_ns", 0)),
            attributes=dict(d.get("attributes") or {}),
            status=d.get("status", "ok"),
            kind=d.get("kind", "INTERNAL"),
            events=list(d.get("events") or []),
        )


@dataclass
class Trace:
    trace_id: str
    case_id: str
    repeat: int = 0
    spans: list[Span] = field(default_factory=list)
    input: Any = None
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    error: str | None = None

    _children: dict[str | None, list[Span]] | None = field(default=None, repr=False, compare=False)

    # -- structure ------------------------------------------------------------------------------------
    def _index(self) -> dict[str | None, list[Span]]:
        if self._children is None:
            ids = {s.span_id for s in self.spans}
            children: dict[str | None, list[Span]] = {}
            for s in sorted(self.spans, key=lambda s: (s.start_ns, s.span_id)):
                parent = s.parent_id if s.parent_id in ids else None
                children.setdefault(parent, []).append(s)
            self._children = children
        return self._children

    def invalidate(self) -> None:
        self._children = None

    @property
    def roots(self) -> list[Span]:
        return self._index().get(None, [])

    @property
    def root(self) -> Span | None:
        roots = self.roots
        return roots[0] if roots else None

    def children(self, span: Span) -> list[Span]:
        return self._index().get(span.span_id, [])

    def walk(self) -> Iterator[tuple[Span, int]]:
        """Depth-first, in start-time order, with depth."""
        def rec(span: Span, depth: int) -> Iterator[tuple[Span, int]]:
            yield span, depth
            for c in self.children(span):
                yield from rec(c, depth + 1)

        for r in self.roots:
            yield from rec(r, 0)

    def addresses(self) -> dict[str, Span]:
        """Stable span address: path of `label#k`, where k counts same-label siblings in start order.

        Addresses survive re-execution, so a span in one run can be matched, patched or blamed in another.
        """
        out: dict[str, Span] = {}

        def rec(span: Span, prefix: str, k: int) -> None:
            addr = f"{prefix}/{span.label}#{k}" if prefix else f"{span.label}#{k}"
            out[addr] = span
            seen: Counter[str] = Counter()
            for c in self.children(span):
                rec(c, addr, seen[c.label])
                seen[c.label] += 1

        seen_roots: Counter[str] = Counter()
        for r in self.roots:
            rec(r, "", seen_roots[r.label])
            seen_roots[r.label] += 1
        return out

    def address_of(self, span: Span) -> str:
        for addr, s in self.addresses().items():
            if s is span:
                return addr
        raise KeyError(span.span_id)

    # -- derived metrics --------------------------------------------------------------------------------
    @property
    def output(self) -> Any:
        root = self.root
        return root.output if root else None

    @property
    def output_text(self) -> str:
        return text_of(self.output)

    @property
    def tokens(self) -> tuple[int, int]:
        tin = tout = 0
        for s in self.spans:
            a, b = s.tokens
            tin += a
            tout += b
        return tin, tout

    @property
    def latency_ms(self) -> float:
        root = self.root
        return root.duration_ms if root else 0.0

    def tool_calls(self) -> list[Span]:
        return [s for s, _ in self.walk() if s.op == "execute_tool"]

    def llm_calls(self) -> list[Span]:
        return [s for s, _ in self.walk() if s.op in ("chat", "text_completion", "generate_content")]

    @property
    def item_key(self) -> str:
        """Identity of what a human would judge: the case input and the final output."""
        return stable_hash({"input": self.input, "output": self.output_text})

    # -- io ------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "trace_id": self.trace_id,
            "case_id": self.case_id,
            "repeat": self.repeat,
            "input": self.input,
            "spans": [s.to_dict() for s in sorted(self.spans, key=lambda s: (s.start_ns, s.span_id))],
        }
        if self.expected is not None:
            d["expected"] = self.expected
        if self.tags:
            d["tags"] = self.tags
        if self.error:
            d["error"] = self.error
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Trace:
        tid = str(d.get("trace_id") or stable_hash(d))
        return cls(
            trace_id=tid,
            case_id=str(d.get("case_id")),
            repeat=int(d.get("repeat", 0)),
            spans=[Span.from_dict(s, tid) for s in d.get("spans", [])],
            input=d.get("input"),
            expected=d.get("expected"),
            tags=list(d.get("tags") or []),
            error=d.get("error"),
        )


@dataclass
class RunSet:
    """All traces of one agent version over a test set (possibly several repeats per case)."""

    label: str
    traces: list[Trace] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def case_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for t in self.traces:
            seen.setdefault(t.case_id, None)
        return list(seen)

    def by_case(self) -> dict[str, list[Trace]]:
        out: dict[str, list[Trace]] = {}
        for t in self.traces:
            out.setdefault(t.case_id, []).append(t)
        for v in out.values():
            v.sort(key=lambda t: t.repeat)
        return out

    def get(self, case_id: str, repeat: int = 0) -> Trace | None:
        for t in self.traces:
            if t.case_id == case_id and t.repeat == repeat:
                return t
        return None

    @property
    def run_id(self) -> str:
        """Content hash of the run: labels sampled from this run carry it, so they are never reused elsewhere."""
        return stable_hash([[t.case_id, t.repeat, t.item_key] for t in self.traces], 12)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(canonical_json({"format": FORMAT, "label": self.label, "meta": self.meta}) + "\n")
            for t in self.traces:
                # not canonical_json: sorting keys would reorder tool results that agents format into prompts
                f.write(json.dumps(t.to_dict(), ensure_ascii=False, separators=(",", ":"), default=json_default) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path, label: str | None = None) -> RunSet:
        if str(path).startswith("store://"):  # a content-addressed recording (see calibragate.store)
            from .store import load_uri

            return load_uri(str(path), label)
        path = Path(path)
        with path.open("rb") as fh:
            pointer = fh.read(8) == b"store://"  # a pointer file: one line that names a stored recording
        if pointer:
            from .store import load_uri

            return load_uri(path.read_text(encoding="utf-8").strip(), label)
        if path.suffix == ".json":
            from .otel import import_otlp  # OTLP JSON export

            return import_otlp(_json(path.read_text(encoding="utf-8"), path), label or path.stem)
        header: dict[str, Any] = {}
        traces: list[Trace] = []
        loose_spans: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                d = _json(line, path, n + 1)
                if n == 0 and d.get("format", "").startswith("calibragate.cassette"):
                    header = d
                elif "spans" in d and "case_id" in d:
                    traces.append(Trace.from_dict(d))
                elif "resourceSpans" in d:
                    from .otel import import_otlp

                    traces.extend(import_otlp(d, "").traces)
                else:
                    loose_spans.append(d)  # one OTel span per line
        if loose_spans:
            from .otel import import_span_lines

            traces.extend(import_span_lines(loose_spans))
        return cls(label=label or header.get("label") or path.stem, traces=traces, meta=header.get("meta", {}))


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    """Test cases: JSONL or YAML list of {id, input, expected?, tags?}."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml

        try:
            items = yaml.safe_load(text) or []
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: not valid YAML ({exc})") from exc
        if isinstance(items, dict):  # {cases: [...]} form, as written by `calibragate init` / `add`
            items = items.get("cases") or []
    else:
        items = [_json(line, path, k + 1) for k, line in enumerate(text.splitlines()) if line.strip()]
    cases = []
    drafts = 0
    for i, item in enumerate(items):
        if not isinstance(item, dict) or "input" not in item:
            raise ValueError(f"{path}: case {i} needs an 'input' field")
        if item.get("input") == "TODO" or item.get("expected") == "TODO":
            drafts += 1  # a draft from `cg init`: skipped until someone writes it
            continue
        cases.append({"id": str(item.get("id", i)), **item})
    if drafts:
        import sys

        print(f"calibragate: skipping {drafts} draft case(s) in {path} (input or expected is still TODO)",
              file=sys.stderr)
    return cases


def _json(text: str, path: str | Path, line: int | None = None) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        where = f"{path}:{line}" if line else str(path)
        raise ValueError(f"{where}: not valid JSON ({exc.msg} at column {exc.colno})") from exc


def read_json(path: str | Path) -> Any:
    """json.load with the file name in the error (the JSONDecodeError carries `calibragate_path`)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        exc.calibragate_path = str(path)  # type: ignore[attr-defined]
        raise


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [_json(line, path, k + 1) for k, line in enumerate(path.read_text(encoding="utf-8").splitlines())
            if line.strip()]
