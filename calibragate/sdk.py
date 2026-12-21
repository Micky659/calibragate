"""Record, replay, patch and break agent runs.

Wrap the parts of an agent with three decorators and every run becomes a cassette of OpenTelemetry GenAI
spans:

    import calibragate as cg

    @cg.tool                         # execute_tool span; replayed from the cassette in CI
    def search_kb(query: str) -> list[dict]: ...

    @cg.llm(model="claude-opus-5-5", provider="anthropic", step="writer")
    def write(messages: list[dict]) -> str: ...   # chat span; replayed by request hash

    @cg.agent("support")             # invoke_agent span; can be patched for counterfactual blame
    def support(question: str) -> str: ...

The same code runs in four modes, chosen by the `Session` that `run_case` installs:

* live: everything executes and is recorded.
* replay: tool results and model responses come from a recorded trace. A model request that is not in the
  cassette means the cassette is stale (the prompt or code changed), which fails loudly by default.
* patched: like replay, but chosen span addresses return a value taken from another run. This is the
  intervention used by counterfactual blame.
* faults: any mode, with declarative tool faults (timeouts, HTTP 500, empty results, malformed JSON).

Outside a session the decorators are transparent: production code pays nothing.
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import fnmatch
import functools
import inspect
import json
import random
import textwrap
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .model import (
    AGENT_NAME,
    ARGS_HASH,
    CASE_ID,
    CODE_HASH,
    ERROR_TYPE,
    FAULT,
    FINISH_REASONS,
    INPUT_MESSAGES,
    INPUT_TOKENS,
    OP,
    OUTPUT_MESSAGES,
    OUTPUT_TOKENS,
    PROVIDER,
    REPEAT,
    REPLAY,
    REQUEST_HASH,
    REQUEST_MODEL,
    TOOL_ARGS,
    TOOL_NAME,
    TOOL_RESULT,
    Span,
    Trace,
    canonical_json,
    json_default,
    messages,
    stable_hash,
    text_of,
)


class CassetteMiss(RuntimeError):
    """A call has no recording and the session may not go live."""


class StaleCassette(CassetteMiss):
    """A model request differs from every recorded request: the cassette no longer matches the code."""


class ToolTimeout(TimeoutError):
    pass


class ToolHTTPError(RuntimeError):
    def __init__(self, status: int, tool: str):
        super().__init__(f"{tool} returned HTTP {status}")
        self.status = status


@dataclass
class LLMResult:
    """Optional richer return type for @cg.llm functions."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"
    model: str = ""


@dataclass
class Fault:
    """A declarative tool fault. `tool` is a glob; `rate` is the probability per matching call."""

    tool: str = "*"
    type: str = "timeout"  # timeout | http_500 | rate_limit | empty | malformed_json | latency
    rate: float = 1.0
    latency_ms: float = 0.0

    TYPES = ("timeout", "http_500", "rate_limit", "empty", "malformed_json", "latency")

    def __post_init__(self) -> None:
        if self.type not in self.TYPES:
            raise ValueError(f"unknown fault type {self.type!r}; use one of {', '.join(self.TYPES)}")


def load_faults(spec: Any) -> list[Fault]:
    """Faults from a YAML/JSON file path, a list of dicts, or {'faults': [...]}."""
    if spec is None:
        return []
    if isinstance(spec, str):
        import yaml

        with open(spec, encoding="utf-8") as f:
            spec = yaml.safe_load(f)
    if isinstance(spec, dict):
        spec = spec.get("faults", [])
    return [f if isinstance(f, Fault) else Fault(**f) for f in spec]


@dataclass
class Session:
    mode: str = "live"  # live | replay
    recorded: Trace | None = None  # the trace being replayed
    fallbacks: list[Trace] = field(default_factory=list)  # extra traces to resolve model requests from
    tool_miss: str = "strict"  # strict | nearest | live ("nearest" substitutes a similar call and is counted)
    llm_miss: str = "strict"  # strict | live
    patches: dict[str, Any] = field(default_factory=dict)  # span address -> output to return
    faults: list[Fault] = field(default_factory=list)
    seed: int = 0

    # runtime state
    trace: Trace | None = None
    _tokens: dict[str, Any] = field(default_factory=dict)
    child_counts: dict[str, Counter] = field(default_factory=dict)
    clock_ns: int = 0
    stats: Counter = field(default_factory=Counter)
    _rng: random.Random | None = None
    _tool_index: dict[tuple[str, str], list[Span]] | None = None
    _tool_used: set[str] = field(default_factory=set)
    _llm_index: dict[str, list[Span]] | None = None
    _llm_used: set[int] = field(default_factory=set)
    _addr_index: dict[str, Span] | None = None
    # cut-point replay (zero-decorator capture): after the first request the recording lacks, everything runs live
    live: bool = False
    cut_points: list[str] = field(default_factory=list)
    _cap_index: dict[str, list[Span]] | None = None
    _cap_used: set[int] = field(default_factory=set)

    @property
    def rng(self) -> random.Random:
        if self._rng is None:
            self._rng = random.Random(self.seed)
        return self._rng

    # -- recorded-call lookup ---------------------------------------------------------------------------
    def _build_indexes(self) -> None:
        self._tool_index, self._llm_index, self._addr_index = {}, {}, {}
        if self.recorded is not None:
            self._addr_index = self.recorded.addresses()
            for s in self.recorded.tool_calls():
                key = (str(s.attributes.get(TOOL_NAME)), _args_hash(s))
                self._tool_index.setdefault(key, []).append(s)
        self._fallback_tools: dict[tuple[str, str], list[Span]] = {}
        for t in self.fallbacks:
            for s in t.tool_calls():
                key = (str(s.attributes.get(TOOL_NAME)), _args_hash(s))
                self._fallback_tools.setdefault(key, []).append(s)
        for t in ([self.recorded] if self.recorded else []) + list(self.fallbacks):
            for s in t.llm_calls():
                h = s.attributes.get(REQUEST_HASH)
                if h:
                    self._llm_index.setdefault(str(h), []).append(s)

    def take_capture(self, key: str) -> Span | None:
        """The next unused recorded HTTP call with this request key: a multiset over this repeat's recording only,
        so concurrent calls match in any order and one recorded draw is never served twice."""
        if self._cap_index is None:
            self._cap_index = {}
            for s in (self.recorded.spans if self.recorded else []):
                if "calibragate.response.chunks" in s.attributes or "calibragate.response.object" in s.attributes:
                    self._cap_index.setdefault(str(s.attributes.get(REQUEST_HASH)), []).append(s)
        for s in self._cap_index.get(key, []):
            if id(s) not in self._cap_used:
                self._cap_used.add(id(s))
                return s
        return None

    def flip_live(self, where: str) -> None:
        """First divergence: from here on this case runs live (model calls and tools)."""
        if not self.live:
            self.live = True
            self.cut_points.append(where)
            self.stats["cut_points"] += 1

    def recorded_at(self, address: str) -> Span | None:
        if self._addr_index is None:
            self._build_indexes()
        return (self._addr_index or {}).get(address)

    def find_tool(self, tool: str, args: Any, address: str) -> tuple[Span | None, str]:
        if self._tool_index is None:
            self._build_indexes()
        assert self._tool_index is not None
        if self.live and self.tool_miss == "live":  # after the cut point, tools run for real
            self.stats["after_cut"] += 1
            self.stats["after_cut_live"] += 1
            return None, "miss"
        same = self.recorded_at(address)
        h = stable_hash(args)
        if same is not None and same.op == "execute_tool" and _args_hash(same) == h \
                and same.span_id not in self._tool_used:
            self._tool_used.add(same.span_id)
            return same, "recorded"
        for s in self._tool_index.get((tool, h), []):
            if s.span_id not in self._tool_used:
                self._tool_used.add(s.span_id)
                return s, "recorded"
        exact = self._fallback_tools.get((tool, h))
        if exact:  # the same call was made in another run (e.g. the baseline): same answer
            return exact[0], "recorded"
        if self.tool_miss == "nearest":
            pool = [s for (name, _), spans in self._tool_index.items() if name == tool for s in spans]
            if pool:
                target = _tokens(args)
                best = max(pool, key=lambda s: (_jaccard(target, _tokens(s.attributes.get(TOOL_ARGS))),
                                                s.span_id not in self._tool_used))
                return best, "nearest"
        return None, "miss"

    def find_llm(self, request_hash: str) -> Span | None:
        if self._llm_index is None:
            self._build_indexes()
        assert self._llm_index is not None
        for s in self._llm_index.get(request_hash, []):
            if id(s) not in self._llm_used:
                self._llm_used.add(id(s))
                return s
        spans = self._llm_index.get(request_hash)
        return spans[-1] if spans else None  # same request asked again: the answer is the same

    # -- span lifecycle -----------------------------------------------------------------------------------
    def open(self, name: str, attributes: dict[str, Any], kind: str = "INTERNAL") -> tuple[Span, str]:
        assert self.trace is not None
        stack = _STACK.get()
        parent, parent_addr = stack[-1] if stack else (None, "")
        span = Span(span_id=uuid.uuid4().hex[:16], trace_id=self.trace.trace_id,
                    parent_id=parent.span_id if parent else None, name=name, kind=kind,
                    start_ns=self.clock_ns, attributes=dict(attributes))
        counts = self.child_counts.setdefault(parent_addr, Counter())
        k = counts[span.label]
        counts[span.label] += 1
        address = f"{parent_addr}/{span.label}#{k}" if parent_addr else f"{span.label}#{k}"
        self.trace.spans.append(span)
        self.trace.invalidate()
        # the parent chain lives in a ContextVar, so concurrent asyncio tasks each nest under the right parent
        self._tokens[span.span_id] = _STACK.set(stack + ((span, address),))
        return span, address

    @property
    def stack(self) -> tuple[tuple[Span, str], ...]:
        return _STACK.get()

    def close(self, span: Span, elapsed_ns: int | None = None, real_start: float | None = None) -> None:
        if elapsed_ns is None:
            elapsed_ns = int((time.perf_counter() - (real_start or time.perf_counter())) * 1e9)
            elapsed_ns += int(span.attributes.pop(SIM_NS, 0))
        # Children advanced the clock already; never move it backwards.
        self.clock_ns = max(self.clock_ns, span.start_ns + max(elapsed_ns, 0))
        span.end_ns = self.clock_ns
        token = self._tokens.pop(span.span_id, None)
        if token is not None:
            try:
                _STACK.reset(token)
            except ValueError:  # closed in another context (e.g. a callback); drop this span from the chain
                _STACK.set(tuple(x for x in _STACK.get() if x[0] is not span))


_SESSION: contextvars.ContextVar[Session | None] = contextvars.ContextVar("calibragate_session", default=None)
_STACK: contextvars.ContextVar[tuple[tuple[Span, str], ...]] = contextvars.ContextVar("calibragate_stack", default=())


def current_session() -> Session | None:
    return _SESSION.get()


def _args_hash(span: Span) -> str:
    """Hash of the arguments as recorded before redaction (stored at record time), else of what is stored."""
    return str(span.attributes.get(ARGS_HASH) or stable_hash(span.attributes.get(TOOL_ARGS)))


def _tokens(value: Any) -> set[str]:
    return set(canonical_json(value).lower().replace('"', " ").replace(",", " ").split())


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


@dataclass
class _Stream:
    """The chunks a streaming call yielded, recorded once the consumer has read them all."""

    chunks: list[Any]


def _jsonable(value: Any) -> Any:
    if isinstance(value, LLMResult):
        return {"__llm_result__": True, **asdict(value)}
    if isinstance(value, _Stream):
        return {"__stream__": [_jsonable(c) for c in value.chunks]}
    try:
        # round-trip through JSON so replay returns exactly what a reloaded cassette holds; keep key order,
        # because agents often format tool results straight into prompts. SDK objects become their
        # model_dump()/to_dict() form, never a bare type name (two different responses must not look equal).
        return json.loads(json.dumps(value, ensure_ascii=False, default=json_default))
    except (TypeError, ValueError, RecursionError):
        return {"__unserializable__": type(value).__qualname__, "repr": repr(value)[:2000]}


def _restore(value: Any) -> Any:
    if isinstance(value, dict) and value.get("__llm_result__"):
        data = {k: v for k, v in value.items() if k != "__llm_result__"}
        return LLMResult(**data)
    if isinstance(value, dict) and "__stream__" in value and len(value) == 1:
        return (_restore(c) for c in value["__stream__"])
    return value


def _stream_text(chunks: list[Any]) -> str:
    """Readable text of a recorded stream: string chunks, or OpenAI/Anthropic-style delta dicts."""
    out = []
    for c in chunks:
        if isinstance(c, str):
            out.append(c)
            continue
        if not isinstance(c, dict):
            continue
        choices = c.get("choices")
        delta = choices[0].get("delta") if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
            else c.get("delta")
        if isinstance(delta, dict):
            out.append(str(delta.get("content") or delta.get("text") or ""))
        elif isinstance(c.get("text"), str):
            out.append(c["text"])
    return "".join(out)


_CODE_CACHE: dict[int, str] = {}
_PRIMITIVE = (str, int, float, bool, type(None))


def _constant(value: Any, depth: int = 0) -> bool:
    """Immutable values only: a str prompt, a tuple of few-shot examples, a number. Mutable containers are
    skipped because code mutates them at runtime (counters, caches), which would make every replay stale."""
    if isinstance(value, _PRIMITIVE):
        return True
    if depth < 3 and isinstance(value, (tuple, frozenset)):
        return all(_constant(v, depth + 1) for v in value)
    return False


def _names(code: Any) -> tuple[set[str], set[str]]:
    """(names read, names the function itself rebinds with `global`) across nested code objects."""
    import dis

    read, written = set(code.co_names), set()
    for ins in dis.get_instructions(code):
        if ins.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
            written.add(ins.argval)
    for const in code.co_consts:
        if inspect.iscode(const):
            r, w = _names(const)
            read |= r
            written |= w
    return read, written


def code_fingerprint(fn: Callable, extra: Any = None) -> str:
    """What a model step's request depends on besides its arguments: the function's code (comments and
    formatting ignored) and the current values of the module constants and closure variables it reads.
    A module-level SYSTEM prompt edited in a PR changes this, so the cassette is reported stale."""
    fn = inspect.unwrap(fn)
    key = id(fn)
    if key not in _CODE_CACHE:
        try:
            body = ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn))), annotate_fields=False)
        except (OSError, TypeError, SyntaxError):
            code = getattr(fn, "__code__", None)
            body = (code.co_code.hex() + repr(code.co_consts)) if code is not None else repr(fn)
        _CODE_CACHE[key] = body
    used: dict[str, Any] = {}
    code = getattr(fn, "__code__", None)
    if code is not None:
        g = getattr(fn, "__globals__", {})
        read, written = _names(code)
        for name in sorted(read - written):
            if name in g and _constant(g[name]):
                used[name] = g[name]
        for name, cell in zip(code.co_freevars, getattr(fn, "__closure__", None) or (), strict=False):
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if _constant(value):
                used[f"closure:{name}"] = value
    return stable_hash({"code": _CODE_CACHE[key], "constants": used, "extra": extra})


def _bind_args(fn: Callable, args: tuple, kwargs: dict) -> dict[str, Any]:
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        return {k: _jsonable(v) for k, v in bound.arguments.items() if k not in ("self", "cls")}
    except TypeError:
        return {"args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)}


def _empty_like(value: Any) -> Any:
    if isinstance(value, list):
        return []
    if isinstance(value, dict):
        return {}
    if isinstance(value, str):
        return ""
    return None


# ---------------------------------------------------------------------------------------------------------
# Generic span wrapper: one implementation for sync and async functions.
# ---------------------------------------------------------------------------------------------------------
def _wrap(fn: Callable, before: Callable, after: Callable) -> Callable:
    """`before(session, args, kwargs)` returns (span, address, short_circuit_value or _RUN, real_start).
    `after(session, span, value)` records the result and returns what the caller gets."""
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrapper(*args: Any, **kwargs: Any) -> Any:
            session = _SESSION.get()
            if session is None or session.trace is None:
                return await fn(*args, **kwargs)
            span, _addr, value, real_start, elapsed = before(session, args, kwargs)
            try:
                if value is _RUN:
                    value = await fn(*args, **kwargs)
                    elapsed = None
                elif isinstance(value, BaseException):
                    raise value
                return _finish(session, span, value, after)
            except BaseException as exc:
                _fail(span, exc)
                raise
            finally:
                session.close(span, elapsed, real_start)

        return awrapper

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        session = _SESSION.get()
        if session is None or session.trace is None:
            return fn(*args, **kwargs)
        span, _addr, value, real_start, elapsed = before(session, args, kwargs)
        try:
            if value is _RUN:
                value = fn(*args, **kwargs)
                elapsed = None
            elif isinstance(value, BaseException):
                raise value
            return _finish(session, span, value, after)
        except BaseException as exc:
            _fail(span, exc)
            raise
        finally:
            session.close(span, elapsed, real_start)

    return wrapper


_RUN = object()
SIM_NS = "calibragate.sim_ns"


def _finish(session: Session, span: Span, value: Any, after: Callable) -> Any:
    """Plain values are recorded now. A generator (a streaming response) is handed back wrapped: its chunks are
    recorded when the caller has consumed it, and replay yields the same chunks again."""
    if inspect.isgenerator(value):
        def relay(gen: Any = value) -> Any:
            chunks: list[Any] = []
            try:
                for chunk in gen:
                    chunks.append(chunk)
                    yield chunk
            finally:
                after(session, span, _Stream(chunks))
        return relay()
    if inspect.isasyncgen(value):
        async def arelay(gen: Any = value) -> Any:
            chunks: list[Any] = []
            try:
                async for chunk in gen:
                    chunks.append(chunk)
                    yield chunk
            finally:
                after(session, span, _Stream(chunks))
        return arelay()
    return after(session, span, value)


def _restore_async(value: Any) -> Any:
    """Replayed stream for an async generator function."""
    if inspect.isgenerator(value):
        items = list(value)

        async def agen() -> Any:
            for item in items:
                yield item
        return agen()
    return value


def _fail(span: Span, exc: BaseException) -> None:
    span.status = "error"
    span.attributes.setdefault(ERROR_TYPE, type(exc).__name__)
    span.events.append({"name": "exception", "attributes": {"exception.type": type(exc).__name__,
                                                             "exception.message": str(exc)[:500]}})


def _patched(session: Session, address: str) -> tuple[bool, Any]:
    if address in session.patches:
        session.stats["patched"] += 1
        return True, _restore(session.patches[address])
    return False, None


# ---------------------------------------------------------------------------------------------------------
# @cg.tool
# ---------------------------------------------------------------------------------------------------------
def tool(fn: Callable | None = None, *, name: str | None = None, type: str = "function") -> Callable:
    """Record a tool call as an `execute_tool` span; replay it from the cassette; inject faults."""

    def deco(f: Callable) -> Callable:
        tool_name = name or f.__name__

        def before(session: Session, args: tuple, kwargs: dict) -> tuple:
            call_args = _bind_args(f, args, kwargs)
            span, address = session.open(f"execute_tool {tool_name}", {
                OP: "execute_tool", TOOL_NAME: tool_name, "gen_ai.tool.type": type, TOOL_ARGS: call_args,
                ARGS_HASH: stable_hash(call_args),
            })
            real_start = time.perf_counter()
            hit, value = _patched(session, address)
            if hit:
                span.attributes[REPLAY] = "patched"
                return span, address, value, real_start, 0
            recorded: Span | None = None
            if session.mode == "replay":
                recorded, how = session.find_tool(tool_name, call_args, address)
                if recorded is None and session.tool_miss == "strict":
                    exc = CassetteMiss(f"no recording of {tool_name}({canonical_json(call_args)[:200]})")
                    return span, address, exc, real_start, 0
                if recorded is not None:
                    session.stats[f"tool_{how}"] += 1
                    span.attributes[REPLAY] = how
                else:
                    session.stats["tool_live"] += 1
                    span.attributes[REPLAY] = "live"
            fault = _pick_fault(session, tool_name)
            if fault is not None:
                span.attributes[FAULT] = fault.type
                session.stats[f"fault_{fault.type}"] += 1
                if fault.type == "timeout":
                    return span, address, ToolTimeout(f"{tool_name} timed out"), real_start, \
                        int((fault.latency_ms or 30_000) * 1e6)
                if fault.type in ("http_500", "rate_limit"):
                    status = 500 if fault.type == "http_500" else 429
                    return span, address, ToolHTTPError(status, tool_name), real_start, int(fault.latency_ms * 1e6)
                base = recorded.attributes.get(TOOL_RESULT) if recorded is not None else None
                if fault.type == "empty":
                    return span, address, _empty_like(base if base is not None else []), real_start, \
                        int(fault.latency_ms * 1e6)
                if fault.type == "malformed_json":
                    broken = canonical_json(base if base is not None else {"ok": True})
                    return span, address, broken[: max(1, len(broken) // 2)], real_start, int(fault.latency_ms * 1e6)
                if fault.type == "latency" and recorded is not None:
                    return span, address, _restore(recorded.attributes.get(TOOL_RESULT)), real_start, \
                        int(fault.latency_ms * 1e6) + (recorded.end_ns - recorded.start_ns)
            if recorded is not None:
                if recorded.status == "error":
                    msg = (recorded.events[0]["attributes"].get("exception.message") if recorded.events else "")
                    return span, address, RuntimeError(msg or f"{tool_name} failed (recorded)"), real_start, \
                        recorded.end_ns - recorded.start_ns
                return span, address, _restore(recorded.attributes.get(TOOL_RESULT)), real_start, \
                    recorded.end_ns - recorded.start_ns
            return span, address, _RUN, real_start, None

        def after(session: Session, span: Span, value: Any) -> Any:
            span.attributes[TOOL_RESULT] = _jsonable(value)
            return value

        return _wrap(f, before, after)

    return deco(fn) if fn is not None else deco


def _pick_fault(session: Session, tool_name: str) -> Fault | None:
    for f in session.faults:
        if fnmatch.fnmatch(tool_name, f.tool) and session.rng.random() < f.rate:
            return f
    return None


# ---------------------------------------------------------------------------------------------------------
# @cg.llm
# ---------------------------------------------------------------------------------------------------------
def llm(fn: Callable | None = None, *, model: str = "", provider: str = "", step: str | None = None,
        **params: Any) -> Callable:
    """Record a model call as a `chat` span. In replay the response comes from the cassette, keyed by a
    hash of (model, messages, parameters); an unknown request means the cassette is stale."""

    def deco(f: Callable) -> Callable:
        step_name = step or f.__name__
        is_async_gen = inspect.isasyncgenfunction(f)

        def before(session: Session, args: tuple, kwargs: dict) -> tuple:
            call = _bind_args(f, args, kwargs)
            msgs = call.get("messages", call)
            request_hash = stable_hash({"model": model, "messages": msgs, "params": params,
                                        "call": {k: v for k, v in call.items() if k != "messages"}})
            code_hash = code_fingerprint(f, {"model": model, "provider": provider, "params": params})
            attrs = {OP: "chat", "calibragate.step": step_name, REQUEST_HASH: request_hash,
                     CODE_HASH: code_hash, INPUT_MESSAGES: _to_semconv(msgs)}
            if model:
                attrs[REQUEST_MODEL] = model
            if provider:
                attrs[PROVIDER] = provider
            span, address = session.open(f"chat {model}".strip(), attrs, kind="CLIENT")
            real_start = time.perf_counter()
            hit, value = _patched(session, address)
            if hit:
                span.attributes[REPLAY] = "patched"
                return span, address, value, real_start, 0
            if session.mode == "replay" and session.live and session.llm_miss == "live":
                session.stats["after_cut"] += 1
                session.stats["after_cut_live"] += 1
                session.stats["llm_live"] += 1
                span.attributes[REPLAY] = "live"
                return span, address, _RUN, real_start, None
            if session.mode == "replay":
                recorded = session.find_llm(request_hash)
                old_code = recorded.attributes.get(CODE_HASH) if recorded is not None else None
                if recorded is not None and old_code and old_code != code_hash and session.llm_miss != "live":
                    session.stats["llm_stale"] += 1
                    return span, address, StaleCassette(
                        f"step '{step_name}' changed since recording: its code or a module constant it reads "
                        "(e.g. a system prompt) differs; re-record with `calibragate record`"), real_start, 0
                if recorded is not None and old_code and old_code != code_hash:
                    recorded = None  # llm_miss=live: the recording no longer applies; call the model
                if recorded is not None and not old_code:
                    session.stats["llm_legacy"] += 1  # recorded before code hashing: only the request is checked
                if recorded is not None:
                    session.stats["llm_recorded"] += 1
                    span.attributes[REPLAY] = "recorded"
                    for key in (INPUT_TOKENS, OUTPUT_TOKENS, FINISH_REASONS, "gen_ai.response.model"):
                        if key in recorded.attributes:
                            span.attributes[key] = recorded.attributes[key]
                    raw = recorded.attributes.get("calibragate.output", text_of(recorded.output))
                    value = _restore(raw)
                    if is_async_gen:
                        value = _restore_async(value)
                    return span, address, value, real_start, recorded.end_ns - recorded.start_ns
                if session.llm_miss != "live":
                    session.stats["llm_stale"] += 1
                    return span, address, StaleCassette(
                        f"model request for step '{step_name}' is not in the cassette (prompt or inputs changed); "
                        "re-record with `calibragate record`"), real_start, 0
                session.stats["llm_live"] += 1
                session.flip_live(step_name)
                span.attributes[REPLAY] = "live"
            return span, address, _RUN, real_start, None

        def after(session: Session, span: Span, value: Any) -> Any:
            raw = _jsonable(value)
            span.attributes["calibragate.output"] = raw
            if isinstance(value, _Stream):
                span.attributes[OUTPUT_MESSAGES] = messages("assistant", _stream_text(value.chunks))
                span.attributes["calibragate.stream.chunks"] = len(value.chunks)
                return value
            if isinstance(value, LLMResult):
                span.attributes[OUTPUT_MESSAGES] = messages("assistant", value.text)
                span.attributes.setdefault(INPUT_TOKENS, value.input_tokens)
                span.attributes.setdefault(OUTPUT_TOKENS, value.output_tokens)
                span.attributes.setdefault(FINISH_REASONS, [value.finish_reason])
                if value.model:
                    span.attributes.setdefault("gen_ai.response.model", value.model)
            elif isinstance(value, dict) and isinstance(value.get("content", value.get("text")), str):
                # a plain-dict response ({"content", "tool_calls", "finish_reason"}): map it to semconv parts
                parts: list[dict[str, Any]] = []
                text = value.get("content", value.get("text"))
                if text:
                    parts.append({"type": "text", "content": text})
                for call in value.get("tool_calls") or []:
                    if isinstance(call, dict):
                        fn_: dict[str, Any] = call["function"] if isinstance(call.get("function"), dict) else call
                        parts.append({"type": "tool_call", "id": call.get("id"), "name": fn_.get("name"),
                                      "arguments": fn_.get("arguments")})
                span.attributes[OUTPUT_MESSAGES] = [{"role": "assistant", "parts": parts}]
                reason = value.get("finish_reason") or value.get("stop_reason")
                if reason:
                    span.attributes.setdefault(FINISH_REASONS, [str(reason)])
            else:
                span.attributes[OUTPUT_MESSAGES] = messages("assistant", value if isinstance(value, str)
                                                            else canonical_json(raw))
            return value

        return _wrap(f, before, after)

    return deco(fn) if fn is not None else deco


def _to_semconv(msgs: Any) -> Any:
    """[{'role','content'}] (OpenAI/Anthropic style) -> semconv [{'role','parts':[...]}]."""
    if isinstance(msgs, list) and all(isinstance(m, dict) and "role" in m for m in msgs):
        out = []
        for m in msgs:
            if "parts" in m:
                out.append(m)
                continue
            content = m.get("content")
            if isinstance(content, list):
                parts = [p if isinstance(p, dict) and "type" in p else {"type": "text", "content": text_of(p)}
                         for p in content]
                parts = [{"type": "text", "content": p.get("text", "")} if p.get("type") == "text" and "text" in p
                         else p for p in parts]
            else:
                parts = [{"type": "text", "content": content if isinstance(content, str) else canonical_json(content)}]
            out.append({"role": m["role"], "parts": parts})
        return out
    return messages("user", msgs)


def simulate_latency(ms: float) -> None:
    """Add simulated time to the innermost open span (for simulators and tests that should not sleep)."""
    session = _SESSION.get()
    if session and session.stack:
        span = session.stack[-1][0]
        span.attributes[SIM_NS] = int(span.attributes.get(SIM_NS, 0)) + int(ms * 1e6)


def usage(input_tokens: int = 0, output_tokens: int = 0) -> None:
    """Report token usage for the innermost open span (call it inside an @cg.llm function)."""
    session = _SESSION.get()
    if session and session.stack:
        span = session.stack[-1][0]
        span.attributes[INPUT_TOKENS] = int(span.attributes.get(INPUT_TOKENS) or 0) + int(input_tokens)
        span.attributes[OUTPUT_TOKENS] = int(span.attributes.get(OUTPUT_TOKENS) or 0) + int(output_tokens)


# ---------------------------------------------------------------------------------------------------------
# @cg.agent / @cg.step
# ---------------------------------------------------------------------------------------------------------
def _agentic(op: str, label: str | None, fn: Callable | None) -> Callable:
    def deco(f: Callable) -> Callable:
        agent_name = label or f.__name__

        def before(session: Session, args: tuple, kwargs: dict) -> tuple:
            call = _bind_args(f, args, kwargs)
            only = next(iter(call.values())) if len(call) == 1 else call
            span, address = session.open(f"{op} {agent_name}", {
                OP: op, AGENT_NAME: agent_name, "calibragate.input": call,
                INPUT_MESSAGES: messages("user", only),
            })
            hit, value = _patched(session, address)
            if hit:
                span.attributes[REPLAY] = "patched"
                recorded = session.recorded_at(address) if session.mode == "replay" else None
                return span, address, value, time.perf_counter(), \
                    (recorded.end_ns - recorded.start_ns) if recorded is not None else 0
            return span, address, _RUN, time.perf_counter(), None

        def after(session: Session, span: Span, value: Any) -> Any:
            raw = _jsonable(value)
            span.attributes["calibragate.output"] = raw
            span.attributes[OUTPUT_MESSAGES] = messages("assistant", value if isinstance(value, str) else raw)
            return value

        return _wrap(f, before, after)

    return deco(fn) if fn is not None else deco


def agent(name: str | Callable | None = None) -> Callable:
    """An `invoke_agent` span around an agent (or sub-agent) function. `@cg.agent` or `@cg.agent("name")`."""
    if callable(name):
        return _agentic("invoke_agent", None, name)
    return _agentic("invoke_agent", name, None)


def step(name: str | Callable | None = None) -> Callable:
    """A `plan` span around any deterministic step whose output later steps depend on."""
    if callable(name):
        return _agentic("plan", None, name)
    return _agentic("plan", name, None)


# ---------------------------------------------------------------------------------------------------------
# Running a case
# ---------------------------------------------------------------------------------------------------------
def _begin_case(case: dict[str, Any], session: Session, repeat: int) -> tuple[Trace, Span, Any, Any, float]:
    case_id = str(case.get("id"))
    trace = Trace(trace_id=uuid.uuid4().hex, case_id=case_id, repeat=repeat, input=case.get("input"),
                  expected=case.get("expected"), tags=list(case.get("tags") or []))
    session.trace = trace
    session._tokens = {}
    stack_token = _STACK.set(())
    session.child_counts = {}
    session.clock_ns = 0
    session._rng = random.Random(int(stable_hash([session.seed, case_id, repeat], 8), 16))
    token = _SESSION.set(session)
    root, _ = session.open("invoke_workflow case", {
        OP: "invoke_workflow", AGENT_NAME: "case", CASE_ID: case_id, REPEAT: repeat,
        "calibragate.input": _jsonable(case.get("input")), INPUT_MESSAGES: messages("user", case.get("input")),
    })
    return trace, root, token, stack_token, time.perf_counter()


def _record_output(root: Span, value: Any) -> None:
    raw = _jsonable(value)
    root.attributes["calibragate.output"] = raw
    root.attributes[OUTPUT_MESSAGES] = messages("assistant", value if isinstance(value, str) else raw)


def _end_case(session: Session, trace: Trace, root: Span, token: Any, stack_token: Any, real_start: float) -> Trace:
    elapsed = session.clock_ns - root.start_ns if session.mode == "replay" else None  # replay: simulated time
    session.close(root, elapsed, real_start)
    _SESSION.reset(token)
    _STACK.reset(stack_token)
    session.trace = None
    trace.invalidate()
    if session.stats:
        root.attributes["calibragate.replay.stats"] = dict(session.stats)
    return trace


def _running_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _run_coroutine(coro: Any) -> Any:
    """Run a coroutine to completion from sync code. Inside a running event loop (Jupyter, an async test, an async
    web handler) it runs on a worker thread with its own loop, in a copy of the current context, so the spans it
    records still nest under this case."""
    if not _running_loop():
        return asyncio.run(coro)
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="calibragate-case") as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


def run_case(agent_fn: Callable[[Any], Any], case: dict[str, Any], session: Session | None = None,
             repeat: int = 0) -> Trace:
    """Run one test case under a session and return its trace. Exceptions become a failed trace. Async agents
    work from anywhere, including inside a running event loop (`await arun_case(...)` avoids the extra thread)."""
    session = session or Session()
    trace, root, token, stack_token, real_start = _begin_case(case, session, repeat)
    try:
        if inspect.iscoroutinefunction(agent_fn):
            value = _run_coroutine(agent_fn(case.get("input")))
        else:
            value = agent_fn(case.get("input"))
            if inspect.isawaitable(value):
                value = _run_coroutine(value)
        _record_output(root, value)
    except Exception as exc:  # the agent crashed (or the cassette missed): a test result, not a harness error
        _fail(root, exc)
        trace.error = f"{type(exc).__name__}: {exc}"
    finally:
        _end_case(session, trace, root, token, stack_token, real_start)
    return trace


async def arun_case(agent_fn: Callable[[Any], Any], case: dict[str, Any], session: Session | None = None,
                    repeat: int = 0) -> Trace:
    """`run_case` for code that is already inside an event loop."""
    session = session or Session()
    trace, root, token, stack_token, real_start = _begin_case(case, session, repeat)
    try:
        value = agent_fn(case.get("input"))
        if inspect.isawaitable(value):
            value = await value
        _record_output(root, value)
    except Exception as exc:
        _fail(root, exc)
        trace.error = f"{type(exc).__name__}: {exc}"
    finally:
        _end_case(session, trace, root, token, stack_token, real_start)
    return trace
