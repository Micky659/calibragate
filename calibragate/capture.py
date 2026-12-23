"""Zero-decorator capture: record and replay an agent's model and tool traffic without touching its code.

Three layers, installed before the agent module is imported (`calibragate record app:run` does this):

1. **HTTP**: `httpx` and `httpx2` (sync and async; the `openai` and `anthropic` SDKs use `httpx2` since their 2.x/3.x
   releases, most other clients `httpx`) and `requests`.
   Only hosts listed as model or tool endpoints are captured; everything else passes through untouched.
   Streaming responses are recorded chunk by chunk and replayed with the same chunk boundaries.
2. **SDK clients**: `openai` / `anthropic` need no patch of their own, because they speak `httpx2`; their base
   URLs (`OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, ...) are added to the model hosts automatically.
3. **Tools**: `@cg.tool` (explicit), the MCP client (`mcp.ClientSession.call_tool`, patched if installed) and HTTP
   calls to configured tool hosts.

Every captured call becomes a span in the current case's trace, attributed to a step (an OpenTelemetry GenAI span,
a LangGraph node or OpenAI Agents SDK agent, else the calling `file:line`) and keyed by

    sha256(JCS({method, host, path, body_normalised}))

where normalisation removes what changes between identical runs: positional tool-call IDs, timestamps,
`metadata.user` and the user's own `ignore` paths. Replay is a *cut-point* loop per `(case, repeat)`: requests are
matched against that repeat's unused recorded keys as a multiset (safe under `asyncio.gather`, never reusing one
recorded draw twice), and the first request that does not match flips the case to live, so everything after the
change is really executed. `replay_validity` reports what share of the steps after the cut was served live.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import sysconfig
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .model import (
    FINISH_REASONS,
    INPUT_MESSAGES,
    INPUT_TOKENS,
    OP,
    OUTPUT_MESSAGES,
    OUTPUT_TOKENS,
    PROVIDER,
    REPLAY,
    REQUEST_HASH,
    REQUEST_MODEL,
    RESPONSE_MODEL,
    SYSTEM_INSTRUCTIONS,
    TOOL_ARGS,
    TOOL_NAME,
    TOOL_RESULT,
    Span,
)

SOURCE = "calibragate.source"  # replay | live
SERVING = "calibragate.serving"
CHUNKS = "calibragate.response.chunks"
OBJECT = "calibragate.response.object"
HTTP = "calibragate.http"
STEP = "calibragate.step"
CODE_FILE = "code.file.path"
CODE_LINE = "code.line.number"

DEFAULT_LLM_HOSTS = (
    "api.openai.com", "api.anthropic.com", "api.deepseek.com", "generativelanguage.googleapis.com",
    "api.mistral.ai", "api.groq.com", "openrouter.ai", "api.together.xyz", "api.fireworks.ai", "api.cohere.com",
    "openai.azure.com", "bedrock-runtime", "aiplatform.googleapis.com",
)
_PROVIDERS = (("anthropic", "anthropic"), ("openai.azure", "azure.ai.openai"), ("openai", "openai"),
              ("deepseek", "deepseek"), ("googleapis", "gcp.gemini"), ("mistral", "mistral_ai"),
              ("groq", "groq"), ("openrouter", "openrouter"), ("together", "together"), ("fireworks", "fireworks"),
              ("cohere", "cohere"), ("bedrock", "aws.bedrock"), ("localhost", "local"), ("127.0.0.1", "local"))
_ID_KEYS = {"id", "tool_call_id", "tool_use_id", "call_id"}
_ID_RX = re.compile(r"^(call|toolu|tc|fc|tool)_[A-Za-z0-9_\-]{4,}$")
_TS_RX = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+\-]\d{2}:?\d{2})?$")
_DROP = ("metadata.user", "user", "stream_options.include_usage")


class StaleRecording(RuntimeError):
    """A request the recording does not contain, with live calls disabled."""


# ----------------------------------------------------------------------------------------------------------------
# Request keys
# ----------------------------------------------------------------------------------------------------------------
def _num(x: float) -> str:
    """RFC 8785 number form (ECMAScript shortest round-trip)."""
    if math.isnan(x) or math.isinf(x):
        raise ValueError("JCS cannot encode NaN or infinity")
    if x == int(x) and abs(x) < 1e21:
        return str(int(x))
    r = repr(x)
    if "e" in r:
        mant, exp = r.split("e")
        e = int(exp)
        return f"{mant}e{'+' if e > 0 else '-'}{abs(e)}"
    return r


def jcs(value: Any) -> str:
    """JSON Canonicalization Scheme (RFC 8785): sorted keys (UTF-16 order), no whitespace, canonical numbers."""
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _num(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(jcs(v) for v in value) + "]"
    if isinstance(value, dict):
        items = sorted(((str(k), v) for k, v in value.items()), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + jcs(v) for k, v in items) + "}"
    return json.dumps(str(value), ensure_ascii=False)


def _drop_path(obj: Any, parts: list[str]) -> None:
    if not parts:
        return
    head, rest = parts[0], parts[1:]
    if head == "*" and isinstance(obj, list):
        for item in obj:
            _drop_path(item, rest)
        return
    if head.endswith("[*]"):
        key = head[:-3]
        if isinstance(obj, dict) and isinstance(obj.get(key), list):
            for item in obj[key]:
                _drop_path(item, rest)
        return
    if isinstance(obj, dict) and head in obj:
        if rest:
            _drop_path(obj[head], rest)
        else:
            obj.pop(head, None)


def normalise_body(body: Any, ignore: Iterable[str] = ()) -> Any:
    """What two identical runs send identically: positional tool-call IDs, no timestamps, no per-user metadata."""
    if not isinstance(body, (dict, list)):
        return body
    body = json.loads(json.dumps(body))
    for path in (*_DROP, *ignore):
        _drop_path(body, path.replace("[*]", ".*").split(".") if "[*]" in path and "." not in path else path.split("."))
    ids: dict[str, str] = {}

    def walk(v: Any, key: str = "") -> Any:
        if isinstance(v, dict):
            return {k: walk(x, k) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x, key) for x in v]
        if isinstance(v, str):
            if key in _ID_KEYS and _ID_RX.match(v):
                return ids.setdefault(v, f"call_{len(ids)}")
            if _TS_RX.match(v):
                return "<timestamp>"
        return v

    return walk(body)


def request_key(method: str, url: str, body: bytes | str | None, ignore: Iterable[str] = ()) -> str:
    u = urlparse(url)
    raw = body.decode("utf-8", "replace") if isinstance(body, bytes) else (body or "")
    try:
        parsed: Any = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        parsed = raw
    if _CONFIG.redact:  # replay feeds back redacted replies, so the key must not depend on what redaction removes
        from .redact import Redactor

        parsed = Redactor().value(parsed)
    doc = {"method": method.upper(), "host": (u.hostname or "").lower(), "path": u.path,
           "body": normalise_body(parsed, ignore)}
    return "sha256:" + hashlib.sha256(jcs(doc).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class CaptureConfig:
    llm_hosts: tuple[str, ...] = DEFAULT_LLM_HOSTS
    tool_hosts: tuple[str, ...] = ()
    ignore: tuple[str, ...] = ()
    redact: bool = True
    mcp: bool = True

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None) -> CaptureConfig:
        d = d or {}
        hosts = tuple(d.get("llm_hosts") or ()) + DEFAULT_LLM_HOSTS
        return cls(llm_hosts=_with_env_hosts(hosts), tool_hosts=tuple(d.get("tool_hosts") or ()),
                   ignore=tuple(d.get("ignore") or ()), redact=bool(d.get("redact", True)),
                   mcp=bool(d.get("mcp", True)))


def _with_env_hosts(hosts: tuple[str, ...]) -> tuple[str, ...]:
    extra = []
    for var in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "DEEPSEEK_BASE_URL", "LLM_BASE_URL", "OLLAMA_HOST"):
        v = os.environ.get(var)
        if v:
            host = urlparse(v if "://" in v else f"http://{v}").hostname
            if host:
                extra.append(host)
    return tuple(dict.fromkeys((*hosts, *extra)))


_CONFIG = CaptureConfig(llm_hosts=_with_env_hosts(DEFAULT_LLM_HOSTS))
_INSTALLED: dict[str, Any] = {}


def _kind(host: str) -> str | None:
    host = (host or "").lower()
    if any(h and (host == h or host.endswith("." + h) or h in host) for h in _CONFIG.llm_hosts):
        return "llm"
    if any(h and (host == h or host.endswith("." + h)) for h in _CONFIG.tool_hosts):
        return "tool"
    return None


def provider_of(host: str) -> str:
    host = (host or "").lower()
    return next((p for needle, p in _PROVIDERS if needle in host), host or "unknown")


# ----------------------------------------------------------------------------------------------------------------
# Step attribution: OTel GenAI span -> LangGraph node / Agents SDK agent -> calling frame
# ----------------------------------------------------------------------------------------------------------------
_SKIP_DIRS = tuple(p for p in {sysconfig.get_paths().get("stdlib"), sysconfig.get_paths().get("purelib"),
                               sysconfig.get_paths().get("platlib"), os.path.dirname(__file__)} if p)


def _frame_site() -> tuple[str | None, int | None, str | None]:
    f = sys._getframe(1)
    while f is not None:
        fn = f.f_code.co_filename
        if not (fn.startswith("<") or any(fn.startswith(d) for d in _SKIP_DIRS) or "site-packages" in fn):
            try:
                rel = os.path.relpath(fn)
            except ValueError:  # another drive on Windows
                rel = fn
            return rel.replace("\\", "/"), f.f_lineno, f.f_code.co_name
        f = f.f_back  # type: ignore[assignment]
    return None, None, None


def attribute_step() -> dict[str, Any]:
    """Which step of the agent made this call, from the most to the least specific source."""
    out: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        from opentelemetry import trace as ot

        sp = ot.get_current_span()
        if sp is not None and sp.is_recording():
            attrs = dict(getattr(sp, "attributes", {}) or {})
            name = attrs.get("gen_ai.agent.name") or getattr(sp, "name", None)
            if name:
                out[STEP] = str(name)
                out["calibragate.step.source"] = "otel"
    if STEP not in out:
        with contextlib.suppress(Exception):
            from langgraph.config import get_config

            node = (get_config() or {}).get("metadata", {}).get("langgraph_node")
            if node:
                out[STEP], out["calibragate.step.source"] = str(node), "langgraph"
    if STEP not in out:
        with contextlib.suppress(Exception):
            from agents.tracing import get_current_span

            sp = get_current_span()
            data = getattr(sp, "span_data", None)
            name = getattr(data, "name", None)
            if name:
                out[STEP], out["calibragate.step.source"] = str(name), "openai-agents"
    path, line, func = _frame_site()
    if path:
        out[CODE_FILE], out[CODE_LINE] = path, line
        out.setdefault(STEP, func or path)
        out.setdefault("calibragate.step.source", "frame")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Response bodies: chunk storage and parsing
# ----------------------------------------------------------------------------------------------------------------
def whole_chunks(chunks: list[bytes], ctype: str) -> list[bytes]:
    """The body cut where it can be cut safely: one chunk per server-sent event, or one for the whole body. The
    network splits bodies anywhere, and half a JSON document can be neither redacted nor checked."""
    body = b"".join(chunks)
    if not body or not _utf8(body):
        return chunks
    if "event-stream" not in ctype:
        return [body]
    return [p for p in re.split(rb"(?<=\n\n)|(?<=\r\n\r\n)", body) if p]


def encode_chunks(chunks: list[bytes]) -> list[str]:
    out = []
    for c in chunks:
        try:
            out.append(c.decode("utf-8"))
        except UnicodeDecodeError:
            out.append("b64:" + base64.b64encode(c).decode("ascii"))
    return out


def decode_chunks(chunks: list[str]) -> list[bytes]:
    return [base64.b64decode(c[4:]) if c.startswith("b64:") else c.encode("utf-8") for c in chunks]


def _sse_events(text: str) -> Iterator[dict[str, Any]]:
    for block in re.split(r"\r?\n\r?\n", text):
        data = "\n".join(line[5:].strip() for line in block.splitlines() if line.startswith("data:"))
        if data and data != "[DONE]":
            with contextlib.suppress(json.JSONDecodeError):
                yield json.loads(data)


def parse_response(body: str, content_type: str = "") -> dict[str, Any]:
    """Text, tool calls, model, usage and finish reason from an OpenAI / Anthropic / Responses-API body or stream."""
    out: dict[str, Any] = {"text": "", "tool_calls": [], "model": None, "system_fingerprint": None,
                           "input_tokens": 0, "output_tokens": 0, "finish": None}
    stream = "event-stream" in content_type or body.lstrip().startswith(("data:", "event:"))
    docs: list[dict[str, Any]] = list(_sse_events(body)) if stream else []
    if not stream:
        with contextlib.suppress(json.JSONDecodeError):
            d = json.loads(body)
            docs = [d] if isinstance(d, dict) else []
    texts: list[str] = []
    tool_args: dict[int, dict[str, Any]] = {}
    for d in docs:
        out["model"] = d.get("model") or (d.get("message") or {}).get("model") or out["model"]
        out["system_fingerprint"] = d.get("system_fingerprint") or out["system_fingerprint"]
        usage = d.get("usage") or (d.get("message") or {}).get("usage") or {}
        out["input_tokens"] = usage.get("prompt_tokens") or usage.get("input_tokens") or out["input_tokens"]
        out["output_tokens"] = usage.get("completion_tokens") or usage.get("output_tokens") or out["output_tokens"]
        for ch in d.get("choices") or []:  # OpenAI chat (full or delta)
            msg = ch.get("message") or ch.get("delta") or {}
            if msg.get("content"):
                texts.append(str(msg["content"]))
            for tc in msg.get("tool_calls") or []:
                slot = tool_args.setdefault(int(tc.get("index", len(tool_args))), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                slot["name"] = fn.get("name") or slot["name"]
                slot["arguments"] += fn.get("arguments") or ""
            out["finish"] = ch.get("finish_reason") or out["finish"]
        for block in d.get("content") or []:  # Anthropic message
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                out["tool_calls"].append({"name": block.get("name"), "arguments": block.get("input")})
        t = d.get("type")
        if t == "content_block_start" and (d.get("content_block") or {}).get("type") == "tool_use":
            tool_args[int(d.get("index", 0))] = {"name": d["content_block"].get("name"), "arguments": ""}
        elif t == "content_block_delta":
            delta = d.get("delta") or {}
            if delta.get("type") == "text_delta":
                texts.append(delta.get("text", ""))
            elif delta.get("type") == "input_json_delta":
                tool_args.setdefault(int(d.get("index", 0)), {"name": "", "arguments": ""})["arguments"] += \
                    delta.get("partial_json", "")
        if d.get("stop_reason") or (d.get("delta") or {}).get("stop_reason"):
            out["finish"] = d.get("stop_reason") or d["delta"]["stop_reason"]
        for item in d.get("output") or []:  # OpenAI Responses API
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    texts.append(c.get("text", ""))
            if item.get("type") == "function_call":
                out["tool_calls"].append({"name": item.get("name"), "arguments": item.get("arguments")})
    out["tool_calls"] += [tool_args[k] for k in sorted(tool_args)]
    out["text"] = "".join(texts)
    return out


def _input_messages(body: Any) -> tuple[Any, Any]:
    if not isinstance(body, dict):
        return None, None
    msgs = body.get("messages") or body.get("input") or body.get("contents") or body.get("prompt")
    return msgs, body.get("system") or body.get("instructions")


# ----------------------------------------------------------------------------------------------------------------
# Session glue
# ----------------------------------------------------------------------------------------------------------------
def _redactor() -> Any:
    if not _CONFIG.redact:
        return None
    from .redact import Redactor

    return Redactor()


def _open_span(session: Any, kind: str, method: str, url: str, body_bytes: bytes, key: str) -> tuple[Span, str]:
    u = urlparse(url)
    try:
        body: Any = json.loads(body_bytes.decode("utf-8")) if body_bytes else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = None
    step = attribute_step()
    if kind == "llm":
        model = (body or {}).get("model", "") if isinstance(body, dict) else ""
        msgs, system = _input_messages(body)
        attrs: dict[str, Any] = {OP: "chat", REQUEST_MODEL: model, PROVIDER: provider_of(u.hostname or ""),
                                 INPUT_MESSAGES: msgs}
        if system:
            attrs[SYSTEM_INSTRUCTIONS] = system
        name = f"chat {model}".strip()
    else:
        attrs = {OP: "execute_tool", TOOL_NAME: f"http {u.hostname}{u.path}", TOOL_ARGS: body if body is not None
                 else body_bytes.decode("utf-8", "replace")[:2000], "gen_ai.tool.type": "extension"}
        name = f"execute_tool http {u.hostname}"
    attrs.update(step)
    attrs[REQUEST_HASH] = key
    attrs[HTTP] = {"method": method, "host": u.hostname, "path": u.path}
    return session.open(name, attrs, kind="CLIENT")


def _finish_span(session: Any, span: Span, status: int, headers: dict[str, str], chunks: list[bytes],
                 source: str, real_start: float | None) -> None:
    ctype = headers.get("content-type", "")
    text = b"".join(chunks).decode("utf-8", "replace")
    a = span.attributes
    a[HTTP] = {**a.get(HTTP, {}), "status": status, "content_type": ctype}
    a[SOURCE] = source
    a[REPLAY] = "recorded" if source == "replay" else "live"
    stored = whole_chunks(chunks, ctype) if source == "live" else chunks
    red = _redactor() if source == "live" else None
    if red is not None:
        stored = [red.text(c.decode("utf-8")).encode("utf-8") if _utf8(c) else c for c in stored]
    a[CHUNKS] = encode_chunks(stored)
    if a.get(OP) == "chat":
        p = parse_response(text, ctype)
        msg: list[dict[str, Any]] = [{"type": "text", "content": p["text"]}] if p["text"] else []
        msg += [{"type": "tool_call", "name": t.get("name"), "arguments": t.get("arguments")} for t in p["tool_calls"]]
        a[OUTPUT_MESSAGES] = [{"role": "assistant", "parts": msg}]
        a[RESPONSE_MODEL] = p["model"]
        a[INPUT_TOKENS], a[OUTPUT_TOKENS] = int(p["input_tokens"] or 0), int(p["output_tokens"] or 0)
        if p["finish"]:
            a[FINISH_REASONS] = [p["finish"]]
        a[SERVING] = {"provider": a.get(PROVIDER), "response.model": p["model"],
                      "system_fingerprint": p["system_fingerprint"],
                      "region": headers.get("x-ms-region") or headers.get("x-region") or headers.get("cf-ray", "")[-3:]
                      or None, "calibragate_version": __version__}
    else:
        try:
            a[TOOL_RESULT] = json.loads(text)
        except json.JSONDecodeError:
            a[TOOL_RESULT] = text[:4000]
    if status >= 400:
        a["error.type"] = str(status)
    if source == "live" and session.mode == "replay":
        _check_serving(session, span)
    session.close(span, None if source == "live" else 1_000_000, real_start)


def _utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _check_serving(session: Any, span: Span) -> None:
    """A live call in replay whose serving build differs from what the recording saw for the same model."""
    now = span.attributes.get(SERVING) or {}
    if session.recorded is None or not now:
        return
    for s in session.recorded.llm_calls():
        before = s.attributes.get(SERVING) or {}
        if before and s.attributes.get(REQUEST_MODEL) == span.attributes.get(REQUEST_MODEL):
            if (before.get("response.model"), before.get("system_fingerprint")) != \
                    (now.get("response.model"), now.get("system_fingerprint")):
                session.stats["serving_mismatch"] += 1
                span.attributes["calibragate.serving.mismatch"] = {"recorded": before, "live": now}
            return


def _lookup(session: Any, key: str, where: str) -> Span | None:
    """Replay: the next unused recorded span with this key, or None after flipping to live (or raising)."""
    if session.mode != "replay":
        return None
    if session.live:
        session.stats["after_cut"] += 1
        session.stats["after_cut_live"] += 1
        return None
    hit = session.take_capture(key)
    if hit is not None:
        session.stats["capture_replayed"] += 1
        return hit
    if session.llm_miss != "live":
        raise StaleRecording(f"{where}: request {key[7:19]} is not in the recording for this case and repeat "
                             "(the code or prompt changed). Re-record, or allow live calls after the change.")
    session.flip_live(where)
    session.stats["after_cut"] += 1
    session.stats["after_cut_live"] += 1
    return None


def _detach(session: Any, span: Span) -> None:
    """Take a span off the parent chain once its response has started: the body may be read after the agent's next
    call begins, and that call is a sibling, not a child."""
    from .sdk import _STACK

    token = session._tokens.pop(span.span_id, None)
    if token is not None:
        try:
            _STACK.reset(token)
        except ValueError:
            _STACK.set(tuple(x for x in _STACK.get() if x[0] is not span))


def _inside_model_step(session: Any) -> bool:
    stack = session.stack
    return bool(stack) and stack[-1][0].op == "chat"


def _where(span_attrs: dict[str, Any]) -> str:
    f, ln = span_attrs.get(CODE_FILE), span_attrs.get(CODE_LINE)
    return f"{f}:{ln}" if f else str(span_attrs.get(STEP) or "?")


# ----------------------------------------------------------------------------------------------------------------
# httpx
# ----------------------------------------------------------------------------------------------------------------
def _headers_dict(h: Any) -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in h.items()}


def _keep_headers(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k in ("content-type", "x-ms-region", "x-region", "openai-model",
                                                  "anthropic-organization-id") or k.startswith("x-ratelimit")}


def _replay_httpx(httpx: Any, request: Any, span: Span) -> Any:
    rec = span.attributes
    chunks = decode_chunks(rec.get(CHUNKS) or [])
    status = int((rec.get(HTTP) or {}).get("status") or 200)
    headers = {"content-type": (rec.get(HTTP) or {}).get("content_type") or "application/json"}

    class _Stream(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield from chunks

        async def __aiter__(self) -> Any:
            for c in chunks:
                yield c

    return httpx.Response(status, headers=headers, stream=_Stream(), request=request)


def _make_httpx_hooks(httpx: Any) -> tuple[Callable[..., Any], Callable[..., Any]]:
    orig_sync = httpx.Client._send_single_request
    orig_async = httpx.AsyncClient._send_single_request

    def prepare(request: Any) -> tuple[Any, str | None]:
        from .sdk import current_session

        session = current_session()
        kind = _kind(request.url.host) if session is not None and session.trace is not None else None
        if kind and _inside_model_step(session):
            kind = None  # an explicit @cg.llm step already records (and replays) this call
        return session, kind

    def sync_send(self: Any, request: Any) -> Any:
        session, kind = prepare(request)
        if kind is None:
            return orig_sync(self, request)
        import time

        body = request.read()
        key = request_key(request.method, str(request.url), body, _CONFIG.ignore)
        t0 = time.perf_counter()
        span, _addr = _open_span(session, kind, request.method, str(request.url), body, key)
        try:
            hit = _lookup(session, key, _where(span.attributes))
        except StaleRecording:
            session.trace.spans.remove(span)
            session.close(span, 0)
            raise
        if hit is not None:
            resp = _replay_httpx(httpx, request, hit)
            _finish_span(session, span, resp.status_code, {"content-type": resp.headers.get("content-type", "")},
                         decode_chunks(hit.attributes.get(CHUNKS) or []), "replay", t0)
            return resp
        request.headers["accept-encoding"] = "identity"  # store plain bytes
        resp = orig_sync(self, request)
        _detach(session, span)
        status, headers = resp.status_code, _keep_headers(_headers_dict(resp.headers))
        if "event-stream" not in headers.get("content-type", "") or hasattr(resp, "_content"):
            resp.read()  # a plain body, or one already in memory: record it now
            _finish_span(session, span, status, headers, [resp.content], "live", t0)
            return resp
        inner = resp.stream
        collected: list[bytes] = []

        def done() -> None:
            if not span.attributes.get(SOURCE):
                _finish_span(session, span, status, headers, collected, "live", t0)

        class _Recording(httpx.SyncByteStream):
            def __iter__(self) -> Iterator[bytes]:
                for c in inner:
                    collected.append(c)
                    yield c
                done()

            def close(self) -> None:
                with contextlib.suppress(Exception):
                    inner.close()
                done()

        resp.stream = _Recording()
        return resp

    async def async_send(self: Any, request: Any) -> Any:
        session, kind = prepare(request)
        if kind is None:
            return await orig_async(self, request)
        import time

        body = await request.aread()
        key = request_key(request.method, str(request.url), body, _CONFIG.ignore)
        t0 = time.perf_counter()
        span, _addr = _open_span(session, kind, request.method, str(request.url), body, key)
        try:
            hit = _lookup(session, key, _where(span.attributes))
        except StaleRecording:
            session.trace.spans.remove(span)
            session.close(span, 0)
            raise
        if hit is not None:
            resp = _replay_httpx(httpx, request, hit)
            _finish_span(session, span, resp.status_code, {"content-type": resp.headers.get("content-type", "")},
                         decode_chunks(hit.attributes.get(CHUNKS) or []), "replay", t0)
            return resp
        request.headers["accept-encoding"] = "identity"
        resp = await orig_async(self, request)
        _detach(session, span)
        status, headers = resp.status_code, _keep_headers(_headers_dict(resp.headers))
        if "event-stream" not in headers.get("content-type", "") or hasattr(resp, "_content"):
            await resp.aread()
            _finish_span(session, span, status, headers, [resp.content], "live", t0)
            return resp
        inner = resp.stream
        collected: list[bytes] = []

        def done() -> None:
            if not span.attributes.get(SOURCE):
                _finish_span(session, span, status, headers, collected, "live", t0)

        class _ARecording(httpx.AsyncByteStream):
            async def __aiter__(self) -> Any:
                async for c in inner:
                    collected.append(c)
                    yield c
                done()

            async def aclose(self) -> None:
                with contextlib.suppress(Exception):
                    await inner.aclose()
                done()

        resp.stream = _ARecording()
        return resp

    return sync_send, async_send


# ----------------------------------------------------------------------------------------------------------------
# requests
# ----------------------------------------------------------------------------------------------------------------
def _make_requests_hook(requests: Any) -> Callable[..., Any]:
    orig = requests.adapters.HTTPAdapter.send

    def send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        from .sdk import current_session

        session = current_session()
        host = urlparse(request.url).hostname or ""
        kind = _kind(host) if session is not None and session.trace is not None else None
        if kind and _inside_model_step(session):
            kind = None
        if kind is None or session is None:
            return orig(self, request, *args, **kwargs)
        import time

        body = request.body or b""
        body = body.encode("utf-8") if isinstance(body, str) else bytes(body)
        key = request_key(request.method, request.url, body, _CONFIG.ignore)
        t0 = time.perf_counter()
        span, _ = _open_span(session, kind, request.method, request.url, body, key)
        try:
            hit = _lookup(session, key, _where(span.attributes))
        except StaleRecording:
            if session.trace is not None:
                session.trace.spans.remove(span)
            session.close(span, 0)
            raise
        if hit is not None:
            chunks = decode_chunks(hit.attributes.get(CHUNKS) or [])
            resp = requests.models.Response()
            resp.status_code = int((hit.attributes.get(HTTP) or {}).get("status") or 200)
            resp._content = b"".join(chunks)
            resp.headers = requests.structures.CaseInsensitiveDict(
                {"content-type": (hit.attributes.get(HTTP) or {}).get("content_type") or "application/json"})
            resp.url, resp.request, resp.reason, resp.encoding = request.url, request, "OK", "utf-8"
            _finish_span(session, span, resp.status_code, dict(resp.headers), chunks, "replay", t0)
            return resp
        request.headers["Accept-Encoding"] = "identity"
        resp = orig(self, request, *args, **kwargs)
        content = resp.content  # reads the whole body (a streamed `requests` body is buffered while recording)
        _finish_span(session, span, resp.status_code, _keep_headers(_headers_dict(resp.headers)), [content], "live", t0)
        return resp

    return send


# ----------------------------------------------------------------------------------------------------------------
# MCP client
# ----------------------------------------------------------------------------------------------------------------
def _make_mcp_hook(cls: Any) -> Callable[..., Any]:
    orig = cls.call_tool

    async def call_tool(self: Any, name: str, arguments: dict[str, Any] | None = None, *args: Any, **kw: Any) -> Any:
        from .sdk import current_session

        session = current_session()
        if session is None or session.trace is None:
            return await orig(self, name, arguments, *args, **kw)
        attrs = {OP: "execute_tool", TOOL_NAME: f"mcp:{name}", TOOL_ARGS: arguments or {},
                 "gen_ai.tool.type": "extension", **attribute_step()}
        span, address = session.open(f"execute_tool mcp:{name}", attrs, kind="CLIENT")
        if session.mode == "replay":
            rec, how = session.find_tool(f"mcp:{name}", arguments or {}, address)
            if rec is not None:
                span.attributes[TOOL_RESULT] = rec.attributes.get(TOOL_RESULT)
                span.attributes[REPLAY] = how
                span.attributes[SOURCE] = "replay"
                session.close(span, 1_000_000)
                return _as_mcp_result(rec.attributes.get(TOOL_RESULT))
            if session.tool_miss != "live":
                session.trace.spans.remove(span)
                session.close(span, 0)
                raise StaleRecording(f"MCP tool {name!r} called with arguments the recording does not contain")
            session.flip_live(f"mcp:{name}")
        import time

        t0 = time.perf_counter()
        result = await orig(self, name, arguments, *args, **kw)
        span.attributes[TOOL_RESULT] = _jsonable_mcp(result)
        span.attributes[SOURCE] = "live"
        span.attributes[REPLAY] = "live"
        session.close(span, None, t0)
        return result

    return call_tool


def _jsonable_mcp(result: Any) -> Any:
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    return result


def _as_mcp_result(value: Any) -> Any:
    with contextlib.suppress(Exception):
        from mcp.types import CallToolResult

        return CallToolResult.model_validate(value)
    return value


# ----------------------------------------------------------------------------------------------------------------
# Install / uninstall
# ----------------------------------------------------------------------------------------------------------------
def install(config: CaptureConfig | dict[str, Any] | None = None) -> CaptureConfig:
    """Patch httpx, requests and the MCP client (whichever are installed). Idempotent; call before importing the
    agent so module-level clients are covered too. Outside a CalibraGate case the patches pass straight through."""
    global _CONFIG
    if isinstance(config, dict):
        config = CaptureConfig.from_mapping(config)
    if config is not None:
        _CONFIG = config
    if os.environ.get("CALIBRAGATE_CAPTURE", "1") == "0":
        return _CONFIG
    import importlib

    for name in ("httpx", "httpx2"):  # openai and anthropic 2.x ship on httpx2, older SDKs on httpx
        if name in _INSTALLED:
            continue
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if not hasattr(mod.Client, "_send_single_request"):
            continue
        _INSTALLED[name] = (mod, mod.Client._send_single_request, mod.AsyncClient._send_single_request)
        s_hook, a_hook = _make_httpx_hooks(mod)
        mod.Client._send_single_request = s_hook
        mod.AsyncClient._send_single_request = a_hook
    with contextlib.suppress(ImportError):
        import requests

        if "requests" not in _INSTALLED:
            _INSTALLED["requests"] = requests.adapters.HTTPAdapter.send
            requests.adapters.HTTPAdapter.send = _make_requests_hook(requests)  # type: ignore[method-assign]
    if _CONFIG.mcp and "mcp" not in _INSTALLED:
        with contextlib.suppress(ImportError, AttributeError):
            import mcp

            cls = mcp.ClientSession
            _INSTALLED["mcp"] = (cls, cls.call_tool)
            cls.call_tool = _make_mcp_hook(cls)
    return _CONFIG


def uninstall() -> None:
    for name in ("httpx", "httpx2"):
        if name in _INSTALLED:
            mod, sync_orig, async_orig = _INSTALLED.pop(name)
            mod.Client._send_single_request = sync_orig
            mod.AsyncClient._send_single_request = async_orig
    if "requests" in _INSTALLED:
        import requests

        requests.adapters.HTTPAdapter.send = _INSTALLED.pop("requests")  # type: ignore[method-assign]
    if "mcp" in _INSTALLED:
        cls, orig = _INSTALLED.pop("mcp")
        cls.call_tool = orig


def installed() -> list[str]:
    return sorted(_INSTALLED)


@dataclass
class ReplayValidity:
    """How faithful a cut-point replay was: steps before the cut came from the recording, steps after it ran live."""

    replayed: int = 0
    after_cut: int = 0
    after_cut_live: int = 0
    cut_points: list[str] = field(default_factory=list)
    serving_mismatch: int = 0

    @property
    def validity(self) -> float | None:
        return None if not self.after_cut else self.after_cut_live / self.after_cut

    def as_dict(self) -> dict[str, Any]:
        return {"replayed": self.replayed, "after_cut": self.after_cut, "after_cut_live": self.after_cut_live,
                "replay_validity": self.validity, "cut_points": self.cut_points[:20],
                "serving_mismatch": self.serving_mismatch}
