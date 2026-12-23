"""Zero-decorator capture: real SDK clients over a mock transport, recorded and replayed with cut-point semantics."""

from __future__ import annotations

import asyncio
import json
import sys
import types

import httpx
import httpx2
import pytest

from calibragate import capture
from calibragate.model import RunSet
from calibragate.runner import record, replay

CALLS: list[dict] = []


def _chat(body: dict) -> dict:
    last = body["messages"][-1]["content"]
    return {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-test-2026", "system_fingerprint": "fp_a",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": f"echo: {last}"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}


def _resp(request, *a, **k):
    mod = httpx2 if type(request).__module__.startswith("httpx2") else httpx
    return mod.Response(*a, **k)


def _handler(request):
    body = json.loads(request.content)
    CALLS.append(body)
    if body.get("stream"):
        last = body["messages"][-1]["content"]
        parts = ["echo", ": ", last]
        sse = "".join("data: " + json.dumps({"model": "gpt-test-2026", "choices": [
            {"index": 0, "delta": {"content": p}, "finish_reason": None}]}) + "\n\n" for p in parts)
        sse += "data: [DONE]\n\n"
        return _resp(request, 200, headers={"content-type": "text/event-stream"}, content=sse.encode())
    return _resp(request, 200, json=_chat(body))


def _offline(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"network call during replay: {request.url}")


STATE = {"handler": _handler, "prompt2": "summarise"}


def _client():
    import openai

    return openai.OpenAI(api_key="sk-test", base_url="https://api.openai.com/v1",
                         http_client=httpx2.Client(transport=httpx2.MockTransport(lambda r: STATE["handler"](r))))


def agent(question: str) -> str:
    """Plain code: no decorators, two dependent model calls."""
    c = _client()
    first = c.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": question}])
    text = first.choices[0].message.content
    second = c.chat.completions.create(model="gpt-test", messages=[
        {"role": "user", "content": f"{STATE['prompt2']}: {text}"}])
    return second.choices[0].message.content


def streaming_agent(question: str) -> str:
    stream = _client().chat.completions.create(model="gpt-test", stream=True,
                                               messages=[{"role": "user", "content": question}])
    return "".join(ch.choices[0].delta.content or "" for ch in stream)


CASES = [{"id": "a", "input": "hello"}, {"id": "b", "input": "world"}]


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()
    STATE.update(handler=_handler, prompt2="summarise")
    capture.install(capture.CaptureConfig())
    yield
    capture.uninstall()


def test_jcs_and_request_key_normalisation():
    assert capture.jcs({"b": 1, "a": [1.0, 2.5, None, True], "é": "x"}) == '{"a":[1,2.5,null,true],"b":1,"é":"x"}'
    assert capture.jcs(1e21) == "1e+21" and capture.jcs(1e-7) == "1e-7"
    a = {"model": "m", "metadata": {"user": "u1"}, "messages": [
        {"role": "assistant", "tool_calls": [{"id": "call_AbC123xyz", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_AbC123xyz", "content": "2026-12-21T10:00:00Z"}]}
    b = json.loads(json.dumps(a).replace("AbC123xyz", "Zz9988qq").replace("u1", "u2").replace("10:00:00", "11:30:05"))
    k = capture.request_key("POST", "https://api.openai.com/v1/chat/completions", json.dumps(a))
    assert k == capture.request_key("post", "https://API.openai.com/v1/chat/completions", json.dumps(b).encode())
    assert k != capture.request_key("POST", "https://api.openai.com/v1/chat/completions",
                                    json.dumps({**a, "model": "other"}))
    ignored = capture.request_key("POST", "https://x/y", json.dumps({"q": 1, "trace": "t1"}), ignore=["trace"])
    assert ignored == capture.request_key("POST", "https://x/y", json.dumps({"q": 1, "trace": "t2"}), ignore=["trace"])


def test_record_then_replay_offline_with_real_sdk():
    run = record(agent, CASES, "main", repeats=2)
    assert not any(t.error for t in run.traces), [t.error for t in run.traces]
    assert len(CALLS) == 8
    chat = run.traces[0].llm_calls()
    assert len(chat) == 2 and chat[0].attributes[capture.SOURCE] == "live"
    assert chat[0].attributes["gen_ai.usage.input_tokens"] == 7
    assert chat[0].attributes[capture.SERVING]["system_fingerprint"] == "fp_a"
    assert chat[0].attributes[capture.CODE_FILE].endswith("test_capture.py")  # attributed to the calling line
    STATE["handler"] = _offline
    again, report = replay(agent, run)
    assert report["fresh"], report
    assert [t.output_text for t in again.traces] == [t.output_text for t in run.traces]
    assert all(s.attributes[capture.SOURCE] == "replay" for t in again.traces for s in t.llm_calls())


def test_recording_survives_the_jsonl_round_trip(tmp_path):
    run = record(agent, CASES, "main")
    path = tmp_path / "main.jsonl"
    run.save(path)
    STATE["handler"] = _offline
    _, report = replay(agent, RunSet.load(path))
    assert report["fresh"], report


def test_streaming_is_recorded_and_replayed_chunk_by_chunk():
    run = record(streaming_agent, CASES, "main")
    assert run.traces[0].output_text == "echo: hello"
    span = run.traces[0].llm_calls()[0]
    assert len(span.attributes[capture.CHUNKS]) >= 1
    assert span.attributes["gen_ai.output.messages"][0]["parts"][0]["content"] == "echo: hello"
    STATE["handler"] = _offline
    again, report = replay(streaming_agent, run)
    assert report["fresh"] and again.traces[1].output_text == "echo: world"


def test_cut_point_replays_the_prefix_and_runs_the_rest_live():
    run = record(agent, CASES, "main")
    CALLS.clear()
    STATE["prompt2"] = "translate"  # the second call changes: the first must still replay
    strict, rep = replay(agent, run)
    assert all("StaleRecording" in (t.error or "") for t in strict.traces) and rep["stale"]
    live, rep = replay(agent, run, llm_miss="live", tool_miss="live")
    assert len(CALLS) == 2  # only the changed second call per case went to the network
    v = rep["replay_validity"]
    assert v["replayed"] == 2 and v["after_cut"] == 2 and v["replay_validity"] == 1.0
    assert live.traces[0].output_text == "echo: translate: echo: hello"
    sources = [s.attributes[capture.SOURCE] for s in live.traces[0].llm_calls()]
    assert sources == ["replay", "live"]


def test_concurrent_calls_match_as_a_multiset_and_never_reuse_a_draw():
    import openai

    order = {"rev": False}

    async def fan_out(q: str) -> str:
        c = openai.AsyncOpenAI(api_key="sk", base_url="https://api.openai.com/v1",
                               http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(lambda r: STATE["handler"](r))))
        qs = [f"{q}-1", f"{q}-2", f"{q}-1"]  # the same request twice: two recorded draws
        if order["rev"]:
            qs.reverse()
        rs = await asyncio.gather(*[c.chat.completions.create(model="m", messages=[{"role": "user", "content": x}])
                                    for x in qs])
        return "|".join(sorted(r.choices[0].message.content for r in rs))

    run = record(fan_out, CASES[:1], "main", repeats=2)
    assert len(CALLS) == 6
    STATE["handler"] = _offline
    order["rev"] = True
    again, report = replay(fan_out, run)
    assert report["fresh"], report
    assert again.traces[0].output_text == run.traces[0].output_text
    # repeat 0 and repeat 1 each consumed exactly their own three recorded draws
    assert report["replay_validity"]["replayed"] == 6


def test_anthropic_streaming_through_the_same_layer():
    import anthropic

    def handler(request: httpx.Request) -> httpx.Response:
        CALLS.append(json.loads(request.content))
        events = [("message_start", {"type": "message_start", "message": {
                      "id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "claude-haiku-5-5",
                      "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0}}}),
                  ("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": ""}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "text_delta", "text": "Hi "}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "text_delta", "text": "there"}}),
                  ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                  ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                     "usage": {"output_tokens": 2}}),
                  ("message_stop", {"type": "message_stop"})]
        body = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)
        return _resp(request, 200, headers={"content-type": "text/event-stream"}, content=body.encode())

    STATE["handler"] = handler

    def claude_agent(q: str) -> str:
        c = anthropic.Anthropic(api_key="sk-ant-test", http_client=httpx2.Client(
            transport=httpx2.MockTransport(lambda r: STATE["handler"](r))))
        with c.messages.stream(model="claude-haiku-5-5", max_tokens=64,
                               messages=[{"role": "user", "content": q}]) as s:
            return s.get_final_text()

    run = record(claude_agent, CASES[:1], "main")
    assert run.traces[0].output_text == "Hi there", run.traces[0].error
    span = run.traces[0].llm_calls()[0]
    assert span.attributes["gen_ai.provider.name"] == "anthropic"
    assert span.attributes["gen_ai.usage.output_tokens"] == 2
    STATE["handler"] = _offline
    again, report = replay(claude_agent, run)
    assert report["fresh"] and again.traces[0].output_text == "Hi there"


def test_requests_tool_host_and_secrets_are_redacted_on_write(monkeypatch):
    import requests

    capture.install(capture.CaptureConfig(tool_hosts=("tools.example.com",)))
    served = {"n": 0}

    def fake_send(self, request, *a, **k):
        served["n"] += 1
        r = requests.models.Response()
        r.status_code = 200
        r._content = b'{"temp": 21, "token": "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"}'
        r.headers = requests.structures.CaseInsensitiveDict({"content-type": "application/json"})
        r.url, r.request = request.url, request
        return r

    capture.uninstall()
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    capture.install(capture.CaptureConfig(tool_hosts=("tools.example.com",)))

    def weather(q: str) -> str:
        return str(requests.get("https://tools.example.com/weather", params={"q": q}).json()["temp"])

    run = record(weather, CASES[:1], "main")
    span = run.traces[0].tool_calls()[0]
    assert span.attributes["gen_ai.tool.name"].startswith("http tools.example.com")
    assert "sk-ant-api03" not in json.dumps(span.attributes[capture.CHUNKS])  # redacted before it is stored
    n = served["n"]
    again, report = replay(weather, run)
    assert served["n"] == n and again.traces[0].output_text == "21", report


def test_mcp_client_calls_are_captured(monkeypatch):
    calls = {"n": 0}

    class ClientSession:
        async def call_tool(self, name, arguments=None):
            calls["n"] += 1
            return {"content": [{"type": "text", "text": f"{name}:{arguments['x']}"}]}

    fake = types.ModuleType("mcp")
    fake.ClientSession = ClientSession
    monkeypatch.setitem(sys.modules, "mcp", fake)
    capture.uninstall()
    capture.install(capture.CaptureConfig())

    async def uses_mcp(q: str) -> str:
        r = await ClientSession().call_tool("lookup", {"x": q})
        return r["content"][0]["text"]

    run = record(uses_mcp, CASES[:1], "main")
    assert run.traces[0].output_text == "lookup:hello"
    assert run.traces[0].tool_calls()[0].attributes["gen_ai.tool.name"] == "mcp:lookup"
    again, report = replay(uses_mcp, run)
    assert calls["n"] == 1 and again.traces[0].output_text == "lookup:hello", report


def test_outside_a_case_the_patches_pass_through():
    with httpx.Client(transport=httpx.MockTransport(_handler)) as c:
        r = c.post("https://api.openai.com/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.json()["choices"][0]["message"]["content"] == "echo: x"
    assert {"httpx", "httpx2"} <= set(capture.installed())


def test_parse_response_covers_the_responses_api_and_tool_calls():
    p = capture.parse_response(json.dumps({"model": "gpt-5", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "done"}]},
        {"type": "function_call", "name": "search", "arguments": "{\"q\":1}"}],
        "usage": {"input_tokens": 3, "output_tokens": 1}}))
    assert p["text"] == "done" and p["tool_calls"][0]["name"] == "search" and p["input_tokens"] == 3
    sse = "".join("data: " + json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"name": "f" if i == 0 else None, "arguments": a}}]}}]}) + "\n\n"
        for i, a in enumerate(['{"a"', ':1}']))
    p = capture.parse_response(sse, "text/event-stream")
    assert p["tool_calls"] == [{"name": "f", "arguments": '{"a":1}'}]


def _tool_handler(request):
    """What a real OpenAI-compatible server sends: a Unix timestamp, usage, and a reply with a customer's address."""
    body = json.loads(request.content)
    msg = {"role": "assistant", "content": "done"}
    finish = "stop"
    if len(body["messages"]) == 1:
        args = json.dumps({"to": "jo.miller@example.org"})
        msg = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "mail", "arguments": args}}]}
        finish = "tool_calls"
    doc = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1766444972, "model": "gpt-test-2026",
           "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
           "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
    if body.get("stream"):
        ev = {**doc, "object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {"content": "write to jo.miller@example.org"}, "finish_reason": "stop"}]}
        return _resp(request, 200, headers={"content-type": "text/event-stream"},
                     content=f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode())
    return _resp(request, 200, json=doc)


def _mail_agent(question: str) -> str:
    c = _client()
    msgs = [{"role": "user", "content": question}]
    m = c.chat.completions.create(model="gpt-test", messages=msgs).choices[0].message
    msgs += [m.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": "call_1", "content": "sent"}]
    return c.chat.completions.create(model="gpt-test", messages=msgs).choices[0].message.content


def test_real_response_shape_survives_redaction_and_replays(monkeypatch, tmp_path):
    # Found on live DeepSeek: `"created": 1766444972` was taken for a phone number, which broke the stored JSON
    from calibragate.redact import Redactor

    monkeypatch.setitem(STATE, "handler", _tool_handler)
    run = Redactor().run(record(_mail_agent, CASES, "main"))
    run.save(tmp_path / "r.jsonl")
    raw = (tmp_path / "r.jsonl").read_text(encoding="utf-8")
    assert "jo.miller" not in raw and "1766444972" in raw
    monkeypatch.setitem(STATE, "handler", _offline)
    again, report = replay(_mail_agent, RunSet.load(tmp_path / "r.jsonl"))
    assert report["fresh"], report
    assert [t.output_text for t in again.traces] == ["done"] * len(run.traces)


def test_stream_split_anywhere_is_stored_event_by_event():
    body = b'data: {"created": 1766444972, "x": "jo@example.org"}\n\ndata: [DONE]\n\n'
    got = capture.whole_chunks([body[:20], body[20:45], body[45:]], "text/event-stream")
    assert len(got) == 2 and b"".join(got) == body
    from calibragate.redact import Redactor

    red = Redactor().text(got[0].decode())
    assert "jo@example.org" not in red and json.loads(red[6:])["created"] == 1766444972
