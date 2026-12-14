import json

import pytest
import toy_agent as T

import calibragate as cg
from calibragate.model import RunSet
from calibragate.runner import record, replay


@pytest.fixture(autouse=True)
def _reset():
    T.PROMPT = "Answer briefly."
    T.CALLS.update(tool=0, llm=0)


def test_record_produces_semconv_spans():
    run = record(T.agent, T.CASES, "base", repeats=2)
    assert len(run.traces) == 6
    t = run.traces[0]
    ops = [s.op for s in t.spans]
    assert ops[0] == "invoke_workflow" and {"invoke_agent", "execute_tool", "chat"} <= set(ops)
    tool = next(s for s in t.spans if s.op == "execute_tool")
    assert tool.attributes["gen_ai.tool.name"] == "lookup"
    assert tool.attributes["gen_ai.tool.call.result"]["city"] == "Berlin"
    assert t.output_text.startswith("Forecast:")


def test_replay_is_offline_and_fresh(tmp_path):
    run = record(T.agent, T.CASES, "base")
    path = tmp_path / "c.jsonl"
    run.save(path)
    T.CALLS.update(tool=0, llm=0)
    out, rep = replay(T.agent, RunSet.load(path), tool_miss="strict")
    assert rep["fresh"] and not rep["stale"]
    assert T.CALLS == {"tool": 0, "llm": 0}  # nothing ran for real
    assert [t.output_text for t in out.traces] == [t.output_text for t in run.traces]


def test_cassette_round_trip_keeps_key_order(tmp_path):
    run = record(T.agent, T.CASES[:1], "base")
    run.save(tmp_path / "c.jsonl")
    again = RunSet.load(tmp_path / "c.jsonl")
    res = next(s for s in again.traces[0].spans if s.op == "execute_tool").attributes["gen_ai.tool.call.result"]
    assert list(res) == ["city", "temp_c", "sky"]


def test_prompt_change_makes_the_cassette_stale():
    run = record(T.agent, T.CASES, "base")
    T.PROMPT = "Answer in detail."
    _, rep = replay(T.agent, run)
    assert len(rep["stale"]) == 3 and "StaleCassette" in rep["stale"][0]["error"]


def test_faults_exercise_fallbacks():
    run = record(T.agent, T.CASES, "base")
    out, _ = replay(T.agent, run, faults=cg.sdk.load_faults([{"tool": "look*", "type": "timeout"}]))
    assert all(t.output_text.startswith("Sorry") for t in out.traces)
    span = next(s for s in out.traces[0].spans if s.op == "execute_tool")
    assert span.attributes["calibragate.fault"] == "timeout" and span.status == "error"


def test_unknown_fault_type_is_rejected():
    with pytest.raises(ValueError):
        cg.Fault(type="meteor")


def test_patch_overrides_a_step_by_address():
    run = record(T.agent, T.CASES[:1], "base")
    tool_addr = next(a for a, s in run.traces[0].addresses().items() if s.op == "execute_tool")
    session = cg.Session(mode="replay", recorded=run.traces[0], llm_miss="live",
                         patches={tool_addr: {"city": "Mars", "temp_c": -60, "sky": "dusty"}})
    t = cg.run_case(T.agent, T.CASES[0], session)
    assert "Mars" in t.output_text


def test_agent_exception_becomes_a_failed_trace():
    @cg.agent("boom")
    def broken(q):
        raise RuntimeError("kaput")

    t = cg.run_case(broken, {"id": "x", "input": "?"})
    assert t.error and "kaput" in t.error


def test_saved_cassette_has_header(tmp_path):
    run = record(T.agent, T.CASES[:1], "base")
    run.save(tmp_path / "c.jsonl")
    head = json.loads((tmp_path / "c.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert head["format"].startswith("calibragate.cassette/")


def test_concurrent_async_steps_nest_under_the_right_parent():
    import asyncio

    @cg.tool
    async def fetch(item: str) -> str:
        await asyncio.sleep(0.01)
        return item.upper()

    @cg.agent("worker")
    async def worker(item: str) -> str:
        return await fetch(item=item)

    @cg.agent("fanout")
    async def fanout(q: str) -> str:
        return ",".join(await asyncio.gather(*(worker(x) for x in q.split())))

    t = cg.run_case(fanout, {"id": "a", "input": "a b c"})
    assert t.output_text == "A,B,C"
    by_id = {s.span_id: s for s in t.spans}
    for s in t.spans:
        if s.op == "execute_tool":
            assert by_id[s.parent_id].attributes.get("gen_ai.agent.name") == "worker"
    workers = [s for s in t.spans if s.attributes.get("gen_ai.agent.name") == "worker"]
    assert len(workers) == 3 and len({by_id[w.parent_id].span_id for w in workers}) == 1


def test_request_hash_ignores_object_identity():
    class Client:
        pass

    @cg.llm(model="m", step="s")
    def call(client, messages):
        return "ok"

    @cg.agent("a")
    def run(q):
        return call(Client(), [{"role": "user", "content": q}])

    run_a = record(run, [{"id": "x", "input": "hi"}], "a")
    _, rep = replay(run, run_a)
    assert rep["fresh"]
