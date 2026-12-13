"""A real Claude tool-use agent, instrumented for CalibraGate.

Three decorators are the whole integration:
  @cg.tool   - each tool call becomes an `execute_tool` span (replayed from the cassette in CI)
  @cg.llm    - each model request becomes a `chat` span, keyed by a hash of the request (stale if it changes)
  @cg.agent  - groups the steps under an `invoke_agent` span

Record once with a key, then replay in CI with no key and no network:
  calibragate record agent:run --cases cases.jsonl --out cassettes/main.jsonl --repeats 3
  calibragate replay agent:run cassettes/main.jsonl --cases cases.jsonl --strict
"""

from __future__ import annotations

import json
import os
from typing import Any

import calibragate as cg

MODEL = os.environ.get("AGENT_MODEL", "claude-opus-5-5")
SYSTEM = ("You answer questions about the Northwind travel policy. Always call search_policy first, answer only "
          "from what it returns, and cite each fact as [doc:ID]. If the policy does not say, reply that you "
          "don't know.")

POLICY = {
    "per-diem": "Meals are reimbursed up to EUR 60 per day within the EU and EUR 75 per day outside it.",
    "hotel": "Hotels are capped at EUR 180 per night; Paris, London and Zurich are capped at EUR 240.",
    "rail": "Rail travel under 4 hours must be booked in second class; longer journeys may use first class.",
    "flights": "Economy class is required for flights under 6 hours. Book at least 14 days ahead.",
    "approval": "Trips over EUR 2,000 in total need approval from a director before booking.",
    "receipts": "Submit receipts within 30 days of returning. Lost receipts need a signed declaration.",
}

TOOLS = [{
    "name": "search_policy",
    "description": "Search the travel policy. Returns matching sections with their IDs.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    "strict": True,
}]


@cg.tool
def search_policy(query: str) -> list[dict[str, str]]:
    words = {w.strip("?.,").lower() for w in query.split() if len(w) > 3}
    hits = [{"id": k, "text": v} for k, v in POLICY.items() if words & set(v.lower().replace(",", " ").split()) or
            any(w in k for w in words)]
    return hits[:3]


_client: Any = None


@cg.llm(model=MODEL, provider="anthropic", step="agent_turn")
def claude(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """One Messages API call. Returns a JSON-able dict so it can be stored in, and replayed from, a cassette."""
    global _client
    import anthropic

    _client = _client or anthropic.Anthropic()
    resp = _client.beta.messages.create(
        model=MODEL, max_tokens=2048, system=SYSTEM, tools=TOOLS, messages=messages,
        output_config={"effort": "low"},
        # if a safety classifier declines, the API retries on a fallback model instead of returning a refusal
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    cg.usage(resp.usage.input_tokens, resp.usage.output_tokens)
    return {"stop_reason": resp.stop_reason, "content": [b.model_dump(exclude_none=True) for b in resp.content]}


@cg.agent("policy_assistant")
def run(question: str) -> str:
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    for _ in range(6):
        out = claude(messages)
        if out["stop_reason"] == "refusal":
            return "I can't help with that request."
        # pass every block back unchanged (thinking blocks included) on the next turn
        messages.append({"role": "assistant", "content": out["content"]})
        calls = [b for b in out["content"] if b.get("type") == "tool_use"]
        if not calls:
            return "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text").strip()
        results = []
        for c in calls:
            hits = search_policy(**c["input"]) if c["name"] == "search_policy" else {"error": "unknown tool"}
            results.append({"type": "tool_result", "tool_use_id": c["id"], "content": json.dumps(hits)})
        messages.append({"role": "user", "content": results})
    return "I couldn't finish within the step limit."
