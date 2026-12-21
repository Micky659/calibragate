"""A refund agent as a LangGraph StateGraph. Entry point for CalibraGate: run(input) -> str.

Three nodes, so CalibraGate's blame can point at the one that broke: extract -> compute -> answer."""

import json
import os
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

llm = init_chat_model(os.environ.get("AGENT_MODEL", "anthropic:claude-opus-5-5"))


class State(TypedDict, total=False):
    question: str
    facts: dict
    refund: float
    answer: str


def extract(state: State) -> State:
    msg = llm.invoke("Return only JSON {\"price_eur\": number, \"days_late\": integer} for: " + state["question"])
    try:
        facts = json.loads(str(msg.content).strip().strip("`").removeprefix("json"))
    except ValueError:
        facts = {"price_eur": 0, "days_late": 0}
    return {"facts": facts}


def compute(state: State) -> State:
    f = state["facts"]
    return {"refund": round(float(f.get("price_eur", 0)) * min(0.02 * int(f.get("days_late", 0)), 0.20), 2)}


def answer(state: State) -> State:
    msg = llm.invoke(f"Question: {state['question']}\nComputed refund: {state['refund']} EUR. Answer in one sentence.")
    return {"answer": str(msg.content)}


graph = StateGraph(State)
graph.add_node("extract", extract)
graph.add_node("compute", compute)
graph.add_node("answer", answer)
graph.add_edge(START, "extract")
graph.add_edge("extract", "compute")
graph.add_edge("compute", "answer")
graph.add_edge("answer", END)
app = graph.compile()


def run(input: str) -> str:
    return app.invoke({"question": input})["answer"]
