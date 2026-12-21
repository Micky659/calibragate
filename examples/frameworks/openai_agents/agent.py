"""A refund agent with the OpenAI Agents SDK. Entry point for CalibraGate: run(input) -> str."""

import os

from agents import Agent, Runner, function_tool


@function_tool
def late_refund(price_eur: float, days_late: int) -> float:
    """Refund for a late delivery: 2% of the price per late day, capped at 20%."""
    return round(price_eur * min(0.02 * days_late, 0.20), 2)


agent = Agent(
    name="refund_agent",
    instructions="Answer late-delivery refund questions. Always compute amounts with the late_refund tool.",
    tools=[late_refund],
    model=os.environ.get("AGENT_MODEL", "gpt-5"),
)


def run(input: str) -> str:
    return str(Runner.run_sync(agent, input).final_output)
