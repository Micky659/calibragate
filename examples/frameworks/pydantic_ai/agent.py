"""A refund agent with PydanticAI. Entry point for CalibraGate: run(input) -> str."""

import os

from pydantic_ai import Agent

agent = Agent(
    os.environ.get("AGENT_MODEL", "anthropic:claude-opus-5-5"),
    instructions="Answer late-delivery refund questions. Always compute amounts with the late_refund tool.",
)


@agent.tool_plain
def late_refund(price_eur: float, days_late: int) -> float:
    """Refund for a late delivery: 2% of the price per late day, capped at 20%."""
    return round(price_eur * min(0.02 * days_late, 0.20), 2)


def run(input: str) -> str:
    return str(agent.run_sync(input).output)
