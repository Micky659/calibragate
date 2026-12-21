"""A refund agent with Google's Agent Development Kit. Entry point for CalibraGate: run(input) -> str."""

import asyncio
import os

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types


def late_refund(price_eur: float, days_late: int) -> float:
    """Refund for a late delivery: 2% of the price per late day, capped at 20%.

    Args:
        price_eur: The price paid.
        days_late: Days the delivery was late.
    """
    return round(price_eur * min(0.02 * days_late, 0.20), 2)


agent = LlmAgent(name="refund_agent", model=os.environ.get("AGENT_MODEL", "gemini-2.5-flash"),
                 instruction="Answer late-delivery refund questions. Compute amounts with the late_refund tool.",
                 tools=[late_refund])


async def _ask(text: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name="refunds")
    session = await runner.session_service.create_session(app_name="refunds", user_id="cg")
    out = ""
    async for event in runner.run_async(user_id="cg", session_id=session.id,
                                        new_message=types.Content(role="user", parts=[types.Part.from_text(text=text)])):
        if event.content and event.content.parts:
            out = "".join(p.text or "" for p in event.content.parts) or out
    return out


def run(input: str) -> str:
    return asyncio.run(_ask(input))
