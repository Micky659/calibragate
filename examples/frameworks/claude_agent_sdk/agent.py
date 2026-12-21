"""A refund agent with the Claude Agent SDK. Entry point for CalibraGate: run(input) -> str."""

import anyio
from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

OPTIONS = ClaudeAgentOptions(
    system_prompt=("Answer late-delivery refund questions. The policy refunds 2% of the price per late day, capped at "
                   "20%. Show the arithmetic, then the amount."),
    allowed_tools=[],          # no file or shell access: this agent only reasons
    max_turns=2,
    max_budget_usd=0.25,
)


async def _ask(prompt: str) -> str:
    result = ""
    async for message in query(prompt=prompt, options=OPTIONS):
        if isinstance(message, ResultMessage) and message.subtype == "success":
            result = message.result or ""
    return result


def run(input: str) -> str:
    return anyio.run(_ask, input)
