"""CalibraGate: statistically honest CI gates for AI agents."""

__version__ = "0.4.1"

from .sdk import (  # noqa: E402
    CassetteMiss,
    Fault,
    LLMResult,
    Session,
    StaleCassette,
    ToolHTTPError,
    ToolTimeout,
    agent,
    arun_case,
    llm,
    run_case,
    simulate_latency,
    step,
    tool,
    usage,
)

__all__ = [
    "CassetteMiss", "Fault", "LLMResult", "Session", "StaleCassette", "ToolHTTPError", "ToolTimeout",
    "agent", "arun_case", "llm", "run_case", "simulate_latency", "step", "tool", "usage", "__version__",
]
