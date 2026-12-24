"""CalibraGate: statistically honest CI gates for AI agents."""

__version__ = "0.5.0"

from .compare import Comparison, compare  # noqa: E402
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
    "CassetteMiss", "Comparison", "Fault", "LLMResult", "Session", "StaleCassette", "ToolHTTPError", "ToolTimeout",
    "agent", "arun_case", "compare", "llm", "run_case", "simulate_latency", "step", "tool", "usage", "__version__",
]
