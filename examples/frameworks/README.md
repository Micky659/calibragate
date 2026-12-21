# Framework examples

The same three-case refund agent in six frameworks, each wired to CalibraGate with the zero-decorator capture
(`cg record module:function` patches the model SDKs and HTTP clients, so no code changes in the agent):

| folder | framework | step attribution |
|---|---|---|
| `openai_agents/` | OpenAI Agents SDK | agent and tool names |
| `claude_agent_sdk/` | Claude Agent SDK | session and tool calls |
| `langgraph/` | LangGraph | node names (extract → compute → answer) |
| `pydantic_ai/` | PydanticAI | agent and tool calls |
| `crewai/` | CrewAI | crew agent and task |
| `adk/` | Google ADK | agent and tool calls |

These are scaffolds: they import their framework and need its API key to record. CI only checks that they parse
(`tests/test_packaging.py`). Three cases are far too few for a verdict; they show the wiring, not the statistics.
