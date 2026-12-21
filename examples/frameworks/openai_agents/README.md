# CalibraGate + OpenAI Agents SDK

A tiny refund-policy agent built with OpenAI Agents SDK, gated by CalibraGate. Scaffold: the agent is deliberately small; the point
is the wiring.

```bash
pip install calibragate openai-agents
export OPENAI_API_KEY=...                     # the agent's model key; ANTHROPIC_API_KEY for the grader
cg record agent:run --cases evals/cases.yaml --out runs/base.jsonl         # zero-decorator capture records every model and tool call
# ... change the agent ...
cg record agent:run --cases evals/cases.yaml --out runs/pr.jsonl
cg check runs/base.jsonl runs/pr.jsonl --md comment.md
```

Steps are attributed by the SDK's agent and tool names. In CI, use the Action (see the main README): it replays the recorded calls, so PRs that
do not touch the agent cost nothing.
