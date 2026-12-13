# Example: a Claude tool-use agent under CalibraGate

`agent.py` is a small policy assistant built on the Messages API (`claude-opus-5-5`, one tool, a manual
tool-use loop). Three decorators make it recordable and replayable.

Recording calls the API and is billed to your key. Replay, eval and blame run offline.

```bash
pip install "calibragate[anthropic]"
ant auth login                     # or: export ANTHROPIC_API_KEY=...
cd examples/claude_agent

# 1. record main (3 repeats per case) and mine its contract
calibragate record agent:run --cases cases.jsonl --out cassettes/main.jsonl
calibragate mine cassettes/main.jsonl

# 2. change SYSTEM or the tool in agent.py, then record the PR
calibragate record agent:run --cases cases.jsonl --out cassettes/pr.jsonl

# 3. CI: prove the cassette matches the code, then gate
calibragate replay agent:run cassettes/pr.jsonl --cases cases.jsonl --strict
calibragate sample-labels cassettes/main.jsonl cassettes/pr.jsonl --budget 20   # blind, in the terminal
calibragate eval cassettes/main.jsonl cassettes/pr.jsonl --report report.html \
    --agent agent:run --cases cases.jsonl
```

Refusal fallback is on: if a safety classifier declines a request, the API retries it on a fallback model
(`fallbacks: "default"`). Remove the `betas` and `fallbacks` arguments in `agent.py` to turn it off.
