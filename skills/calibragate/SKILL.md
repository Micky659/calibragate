---
name: calibragate
description: Use when changing an AI agent's prompts, tools, model or code in a repository gated by CalibraGate (an evals/gate.toml or calibragate.yaml file, or a "CalibraGate" PR comment). Explains how to re-record evidence, read a verdict, and what never to do to make the gate pass.
---

# Working in a CalibraGate-gated repository

CalibraGate decides whether an agent change made the agent worse. It compares the PR's recorded run with main's,
corrects the AI grader with human labels, and answers with an exit code. Your job is to give it honest evidence,
not to make it green.

## Read the verdict

Run `cg check` locally (`cg status` says what is missing if it cannot; `cg explain WORD` defines a verdict or a term), or read the PR comment. If the MCP server is configured
(`calibragate mcp --result result.json`), call `check_change` first, then `explain` with a `case_id` for detail.

| exit | outcome | what to do |
|---:|---|---|
| 0 | PASS | done |
| 1 | REGRESSION | fix the change; `explain` shows the first diverging step and the blame |
| 2 | NOT_ENOUGH_EVIDENCE | do the `next_action` (more repeats, labels or cases); re-running the same job changes nothing |
| 3 | JUDGE_UNTRUSTED | a human must grade answers (`cg label`); you cannot do this for them |
| 4 | STALE | re-record: `cg record`, commit evals/run.jsonl |
| 5 | CONTRACT_VIOLATION | the agent broke a rule it used to follow (tool order, schema, citation); fix the agent |
| 6 | PROTOCOL_CHANGE | you edited `evals/`; move that edit to its own PR for a code owner |
| 10 | ADVISORY | not blocking; nobody has checked the grader yet |

## Never

- Edit `evals/gate.toml`, `evals/cases.*`, labels, judgments or the contract in the same PR as an agent change to
  get a pass. The rules are read from main; the edit only adds PROTOCOL_CHANGE.
- Write or edit human labels. Labels are a person's judgment; inventing them corrupts every later verdict.
- Delete or weaken test cases, or record with a different case file than main's.
- Retry, re-record repeatedly or generate many variants until one passes. Each look is counted
  (`look-spending`), so repeated tries make the gate stricter, not more lenient.
- Hand-edit a cassette (`*.jsonl` run file). Replay detects it as stale.

## Do

- Re-record after any change to prompts, model settings, tool code or anything a `@cg.llm` function reads.
- Say in the PR description what the change trades (for example "30% cheaper; expect ≤ 3 pts quality cost").
- When blocked with NOT_ENOUGH_EVIDENCE, quote the comment's cheapest next step to the user and ask them.
