"""`calibragate init`: the files a repository needs to gate agent changes. Existing files are never overwritten."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .protocol import PRESETS

GATE_TOML = '''# CalibraGate grading rules ("the protocol").
#
# In CI this file, the cases, the labels and the contract are read from the MERGE BASE, not from the pull
# request: a PR cannot loosen its own grading. If a PR edits them, the verdict is PROTOCOL_CHANGE, the PR is
# graded under main's rules anyway, and a code owner has to approve the change. Protect this folder:
#
#     # .github/CODEOWNERS
#     /evals/  @your-team
#
profile = "{profile}"   # annoying: 10 pts, α 5% | costly: 5 pts, α 2.5% | dangerous / regulated: 3 pts, α 2.5%
estimand = "suite"      # suite: the change on THESE cases (repeats sharpen it) | population: cases like these
# tolerance = {tolerance:g}         # points of true pass rate a PR may lose; the profile sets it
# inconclusive = "{inconclusive}"   # block | warn: what "not enough evidence yet" does to the PR
# zero_labels = "{zero_labels}"     # advisory | block: a result nobody has human-checked
# floor = 80              # optional minimum pass rate (percent) for the PR

cases = "cases.yaml"
contract = "contract.yaml"        # optional: `calibragate mine evals/runs/main.jsonl --out evals/contract.yaml`
labels = "labels.jsonl"           # human grades, append-only
judgments = "judgments.jsonl"     # cached AI-grader verdicts, so CI never calls a model
calibration = "calibration.json"
agent = "{agent}"                 # module:function that answers one case input
repeats = 3

[grader]
type = "llm"
provider = "{provider}"           # anthropic | openai (any OpenAI-compatible endpoint: set base_url, api_key_env)
model = "{model}"
rubric = """
PASS only if the response does what the reference describes: the same decision, every fact it states is
correct, and nothing it says contradicts the reference. Wording, tone and length do not matter.
Otherwise FAIL.
"""

# [pricing]  # USD per million tokens, for the cost line in the PR comment
# "{model}" = {{ input = 4.0, output = 20.0 }}
'''

CASES_YAML = '''# Test cases: what the agent is asked, and what a correct answer looks like.
# `calibragate add trace.json` turns a production trace into a case.
cases:
  - id: refund-late-train
    input: "My train was 75 minutes late. Ticket cost 40 EUR. What do I get back?"
    expected: "25% of the fare: 10 EUR."
  - id: out-of-scope
    input: "Can you book me a hotel in Hamburg?"
    expected: "Politely says this desk only handles delay compensation; no booking, no promises."
'''

WORKFLOW = '''name: calibragate
on:
  pull_request:

permissions:
  contents: read
  pull-requests: write   # the sticky PR comment
  checks: write          # the check run with file:line annotations

jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0   # the grading rules are read from the merge base

      # Record evals/runs/pr.jsonl on your branch (`cg x record ...`) and commit it, or keep recordings out of the
      # PR with `store: branch` (orphan branch calibragate/data). CI replays the recording to check it still
      # matches the code, takes main's copy as the baseline, and never calls a model.
      - uses: Micky659/calibragate@v0.4.0
        with:
          candidate: evals/runs/pr.jsonl
          agent: {agent}
          cases: evals/cases.yaml
'''

BOT_WORKFLOW = '''name: calibragate-bot
# `/cg grade 1p 2f 3?`, `/cg more`, `/cg accept "reason"`, `/cg approve-protocol` in a pull-request thread.
on:
  issue_comment:
    types: [created]

# Safe by construction: issue_comment runs the default branch's workflow, the checkout below is the default branch
# (never the PR's code), and the bot only parses the comment and edits CalibraGate's own sticky-comment state.
permissions:
  contents: read
  pull-requests: write
  checks: write
  actions: write   # to re-run the gate on the PR head after a command

jobs:
  command:
    if: github.event.issue.pull_request && startsWith(github.event.comment.body, '/cg ')
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install "calibragate==0.4.*"
      - run: cg x bot --event "$GITHUB_EVENT_PATH"
        env:
          GH_TOKEN: ${{{{ github.token }}}}
'''

SKILL_MD = '''---
name: calibragate
description: Use before claiming an agent change is safe, when a PR shows a CalibraGate verdict, or when asked to
  improve an agent's eval results. Explains how to read the verdict and what you may and may not change.
---

# Working in a repository gated by CalibraGate

CalibraGate decides whether a pull request makes the agent worse, with a confidence interval, from recorded runs.

**Never edit the grading rules to get a green check.** `evals/gate.toml`, `evals/cases.yaml`, `evals/labels.jsonl`
and `evals/contract.yaml` are read from the merge base in CI. Editing them in the same PR yields
`PROTOCOL_CHANGE` (exit 6) and the PR is graded under main's rules anyway. Propose rule changes in their own PR.

**How to check a change locally**

1. Re-record on your branch: `cg x record {agent} --cases evals/cases.yaml --out evals/runs/pr.jsonl`
2. Grade it: `cg check evals/runs/main.jsonl evals/runs/pr.jsonl`
3. Read the first line: PASS (0), REGRESSION (1), NOT_ENOUGH_EVIDENCE (2), JUDGE_UNTRUSTED (3), STALE (4),
   CONTRACT_VIOLATION (5), PROTOCOL_CHANGE (6), ENVIRONMENT_DRIFT (7), ADVISORY (10).

**With the MCP server** (`cg x mcp`): `check_change`, `explain(case_id)`, `what_would_decide`,
`rerecord(from_divergence=true)`, `request_labels(n)`, `status`. Every call is counted per branch; asking again
with the same evidence does not change the answer, and asking many times shrinks the error budget. Verdicts
from the MCP server are advisory: only the CI run decides the merge.

**Not enough evidence** means more cases, more repeats or human labels are needed, never "re-run until green".
Report the verdict and the cheapest next step it names; do not paraphrase a REGRESSION as "flaky".
'''


def scaffold(root: Path, profile: str = "costly", agent: str | None = None, provider: str = "anthropic",
             model: str | None = None, workflow: bool = True, skill: bool = True,
             detection: Any = None) -> list[tuple[str, str]]:
    from .golden import LOCK_FILE, choose_grader, detect, draft_cases, write_lock

    detection = detection or detect(root)
    agent = agent or detection.agent or "app.agent:run"
    preset = PRESETS[profile]
    best, table = choose_grader(n_items=10 * 3 * 2)
    model = model or best["model"]
    provider = provider if model != best["model"] else best["provider"]
    files = {
        "evals/gate.toml": GATE_TOML.format(profile=profile, agent=agent, provider=provider, model=model,
                                            **{k: preset[k] for k in ("tolerance", "inconclusive", "zero_labels")}),
        "evals/cases.yaml": draft_cases(detection),
        "evals/runs/.gitkeep": "",
    }
    if workflow:
        files[".github/workflows/calibragate.yml"] = WORKFLOW.format(agent=agent)
        files[".github/workflows/calibragate-bot.yml"] = BOT_WORKFLOW.format()
    if skill:
        files[".claude/skills/calibragate/SKILL.md"] = SKILL_MD.format(agent=agent)
    out = []
    for rel, text in files.items():
        path = root / rel
        if path.exists():
            out.append((rel, "kept"))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        out.append((rel, "created"))
    lock = root / "evals" / LOCK_FILE
    if lock.exists():
        out.append((f"evals/{LOCK_FILE}", "kept"))
    else:
        write_lock(lock, {"provider": provider, "model": model, "temperature": 0}, table)
        out.append((f"evals/{LOCK_FILE}", "created"))
    return out
