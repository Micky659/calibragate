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
contract = "contract.yaml"        # optional: `calibragate mine evals/run.jsonl`
labels = "labels.jsonl"           # human grades, append-only
judgments = "judgments.jsonl"     # cached AI-grader verdicts, so CI never calls a model
calibration = "calibration.json"
agent = "{agent}"                 # module:function that answers one case input
repeats = 3

# Who decides pass or fail. An AI grader needs a few human grades (`cg label`) before it can block or approve.
# If code can decide, use that instead; no human grades are needed:
#     type = "python"
#     function = "evals.grader:check"   # def check(input, output, expected) -> bool
#     exact = true                      # this check is the definition of a correct answer
[grader]
type = "llm"
provider = "{provider}"           # anthropic | openai (any OpenAI-compatible endpoint: set base_url, api_key_env)
model = "{model}"                 # evals/grader.lock pins it too: change both
{extra}rubric = """
{rubric}
"""

# [pricing]  # USD per million tokens, for the cost line in the PR comment
# "your-model" = {{ input = 1.0, output = 2.0 }}   # example numbers: use your provider's
'''

RUBRIC = '''PASS only if the response does what the reference describes: the same decision, every fact it states is
correct, and nothing it says contradicts the reference. Wording, tone and length do not matter.
Otherwise FAIL.'''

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

{install}
      # Run `cg record` on your branch and commit evals/run.jsonl. CI replays it to check that it matches the code,
      # compares it with main's copy, and never calls a model. The first pull request only sets the baseline.
      - uses: Micky659/calibragate@v0.5.0
        with:
          candidate: evals/run.jsonl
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
      - run: pip install "calibragate==0.5.*"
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

1. Re-record on your branch: `cg record` (runs the agent on evals/cases.yaml, writes evals/run.jsonl)
2. Compare it with main's recording: `cg check`. `cg status` says what is missing if that does not work.
3. Read the first line: PASS (0), REGRESSION (1), NOT_ENOUGH_EVIDENCE (2), JUDGE_UNTRUSTED (3), STALE (4),
   CONTRACT_VIOLATION (5), PROTOCOL_CHANGE (6), ENVIRONMENT_DRIFT (7), ADVISORY (10). `cg explain WORD` says
   what a verdict or a term means.

**With the MCP server** (`cg x mcp`): `check_change`, `explain(case_id)`, `what_would_decide`,
`rerecord(from_divergence=true)`, `request_labels(n)`, `status`. Every call is counted per branch; asking again
with the same evidence does not change the answer, and asking many times shrinks the error budget. Verdicts
from the MCP server are advisory: only the CI run decides the merge.

**Not enough evidence** means more cases, more repeats or human labels are needed, never "re-run until green".
Report the verdict and the cheapest next step it names; do not paraphrase a REGRESSION as "flaky".
'''


def _install_step(root: Path) -> str:
    """CI imports the agent to replay it, so its packages have to be there."""
    if (root / "requirements.txt").exists():
        cmd = "pip install -r requirements.txt"
    elif (root / "pyproject.toml").exists() or (root / "setup.py").exists():
        cmd = "pip install -e ."
    else:
        return "      # If your agent needs packages, install them here:  - run: pip install ...\n"
    return ("      - uses: actions/setup-python@v5\n        with:\n          python-version: \"3.12\"\n"
            f"      - run: {cmd}   # your agent's packages, so CI can replay it\n")


def scaffold(root: Path, profile: str = "costly", agent: str | None = None, provider: str | None = None,
             model: str | None = None, workflow: bool = True, skill: bool = True,
             detection: Any = None, cases: str | None = None) -> list[tuple[str, str]]:
    from .golden import LOCK_FILE, choose_grader, detect, draft_cases, suggest_grader, write_lock

    detection = detection or detect(root)
    agent = agent or detection.agent or "app.agent:run"
    preset = PRESETS[profile]
    best, table = choose_grader(n_items=10 * 3 * 2)
    if model or provider:
        grader = {"provider": provider or ("anthropic" if str(model).startswith("claude") else "openai"),
                  "model": model or (best["model"] if provider == "anthropic" else "TODO")}
    else:
        grader = suggest_grader(detection) or {"provider": best["provider"], "model": best["model"]}
    extra = "".join(f'{k} = "{grader[k]}"\n' for k in ("base_url", "api_key_env") if grader.get(k))
    files = {
        "evals/gate.toml": GATE_TOML.format(profile=profile, agent=agent, provider=grader["provider"],
                                            model=grader["model"], extra=extra, rubric=RUBRIC,
                                            **{k: preset[k] for k in ("tolerance", "inconclusive", "zero_labels")}),
        "evals/cases.yaml": cases or draft_cases(detection),
    }
    if workflow:
        files[".github/workflows/calibragate.yml"] = WORKFLOW.format(agent=agent, install=_install_step(root))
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
    if grader["model"] == "TODO":
        pass  # nothing to pin until someone picks a model
    elif lock.exists():
        out.append((f"evals/{LOCK_FILE}", "kept"))
    else:
        write_lock(lock, {**grader, "temperature": 0, "rubric": RUBRIC}, None if grader["model"] != best["model"] else table)
        out.append((f"evals/{LOCK_FILE}", "created"))
    return out
