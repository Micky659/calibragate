"""`calibragate init`: the files a repository needs to gate agent changes. Existing files are never overwritten."""

from __future__ import annotations

from pathlib import Path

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

WORKFLOW = '''name: agent-gate
on:
  pull_request:

permissions:
  contents: read
  pull-requests: write   # the sticky PR comment

jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0   # the grading rules are read from the merge base

      # Record evals/runs/pr.jsonl on your branch (`calibragate record ...`) and commit it. CI replays it to
      # check it still matches the code, takes main's copy as the baseline, and never calls a model.
      - uses: Micky659/calibragate@v0.3.0
        with:
          candidate: evals/runs/pr.jsonl
          agent: {agent}
          cases: evals/cases.yaml
'''


def scaffold(root: Path, profile: str = "costly", agent: str = "app.agent:run", provider: str = "anthropic",
             model: str = "claude-opus-5-5", workflow: bool = True) -> list[tuple[str, str]]:
    preset = PRESETS[profile]
    files = {
        "evals/gate.toml": GATE_TOML.format(profile=profile, agent=agent, provider=provider, model=model,
                                            **{k: preset[k] for k in ("tolerance", "inconclusive", "zero_labels")}),
        "evals/cases.yaml": CASES_YAML,
        "evals/runs/.gitkeep": "",
    }
    if workflow:
        files[".github/workflows/agent-gate.yml"] = WORKFLOW.format(agent=agent)
    out = []
    for rel, text in files.items():
        path = root / rel
        if path.exists():
            out.append((rel, "kept"))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        out.append((rel, "created"))
    return out
