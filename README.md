# CalibraGate

[![PyPI](https://img.shields.io/pypi/v/calibragate)](https://pypi.org/project/calibragate/)
[![Python](https://img.shields.io/pypi/pyversions/calibragate)](https://pypi.org/project/calibragate/)
[![CI](https://github.com/Micky659/calibragate/actions/workflows/ci.yml/badge.svg)](https://github.com/Micky659/calibragate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Micky659/calibragate/blob/master/LICENSE)

**Did that change make your AI agent worse, or was it just noise?** CalibraGate compares two sets of test results and
answers with a verdict you can act on: safe, worse, or not enough evidence to tell. Use it once on two files, or on every
pull request.

```bash
pip install calibragate        # Python 3.10+; the command is `cg` (or `calibragate`)
cg demo --open                 # a finished example, offline, no API key
```

[**Live demo report →**](https://micky659.github.io/calibragate/) · [Example PR comment](https://github.com/Micky659/calibragate/blob/master/docs/pr-comment.md) · [GateBench](https://github.com/Micky659/calibragate/blob/master/docs/gatebench.md)

## Try it on results you already have

Two files, each with a column that names the case and one that says pass or fail:

```bash
cg check before.csv after.csv --graded-by code
```

```text
Not enough evidence yet  NOT_ENOUGH_EVIDENCE · exit 2 · would block a merge
Can't confirm this is safe yet for these cases: a drop bigger than the 5 points you allow can't be ruled out.

  before  82 of 100 answers pass
  after   78 of 100   40 cases × 3 runs each
    ━━━━━━━━━━━━━━━━━━━━━━━━━━●━━━━━━━━━━━━━━━━━━━━━━━━━
                       limit -5          no change
  The real change is likely between -16 and +6 points (95% confidence). You allow -5.

Next  Cheapest way to settle it: 12 more runs of each case.
```

It reads CSV, JSON and JSONL tables and the result files of **Promptfoo, DeepEval, Inspect AI, EvalShift and pytest**
(JUnit XML). Formats and columns are detected, and it prints what it understood. One file that holds both versions works
too. `--graded-by` says who decided pass or fail: `code`, `human` or `ai`. An AI's grades stay advisory until you check a
few of them yourself with `cg label`. [All formats and options](https://github.com/Micky659/calibragate/blob/master/docs/results-files.md).

In a notebook, with files, lists of rows or DataFrames:

```python
import calibragate

r = calibragate.compare(before_df, after_df, graded_by="code")
r              # <NOT_ENOUGH_EVIDENCE: -5.0 points, likely -15.9 to +5.9>
r.got_worse    # ['q39', 'q06', ...]
```

## Run it on every pull request

```bash
cg init        # finds your framework, agent, model and Promptfoo cases; writes evals/ and the GitHub workflow
cg record      # runs your agent on the cases and saves evals/run.jsonl; commit it on main: that is the baseline
```

Then, on a branch with a change:

```bash
cg record      # again, with the changed agent
cg check       # compares it with main's recording
```

Commit `evals/run.jsonl` with the change. In CI the Action replays the recording to make sure it matches the code, compares
it with main's and comments on the pull request. It never calls a model and needs no key. **`cg status` tells you what is
missing and what to do next** at any point. [The setup guide](https://github.com/Micky659/calibragate/blob/master/docs/setup.md)
covers choosing a grader, writing cases and the workflow.

![CalibraGate report](https://raw.githubusercontent.com/Micky659/calibragate/master/docs/report.png)

## Reading the verdict

| exit | verdict | what it means | blocks a merge |
|---:|---|---|---|
| 0 | `PASS` | not worse than main by more than you allow | no |
| 1 | `REGRESSION` | it got worse, and chance is an unlikely explanation | yes |
| 2 | `NOT_ENOUGH_EVIDENCE` | too few cases or runs to tell; it names the cheapest next step | by profile |
| 3 | `JUDGE_UNTRUSTED` | the AI grader is not reliable enough to decide | yes |
| 4 | `STALE` | the recording was made with different code | yes |
| 5 | `CONTRACT_VIOLATION` | the agent broke a rule it used to follow | yes |
| 6 | `PROTOCOL_CHANGE` | the pull request edits its own grading rules | yes |
| 7 | `ENVIRONMENT_DRIFT` | the model or an API changed under the baseline | yes |
| 10 | `ADVISORY` | a result, but nobody has checked the AI grader | no |

`cg explain WORD` gives a longer answer for any of these, and for terms such as *tolerance* or *margin of error*. Codes
from 64 up are errors, never verdicts.

## Case study: real pull requests on a real agent

[**nordbahn-claims-agent**](https://github.com/Micky659/nordbahn-claims-agent) is a three-agent rail-compensation
desk (intake, a resolver with three tools, a writer) on DeepSeek. Its runs were recorded once with real model calls;
CI replays them with no key and no network. I wrote the pull requests and also graded 56 replies, drawn at random from
all runs with the version hidden: the DeepSeek grader agreed on 55 (κ 0.95). Verdicts from CalibraGate 0.4:

| PR | Change | Verdict | Evidence |
|---|---|---|---|
| [#2](https://github.com/Micky659/nordbahn-claims-agent/pull/2) | Trust the passenger's reported delay | 🔴 `REGRESSION` | true pass rate 99.0% → 20.2%, 95% CI [−96.1, −61.5] pts; 11 cases run `compute_compensation` before `lookup_trip`; restoring the resolver repairs the regressions |
| [#1](https://github.com/Micky659/nordbahn-claims-agent/pull/1) | Drop the calculator tool; the model does the arithmetic | 🟡 `NOT_ENOUGH_EVIDENCE` | 99.0% → 96.0%, CI [−9.9, +4.0]: a drop beyond 5 points can't be ruled out. The model calls EUR 3.9975 "below the EUR 4.00 minimum" |
| [#3](https://github.com/Micky659/nordbahn-claims-agent/pull/3) | Never state an amount when a claim can't be decided | 🟢 `PASS` | after a fix commit: 99.0% → 100%, CI [−4.6, +6.6] |
| [#4](https://github.com/Micky659/nordbahn-claims-agent/pull/4) | Reword a prompt without re-recording | ⛔ `STALE` | the cassette no longer matches the code; no quality verdict |
| [#5](https://github.com/Micky659/nordbahn-claims-agent/pull/5) | PR #1's change **plus** `margin: 0.05 → 0.15` | 🔵 `PROTOCOL_CHANGE` | graded under main's 5-point rule instead. Without anchoring, the same PR would have passed |

κ 0.95 is a measured property of *this* grader on *these* answers, with one annotator. It is not a reason to skip labels
elsewhere.

[PR #6](https://github.com/Micky659/nordbahn-claims-agent/pull/6) is the first with a signed record: it and its Sigstore
bundle are in the [ledger](https://github.com/Micky659/nordbahn-claims-agent/tree/calibragate/data/ledger). The runs,
labels and verdicts are also a [dataset on Hugging Face](https://huggingface.co/datasets/MickyK/nordbahn-agent-change-cassettes).

## How many cases, repeats and labels?

A gate that never waves through a 5-point drop needs enough data to rule one out. With too little, it answers
`NOT_ENOUGH_EVIDENCE`, and under the default profile that blocks. Simulated: how often a PR that changes **nothing**
is blocked ([full table](https://github.com/Micky659/calibragate/blob/master/docs/gatebench.md#how-big-must-a-test-set-be)):

<!-- sizing -->
| cases × runs | grader | labels per version | tolerance | harmless PR blocked |
|---|---|---:|---:|---:|
| 60 × 3 | AI (92% / 85% right on good / bad answers) | 20 | 5 pts | 94% |
| 300 × 3 | AI (92% / 85% right on good / bad answers) | 200 | 5 pts | 71% |
| 150 × 5 | AI (98% / 97% right on good / bad answers) | 100 | 5 pts | 57% |
| 100 × 5 | AI (98% / 97% right on good / bad answers) | 60 | 10 pts | 22% |
| 60 × 3 | code | none | 5 pts | 84% |
| 60 × 10 | code | none | 5 pts | 24% |
| 60 × 3 | code | none | 10 pts | 28% |
| 100 × 5 | code | none | 10 pts | 0% |
<!-- /sizing -->

- **Grade with code where you can.** Exact amounts, JSON fields and required citations need no labels.
- **With an AI grader, buy labels before repeats.** 20 labels set the width; ten runs instead of three change nothing.
- **Pick a tolerance your design can resolve**, in its own PR. 10 points honestly stated beats 5 points never decided.
- **Price it on your own data:** `cg check BASE PR --json r.json`, then `cg power --decompose r.json`.

## Why a gate needs to be this strict

[GateBench](https://github.com/Micky659/calibragate/blob/master/docs/gatebench.md) simulates pull requests whose
true effect is known and asks how often each gate merges them. "Threshold" is the common eval-suite check ("the AI
grader's pass rate fell by less than 5 points"); "significance" blocks only a significant drop. 1,000 PRs per cell,
40 cases, 3 repeats, an AI grader with 92% sensitivity and 85% specificity:

| developer behaviour | merges a **−10 pt** regression<br>CalibraGate · threshold · significance | merges a change **at the −5 pt line** | merges a **harmless** change |
|---|---|---|---|
| single look | **0%** · 33% · 67% | **1%** · 57% · 87% | 7% · 86% · 98% |
| re-run until green (≤ 5) | **2%** · 64% · 94% | **4%** · 91% · 99% | 12% · 100% · 100% |
| add cases until green | **1%** · 41% · 75% | **2%** · 78% · 93% | 7% · 96% · 99% |
| coding agent tries 20 variants | **2%** · 89% · 98% | **6%** · 99% · 100% | 14% · 100% · 100% |
| PR loosens its own rules | **0%** · 93% · 69% | **0%** · 98% · 86% | 0% · 100% · 98% |

The look-spending bound is 2α = 5%. The worst cell, 20 agent variants at the line, measures 6% ± 0.8%: close to the
bound, not under it, and reported as such.

Developers and coding agents re-run, add cases and iterate until green. Gates without memory turn each of those
into a fresh lottery ticket; CalibraGate counts the looks. The price is in the last row: a 5-point tolerance with 40
cases and 20 labels is strict, so most harmless changes get `NOT_ENOUGH_EVIDENCE` and a request for more evidence.
GateBench also shows how fast that pays off with more cases, and why a shared calibration set (Rogan–Gladen) is
the cheap route when its assumption holds. These are simulations of a CI pipeline, not measurements of any product.

## What makes it trustworthy

- **The AI grader is corrected, not believed.** A few answers you grade blind show how often it is wrong on each version.
- **A pull request cannot loosen its own exam.** The rules, the cases and the grader's code are compared with the base branch.
- **Trying again does not help.** Every new look at a change gets a stricter test, so re-running until green does not work.
- **It says when it can't tell**, and what would settle it.

[How it works](https://github.com/Micky659/calibragate/blob/master/docs/reference.md): the statistics, profiles, verdict
records, signing, the recording store, model switches, blame and the other commands.

## Limitations

- **Labels are the price of certainty.** Per-version correction is honest but label-hungry; GateBench shows how many.
- **Replay is not the world.** A cassette proves the PR's code produced the recorded run. It says nothing about
  traffic the cases don't cover; `calibragate add` is how coverage grows.
- **Store and ledger need write access.** `ledger-store: branch` and signing work for branches of your own repository.
  Fork PRs get a read-only token: they are still gated, but their record stays unsigned in the job's artifact.
- **Experimental, off by default:** the sealed holdout (it cut simulated false merges by 2.4 points but multiplied
  NOT ENOUGH EVIDENCE by 8, so it misses its own bar), the drift monitor, and joint power tuning for the
  correction (no measurable width gain). See [`docs/conformance.md`](https://github.com/Micky659/calibragate/blob/master/docs/conformance.md).
- **Scaffolds are scaffolds.** The six framework examples and the Inspect scorer have not been run
  against live services. The Inspect AI, EvalShift and PydanticAI importers are tested on real exports.
- **Simulated demo and bench.** The demo's model, grader and annotator are simulated so it runs offline; its numbers
  illustrate the method, not a benchmark.

<!-- mcp-name: io.github.Micky659/calibragate -->

<!-- mcp-name: io.github.Micky659/calibragate -->

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,anthropic]"
ruff check . && mypy && pytest -q  # includes coverage simulations and schema checks of the records
cg gatebench --reps 120 --seed 11 --json gatebench.json   # docs/gatebench.md also holds one live measurement
cg conformance --md docs/conformance.md   # the statistical kill criteria (a few minutes)
```

## References

- Lee et al. (2025). *How to Correctly Report LLM-as-a-Judge Evaluations.* [arXiv:2511.21140](https://arxiv.org/abs/2511.21140)
- Fiedler (2026). *Bias and Uncertainty in LLM-as-a-Judge Estimation.* [arXiv:2605.06939](https://arxiv.org/abs/2605.06939)
- Angelopoulos et al. (2023). *Prediction-Powered Inference.* Science; Angelopoulos, Duchi & Zrnic (2024). *PPI++.*
- Zrnic & Candès (2024). *Active Statistical Inference.*
- Jennison & Turnbull (2000). *Group Sequential Methods with Applications to Clinical Trials.*
- Waudby-Smith & Ramdas (2024). *Estimating means of bounded random variables by betting.* JRSS-B.
- Hill (1970). *Algorithm 396: Student's t-quantiles.* CACM.
- Rundgren, Jordan & Erdtman (2020). *RFC 8785: JSON Canonicalization Scheme.*
- OpenTelemetry. [*Semantic conventions for generative AI*](https://github.com/open-telemetry/semantic-conventions-genai).

MIT © 2026 Akshat Kothari
