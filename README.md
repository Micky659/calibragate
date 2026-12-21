# CalibraGate

[![PyPI](https://img.shields.io/pypi/v/calibragate)](https://pypi.org/project/calibragate/)
[![Python](https://img.shields.io/pypi/pyversions/calibragate)](https://pypi.org/project/calibragate/)
[![CI](https://github.com/Micky659/calibragate/actions/workflows/ci.yml/badge.svg)](https://github.com/Micky659/calibragate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Micky659/calibragate/blob/master/LICENSE)

**The merge gate for AI-agent changes.** CalibraGate answers one question about a pull request: *did this make the
agent worse?* It compares the PR's recorded run with main's, corrects the AI grader with a few blind human labels,
and returns a verdict with a confidence interval, a plain-language explanation and the cheapest way to settle it if
the evidence is not there yet. The rules it grades by are read from the base branch, so a PR cannot loosen its own
exam.

```bash
pip install calibragate        # Python 3.10+
calibragate demo --open        # offline, a few seconds, no API key
```

[**Live demo report →**](https://micky659.github.io/calibragate/) · [Example PR comment](https://github.com/Micky659/calibragate/blob/master/docs/pr-comment.md) · [GateBench](https://github.com/Micky659/calibragate/blob/master/docs/gatebench.md)

![CalibraGate report](https://raw.githubusercontent.com/Micky659/calibragate/master/docs/report.png)

## Three commands

```bash
calibragate init                   # evals/gate.toml, a cases file and .github/workflows/agent-gate.yml
calibragate check BASE.jsonl PR.jsonl
calibragate label BASE.jsonl PR.jsonl   # ~10 minutes of blind grading turns advice into a certified verdict
```

| exit | outcome | meaning | blocks merge |
|---:|---|---|---|
| 0 | `PASS` | no drop bigger than your tolerance, with stated confidence | no |
| 1 | `REGRESSION` | the pass rate dropped, and the interval excludes zero | yes |
| 2 | `NOT_ENOUGH_EVIDENCE` | can't tell yet; the comment says what evidence would settle it | by profile |
| 3 | `JUDGE_UNTRUSTED` | the AI grader disagrees with humans, or drifts under probes | yes |
| 4 | `STALE` | the recording no longer matches the code, so it is not evidence | yes |
| 5 | `CONTRACT_VIOLATION` | the agent broke a rule it used to follow (tool order, schema, citation) | yes |
| 6 | `PROTOCOL_CHANGE` | the PR edits its own grading rules; graded under main's instead | yes |
| 10 | `ADVISORY` | looks fine, but no human has checked the grader | no |

Other codes are errors, never verdicts: 64 usage, 65 bad data, 66 missing file, 69 grader unavailable, 70 internal
error, 78 bad config.

## Case study: real pull requests on a real agent

[**nordbahn-claims-agent**](https://github.com/Micky659/nordbahn-claims-agent) is a three-agent rail-compensation
desk (intake, a resolver with three tools, a writer) on DeepSeek. Its runs were recorded once with real model calls;
CI replays them with no key and no network. 56 replies, drawn blind from all runs, were graded by a human: the
DeepSeek grader agreed on 55 (κ 0.95). Re-graded with CalibraGate 0.3:

| PR | Change | Verdict | Evidence |
|---|---|---|---|
| [#2](https://github.com/Micky659/nordbahn-claims-agent/pull/2) | Trust the passenger's reported delay | 🔴 `REGRESSION` | true pass rate 99.0% → 20.2%, 95% CI [−96.1, −61.5] pts; 11 cases run `compute_compensation` before `lookup_trip`; restoring the resolver repairs the regressions |
| [#1](https://github.com/Micky659/nordbahn-claims-agent/pull/1) | Drop the calculator tool; the model does the arithmetic | 🟡 `NOT_ENOUGH_EVIDENCE` | 99.0% → 96.0%, CI [−9.9, +4.0]: a drop beyond 5 points can't be ruled out. The model calls EUR 3.9975 "below the EUR 4.00 minimum" |
| [#3](https://github.com/Micky659/nordbahn-claims-agent/pull/3) | Never state an amount when a claim can't be decided | 🟢 `PASS` | after a fix commit: 99.0% → 100%, CI [−4.6, +6.6] |
| [#4](https://github.com/Micky659/nordbahn-claims-agent/pull/4) | Reword a prompt without re-recording | ⛔ `STALE` | the cassette no longer matches the code; no quality verdict |
| #5 | PR #1's change **plus** `margin: 0.05 → 0.15` | 🔵 `PROTOCOL_CHANGE` | graded under main's 5-point rule instead. Without anchoring, the same PR would have passed |

Accuracy of κ 0.95 is a measured property of *this* grader on *these* answers. It is not a reason to skip labels
elsewhere.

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

## How a verdict is made

1. **The question** (`estimand`): the paired change in *true* pass rate, either on *these* cases (`suite`, the
   default) or on cases like these (`population`). Each case is one unit; repeats sharpen it.
2. **The grader is corrected, not trusted.** With labels drawn from both runs, each version is corrected with its
   own labels (prediction-powered inference), because a grader can be more lenient on one version than the other.
   λ, the weight on the grader, is chosen per version and falls back to labels only when a few labels can't show the
   grader helps (ρ < 1/√(m−2)). With only a shared calibration set, Rogan–Gladen with the
   [Lee et al.](https://arxiv.org/abs/2511.21140) interval. With nothing, the raw grader, and the verdict is
   `ADVISORY` or, under the `dangerous` and `regulated` profiles, `JUDGE_UNTRUSTED`.
3. **No zero-width intervals.** Per-case rates are shrunk toward the run's pooled rate, with Bessel's correction.
   Label residuals get a Jeffreys floor. The critical value is Student's t, with Welch–Satterthwaite degrees of
   freedom across cases and labels.
4. **The rule.** `PASS` if the lower bound clears −tolerance; `REGRESSION` if the upper bound is below 0; otherwise
   `NOT_ENOUGH_EVIDENCE`, with the cheapest of more repeats, labels or cases to settle it.
5. **Looks are counted.** The k-th verdict on the same PR uses α·2/(k(k+1)), so re-running until green keeps the
   total error ≤ 2α. In the Action the look is `github.run_attempt`; with `--ledger` it is the number of earlier
   records for the PR.
6. **A coverage receipt.** Every verdict reports how often *this exact design* (cases, repeats, labels, grader
   accuracy) would approve a change that is exactly at the tolerance, by simulation. When that exceeds α, the
   `RECEIPT_ABOVE_TARGET` check says so.

| profile | tolerance | one-sided α | not enough evidence | no labels |
|---|---:|---:|---|---|
| `annoying` | 10 pts | 5% | warns | advisory |
| `costly` (default) | 5 pts | 2.5% | blocks | advisory |
| `dangerous` | 3 pts | 2.5% | blocks | blocks |
| `regulated` | 3 pts | 2.5% | blocks | blocks |

## The rules live on main

`evals/gate.toml` (profile, tolerance, grader, files) is read from the **merge base**, not from the PR. Cases may
be added, but not removed or edited; labels and cached grader verdicts are append-only; and new labels must come
from the sampler. Any other change to `evals/` makes the verdict `PROTOCOL_CHANGE`, and the PR is graded under
main's rules. Add `evals/` and `.github/workflows/` to CODEOWNERS and make the check required. The legacy
`calibragate.yaml` layout of 0.2 still works and is anchored the same way.

## Every verdict is a record

`--gvr verdict.json` writes a **Gate Verdict Record** ([schema](https://github.com/Micky659/calibragate/blob/master/schemas/gvr-v0.schema.json)):

- **contents:** what was decided, under which rules (with their digest and where they were read from), the
  estimand, the estimator and why it was chosen, the coverage receipt and the evidence digests;
- **integrity:** an RFC 8785 (JCS) SHA-256 digest that chains to the previous record.

`calibragate verify` detects edits. The same result goes out as SARIF (code scanning), JUnit (any CI test tab),
OpenTelemetry `gen_ai.evaluation.result` events and an HTML report.

## Also in the box

| | |
|---|---|
| **Record & replay** | `@cg.tool`, `@cg.llm`, `@cg.agent` emit [OpenTelemetry GenAI](https://github.com/open-telemetry/semantic-conventions-genai) spans. Model calls replay by request hash *and* by a fingerprint of the calling code and the module constants it reads, so editing a prompt constant fails as `STALE`. Streaming and async agents are recorded; tool replay is strict by default |
| **Counterfactual blame** | replays each regressed case with one step restored to main's output, or a new step removed; the earliest repair is the cause |
| **Behavioural contract** | mined from main's passing runs: tool order, precedence, schemas, citation grounding, distribution-free token and latency budgets |
| **Grader health** | κ, sensitivity, specificity and Youden J against humans; ΔJ between versions; verbosity and consistency probes (cached per grader fingerprint); the grader fingerprint invalidates stale calibration |
| **Model migration** | `calibragate migrate --base-env MODEL=a --cand-env MODEL=b` runs both arms live, interleaved, and writes a certificate |
| **Production → test** | `calibragate add trace.json` turns a production trace into a case |
| **For coding agents** | `calibragate mcp result.json`, a read-only MCP server that counts the agent's verdict queries, and [`skills/calibragate/SKILL.md`](https://github.com/Micky659/calibragate/blob/master/skills/calibragate/SKILL.md) |
| **pytest** | `@pytest.mark.agent_eval(...)` with `agent_run.assert_gate("main.jsonl")` |

## In CI

```yaml
- uses: actions/checkout@v4
  with: { fetch-depth: 0 }          # rules and baseline come from the merge base
- uses: Micky659/calibragate@v0.3.0
  with:
    candidate: evals/runs/pr.jsonl    # baseline: the same path on the base branch
    agent: app.agent:run              # replays it first: a stale recording fails as STALE
```

The Action comments on every outcome, errors included (an error is never shown as a verdict). It uploads the
report, the record, SARIF and JUnit, and fails the job on blocking outcomes only. See
[`examples/github-workflow.yml`](https://github.com/Micky659/calibragate/blob/master/examples/github-workflow.yml)
and [nordbahn's workflow](https://github.com/Micky659/nordbahn-claims-agent/blob/master/.github/workflows/agent-gate.yml).

## Limitations

- **Labels are the price of certainty.** Per-version correction is honest but label-hungry; GateBench shows how many.
- **Replay is not the world.** A cassette proves the PR's code produced the recorded run. It says nothing about
  traffic the cases don't cover; `calibragate add` is how coverage grows.
- **Not yet:** recording HTTP calls below the SDK (httpx transport capture) and a Promptfoo importer.
  `ENVIRONMENT_DRIFT`, which notices that the serving model changed between recordings, is a warning only.
- **Ephemeral ledger.** In the Action the ledger lives only for one job unless you persist the records, so the look
  counter there is `run_attempt`.
- **Simulated demo and bench.** The demo's model, grader and annotator are simulated so it runs offline; its numbers
  illustrate the method, not a benchmark.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,anthropic]"
ruff check . && pytest -q          # includes coverage simulations and a schema check of the verdict record
calibragate bench --reps 1000      # regenerates docs/gatebench.md
```

## References

- Lee et al. (2025). *How to Correctly Report LLM-as-a-Judge Evaluations.* [arXiv:2511.21140](https://arxiv.org/abs/2511.21140)
- Fiedler (2026). *Bias and Uncertainty in LLM-as-a-Judge Estimation.* [arXiv:2605.06939](https://arxiv.org/abs/2605.06939)
- Angelopoulos et al. (2023). *Prediction-Powered Inference.* Science; Angelopoulos, Duchi & Zrnic (2024). *PPI++.*
- Zrnic & Candès (2024). *Active Statistical Inference.*
- Hill (1970). *Algorithm 396: Student's t-quantiles.* CACM.
- Rundgren, Jordan & Erdtman (2020). *RFC 8785: JSON Canonicalization Scheme.*
- OpenTelemetry. [*Semantic conventions for generative AI*](https://github.com/open-telemetry/semantic-conventions-genai).

MIT © 2026 Akshat Kothari
