# CalibraGate

[![PyPI](https://img.shields.io/pypi/v/calibragate)](https://pypi.org/project/calibragate/)
[![Python](https://img.shields.io/pypi/pyversions/calibragate)](https://pypi.org/project/calibragate/)
[![CI](https://github.com/Micky659/calibragate/actions/workflows/ci.yml/badge.svg)](https://github.com/Micky659/calibragate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Micky659/calibragate/blob/master/LICENSE)

**A statistically sound CI gate for AI agents.** CalibraGate records agent runs as OpenTelemetry GenAI cassettes and replays them offline. It corrects the LLM judge's bias with a few blind human labels and decides `PASS`, `REGRESSION` or `INCONCLUSIVE` with a confidence interval. When an agent change does regress, it replays the regressed cases to find the step that caused it.

```bash
pip install calibragate        # Python 3.10+
calibragate demo --open        # offline, ~2 s, no API key
```

[**Live demo report →**](https://micky659.github.io/calibragate/) · [Example PR comment](https://github.com/Micky659/calibragate/blob/master/docs/pr-comment.md)

![CalibraGate report](https://raw.githubusercontent.com/Micky659/calibragate/master/docs/report.png)

## Case study: four real pull requests

[**nordbahn-claims-agent**](https://github.com/Micky659/nordbahn-claims-agent) is a three-agent claims desk (intake,
a resolver with three tools, and a writer) running on DeepSeek. Its runs were recorded once with real model calls;
CI replays them with no key and no network. Each PR is a change someone might plausibly make, and each is gated by
this package from PyPI:

| PR | Change | Gate | Why |
|---|---|---|---|
| [#2](https://github.com/Micky659/nordbahn-claims-agent/pull/2) | Trust the passenger's reported delay instead of the delay feed | 🔴 REGRESSION | True pass rate 99.2% → 20.2%, 95% CI [−95.8, −62.1] pts. 11 cases run `compute_compensation` without `lookup_trip`, breaking a mined precedence rule. Counterfactual blame: restoring the resolver repairs 28 of 29 regressions |
| [#1](https://github.com/Micky659/nordbahn-claims-agent/pull/1) | Drop the calculator tool; the model does the arithmetic itself | 🟡 INCONCLUSIVE (blocks) | 99.2% → 96.0%, CI [−7.9, +1.6] pts: it can't rule out a drop beyond the 5-point margin, and estimates ~43 more cases would decide it. The model calls EUR 3.9975 "below the EUR 4.00 minimum". `compute_compensation` usage fell 91% → 0% |
| [#3](https://github.com/Micky659/nordbahn-claims-agent/pull/3) | Never state an amount when a claim cannot be decided | 🔴 → 🟢 PASS | The first push was blocked: one reply cited a charter section that no tool had returned. After the fix commit: 99.2% → 100%, CI [−1.1, +2.8] pts, non-inferior |
| [#4](https://github.com/Micky659/nordbahn-claims-agent/pull/4) | Reword one sentence of a prompt, without re-recording | ⛔ STALE CASSETTE | The recording no longer matches the code, so no verdict is issued on it |

**Calibration.** 56 replies, drawn blind from all four runs, were labelled by a human. The DeepSeek judge agreed on
55 (Cohen's κ 0.95, sensitivity 97.9%, specificity 100% with 95% CI 77–100%), and the numbers above are per-version
PPI++ estimates corrected with those labels. All three quality verdicts matched the uncalibrated judge, which is
what a judge this accurate should give. The difference is that its accuracy is now measured rather than assumed.

A plain threshold ("pass rate above 80%") would have merged #1 and could not have told #3's two pushes apart.

---

## The problem

A pull request cuts the agent's token cost by a third. Its LLM judge says the pass rate fell from 90.6% to 79.2%. Is that real, is it noise, and is it even the right size?

* **The judge is a noisy instrument.** Raw judge pass rates are biased by the judge's false-positive and false-negative rates.
* **The bias changes with the agent.** A judge can be fooled more easily by the new version's answers. Correcting both versions with one calibration set then gives the wrong difference, and the sign can even flip ([Fiedler, 2026](https://arxiv.org/abs/2605.06939)).
* **A point estimate isn't a decision.** With 50 test cases, ±10 points is noise. CI needs a rule that can also say "not enough evidence yet".
* **"It got worse" isn't actionable.** Reviewers need to know *which step* broke.

In the bundled demo, the uncorrected judge reports **−11.3 points**. CalibraGate reports **−28.1 points [−42.7, −13.6]**, and its interval covers the simulated ground truth of −23.3. It also names the cause: a new query-rewrite step in the retriever agent repairs 5 of the 8 regressions when removed, and restoring the old search results repairs the other 3.

## What it does

| | |
|---|---|
| **Record & replay** | Three decorators (`@cg.tool`, `@cg.llm`, `@cg.agent`) emit spans following the [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai). Model calls are stored by request hash, so CI replays with no key and no network. A changed prompt or model fails as a **stale cassette** instead of silently reusing old answers. You can also import existing OTLP / OpenInference traces. |
| **Fault injection** | Declarative `timeout`, `http_500`, `rate_limit`, `empty`, `malformed_json` and `latency` faults on any tool, to test fallbacks. |
| **Calibrated verdict** | Uses per-version **PPI++** (prediction-powered inference) on blind human labels drawn by Neyman-allocated Poisson sampling. It falls back to Rogan–Gladen with the Lee et al. interval when you only have a shared calibration set, and to the raw judge when you have neither. The verdict is a three-way non-inferiority decision on the *paired* difference. |
| **Judge health** | Checks the judge against humans (κ, sensitivity, specificity, Youden J), flags **ΔJ** between versions, runs verbosity and consistency invariance probes, and fingerprints the judge (model, prompt, rubric, code) so a changed judge invalidates its calibration. |
| **Behavioural contract** | Mined from the baseline's passing runs: allowed tools and transitions, precedence rules ("`get_order` before `issue_refund`"), argument and output schemas, citation grounding, and distribution-free token and latency budgets. |
| **Counterfactual blame** | Replays each regressed case with the PR's code while forcing one step back to main's output (*restore*) or skipping a step the PR added (*remove*). The earliest repair that turns the failure into a pass is the root cause. |
| **Report & CI** | A single-file interactive HTML report (forest plot, judge health, contract, blame, side-by-side trace diff with word-level diffs), a sticky PR comment, a GitHub Action and a pytest plugin. Exit codes: `0` pass, `1` regression, `2` inconclusive (if configured), `3` untrustworthy judge, `4` stale cassette. |

## Quick start

**1. Instrument your agent.** Your code is otherwise unchanged:

```python
import calibragate as cg

@cg.tool
def search(query: str) -> list[dict]: ...

@cg.llm(model="claude-opus-5-5", provider="anthropic", step="answer")
def answer(messages: list[dict]) -> str: ...

@cg.agent("support")
def run(question: str) -> str: ...
```

A complete Claude tool-use agent is in [`examples/claude_agent`](https://github.com/Micky659/calibragate/tree/master/examples/claude_agent).

**2. Record, mine, label, gate:**

```bash
calibragate record app.agent:run --cases cases.jsonl --out main.jsonl --repeats 3   # live, once
calibragate mine main.jsonl                                       # -> contract.yaml
calibragate record app.agent:run --cases cases.jsonl --out pr.jsonl                 # on the PR branch
calibragate replay app.agent:run pr.jsonl --strict                # offline: proves pr.jsonl matches the code
calibragate sample-labels main.jsonl pr.jsonl --budget 30         # blind labelling in the terminal (or --csv)
calibragate eval main.jsonl pr.jsonl --report report.html --agent app.agent:run --cases cases.jsonl
```

Other commands: `calibrate` (judge vs. human labels), `blame`, `lint` (semconv check), `redact` (secrets and PII), `import` / `export` (OTLP), `check` (contract) and `power` (how many cases you need).

**3. In CI**, see [`examples/github-workflow.yml`](https://github.com/Micky659/calibragate/blob/master/examples/github-workflow.yml):

```yaml
- uses: Micky659/calibragate@v0.2.0
  with:
    baseline: main.jsonl
    candidate: tests/cassettes/pr.jsonl
    agent: app.agent:run
```

The Action installs `calibragate` from PyPI; pin it with `version: calibragate==0.2.0`. It posts a sticky PR comment
and uploads the HTML report as an artifact. [nordbahn-claims-agent's workflow](https://github.com/Micky659/nordbahn-claims-agent/blob/master/.github/workflows/agent-gate.yml)
is a complete example, including an offline gate (`offline: true`, the default) that judges only from a committed
judgment cache.

**4. Or in pytest:**

```python
@pytest.mark.agent_eval(agent="app.agent:run", cassette="tests/cassettes/main.jsonl",
                        contract="contract.yaml", min_pass=0.85)
def test_agent(agent_run):
    agent_run.assert_contract()
    agent_run.assert_pass_rate()
```

## How the verdict is computed

The unit is the **case**: repeats are averaged, so a flaky case counts once. The estimand is the paired change in the *true* pass rate, Δ = θ_PR − θ_main.

* **PPI++ (default with labels).** For each version, the judge score *f* is debiased with human labels *y* drawn with known inclusion probabilities π. The per-item term is ψ = λf + (y − λf)·ξ/π, where ξ marks a labelled item and λ is the variance-optimal power-tuning weight. Each version is corrected **with its own labels**, so a judge that is more lenient on the PR cannot bias the difference. The sample is Poisson with Neyman allocation over judge strata, and cases whose judge verdict differs between the two versions are sampled twice as often. It stays unbiased because every label carries its π.
* **Rogan–Gladen (shared calibration only).** θ = (p + q₀ − 1)/(q₀ + q₁ − 1), with **q₀ the specificity, P(judge = fail | human = fail)**. It is not the false-positive rate, which would flip a sign in the formula. The interval is the adjusted one of [Lee et al. (2025)](https://arxiv.org/abs/2511.21140), which includes the uncertainty of the calibration set itself. CalibraGate warns when J differs between versions.
* **Decision with margin δ.** `PASS` if the 95% lower bound is ≥ −δ; `REGRESSION` if the upper bound is < 0; otherwise `INCONCLUSIVE`, with an estimate of how many more cases or labels would settle it. An optional absolute floor applies to the PR's pass rate.

## How this differs from what exists

* **Replay and cassette tools** make agent tests deterministic. They don't tell you whether a pass-rate change is real or whether the judge can be trusted.
* **Eval platforms** report judge scores, usually uncorrected and often without intervals. Most need a hosted backend. CalibraGate is a pip package with files in your repo.
* **Failure-attribution research** (e.g. AgenTracer, counterfactual replay) explains *one failed trace*. CalibraGate attributes *the difference between two versions* across all regressed cases, and treats steps the PR added as interventions too.

## Limitations

* Counterfactual blame needs the agent importable in CI. Interventions that reach unrecorded model calls need `--live` and a key.
* Calibration is only as good as the labels. CalibraGate makes them cheap (blind, budgeted, prioritised), not unnecessary.
* The demo's model, judge and annotator are simulated so it can run offline. Its numbers illustrate the method; they are not a benchmark.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,anthropic]"
ruff check . && pytest -q        # 47 tests, incl. coverage simulations for the estimators
```

Published on [PyPI](https://pypi.org/project/calibragate/). Releases are built and uploaded by GitHub Actions through Trusted Publishing when a `v*` tag is pushed; see [docs/PUBLISHING.md](https://github.com/Micky659/calibragate/blob/master/docs/PUBLISHING.md).

The [demo report](https://micky659.github.io/calibragate/) is rebuilt and published to GitHub Pages by `.github/workflows/ci.yml` on every push to `master`.

## References

* Lee et al. (2025). *How to Correctly Report LLM-as-a-Judge Evaluations.* [arXiv:2511.21140](https://arxiv.org/abs/2511.21140)
* Fiedler (2026). *Bias and Uncertainty in LLM-as-a-Judge Estimation.* [arXiv:2605.06939](https://arxiv.org/abs/2605.06939)
* Angelopoulos, A. et al. (2023). *Prediction-Powered Inference.* Science. Angelopoulos et al. (2024), *PPI++*.
* Zrnic, T. & Candès, E. (2024). *Active Statistical Inference.*
* OpenTelemetry. [*Semantic conventions for generative AI*](https://github.com/open-telemetry/semantic-conventions-genai).

MIT © 2026 Akshat Kothari
