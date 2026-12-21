<!-- calibragate:report -->
## 🔴 Worse than main · `REGRESSION` · blocks merge

**Worse for these cases: about 28 of every 100 answers that used to pass now fail (at least 12, maybe 45).** This verdict holds for these 53 cases.

About **64 out of 100** answers pass with this PR, against 93 out of 100 on main. In the worst case (95% confidence) the PR loses 45 of every 100 answers that pass on main. You allow a drop of 3 in 100.

**Why**
- 8 case(s) break error-level contract rules that held on the baseline

**Where it broke:** 62% of regressions trace to **support › retriever › rewrite_query (model call)**

**Next step:** Fix the change. If the drop is intended, raise the tolerance in a separate PR that a code owner approves.

- `/cg accept "reason"`: a maintainer who is not the author can accept the drop; it is recorded

| | `main` (main) | `pr-142` (PR) | change |
|---|---:|---:|---:|
| **True pass rate** | 92.9% | 64.4% | **−28.5 pts** |
| AI-grader pass rate | 90.6% | 79.2% | **−11.3 pts** |
| Tokens per run | 370 | 242 | −35% |
| Cost per 1k runs | $1.21 | $0.71 | −41% |
| Latency p95 | 535 ms | 516 ms | −4% |
| _Ground truth (demo)_ | 93.7% | 70.4% | −23.3 pts |

Cases: 8 regressed · 1 improved · 17 flaky · 1 fail on both.

<details><summary>Can I trust this? Method, grader health, cases</summary>

**How this was decided**

- Question: the change on these cases (suite estimand), paired by case; 53 cases × 3 runs.
- Interval: −44.9 pts to −12.0 pts (95% confidence), corrected with human labels drawn from both runs.
- Rule: PASS if the lower bound ≥ −3 pts; REGRESSION if the upper bound < 0; otherwise not enough evidence. Statistical verdict: **REGRESSION** (the pass rate dropped: the whole interval [−44.9, −12.0] pts lies below zero).
- Estimator: 29 + 24 human labels drawn from these two runs correct the AI grader on each version separately (base: PPI++ λ = 1.00 (judge–human correlation 0.80 on 29 labels); PR: PPI++ λ = 0.86 (judge–human correlation 0.78 on 24 labels)).
- Coverage receipt: designs like this wrongly approve a 3-pt regression 0.9% of the time (4,000 simulations); assumes grader accuracy from the calibration set; labels modelled as a uniform sample at the observed rate.
- Rules: `evals/gate.toml` read from working tree (profile `dangerous`, digest `78845bb5df81`); look 1 at this evidence, α 2.50%. Re-running the same evidence is the same look.

**Grader health**

- `JUDGE_AGREEMENT` (pass): κ = 0.81, sensitivity 96%, specificity 100% (m = 52)
- `JUDGE_PROBES` (pass): invariance probes held: verbosity 0/12 flips, consistency n/a (deterministic grader)

**New contract violations**

- `refund-A1004` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1005` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1006` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1007` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1008` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1009` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1010` `tools.precedence`: 'issue_refund' ran without 'get_order' before it
- `refund-A1011` `tools.precedence`: 'issue_refund' ran without 'get_order' before it

**Regressed cases**

| case | input | first divergence |
|---|---|---|
| `kb-04` | How much does the Aurora Light Bar cost? | `support › retriever › rewrite_query (model call)` |
| `kb-07` | What does the Pulse Earbuds work with? | `support › retriever › rewrite_query (model call)` |
| `kb-08` | How long is the warranty on the Nimbus Thermostat? | `support › retriever › rewrite_query (model call)` |
| `kb-12` | How much does the Vela Camera cost? | `support › retriever › rewrite_query (model call)` |
| `kb-13` | What is the price of the Strata Router? | `support › retriever › rewrite_query (model call)` |
| `kb-19` | How much does the Nimbus Thermostat cost? | `support › retriever › rewrite_query (model call)` |
| `kb-22` | What warranty comes with my Pulse Earbuds? | `support › retriever › rewrite_query (model call)` |
| `kb-31` | What's the return window for the Strata Router? | `support › retriever › rewrite_query (model call)` |

</details>

<sub>calibragate 0.4.0 · exit 1 · grader `ca5277d9d59e` · runs `d78af0cfe98b` → `736fe786891f` · record `01KDEMORECORD0000000000000`</sub>
