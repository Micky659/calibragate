<!-- calibragate:report -->
## 🔴 Worse than main · `REGRESSION` · blocks merge

**Worse for these cases: about 28 of every 100 answers that used to pass now fail (at least 11, maybe 45).**

True pass rate **92.7% → 64.6%** (−28.1 pts; 95% CI −44.9 pts to −11.3 pts). You allow a drop of 3 pts. _corrected with human labels drawn from both runs; 53 cases × 3 runs._

**Why**
- 8 case(s) break error-level contract rules that held on the baseline

**What now:** Fix the change, or if the drop is intended, raise the tolerance in a separate PR that a code owner approves.

**Where it broke:** 8 of 8 reproduced regressions are repaired inside the retriever agent: removing the new step retriever › rewrite_query fixes 5; restoring retriever › search_kb fixes 3.

| | `main` | `pr-142` | change |
|---|---:|---:|---:|
| **True pass rate** | 92.7% | 64.6% | **−28.1 pts** |
| AI-grader pass rate | 90.6% | 79.2% | −11.3 pts |
| Tokens per run | 370 | 242 | −35% |
| Cost per 1k runs | $1.21 | $0.71 | −41% |
| Latency p95 | 535 ms | 516 ms | −4% |
| _Ground truth (demo)_ | 93.7% | 70.4% | −23.3 pts |

Cases: 8 regressed · 1 improved · 17 flaky · 1 fail on both.

<details><summary>Details: method, grader health, cases</summary>

**How this was decided**

- Question: the change on these cases (suite estimand), paired by case.
- Rule: PASS if the lower 95% bound ≥ −3 pts; REGRESSION if the upper bound < 0; otherwise not enough evidence. Statistical verdict: **REGRESSION** (the pass rate dropped: the whole interval [−44.9, −11.3] pts lies below zero).
- Estimator: 28 + 24 human labels drawn from these two runs correct the AI grader on each version separately (base: PPI++ λ = 1.00 (judge–human correlation 0.80 on 28 labels); PR: PPI++ λ = 0.86 (judge–human correlation 0.78 on 24 labels)).
- Coverage receipt: designs like this wrongly approve a 3-pt regression 1.2% of the time (2,000 simulations); assumes grader accuracy from the calibration set; labels modelled as a uniform sample at the observed rate.
- Rules: `demo1\evals\gate.toml` read from working tree (profile `dangerous`, digest `78845bb5df81`).

**Grader health**

- `JUDGE_AGREEMENT` (pass): κ = 0.81, sensitivity 96%, specificity 100% (m = 52)
- `JUDGE_PROBES` (pass): invariance probes held: verbosity 0/12 flips, consistency 0/0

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
| `kb-04` | How much does the Aurora Light Bar cost? | `retriever › rewrite_query` |
| `kb-07` | What does the Pulse Earbuds work with? | `retriever › rewrite_query` |
| `kb-08` | How long is the warranty on the Nimbus Thermostat? | `retriever › rewrite_query` |
| `kb-12` | How much does the Vela Camera cost? | `retriever › rewrite_query` |
| `kb-13` | What is the price of the Strata Router? | `retriever › rewrite_query` |
| `kb-19` | How much does the Nimbus Thermostat cost? | `retriever › rewrite_query` |
| `kb-22` | What warranty comes with my Pulse Earbuds? | `retriever › rewrite_query` |
| `kb-31` | What's the return window for the Strata Router? | `retriever › rewrite_query` |

</details>

<sub>calibragate 0.3.0 · exit 1 · grader `ca5277d9d59e` · runs `d78af0cfe98b` → `736fe786891f` · record `gvr_78dd43dbdac35b74f685`</sub>
