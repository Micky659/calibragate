<!-- calibragate:report -->
## 🔴 CalibraGate: **REGRESSION**

**True pass rate 92.8% → 64.7% (−28.1 pts, 95% CI −42.7 pts to −13.6 pts)**  
The true pass rate dropped: the whole 95% interval [−42.7, −13.6] pts lies below zero. Method: PPI++ with per-version human labels; margin 3%; 53 paired cases.

**Blocking**
- 8 case(s) break error-level contract rules that held on the baseline

| | `main` | `pr-142` | change |
|---|---:|---:|---:|
| True pass rate (calibrated) | 92.8% | 64.7% | −28.1 pts |
| Judge pass rate (raw) | 90.6% | 79.2% | −11.3 pts |
| Tokens per run | 370 | 242 | −35% |
| Cost per 1k runs | $1.21 | $0.71 | −41% |
| Latency p95 | 535 ms | 516 ms | −4% |
| _Ground truth (demo)_ | 93.7% | 70.4% | −23.3 pts |

**Why:** 8 of 8 reproduced regressions are repaired inside the retriever agent: removing the new step retriever › rewrite_query fixes 5; restoring retriever › search_kb fixes 3.

Cases: 8 regressed · 1 improved · 17 flaky · 1 fail on both.

<details><summary>Details</summary>

**Judge health**

- `JUDGE_AGREEMENT` (pass): κ = 0.75, sensitivity 96%, specificity 100% (m = 90)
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

<sub>calibragate 0.1.0 · judge `ca5277d9d59e` · runs `d78af0cfe98b` → `736fe786891f`</sub>
