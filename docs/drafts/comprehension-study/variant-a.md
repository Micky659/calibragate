<!-- Variant A: a conventional eval-metrics comment (control). Scenario: nordbahn PR #1. -->
<!-- Pass rates and interval are from nordbahn PR #1; token, latency, file:line and cost figures are illustrative. -->
### Eval results

| metric | main | this PR | Δ |
|---|---|---|---|
| pass rate (LLM judge) | 99.0% | 96.0% | -3.0 |
| avg tokens | 2,410 | 2,180 | -230 |
| p95 latency | 6.1 s | 5.4 s | -0.7 s |
| tool calls / run | 3.9 | 2.9 | -1.0 |

✅ pass rate above threshold (85%)
