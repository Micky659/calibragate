<!-- Variant B: the CalibraGate 0.4 comment. Scenario: nordbahn PR #1. -->
<!-- Pass rates and interval are from nordbahn PR #1; token, latency, file:line and cost figures are illustrative. -->
### 🟡 Not enough evidence: blocked until decided

For these 33 cases, this change could be **up to 8 out of 100 worse** (best estimate: 3 out of 100 worse). The rules
allow at most 5 out of 100, so the gate can't tell yet.

**Why:** the agent stopped calling `compute_compensation` (91% of runs → 0%) and now does the arithmetic itself
(`railclaim/resolver.py:88`).
**Next step:** run `/cg more` to add 60 repeats (≈ $0.40), or restore the tool.

| | main | this PR |
|---|---|---|
| pass rate (calibrated) | 99 / 100 | 96 / 100 |
| tokens | ⚪ no real change | |
| latency | ⚪ no real change | |

<details><summary>Can I trust this? Grader checked against 56 human labels</summary>

Estimate corrected for grader error (prediction-powered inference, 56 blind labels; κ 0.95, but the correction is
still applied). 90% interval −7.9 to +1.6 points, suite estimand, 33 cases × 3 repeats, rules from `main`
(`calibragate.yaml` sha256:…). Record `gvr_…` in the ledger.
</details>
