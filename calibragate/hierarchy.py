"""The decision hierarchy: the primary endpoint decides; secondaries are tested only behind it.

    1. Primary: the (calibrated) pass rate, non-inferior within `tolerance`. This alone sets the verdict.
    2. Secondaries, gatekept: tested only when the primary passes (a fixed-sequence gate, so the family-wise error
       of "primary + any secondary" stays ≤ α without splitting α). Among themselves they are corrected with
       Benjamini–Hochberg at q = α: a secondary flagged worse is a finding, not a merge block, unless its entry says
       `blocking = true`.
    3. Pareto: "no worse on every endpoint" is an intersection–union test: it holds when every endpoint's own
       non-inferiority test rejects at α. IUTs need no multiplicity correction (Berger 1982), which is why the
       claim can be made at full α even with many endpoints.
    4. Traffic: if cases carry a `weight` (their share of production traffic), the traffic-weighted change is
       reported next to the suite estimate. Report-only: weights tuned after the fact could steer a verdict.

gate.toml:

    secondary = [
      { metric = "cost", max_increase = 0.10 },          # relative: at most +10 % cost per run
      { metric = "latency_p95", max_increase = 0.25 },
      { metric = "tokens", max_increase = 0.15, blocking = true },
    ]
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np

_N = NormalDist()
METRICS: dict[str, str] = {
    "cost": "cost per run (USD)", "tokens": "tokens per run", "latency": "latency per run (ms)",
    "latency_p95": "latency per run (ms), tested on case means", "tool_calls": "tool calls per run",
    "llm_calls": "model calls per run", "errors": "runs ending in an error",
}


def _metric_fn(name: str, pricing: dict[str, dict[str, float]]) -> Callable[[Any], float]:
    from .evaluate import _cost

    return {
        "cost": lambda t: _cost(t, pricing),
        "tokens": lambda t: float(sum(t.tokens)),
        "latency": lambda t: float(t.latency_ms),
        "latency_p95": lambda t: float(t.latency_ms),
        "tool_calls": lambda t: float(len(t.tool_calls())),
        "llm_calls": lambda t: float(len(t.llm_calls())),
        "errors": lambda t: float(bool(t.error)),
    }[name]


def _case_means(traces: Sequence[Any], fn: Callable[[Any], float]) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    for t in traces:
        acc[t.case_id].append(fn(t))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def ni_test(base: np.ndarray, cand: np.ndarray, max_increase: float, absolute: bool = False) -> dict[str, Any]:
    """One-sided paired non-inferiority test for a lower-is-better metric.
    H0: mean(cand) − mean(base) ≥ δ, with δ = max_increase × mean(base) (relative) or max_increase (absolute)."""
    n = len(base)
    d = cand - base
    mb = float(base.mean()) if n else 0.0
    delta = max_increase if absolute else max_increase * abs(mb)
    if n < 2:
        return {"n": n, "p": 1.0, "change": float(d.mean()) if n else 0.0, "margin": delta, "rel_change": None}
    se = float(d.std(ddof=1) / math.sqrt(n))
    est = float(d.mean())
    if se <= 1e-15:
        p = 0.0 if est < delta else 1.0
    else:
        p = 1 - _N.cdf((delta - est) / se)
    return {"n": n, "p": float(p), "change": est, "se": se, "margin": delta,
            "rel_change": est / mb if mb else None, "worse_p": float(1 - _N.cdf(est / se)) if se > 1e-15 else
            (0.0 if est > 0 else 1.0)}


def benjamini_hochberg(p: Sequence[float], q: float) -> list[bool]:
    """Which hypotheses BH rejects at false discovery rate q."""
    m = len(p)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p[i])
    k_max = 0
    for rank, i in enumerate(order, 1):
        if p[i] <= q * rank / m:
            k_max = rank
    rejected = set(order[:k_max])
    return [i in rejected for i in range(m)]


def secondaries(base: Any, cand: Any, spec: list[dict[str, Any]], alpha: float, primary_verdict: str,
                pricing: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Test the secondary endpoints behind the primary, then the Pareto (all-endpoints) IUT."""
    out: dict[str, Any] = {"gate": "primary passed" if primary_verdict == "PASS" else
                           f"not tested: the primary endpoint is {primary_verdict} (fixed-sequence gatekeeping)",
                           "endpoints": [], "pareto_noninferior": None, "blocking": []}
    if not spec:
        out["gate"] = "no secondary endpoints configured"
        return out
    tests = []
    for entry in spec:
        name = str(entry.get("metric", ""))
        if name not in METRICS:
            raise ValueError(f"unknown secondary metric '{name}' (choose from {', '.join(METRICS)})")
        fn = _metric_fn(name, pricing)
        bm, cm = _case_means(base.traces, fn), _case_means(cand.traces, fn)
        common = sorted(set(bm) & set(cm))
        b, c = np.array([bm[k] for k in common]), np.array([cm[k] for k in common])
        t = ni_test(b, c, float(entry.get("max_increase", 0.1)), absolute=bool(entry.get("absolute", False)))
        tests.append({"metric": name, "what": METRICS[name], "blocking": bool(entry.get("blocking", False)),
                      "max_increase": entry.get("max_increase", 0.1), **t})
    worse = benjamini_hochberg([t.get("worse_p", 1.0) for t in tests], alpha)  # flagged worse (any increase)
    noninf = [t["p"] <= alpha for t in tests]  # each endpoint's own NI test at full α
    for t, w, ni in zip(tests, worse, noninf, strict=True):
        t["flagged_worse"] = bool(w) and primary_verdict == "PASS"
        t["noninferior"] = bool(ni)
        if primary_verdict == "PASS" and t["blocking"] and not ni:
            out["blocking"].append(f"{t['what']}: not shown to stay within +{100 * float(t['max_increase']):.0f}%")
    out["endpoints"] = tests
    out["pareto_noninferior"] = primary_verdict == "PASS" and all(noninf)
    return out


def traffic_estimate(case_deltas: dict[str, float], weights: dict[str, float], alpha: float) -> dict[str, Any] | None:
    """Traffic-weighted mean change (report-only), with a normal interval from the weighted variance."""
    common = [c for c in case_deltas if weights.get(c, 0) > 0]
    if len(common) < 2:
        return None
    w = np.array([weights[c] for c in common], dtype=float)
    w = w / w.sum()
    d = np.array([case_deltas[c] for c in common])
    est = float((w * d).sum())
    se = float(math.sqrt(((w ** 2) * (d - est) ** 2).sum() * len(common) / max(len(common) - 1, 1)))
    z = _N.inv_cdf(1 - alpha)
    return {"estimate": est, "lo": est - z * se, "hi": est + z * se, "cases": len(common),
            "note": "report-only: weights come from the cases' `weight` field and never change the verdict"}
