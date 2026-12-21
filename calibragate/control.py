"""The concurrent control arm: is the baseline still what the base branch does today?

A recorded baseline goes stale for reasons that are not in the PR: the provider serves a new snapshot of the same
model, a tool's data changes, a price or rate limit moves. When the baseline is older than `max_age_days` or the
served model changed, CalibraGate re-records a small random share (5-10 %) of the baseline's cases live with the
*base* agent and compares them, case by case, with the recording. If they differ beyond chance, the comparison
the PR is judged by is not apples to apples: the verdict is ENVIRONMENT_DRIFT (exit 7) and the baseline must be
refreshed (`--refresh` re-records it) before a PR can be judged against it.
"""

from __future__ import annotations

import math
import random
import time
from statistics import NormalDist
from typing import Any

from .model import RunSet

_N = NormalDist()


def baseline_age_days(run: RunSet, now: float | None = None) -> float | None:
    """Days since the run was recorded (its earliest span), or None if it carries no timestamps."""
    starts = [s.start_ns for t in run.traces for s in t.spans if s.start_ns > 0]
    if not starts:
        return None
    return max(0.0, ((now or time.time()) - min(starts) / 1e9) / 86400)


def reasons_to_check(base: RunSet, cand: RunSet | None = None, max_age_days: float = 14.0,
                     now: float | None = None) -> list[str]:
    from .evaluate import _serving_drift

    out = []
    age = baseline_age_days(base, now)
    if age is not None and age > max_age_days:
        out.append(f"the baseline is {age:.0f} days old (limit {max_age_days:.0f})")
    if cand is not None:
        out += [f"served model changed: {d}" for d in _serving_drift(base, cand)]
    return out


def sample_cases(case_ids: list[str], share: float = 0.075, seed: int = 0, minimum: int = 5) -> list[str]:
    """A seeded random share of the cases (at least `minimum`, at most all)."""
    ids = sorted(set(case_ids))
    k = min(len(ids), max(minimum, math.ceil(share * len(ids))))
    return sorted(random.Random(seed).sample(ids, k))


def compare(recorded: dict[str, float], live: dict[str, float], alpha: float = 0.05,
            tolerance: float = 0.0) -> dict[str, Any]:
    """Paired comparison of per-case pass rates, live minus recorded, on the control cases. Drift when the
    two-sided (1 − alpha) interval excludes ±tolerance."""
    cases = sorted(set(recorded) & set(live))
    d = [live[c] - recorded[c] for c in cases]
    n = len(d)
    if n < 2:
        return {"cases": n, "drift": False, "plain": "too few control cases to compare"}
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    z = _N.inv_cdf(1 - alpha / 2)
    lo, hi = mean - z * se, mean + z * se
    if se == 0:
        lo = hi = mean
    drift = lo > tolerance or hi < -tolerance
    plain = (f"live re-runs of {n} baseline cases differ from the recording by {100 * mean:+.1f} pts "
             f"({100 * (1 - alpha):.0f}% CI {100 * lo:+.1f} to {100 * hi:+.1f}): "
             + ("the environment changed under the baseline; refresh it before judging PRs against it" if drift
                else "no sign that the environment changed"))
    return {"cases": n, "difference": mean, "ci": [lo, hi], "alpha": alpha, "drift": drift, "plain": plain}
