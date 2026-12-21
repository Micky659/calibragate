"""Swapping the AI grader: does the old calibration carry over? And is the grader drifting?

`cg x judge-swap` runs when evals/grader.lock changes. A grader swap is not a change to the grading rules (no code
owner approval needed), but every calibrated verdict rests on the grader's measured sensitivity and specificity, so
it must be shown they did not move:

1. **Anchor audit.** ~200 items, stratified by (version × old grader's verdict × human label where known), are
   graded by the new grader. The labelled anchors give the new grader's sensitivity / specificity directly.
2. **Equivalence (TOST).** Two one-sided tests at α each that |Δ sensitivity|, |Δ specificity| and |ΔJ| (Youden) are
   all below δ (default 0.05). Equivalence must be *shown*: "no significant difference" on 30 labels proves nothing.
3. **Classification of the swap**: *origin* (another provider or model family: anything may change), *geometry*
   (same model, different temperature / effort / prompt: the score distribution shifts), *resolution* (same model,
   more or fewer samples: noise changes, bias should not). It sets the prior expectation and the message, never the
   test.
4. **Outcome**: "calibration transfers ✓", or "recalibrate: N labels needed", N from the precision the TOST needs.

`DriftMonitor` is the experimental e-process behind JUDGE_DRIFT (exit 3): a test-martingale that bets against "the
grader disagrees with humans no more often than it did at calibration". Valid at every look, so it can watch every
labelled item as it arrives and alarm the moment evidence of drift reaches 1/α.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

_N = NormalDist()
ORIGIN_KEYS = ("provider", "model", "base_url")
GEOMETRY_KEYS = ("temperature", "effort", "rubric", "prompt")
RESOLUTION_KEYS = ("samples",)


def classify(changes: dict[str, tuple[Any, Any]]) -> str:
    keys = set(changes)
    if keys & set(ORIGIN_KEYS):
        return "origin"
    if keys & set(GEOMETRY_KEYS):
        return "geometry"
    if keys & set(RESOLUTION_KEYS):
        return "resolution"
    return "none"


def stratified_anchor_sample(items: Sequence[dict[str, Any]], size: int = 200, seed: int = 0) -> list[int]:
    """Indices of up to `size` items, allocated equally across strata (arm × old verdict × labelled), so that rare
    strata (e.g. the grader's failures on the candidate) are not crowded out by the common pass/pass items."""
    rng = np.random.default_rng(seed)
    strata: dict[tuple[Any, ...], list[int]] = {}
    for i, it in enumerate(items):
        strata.setdefault((it.get("arm"), bool(it.get("old")), it.get("human") is not None), []).append(i)
    keys = sorted(strata, key=str)
    chosen: list[int] = []
    left = size
    for j, k in enumerate(keys):  # equal allocation, unused share rolls over to the remaining strata
        share = left // (len(keys) - j)
        pool = strata[k]
        take = min(share, len(pool))
        chosen += [int(x) for x in rng.choice(pool, size=take, replace=False)]
        left -= take
    return sorted(chosen)


def _rate_ci_diff(k_a: int, n_a: int, k_b: int, n_b: int, alpha: float) -> tuple[float, float, float]:
    """Difference of two proportions (b − a), Agresti–Caffo adjusted, with a (1 − 2α) Wald interval."""
    pa, pb = (k_a + 1) / (n_a + 2), (k_b + 1) / (n_b + 2)
    d = pb - pa
    se = math.sqrt(pa * (1 - pa) / (n_a + 2) + pb * (1 - pb) / (n_b + 2))
    z = _N.inv_cdf(1 - alpha)
    return d, d - z * se, d + z * se


def _paired_diff(right_old: np.ndarray, right_new: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Paired difference in accuracy on the same items (new − old), from the discordant pairs (McNemar-style):
    d = (n_new_only − n_old_only)/m, Var(d) = (n10 + n01 − (n10 − n01)²/m)/m², with a +0.5 continuity guard."""
    m = len(right_old)
    if m == 0:
        return 0.0, -1.0, 1.0
    n10 = float(((right_new == 1) & (right_old == 0)).sum())
    n01 = float(((right_new == 0) & (right_old == 1)).sum())
    d = (n10 - n01) / m
    var = max(n10 + n01 + 0.5 - (n10 - n01) ** 2 / m, 0.5) / m ** 2
    z = _N.inv_cdf(1 - alpha)
    return d, d - z * math.sqrt(var), d + z * math.sqrt(var)


def tost(d: float, lo: float, hi: float, delta: float) -> bool:
    """Equivalence holds when the (1 − 2α) interval lies inside (−δ, δ)."""
    return lo > -delta and hi < delta


def labels_needed(q: float, delta: float, alpha: float, power: float = 0.8) -> int:
    """Labels per class so a TOST on a rate near q can show |Δ| < δ when the true difference is 0."""
    z = _N.inv_cdf(1 - alpha) + _N.inv_cdf(1 - (1 - power) / 2)
    return int(math.ceil(2 * q * (1 - q) * (z / delta) ** 2))


def anchor_audit(human: Sequence[int], old: Sequence[int], new: Sequence[int], changes: dict[str, tuple[Any, Any]],
                 delta: float = 0.05, alpha: float = 0.05) -> dict[str, Any]:
    """Compare the old and new grader on the labelled anchors (same items, same human labels)."""
    y, fo, fn = (np.asarray(x, dtype=int) for x in (human, old, new))
    m1, m0 = int((y == 1).sum()), int((y == 0).sum())

    def rates(f: np.ndarray) -> tuple[int, int]:
        return int(((y == 1) & (f == 1)).sum()), int(((y == 0) & (f == 0)).sum())

    tp_o, tn_o = rates(fo)
    tp_n, tn_n = rates(fn)
    # both graders judged the same anchors: compare them paired (independent-sample intervals would be ~2× wider)
    pos, neg = y == 1, y == 0
    sens = _paired_diff((fo[pos] == 1).astype(int), (fn[pos] == 1).astype(int), alpha)
    spec = _paired_diff((fo[neg] == 0).astype(int), (fn[neg] == 0).astype(int), alpha)
    # ΔJ = Δsens + Δspec; the two classes are independent samples, so variances add
    dj = sens[0] + spec[0]
    se_j = math.sqrt((sens[2] - sens[0]) ** 2 + (spec[2] - spec[0]) ** 2) if m0 and m1 else float("inf")
    j = (dj, dj - se_j, dj + se_j)
    ok = {"sensitivity": tost(*sens, delta), "specificity": tost(*spec, delta), "youden": tost(*j, delta)}
    transfers = all(ok.values()) and m0 > 0 and m1 > 0
    kind = classify(changes)
    q = max(tp_n / max(m1, 1), tn_n / max(m0, 1), 0.5)
    need = max(labels_needed(q, delta, alpha) - min(m0, m1), 0)
    plain = ("calibration transfers ✓: the new grader's sensitivity, specificity and Youden's J are within "
             f"±{100 * delta:.0f} pts of the old one's (TOST, {m1} + {m0} labelled anchors)") if transfers else (
        f"recalibrate: {need} more label(s) per class needed (the anchors could not show the new grader's accuracy "
        f"is within ±{100 * delta:.0f} pts of the old one's)")
    return {"kind": kind, "changes": {k: list(v) for k, v in changes.items()}, "delta": delta, "alpha": alpha,
            "anchors": {"positive": m1, "negative": m0}, "agreement_old_new": float(np.mean(fo == fn)) if len(y)
            else None,
            "sensitivity": {"old": tp_o / max(m1, 1), "new": tp_n / max(m1, 1), "diff": sens[0],
                            "ci": [sens[1], sens[2]], "equivalent": ok["sensitivity"]},
            "specificity": {"old": tn_o / max(m0, 1), "new": tn_n / max(m0, 1), "diff": spec[0],
                            "ci": [spec[1], spec[2]], "equivalent": ok["specificity"]},
            "youden": {"diff": dj, "ci": [j[1], j[2]], "equivalent": ok["youden"]},
            "transfers": transfers, "labels_needed": 0 if transfers else need, "plain": plain}


@dataclass
class DriftMonitor:
    """E-process for H0: P(grader ≠ human) ≤ p0 (the rate at calibration), on labels as they arrive.

    Wealth K_t = Π (1 + λ_t (x_t − p0)) with x_t = 1 when grader and human disagree and λ_t ∈ [0, 1/(1−p0)) chosen
    predictably (a running-mean plug-in, clipped). Under H0 each factor has expectation ≤ 1, so K is a non-negative
    supermartingale and P(sup K ≥ 1/α) ≤ α (Ville): JUDGE_DRIFT when K ≥ 1/α. Experimental."""

    p0: float
    alpha: float = 0.05
    wealth: float = 1.0
    n: int = 0
    disagreements: int = 0
    history: list[float] = field(default_factory=list)

    def update(self, human: int, grader: int) -> bool:
        x = float(human != grader)
        mean = (self.disagreements + 0.5) / (self.n + 1)
        lam = min(max((mean - self.p0) / max(mean * (1 - mean), 1e-6), 0.0), 0.5 / max(1 - self.p0, 1e-6))
        self.wealth *= 1 + lam * (x - self.p0)
        self.n += 1
        self.disagreements += int(x)
        self.history.append(self.wealth)
        return self.drifted

    @property
    def drifted(self) -> bool:
        return self.wealth >= 1 / self.alpha

    def as_dict(self) -> dict[str, Any]:
        return {"p0": self.p0, "alpha": self.alpha, "e_value": self.wealth, "labels": self.n,
                "disagreements": self.disagreements, "drifted": self.drifted,
                "plain": ("JUDGE_DRIFT: the grader now disagrees with humans more often than at calibration "
                          f"({self.disagreements}/{self.n} vs {100 * self.p0:.0f}%; e-value {self.wealth:.1f} ≥ "
                          f"{1 / self.alpha:.0f})") if self.drifted else
                         f"no drift detected (e-value {self.wealth:.2f} after {self.n} labels; alarm at "
                         f"{1 / self.alpha:.0f})"}
