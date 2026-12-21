"""Decide-until: look again with more evidence until the change is decided, without inflating the error rate.

Two designs, both valid under optional stopping:

* **Group-sequential** (a planned maximum: `--max-looks K`). Lan–DeMets O'Brien–Fleming spending: look k may use
  α(t_k) − α(t_{k−1}) with α(t) = 2 − 2Φ(z_{1−α/2} / √t), t the share of the planned evidence. Early looks get a
  tiny α (they stop only on overwhelming evidence), so the last look keeps almost the whole α and the design costs
  little power against a fixed-n test, while stopping early whenever the answer is clear. The per-look levels add up
  to α, so P(any false PASS) ≤ α by the union bound, whatever the correlation between looks.

* **Confidence sequence** (no maximum: an agent that keeps asking). A betting (hedged-capital) confidence sequence for
  the mean per-case difference (Waudby-Smith & Ramdas 2024): the interval is valid at every look simultaneously, so
  an unbounded loop of "add evidence, look again" cannot manufacture a PASS.

`simulate()` checks both claims by Monte Carlo (false merge at the boundary ≤ α at K = 5 looks; evidence saved
against the fixed-n design with the same maximum), and the conformance suite reports the numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

_N = NormalDist()


# ------------------------------------------------------------------------------------------------------------
# Spending
# ------------------------------------------------------------------------------------------------------------
def obf_spent(t: float, alpha: float) -> float:
    """Cumulative one-sided α spent by information fraction t under Lan–DeMets O'Brien–Fleming."""
    if t <= 0:
        return 0.0
    t = min(t, 1.0)
    return float(2.0 - 2.0 * _N.cdf(_N.inv_cdf(1 - alpha / 2) / math.sqrt(t)))


def pocock_spent(t: float, alpha: float) -> float:
    """Lan–DeMets Pocock-type spending, α·ln(1 + (e − 1)t): spends early, for comparison only."""
    return float(alpha * math.log(1 + (math.e - 1) * min(max(t, 0.0), 1.0)))


def look_alphas(fractions: list[float], alpha: float, kind: str = "obf") -> list[float]:
    """Per-look α for looks at the given information fractions (increasing, last ≤ 1). Sums to ≤ α."""
    spend = obf_spent if kind == "obf" else pocock_spent
    out, prev = [], 0.0
    for t in fractions:
        cur = spend(t, alpha)
        out.append(max(cur - prev, 1e-12))
        prev = cur
    return out


_BOUNDARY_CACHE: dict[tuple[Any, ...], list[float]] = {}


def boundaries(fractions: list[float], alpha: float, kind: str = "obf", paths: int = 400_000,
               seed: int = 20260) -> list[float]:
    """Exact (correlation-aware) one-sided critical values c_k for looks at information fractions t_k: under the
    null, the z-statistics at the looks are Brownian motion W(t_k)/√t_k, and c_k is set so that the probability of
    first crossing at look k equals the α spent between t_{k−1} and t_k. Computed by Monte Carlo on `paths`
    Brownian paths (MC error on the total α ≈ ±0.0003 at α = 0.025), deterministic and cached. Unlike the union
    bound (`look_alphas`), the last look keeps nearly the whole α, so little power is lost against fixed-n."""
    key = (tuple(round(t, 6) for t in fractions), round(alpha, 8), kind, paths, seed)
    if key in _BOUNDARY_CACHE:
        return _BOUNDARY_CACHE[key]
    rng = np.random.default_rng(seed)
    t = np.asarray(fractions, dtype=float)
    inc = np.diff(np.concatenate([[0.0], t]))
    w = np.cumsum(rng.standard_normal((paths, len(t))) * np.sqrt(inc), axis=1)
    z = w / np.sqrt(t)
    alive = np.ones(paths, dtype=bool)
    spent_per = look_alphas(list(t), alpha, kind)
    out = []
    for k in range(len(t)):
        target = spent_per[k] * paths  # number of paths that should first cross here
        zk = z[alive, k]
        if target < 1 or len(zk) == 0:
            c = float("inf")
        else:
            c = float(np.quantile(zk, 1 - min(target / len(zk), 1.0)))
        out.append(c)
        alive &= ~(z[:, k] > c)
    _BOUNDARY_CACHE[key] = out
    return out


# ------------------------------------------------------------------------------------------------------------
# Betting confidence sequence for a mean in [lo, hi]
# ------------------------------------------------------------------------------------------------------------
@dataclass
class BettingCS:
    """Hedged-capital confidence sequence (Waudby-Smith & Ramdas 2024, Thm 3 with predictable plug-in bets)."""

    alpha: float = 0.05
    lo: float = -1.0
    hi: float = 1.0
    grid: int = 801
    c: float = 0.5
    t: int = 0
    _m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _kp: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _km: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _mean: float = 0.5
    _var: float = 0.25

    def __post_init__(self) -> None:
        self._m = np.linspace(0.0, 1.0, self.grid)
        self._kp = np.ones(self.grid)
        self._km = np.ones(self.grid)

    def update(self, values: Any) -> tuple[float, float]:
        for v in np.atleast_1d(np.asarray(values, dtype=float)):
            x = (min(max(float(v), self.lo), self.hi) - self.lo) / (self.hi - self.lo)
            self.t += 1
            lam = min(math.sqrt(2 * math.log(2 / self.alpha) / (self._var * self.t * math.log(self.t + 1) + 1e-12)),
                      self.c)
            lp = np.minimum(lam, self.c / np.maximum(self._m, 1e-9))  # keep wealth positive
            lm = np.minimum(lam, self.c / np.maximum(1 - self._m, 1e-9))
            self._kp *= 1 + lp * (x - self._m)
            self._km *= 1 - lm * (x - self._m)
            # predictable plug-ins for the next bet
            self._mean = (self._mean * (self.t) + x) / (self.t + 1)
            self._var = (self._var * (self.t) + (x - self._mean) ** 2) / (self.t + 1)
        return self.interval()

    def interval(self) -> tuple[float, float]:
        wealth = np.maximum(0.5 * self._kp, 0.5 * self._km)
        keep = self._m[wealth < 1 / self.alpha]
        if len(keep) == 0:  # numerically everything rejected: collapse to the running mean
            mid = self.lo + self._mean * (self.hi - self.lo)
            return mid, mid
        return self.lo + float(keep.min()) * (self.hi - self.lo), self.lo + float(keep.max()) * (self.hi - self.lo)


# ------------------------------------------------------------------------------------------------------------
# The decide-until loop (used by `cg check --until decided`)
# ------------------------------------------------------------------------------------------------------------
@dataclass
class LookPlan:
    max_looks: int
    alpha: float
    kind: str = "obf"

    def fractions(self) -> list[float]:
        return [(i + 1) / self.max_looks for i in range(self.max_looks)]

    def alpha_at(self, k: int) -> float:
        """Union-bound level for look k (valid without knowing the correlation between looks)."""
        return look_alphas(self.fractions(), self.alpha, self.kind)[min(k, self.max_looks) - 1]

    def z_at(self, k: int) -> float:
        """Exact group-sequential critical value for look k (equally spaced information)."""
        return boundaries(self.fractions(), self.alpha, self.kind)[min(k, self.max_looks) - 1]


def _t_crit(z: float, df: float) -> float:
    """The t critical value with the same one-sided tail probability as the normal value z."""
    if not math.isfinite(z):
        return z
    from .engine import z_one_sided

    return z_one_sided(1 - _N.cdf(z), df)


def decide_interval(lo: float, hi: float, margin: float) -> str:
    """The engine's rule (engine.decide): PASS if lo ≥ −margin; REGRESSION if hi < 0; else INCONCLUSIVE."""
    if lo >= -margin:
        return "PASS"
    if hi < 0:
        return "REGRESSION"
    return "INCONCLUSIVE"


def _sim_case_rates(n: int, base_rate: float, rng: np.random.Generator) -> np.ndarray:
    a = 4.0
    return rng.beta(a * base_rate / (1 - base_rate) if base_rate < 1 else 50, a, size=n) if base_rate < 0.999 \
        else np.full(n, 0.999)


def simulate(n_cases: int = 60, base_rate: float = 0.85, true_delta: float = -0.05, margin: float = 0.05,
             max_looks: int = 5, alpha: float = 0.025, sims: int = 2000, design: str = "obf",
             seed: int = 0, exact: bool = True) -> dict[str, Any]:
    """Monte Carlo of the decide-until loop. Each look adds one run per case for both versions (paired); the
    estimate is the mean per-case difference with a t interval at the look's α (group-sequential) or the betting
    CS (design="cs"). Returns false-PASS / decided rates and the mean number of looks used, next to the fixed-n
    design that always runs all `max_looks` rounds and tests once at α."""
    rng = np.random.default_rng(seed)
    from .engine import _shift_to_mean

    p_b = np.clip(_sim_case_rates(n_cases, base_rate, rng), 0.01, 0.99)
    p_c = _shift_to_mean(p_b, true_delta)
    plan = LookPlan(max_looks, alpha, "obf" if design != "pocock" else "pocock")
    harm = LookPlan(max_looks, alpha, "pocock") if design == "asym" else None
    out = {"PASS": 0, "REGRESSION": 0, "INCONCLUSIVE": 0}
    fixed = {"PASS": 0, "REGRESSION": 0, "INCONCLUSIVE": 0}
    looks_used = 0
    for _ in range(sims):
        yb = (rng.random((max_looks, n_cases)) < p_b).astype(float)
        yc = (rng.random((max_looks, n_cases)) < p_c).astype(float)
        verdict, used = "INCONCLUSIVE", max_looks
        cs = BettingCS(alpha=2 * alpha) if design == "cs" else None
        for k in range(1, max_looks + 1):
            d = yc[:k].mean(axis=0) - yb[:k].mean(axis=0)
            if cs is not None:
                cs.update(yc[k - 1] - yb[k - 1])
                lo, hi = cs.interval()
            else:
                se = float(np.sqrt(((yc[:k] - yb[:k]).var(axis=0, ddof=1) / k).sum()) / n_cases) if k > 1 else \
                    float(d.std(ddof=1) / math.sqrt(n_cases))
                # PASS side: O'Brien–Fleming (a false PASS merges a regression). REGRESSION side under "asym":
                # Pocock spending, so clear harm stops early; a false block only costs a re-run.
                if exact:  # t-adjusted exact boundaries: same tail probability, n − 1 degrees of freedom
                    z_lo = _t_crit(plan.z_at(k), n_cases - 1)
                    z_hi = _t_crit(harm.z_at(k) if harm else plan.z_at(k), n_cases - 1)
                else:
                    z_lo = _N.inv_cdf(1 - plan.alpha_at(k))
                    z_hi = _N.inv_cdf(1 - (harm.alpha_at(k) if harm else plan.alpha_at(k)))
                lo, hi = float(d.mean()) - z_lo * se, float(d.mean()) + z_hi * se
            v = decide_interval(lo, hi, margin)
            if v != "INCONCLUSIVE":
                verdict, used = v, k
                break
        out[verdict] += 1
        looks_used += used
        # fixed-n comparator: all rounds, one test at α
        d = yc.mean(axis=0) - yb.mean(axis=0)
        se = float(np.sqrt(((yc - yb).var(axis=0, ddof=1) / max_looks).sum()) / n_cases)
        z = _t_crit(_N.inv_cdf(1 - alpha), n_cases - 1)
        fixed[decide_interval(float(d.mean()) - z * se, float(d.mean()) + z * se, margin)] += 1
    mean_looks = looks_used / sims
    return {"design": design, "true_delta": true_delta, "margin": margin, "max_looks": max_looks, "alpha": alpha,
            "sims": sims, "pass": out["PASS"] / sims, "regression": out["REGRESSION"] / sims,
            "inconclusive": out["INCONCLUSIVE"] / sims, "mean_looks": mean_looks,
            "evidence_saved": 1 - mean_looks / max_looks,
            "fixed_pass": fixed["PASS"] / sims, "fixed_regression": fixed["REGRESSION"] / sims,
            "fixed_inconclusive": fixed["INCONCLUSIVE"] / sims}
