"""Sealed holdout: a split of the cases whose results are never shown, only a decision.

Why: a coding agent (or a person) that iterates against the gate learns the cases. After twenty tries, the change
that finally passes is partly selected for luck on *these* cases. The lockfile stops anyone from changing the rules;
it cannot stop selection. A sealed split can: the agent never sees how the sealed cases went, only

    {"decision": "PROMOTE" | "HOLD", "queries_left": k}

Design (opt-in, `[holdout] sealed = 0.3` in gate.toml, and only with at least 150 cases so both splits keep power):

* membership by hash, `sha256(salt ‖ case_id) < share`: stable, no list to leak, and a new case lands in a split
  without anyone choosing;
* an error budget, not a reusable-holdout mechanism: every query to the sealed split spends α/Q (Bonferroni over a
  budget of Q queries), so the family-wise false-promotion rate over the whole budget stays ≤ α however adaptively
  the queries are chosen. Thresholdout-style noise is not used: with a few hundred binary cases its noise is either
  too small to protect or too large to decide (it is not a default);
* the decision only: no estimate, no interval, no per-case result ever leaves the sealed split.

`benchmark()` simulates an agent iterating on a change 20 times against both designs and reports false merges and
inconclusive sessions; the conformance suite records the numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

_N = NormalDist()
MIN_CASES = 150


def is_sealed(case_id: str, salt: str, share: float = 0.3) -> bool:
    h = hashlib.sha256(f"{salt}\x00{case_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < share


def split(case_ids: Iterable[str], salt: str, share: float = 0.3) -> tuple[list[str], list[str]]:
    ids = sorted(set(case_ids))
    sealed = [c for c in ids if is_sealed(c, salt, share)]
    return [c for c in ids if c not in set(sealed)], sealed


@dataclass
class Budget:
    """The sealed split's query budget, persisted (one line per query: evidence key and decision only)."""

    path: Path
    queries: int = 20
    alpha: float = 0.025

    def used(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def left(self) -> int:
        return max(self.queries - len({u["evidence"] for u in self.used()}), 0)

    def per_query_alpha(self) -> float:
        return self.alpha / self.queries

    def record(self, evidence: str, decision: str) -> None:
        if any(u["evidence"] == evidence for u in self.used()):
            return  # the same evidence asked twice is one query, with the same answer
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"evidence": evidence, "decision": decision}) + "\n")


def query(base_case_means: dict[str, float], cand_case_means: dict[str, float], sealed: list[str], margin: float,
          budget: Budget, evidence: str) -> dict[str, Any]:
    """Decision-only answer from the sealed split. Never returns an estimate."""
    prior = next((u for u in budget.used() if u["evidence"] == evidence), None)
    if prior:
        return {"decision": prior["decision"], "queries_left": budget.left(), "repeat": True}
    if budget.left() <= 0:
        return {"decision": "HOLD", "queries_left": 0, "exhausted": True}
    ids = [c for c in sealed if c in base_case_means and c in cand_case_means]
    if len(ids) < 2:
        return {"decision": "HOLD", "queries_left": budget.left(), "reason": "too few sealed cases ran"}
    d = np.array([cand_case_means[c] - base_case_means[c] for c in ids])
    a = budget.per_query_alpha()
    from .engine import z_one_sided

    z = z_one_sided(a, len(ids) - 1)
    lo = float(d.mean()) - z * float(d.std(ddof=1)) / math.sqrt(len(ids))
    decision = "PROMOTE" if lo > -margin else "HOLD"
    budget.record(evidence, decision)
    return {"decision": decision, "queries_left": budget.left()}


# ------------------------------------------------------------------------------------------------------------
# Benchmark: an agent iterating 20 times, lockfile-only vs sealed
# ------------------------------------------------------------------------------------------------------------
def _session(rng: np.random.Generator, p_base: np.ndarray, design: str, iterations: int, margin: float,
             alpha: float, mean_delta: float, sd_delta: float, case_sd: float, share: float,
             queries: int) -> tuple[bool, bool]:
    """One agent session. Returns (merged, false_merge). Each iteration proposes a change with a population effect
    Δ_j ~ N(mean, sd) and case-specific effects u_ij ~ N(0, case_sd) that do not generalise. The agent merges the
    first change the gate accepts. A false merge: the merged change's population effect is worse than −margin."""
    n = len(p_base)
    logit = np.log(p_base / (1 - p_base))
    sealed_mask = rng.random(n) < share
    dev = ~sealed_mask
    used = 0
    # population effect of a logit shift s with case-specific noise: pop(s) = E_u mean σ(logit + s + u) − mean p_base
    grid = np.linspace(-6, 6, 241)
    u_draws = rng.normal(0, case_sd, (64, 1))
    pop = np.array([float((1 / (1 + np.exp(-(logit + s_ + u_draws)))).mean()) for s_ in grid]) - float(p_base.mean())
    for _ in range(iterations):
        delta = rng.normal(mean_delta, sd_delta)
        s_j = float(np.interp(delta, pop, grid))  # the shift whose *population* effect is delta
        p_c = 1 / (1 + np.exp(-(logit + s_j + rng.normal(0, case_sd, n))))
        yb = (rng.random((3, n)) < p_base).mean(axis=0)
        yc = (rng.random((3, n)) < p_c).mean(axis=0)
        d = yc - yb

        def lower(mask: np.ndarray, a: float, d: np.ndarray = d) -> float:
            x = d[mask]
            return float(x.mean()) - _N.inv_cdf(1 - a) * float(x.std(ddof=1)) / math.sqrt(len(x))

        if design == "lockfile":
            ok = lower(np.ones(n, dtype=bool), alpha) > -margin
        else:
            if lower(dev, alpha) <= -margin:  # screened out on the dev split: no sealed query spent
                continue
            if used >= queries:
                return False, False
            used += 1
            ok = lower(sealed_mask, alpha / queries) > -margin
        if ok:
            return True, delta < -margin
    return False, False


def benchmark(n_cases: int = 200, iterations: int = 20, sessions: int = 2000, margin: float = 0.05,
              alpha: float = 0.025, mean_delta: float = -0.06, sd_delta: float = 0.03, case_sd: float = 0.6,
              share: float = 0.3, queries: int = 20, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    p_base = np.clip(rng.beta(6, 1.2, n_cases), 0.05, 0.98)
    out: dict[str, Any] = {"n_cases": n_cases, "iterations": iterations, "sessions": sessions, "margin": margin,
                           "alpha": alpha, "mean_delta": mean_delta, "sd_delta": sd_delta, "share": share,
                           "queries": queries}
    for design in ("lockfile", "sealed"):
        merged = false = 0
        for _ in range(sessions):
            m, f = _session(rng, p_base, design, iterations, margin, alpha, mean_delta, sd_delta, case_sd, share,
                            queries)
            merged += m
            false += f
        out[design] = {"false_merge": false / sessions, "inconclusive": 1 - merged / sessions,
                       "merged": merged / sessions}
    lf, se = out["lockfile"], out["sealed"]
    out["false_merge_drop_pts"] = 100 * (lf["false_merge"] - se["false_merge"])
    out["inconclusive_ratio"] = se["inconclusive"] / lf["inconclusive"] if lf["inconclusive"] > 0 else float("inf")
    return out
