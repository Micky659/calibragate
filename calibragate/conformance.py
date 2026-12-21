"""Conformance suite: Monte Carlo checks that the statistics do what the documentation claims.

`cg x conformance [--quick] [--md docs/conformance.md] [--json …]` runs every check below and prints a table of
kill criteria: each is a measured number next to the threshold it must meet. A criterion that is missed is reported
as missed: the feature it guards stays experimental or off by default.

    coverage       the (1 − 2α) interval covers the true change at the null and at the margin, per design
    lambda         joint cross-fitted λ vs per-arm λ: interval width and coverage
    sampling       robust Neyman (blend + π_min) vs Neyman vs uniform when the assumed grader error rates are wrong
    estimand       suite vs population estimand: how often each is INCONCLUSIVE on a harmless change
    sequential     decide-until (K = 5): false PASS at the margin ≤ α; evidence saved against fixed-n
    holdout        sealed split vs lockfile-only over 20 agent iterations: false merges and inconclusive sessions
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from . import engine as E
from .stats import ArmData, inclusion_probabilities


def _mcse(p: float, sims: int) -> float:
    return math.sqrt(max(p * (1 - p), 1e-6) / max(sims, 1))


def _design(n: int, rate: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.beta(rate / (1 - rate) * 3, 3, n), 0.02, 0.995)


def coverage(sims: int, alpha: float = 0.025) -> list[dict[str, Any]]:
    rows = []
    for n in (20, 60, 150):
        for rate in (0.8, 0.95):
            p = _design(n, rate, n)
            for method, pi, sens in (("raw", None, (1.0, 1.0)), ("ppi", 0.3, (0.92, 0.92))):
                pis = None if pi is None else np.full(n * 3, pi)
                for where, d in (("null", 0.0), ("margin", -0.05)):
                    r = E.simulate_verdicts(p, 3, 3, d, sens, (0.9, 0.9), pis, pis, 0.05, alpha, "suite", method,
                                            sims=sims, seed=n + int(100 * rate))
                    target = 1 - 2 * alpha
                    rows.append({"n": n, "rate": rate, "method": method, "at": where, "coverage": r["coverage"],
                                 "target": target, "miss": r["coverage"] < target - 3 * _mcse(target, sims)})
    return rows


def _width_cov(n: int, rate: float, sims: int, mode: str, alpha: float, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    p = _design(n, rate, seed)
    k = 3
    case = np.repeat(np.arange(n), k)
    widths, cov = [], 0
    for s in range(sims):
        arms = []
        for pp in (p, p):
            y = (rng.random(n * k) < pp[case]).astype(float)
            f = np.where(y > 0, rng.random(n * k) < 0.9, rng.random(n * k) > 0.85).astype(float)
            pi = np.full(n * k, 0.3)
            xi = (rng.random(n * k) < pi).astype(float)
            arms.append(ArmData(case, f, xi, pi, y))
        res = E.estimate(arms[0], arms[1], n, alpha, "suite", "ppi", mode, seed=s)
        widths.append(res.delta.hi - res.delta.lo)
        cov += res.delta.lo <= 0 <= res.delta.hi
    return float(np.mean(widths)), cov / sims


def lambda_benchmark(sims: int, alpha: float = 0.025) -> list[dict[str, Any]]:
    rows = []
    for n in (40, 120):
        w_a, c_a = _width_cov(n, 0.85, sims, "per_arm", alpha, 5)
        w_j, c_j = _width_cov(n, 0.85, sims, "joint", alpha, 5)
        rows.append({"n": n, "per_arm_width": w_a, "joint_width": w_j, "per_arm_coverage": c_a,
                     "joint_coverage": c_j, "width_change": w_j / w_a - 1})
    return rows


def sampling_benchmark(sims: int) -> list[dict[str, Any]]:
    """Variance of the labels-only (Hájek) estimate of a pass rate under three designs, when the design assumed
    the grader is almost never wrong on its passes (1 %) but it is wrong on 30 % of them. Neyman allocation then
    starves exactly the stratum that holds the variance; the robust blend bounds the damage."""
    rng = np.random.default_rng(9)
    n, budget = 400, 60
    f = (rng.random(n) < 0.85).astype(float)  # the grader's verdicts
    y = np.where(f > 0, rng.random(n) > 0.30, rng.random(n) < 0.10).astype(float)  # the truth: 30 % false passes
    designs = {
        "uniform": np.full(n, budget / n),
        "neyman": inclusion_probabilities(f, budget, 0.01, 0.45, blend=0.0, pi_min=0.0),
        "robust": inclusion_probabilities(f, budget, 0.01, 0.45),
    }
    out: list[dict[str, Any]] = []
    for name, pi in designs.items():
        ests = []
        for _ in range(sims):
            xi = rng.random(n) < pi
            w = 1 / pi[xi]
            ests.append(float((w * y[xi]).sum() / w.sum()) if xi.any() else 0.0)
        out.append({"design": name, "sd": float(np.std(ests)), "max_weight": float(1 / pi.min())})
    base = float(next(r["sd"] for r in out if r["design"] == "uniform"))
    for r in out:
        r["sd_vs_uniform"] = float(r["sd"]) / base
    return out


def estimand_benchmark(sims: int, alpha: float = 0.025, n: int = 60, k: int = 3,
                       heterogeneity: float = 0.15) -> dict[str, Any]:
    """INCONCLUSIVE rate of each estimand on a harmless change: the change helps some cases and hurts others
    (per-case effects with sd `heterogeneity`, mean 0). The suite estimand asks about these cases, so the case-to-case
    spread of the effect is not uncertainty; the population estimand asks about new cases, so it is."""
    rng = np.random.default_rng(4)
    p_b = _design(n, 0.85, 3)
    case = np.repeat(np.arange(n), k)
    res: dict[str, Any] = {"suite": 0, "population": 0}
    for s_ in range(sims):
        e = rng.normal(0, heterogeneity, n)
        e -= e.mean()
        p_c = np.clip(p_b + e, 0.01, 0.99)
        arms = []
        for p in (p_b, p_c):
            y = (rng.random(n * k) < p[case]).astype(float)
            arms.append(ArmData(case, y, np.zeros(n * k), np.ones(n * k), y))
        for est in ("suite", "population"):
            r = E.estimate(arms[0], arms[1], n, alpha, est, "raw", seed=s_)
            res[est] += E.decide(r.delta.lo, r.delta.hi, r.delta.estimate, 0.05, est).verdict == "INCONCLUSIVE"
    res["suite"] /= sims
    res["population"] /= sims
    res["drop_pts"] = 100 * (res["population"] - res["suite"])
    res["heterogeneity"] = heterogeneity
    return res


def sequential_benchmark(sims: int, alpha: float = 0.025) -> dict[str, Any]:
    from .sequential import simulate

    mix = {0.0: 0.5, 0.03: 0.25, -0.2: 0.25}  # a mix of PRs: half harmless, a quarter better, a quarter broken
    out: dict[str, Any] = {}
    for design in ("asym", "obf", "pocock", "cs"):
        at_margin = simulate(true_delta=-0.05, sims=sims, design=design, alpha=alpha, seed=7)
        mixes = {d: simulate(true_delta=d, sims=max(sims // 2, 200), design=design, alpha=alpha, seed=8)
                 for d in mix}
        out[design] = {"false_pass_at_margin": at_margin["pass"], "fixed_false_pass": at_margin["fixed_pass"],
                       "evidence_saved_mix": sum(w * mixes[d]["evidence_saved"] for d, w in mix.items()),
                       "power_at_null": mixes[0.0]["pass"], "fixed_power_at_null": mixes[0.0]["fixed_pass"],
                       "mcse": _mcse(alpha, sims)}
    return out


def holdout_benchmark(sessions: int) -> dict[str, Any]:
    from .holdout import benchmark

    return benchmark(n_cases=200, iterations=20, sessions=sessions, mean_delta=-0.05, queries=10, seed=3)


def run(quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    s = 200 if quick else 1500
    doc: dict[str, Any] = {"quick": quick, "alpha": 0.025}
    doc["coverage"] = coverage(s)
    doc["lambda"] = lambda_benchmark(max(s // 3, 100))
    doc["sampling"] = sampling_benchmark(s)
    doc["estimand"] = estimand_benchmark(max(s // 3, 150), n=150, k=5, heterogeneity=0.25)
    doc["estimand_small"] = estimand_benchmark(max(s // 3, 150), n=60, k=3, heterogeneity=0.15)
    doc["sequential"] = sequential_benchmark(s)
    doc["holdout"] = holdout_benchmark(200 if quick else 800)
    doc["seconds"] = time.time() - t0
    doc["criteria"] = criteria(doc)
    return doc


def criteria(doc: dict[str, Any]) -> list[dict[str, Any]]:
    a = doc["alpha"]
    seq = doc["sequential"]["asym"]
    lam = doc["lambda"]
    worst_cov = min(r["coverage"] for r in doc["coverage"])
    misses = [r for r in doc["coverage"] if r["miss"]]
    robust = next(r for r in doc["sampling"] if r["design"] == "robust")
    ney = next(r for r in doc["sampling"] if r["design"] == "neyman")
    ho = doc["holdout"]
    rows = [
        {"criterion": "Wald/t interval coverage (all designs, null and margin)",
         "measured": f"min {100 * worst_cov:.1f}% · {len(misses)} significant miss(es)",
         "threshold": f"≥ {100 * (1 - 2 * a):.0f}% − 3 MCSE", "met": not misses,
         "consequence": "t interval stays the default; betting interval only where a receipt shows a miss"},
        {"criterion": "joint cross-fitted λ vs per-arm λ (interval width)",
         "measured": ", ".join(f"n={r['n']}: {100 * r['width_change']:+.1f}%" for r in lam),
         "threshold": "narrower at equal coverage", "met": all(r["width_change"] < 0 and
                                                               r["joint_coverage"] >= 1 - 2 * a - 0.03 for r in lam),
         "consequence": "joint becomes the default λ" if all(r["width_change"] < 0 for r in lam) else
         "per-arm stays the default λ; joint is opt-in (`lambda = \"joint\"`)"},
        {"criterion": "robust sampling vs Neyman under misspecified grader errors (sd)",
         "measured": f"robust {robust['sd_vs_uniform']:.2f}× uniform, Neyman {ney['sd_vs_uniform']:.2f}×; "
                     f"max weight {robust['max_weight']:.0f} vs {ney['max_weight']:.0f}",
         "threshold": "robust ≤ 1.05× Neyman (MC noise) and ≤ 1.25× uniform",
         "met": robust["sd"] <= 1.05 * ney["sd"] and robust["sd_vs_uniform"] <= 1.25,
         "consequence": "robust blend (π_min 0.2, 20 % uniform) is the default sampler"
         if robust["sd"] <= 1.05 * ney["sd"] and robust["sd_vs_uniform"] <= 1.25 else
         "robust blend stays the default for its weight cap, but it is not shown to beat Neyman here"},
        {"criterion": "suite vs population estimand: INCONCLUSIVE on a harmless change",
         "measured": f"150 cases × 5 runs, effect sd 0.25: suite {100 * doc['estimand']['suite']:.0f}% vs population "
                     f"{100 * doc['estimand']['population']:.0f}% (−{doc['estimand']['drop_pts']:.0f} pts); at 60 × 3 "
                     f"they coincide ({100 * doc['estimand_small']['suite']:.0f}% vs "
                     f"{100 * doc['estimand_small']['population']:.0f}%): run-to-run noise dominates",
         "threshold": "suite lower", "met": doc["estimand"]["suite"] < doc["estimand"]["population"],
         "consequence": "suite stays the PR default; population for releases and model switches"},
        {"criterion": "decide-until false PASS at the margin, K = 5",
         "measured": f"{100 * seq['false_pass_at_margin']:.2f}% (fixed-n {100 * seq['fixed_false_pass']:.2f}%)",
         "threshold": f"≤ {100 * a:.1f}% + 2 MCSE",
         "met": seq["false_pass_at_margin"] <= a + 2 * seq["mcse"],
         "consequence": "group-sequential looks are valid"},
        {"criterion": "decide-until evidence saved vs fixed-n (PR mix)",
         "measured": f"{100 * seq['evidence_saved_mix']:.0f}% (power at null {100 * seq['power_at_null']:.0f}% vs "
                     f"{100 * seq['fixed_power_at_null']:.0f}% fixed)",
         "threshold": "≥ 25 %", "met": seq["evidence_saved_mix"] >= 0.25,
         "consequence": "`--until decided` recommended" if seq["evidence_saved_mix"] >= 0.25 else
         "`--until decided` ships, but the saving on a realistic PR mix is below the 25 % bar: documented, "
         "not the default"},
        {"criterion": "sealed holdout vs lockfile-only, 20 agent iterations",
         "measured": f"false merges {100 * ho['lockfile']['false_merge']:.1f}% → {100 * ho['sealed']['false_merge']:.1f}% "
                     f"({ho['false_merge_drop_pts']:.1f} pts); inconclusive ×{ho['inconclusive_ratio']:.1f}",
         "threshold": "≥ 5 pts drop at ≤ 1.5× inconclusive",
         "met": ho["false_merge_drop_pts"] >= 5 and ho["inconclusive_ratio"] <= 1.5,
         "consequence": "sealed mode stays opt-in and experimental" if not (
             ho["false_merge_drop_pts"] >= 5 and ho["inconclusive_ratio"] <= 1.5) else "sealed mode recommended"},
    ]
    return rows


def render_markdown(doc: dict[str, Any]) -> str:
    lines = ["# Conformance: measured kill criteria", "",
             f"Generated by `cg x conformance{' --quick' if doc['quick'] else ''}` "
             f"({doc['seconds']:.0f} s, α = {doc['alpha']}). Every number is a Monte Carlo estimate; a missed "
             "criterion keeps its feature off by default.", "",
             "| criterion | measured | threshold | met | consequence |", "|---|---|---|---|---|"]
    for r in doc["criteria"]:
        lines.append(f"| {r['criterion']} | {r['measured']} | {r['threshold']} | {'✅' if r['met'] else '❌'} | "
                     f"{r['consequence']} |")
    lines += ["", "## Interval coverage by design", "", "| cases | pass rate | method | at | coverage |",
              "|---:|---:|---|---|---:|"]
    for r in doc["coverage"]:
        lines.append(f"| {r['n']} | {r['rate']:.2f} | {r['method']} | {r['at']} | {100 * r['coverage']:.1f}%"
                     f"{' ⚠️' if r['miss'] else ''} |")
    lines += ["", "## Decide-until designs (K = 5)", "",
              "| design | false PASS at margin | evidence saved (mix) | power at null | fixed-n power |",
              "|---|---:|---:|---:|---:|"]
    for name, r in doc["sequential"].items():
        lines.append(f"| {name} | {100 * r['false_pass_at_margin']:.2f}% | {100 * r['evidence_saved_mix']:.0f}% | "
                     f"{100 * r['power_at_null']:.0f}% | {100 * r['fixed_power_at_null']:.0f}% |")
    return "\n".join(lines) + "\n"
