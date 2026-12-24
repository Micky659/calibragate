"""The verdict engine: one estimator per method, two estimands, a small-n guard, and a coverage receipt.

Estimands
---------
* ``suite`` (default): the change in true pass rate on *these* test cases. The only randomness is the agent's
  and the judge's run-to-run noise and the label sample, so repeats of a case buy precision cheaply. This is
  the right question for a regression gate over a curated suite.
* ``population``: the change on the population the cases were drawn from. Case-to-case spread then counts
  too, so intervals are wider. Model migrations and release certification use it.

Per-arm item data (one row per case x repeat) holds the judge score f, whether a human label was drawn (ξ),
its inclusion probability π, and the label y. The per-item PPI term is ψ = λ f + ξ/π · (y − λ f); with
λ = 0 it is the labels-only (Horvitz–Thompson) estimator, with no labels and λ = 1 it is the raw judge.

Variance under ``suite`` (per case i, arm v, k repeats):
    Var(ψ̄_i) ≈ [ k · θ̃_i(1 − θ̃_i) + Σ_j ξ_j (1 − π_j)/π_j² · (y_j − λ f_j)² ] / k²
with θ̃_i the Beta(½,½)-smoothed per-case pass probability, so a deterministic case never gives a zero-width
interval. The first term is run-to-run noise (E[ψ | draw] = y), the second the label-sampling noise.
Under ``population`` the empirical variance of the per-case differences is used, floored by the suite
variance (case spread can only add to it).

Small-n guard (Mani et al., arXiv 2505.20178): PPI cannot beat labels-only when the judge–human correlation
on the labelled items is below 1/√(m − 2), so λ is set to 0 there and the reason is recorded.

Joint cross-fitted λ: (λ_base, λ_cand) minimise the variance of the paired difference, fitted on one half of
the cases and applied to the other (K = 2), so the tuning does not double-dip.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

from .stats import ArmData, Estimate, clip01


def z_one_sided(alpha: float, df: float = math.inf) -> float:
    """Critical value for a one-sided error rate α; the reported interval is the two-sided (1 − 2α) interval.
    With finite `df` this is Student's t (Hill 1970 Cornish–Fisher expansion, accurate to ~1e-3 for df ≥ 3):
    the variance is itself estimated from a few dozen cases and labels, and at the small α of late looks the
    normal quantile would understate the tails badly."""
    z = NormalDist().inv_cdf(1 - alpha)
    if not math.isfinite(df) or df > 1e6:
        return z
    v = max(df, 2.0)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    g4 = (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160
    return z + g1 / v + g2 / v ** 2 + g3 / v ** 3 + g4 / v ** 4


def satterthwaite(parts: list[tuple[float, float]]) -> float:
    """Welch–Satterthwaite degrees of freedom for a sum of variance components [(variance, df), ...]."""
    total = sum(v for v, _ in parts)
    denom = sum(v * v / d for v, d in parts if v > 0 and d > 0)
    return total * total / denom if denom > 0 else math.inf


# ------------------------------------------------------------------------------------------------------------
# per-arm building blocks
# ------------------------------------------------------------------------------------------------------------
def _per_case(case: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(case, weights=values, minlength=n)


def _counts(arm: ArmData, n: int) -> np.ndarray:
    return np.maximum(np.bincount(arm.case, minlength=n), 1)


@dataclass
class LambdaChoice:
    value: float
    reason: str


def guarded_lambda(arm: ArmData, n: int, requested: float | None = None) -> LambdaChoice:
    """Per-arm power-tuning λ with the finite-sample guard. Labelled-item correlation below 1/√(m−2) means the
    judge cannot help: fall back to labels-only (λ = 0)."""
    lab = arm.labelled > 0
    m = int(lab.sum())
    if m == 0:
        return LambdaChoice(1.0, "no labels: raw judge")
    if requested is not None:
        return LambdaChoice(float(requested), "fixed")
    f, y = arm.f[lab], arm.y[lab]
    if m >= 4 and np.array_equal(f, y) and f.std() < 1e-12:
        # the grader and every label agree on one constant verdict: the residual is zero, so the grader carries the
        # whole estimate (λ = 1). The correlation is undefined here, not low.
        return LambdaChoice(1.0, f"the AI grader agreed with all {m} labels: λ = 1")
    if m < 4 or f.std() < 1e-12 or y.std() < 1e-12:
        rho = float("nan")
    else:
        rho = float(np.corrcoef(f, y)[0, 1])
    threshold = 1 / math.sqrt(max(m - 2, 1))
    if math.isnan(rho) or rho < threshold:
        shown = "undefined" if math.isnan(rho) else f"{rho:.2f}"
        return LambdaChoice(0.0, f"judge–human correlation {shown} < 1/√(m−2) = {threshold:.2f} on {m} labels: "
                                 "labels-only")
    # plug-in PPI++ weight: λ = Cov(f(1−ξ/π)-part, y-part) form, computed at case level
    a, b = _components(arm, n)
    var_a = float(np.var(a, ddof=1)) if len(a) > 1 else 0.0
    lam = 1.0 if var_a <= 1e-12 else float(min(1.0, max(0.0, -float(np.cov(a, b, ddof=1)[0, 1]) / var_a)))
    return LambdaChoice(lam, f"PPI++ λ = {lam:.2f} (judge–human correlation {rho:.2f} on {m} labels)")


def _hajek(arm: ArmData) -> ArmData:
    """Labels-only arm as a Hájek (ratio) estimator: the grader column is replaced by the weighted label mean, and
    λ = 1 turns ψ into θ̂_H + Σ(y − θ̂_H)ξ/π / N. Bounded in [0, 1], unlike Horvitz–Thompson, and the usual
    linearised variance follows from the same formulas."""
    lab = arm.labelled > 0
    w = np.where(lab, 1.0 / np.maximum(arm.pi, 1e-9), 0.0)
    theta = float((w * arm.y).sum() / w.sum()) if w.sum() > 0 else 0.5
    return ArmData(arm.case, np.full_like(arm.f, theta, dtype=float), arm.labelled, arm.pi, arm.y)


def _components(arm: ArmData, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-case A_i, B_i with ψ̄_i(λ) = λ A_i + B_i."""
    w = np.where(arm.labelled > 0, 1.0 / np.maximum(arm.pi, 1e-9), 0.0)
    k = _counts(arm, n)
    a = _per_case(arm.case, arm.f * (1.0 - w), n) / k
    b = _per_case(arm.case, np.where(arm.labelled > 0, arm.y * w, 0.0), n) / k
    return a, b


def _psi_items(arm: ArmData, lam_per_case: np.ndarray) -> np.ndarray:
    lam = lam_per_case[arm.case]
    w = np.where(arm.labelled > 0, 1.0 / np.maximum(arm.pi, 1e-9), 0.0)
    return lam * arm.f + np.where(arm.labelled > 0, (arm.y - lam * arm.f) * w, 0.0)


def _suite_case_var(arm: ArmData, lam_per_case: np.ndarray, psi_bar: np.ndarray, n: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Var(ψ̄_i | case) per case, split into run-to-run (smoothed Bernoulli) and Horvitz–Thompson label parts."""
    k = _counts(arm, n)
    theta = smoothed_case_rates(clip_arr(psi_bar), k)
    # Var of a mean of k Bernoulli draws, with Bessel's correction: the plug-in θ̂(1−θ̂) is biased low by (k−1)/k
    run_var = theta * (1 - theta) / np.maximum(k - 1, 1)
    lam = lam_per_case[arm.case]
    r = arm.y - lam * arm.f
    pi = np.maximum(arm.pi, 1e-9)
    lab = arm.labelled > 0
    ht = np.where(lab, (1 - pi) / pi ** 2 * r ** 2, 0.0)
    ht_case = _per_case(arm.case, ht, n)
    m = int(lab.sum())
    if m:
        # A handful of labels that all agree with the grader gives a plug-in residual variance of exactly 0, which
        # makes the interval far too narrow in the tails. Floor it with a Jeffreys-smoothed mean squared residual.
        r2 = (float((r[lab] ** 2).sum()) + 0.5) / (m + 1)
        floor_case = _per_case(arm.case, (1 - pi) / pi * r2, n)
        if floor_case.sum() > ht_case.sum():
            ht_case = floor_case
    return run_var, ht_case / k ** 2


def smoothed_case_rates(rate: np.ndarray, k: np.ndarray | int) -> np.ndarray:
    """Per-case pass rates that are never exactly 0 or 1. The arm's pooled rate gets a Jeffreys Beta(½,½) prior;
    each case is then shrunk toward that pooled rate with unit prior weight. A case seen 3/3 in an arm that passes
    99/99 counts as ≈ 0.999 (not the 0.875 of per-case Jeffreys smoothing), so identical runs still give a
    non-zero, but honest, run-to-run variance."""
    k = np.broadcast_to(np.asarray(k, float), np.shape(rate))
    pooled = (float((k * rate).sum()) + 0.5) / (float(k.sum()) + 1.0)
    return (k * rate + pooled) / (k + 1.0)


def clip_arr(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------------------
# the paired estimator
# ------------------------------------------------------------------------------------------------------------
@dataclass
class EngineResult:
    delta: Estimate
    base: Estimate
    cand: Estimate
    method: str
    estimand: str
    lambda_mode: str
    selection_reason: str
    components: dict[str, float] = field(default_factory=dict)


def _joint_lambda(ab: np.ndarray, bb: np.ndarray, ac: np.ndarray, bc: np.ndarray) -> tuple[float, float]:
    """(λ_base, λ_cand) minimising Var(λc·Ac + Bc − λb·Ab − Bb): OLS of T = Bc − Bb on [−Ac, Ab]."""
    t = bc - bb
    x = np.column_stack([-ac, ab])
    xc = x - x.mean(axis=0)
    tc = t - t.mean()
    try:
        beta = np.linalg.lstsq(xc, tc, rcond=None)[0]
    except np.linalg.LinAlgError:
        return 1.0, 1.0
    lam_c, lam_b = float(beta[0]), float(beta[1])
    return float(min(1.0, max(0.0, lam_b))), float(min(1.0, max(0.0, lam_c)))


def estimate(base: ArmData, cand: ArmData, n: int, alpha: float = 0.025, estimand: str = "suite",
             method: str = "ppi", lambda_mode: str = "per_arm", seed: int = 0, interval: str = "t") -> EngineResult:
    """Paired Δ = θ_cand − θ_base with a (1 − 2α) interval. `method`: raw (judge only), ppi, labels_only.
    `lambda_mode`: per_arm (guarded plug-in) or joint (cross-fitted, guarded)."""
    reasons = []
    lab_only = (False, False)
    if method == "raw":
        base_raw = ArmData(base.case, base.f, np.zeros_like(base.labelled), np.ones_like(base.pi), base.y)
        cand_raw = ArmData(cand.case, cand.f, np.zeros_like(cand.labelled), np.ones_like(cand.pi), cand.y)
        base, cand = base_raw, cand_raw
        lam_b = np.ones(n)
        lam_c = np.ones(n)
        reasons.append("raw judge verdicts (uncalibrated)")
    elif method == "labels_only":
        base, cand = _hajek(base), _hajek(cand)
        lam_b, lam_c = np.ones(n), np.ones(n)
        lab_only = (True, True)
        reasons.append("labels-only (Hájek ratio estimator)")
    else:
        gb, gc = guarded_lambda(base, n), guarded_lambda(cand, n)
        if lambda_mode == "joint" and gb.value > 0 and gc.value > 0:
            lam_b, lam_c = np.empty(n), np.empty(n)
            rng = np.random.default_rng(seed + 7919)
            folds = rng.permutation(n) % 2
            ab, bb = _components(base, n)
            ac, bc = _components(cand, n)
            for k in (0, 1):
                fit, apply = folds != k, folds == k
                if fit.sum() < 3:
                    lb_, lc_ = gb.value, gc.value
                else:
                    lb_, lc_ = _joint_lambda(ab[fit], bb[fit], ac[fit], bc[fit])
                lam_b[apply], lam_c[apply] = lb_, lc_
            reasons.append(f"joint cross-fitted λ (base {lam_b.mean():.2f}, PR {lam_c.mean():.2f})")
        else:
            lab_only = (gb.value == 0.0, gc.value == 0.0)
            if lab_only[0]:
                base = _hajek(base)
            if lab_only[1]:
                cand = _hajek(cand)
            lam_b = np.full(n, 1.0 if lab_only[0] else gb.value)
            lam_c = np.full(n, 1.0 if lab_only[1] else gc.value)
            reasons.append(f"base: {gb.reason}; PR: {gc.reason}")
    psi_b = _per_case(base.case, _psi_items(base, lam_b), n) / _counts(base, n)
    psi_c = _per_case(cand.case, _psi_items(cand, lam_c), n) / _counts(cand, n)
    d = psi_c - psi_b
    est = float(np.clip(d.mean(), -1.0, 1.0))
    rb, hb = _suite_case_var(base, lam_b, psi_b, n)
    rc, hc = _suite_case_var(cand, lam_c, psi_c, n)
    vb, vc = rb + hb, rc + hc
    suite_var = float((vb + vc).sum()) / n ** 2
    label_var = float((hb + hc).sum()) / n ** 2
    pop_var = float(d.var(ddof=1)) / n if n > 1 else float("inf")
    one_draw = int(min(_counts(base, n).min(), _counts(cand, n).min())) < 2
    if estimand == "suite" and one_draw:
        reasons.append("one run per case: run-to-run noise cannot be separated from case differences, so the "
                       "population variance is used")
    var = suite_var if estimand == "suite" and not one_draw else max(pop_var, suite_var)
    se = math.sqrt(var)
    mb_, mc_ = int(base.labelled.sum()), int(cand.labelled.sum())
    df = satterthwaite([(max(var - label_var, 0.0), max(n - 1, 1)),
                        (float(hb.sum()) / n ** 2, max(mb_ - 1, 1)),
                        (float(hc.sum()) / n ** 2, max(mc_ - 1, 1))])
    z = z_one_sided(alpha, df)
    comp = {"suite_var": suite_var, "population_var": pop_var if math.isfinite(pop_var) else -1.0,
            "label_var": label_var, "repeat_var": max(0.0, suite_var - label_var),
            "case_var": max(0.0, pop_var - suite_var) if math.isfinite(pop_var) else 0.0,
            "lambda_base": 0.0 if lab_only[0] else float(lam_b.mean()),
            "lambda_cand": 0.0 if lab_only[1] else float(lam_c.mean()),
            "labels_base": mb_, "labels_cand": mc_, "df": df if math.isfinite(df) else -1.0,
            "critical_value": z}

    def arm_est(psi: np.ndarray, v: np.ndarray) -> Estimate:
        e = float(psi.mean())
        s = math.sqrt(float(v.sum()) / n ** 2 if estimand == "suite"
                      else max(float(psi.var(ddof=1)) / n if n > 1 else 0.0, float(v.sum()) / n ** 2))
        return Estimate(method, clip01(e), clip01(e - z * s), clip01(e + z * s), se=s, n=n,
                        extra={"raw_estimate": e})

    m = "raw" if method == "raw" else ("labels_only" if method == "labels_only" or all(lab_only) else "ppi")
    lo_d, hi_d = max(-1.0, est - z * se), min(1.0, est + z * se)
    if interval == "betting" and n >= 2:
        # hedged-capital interval for the mean per-case difference (valid without a normal approximation; wider).
        # Bounds: per-case ψ differences lie in [−b, b]; b = 1 for raw verdicts, larger with inverse-probability
        # weights. b is taken from the design (1 + the largest weight), not from the data.
        from .sequential import BettingCS

        wmax = max(float((1.0 / np.maximum(base.pi[base.labelled > 0], 1e-9)).max(initial=0.0)),
                   float((1.0 / np.maximum(cand.pi[cand.labelled > 0], 1e-9)).max(initial=0.0)))
        b = 1.0 + (wmax if wmax > 0 else 0.0)
        cs = BettingCS(alpha=2 * alpha, lo=-b, hi=b)
        order = np.random.default_rng(seed + 31).permutation(n)
        lo_d, hi_d = cs.update(d[order])
        lo_d, hi_d = max(-1.0, lo_d), min(1.0, hi_d)
        reasons.append("betting (hedged-capital) interval")
    delta = Estimate(m, est, lo_d, hi_d, se=se, n=n,
                     extra={**comp, "estimand": estimand, "label_variance_share":
                            clip01(label_var / suite_var) if suite_var > 0 else 0.0})
    return EngineResult(delta, arm_est(psi_b, vb), arm_est(psi_c, vc), m, estimand, lambda_mode,
                        "; ".join(reasons), comp)


# ------------------------------------------------------------------------------------------------------------
# decision
# ------------------------------------------------------------------------------------------------------------
@dataclass
class Decision:
    verdict: str  # PASS | REGRESSION | INCONCLUSIVE
    reason: str
    margin: float
    plain: str = ""
    next_action: dict[str, Any] | None = None
    needed_cases: int | None = None
    needed_labels: int | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)


def _pts(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}{abs(100 * x):.1f}"


def decide(lo: float, hi: float, est: float, margin: float, estimand: str = "suite") -> Decision:
    """PASS if lo ≥ −margin; REGRESSION if hi < 0; otherwise INCONCLUSIVE ("not enough evidence")."""
    scope = "these cases" if estimand == "suite" else "the case population"
    if any(math.isnan(x) for x in (lo, hi, est)):
        return Decision("INCONCLUSIVE", "the difference could not be estimated", margin,
                        "Not enough evidence: the change could not be estimated.")
    if lo >= -margin:
        reason = (f"non-inferior: the lower bound {_pts(lo)} pts is above the −{100 * margin:.0f}-point margin"
                  if hi >= 0 else f"a small drop is detectable ({_pts(est)} pts) but stays within the "
                                  f"{100 * margin:.0f}-point margin")
        return Decision("PASS", reason, margin, f"Safe to merge for {scope}: at worst {abs(min(0.0, 100 * lo)):.0f} "
                                                f"of every 100 answers got worse (you allow {100 * margin:.0f}).")
    if hi < 0:
        return Decision("REGRESSION", f"the pass rate dropped: the whole interval [{_pts(lo)}, {_pts(hi)}] pts lies "
                                      "below zero", margin,
                        f"Worse for {scope}: about {abs(100 * est):.0f} of every 100 answers that used to pass now "
                        f"fail (at least {abs(100 * hi):.0f}, maybe {abs(100 * lo):.0f}).")
    return Decision("INCONCLUSIVE", f"the interval [{_pts(lo)}, {_pts(hi)}] pts spans both the "
                                    f"−{100 * margin:.0f}-point margin and zero", margin,
                    f"Can't confirm this is safe yet for {scope}: a drop bigger than the {100 * margin:.0f} points "
                    "you allow can't be ruled out.")


def next_action(delta: Estimate, margin: float, n: int, repeats: int, labels: int, estimand: str,
                cost_per_run: float = 0.0, gradable: bool = True) -> dict[str, Any] | None:
    """The cheapest single step that would likely decide an INCONCLUSIVE verdict, from the noise decomposition."""
    lo, hi, est = delta.lo, delta.hi, delta.estimate
    half = (hi - lo) / 2
    targets = ([est + margin] if est > -margin else []) + ([-est] if est < 0 else [])
    target = max(targets) if targets else 0.0
    if target <= 1e-4 or half <= 0:
        return None
    factor = (half / target) ** 2  # how much the variance must shrink
    comp = delta.extra
    share_label = float(comp.get("label_variance_share", 0.0))
    options = []
    if estimand == "suite":
        repeat_share = 1 - share_label
        if repeat_share > 0.05:
            need = factor if factor > 1 else 1.0
            # variance of the repeat term scales with 1/k: k' = k · factor / (1 − (1−factor)… ) — approximate
            k_new = math.ceil(repeats * max(1.0, (factor - share_label) / max(repeat_share, 1e-6)))
            extra_runs = max(1, k_new - repeats)
            options.append({"type": "add_repeats", "quantity": extra_runs,
                            "est_cost_usd": round(extra_runs * n * 2 * cost_per_run, 2),
                            "est_minutes": 0.0, "needed": need,
                            "plain": f"{extra_runs} more run{'s' if extra_runs > 1 else ''} of each case"
                                     + (f" (~${extra_runs * n * 2 * cost_per_run:.2f})" if cost_per_run else "")})
        if labels and share_label > 0.25:
            more = max(1, math.ceil(labels * (1 + (factor - 1) * share_label)) - labels)
            options.append({"type": "add_labels", "quantity": more, "est_cost_usd": 0.0,
                            "est_minutes": round(more * 20 / 60, 1),
                            "plain": f"grade {more} more answers (≈{max(1, round(more * 20 / 60))} min)"})
        elif not labels and gradable:
            options.append({"type": "add_labels", "quantity": 12, "est_cost_usd": 0.0, "est_minutes": 4.0,
                            "plain": "grade 12 answers (≈4 min) so the AI grader is checked by a human"})
    else:
        more_cases = max(1, math.ceil(n * factor) - n)
        options.append({"type": "add_cases", "quantity": more_cases, "est_cost_usd": 0.0, "est_minutes": 0.0,
                        "plain": f"~{more_cases} more test cases"})
    if not options:
        return None
    # cheapest first: dollars, then human minutes (a minute of a person ≈ $1 here)
    options.sort(key=lambda o: float(o["est_cost_usd"]) + float(o["est_minutes"]))  # type: ignore[arg-type]
    best = dict(options[0])
    best["alternatives"] = options[1:]
    return best


# ------------------------------------------------------------------------------------------------------------
# coverage receipt: a Monte Carlo of *this* design
# ------------------------------------------------------------------------------------------------------------
def _shift_to_mean(p: np.ndarray, target_delta: float) -> np.ndarray:
    """Shift per-case probabilities on the logit scale so their mean moves by `target_delta`."""
    if abs(target_delta) < 1e-12:
        return p.copy()
    lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    goal = float(p.mean()) + target_delta
    goal = min(max(goal, 1e-3), 1 - 1e-3)
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        m = float((1 / (1 + np.exp(-(lp + mid)))).mean())
        lo, hi = (mid, hi) if m < goal else (lo, mid)
    return 1 / (1 + np.exp(-(lp + (lo + hi) / 2)))


def simulate_verdicts(p_base: np.ndarray, k_base: int, k_cand: int, true_delta: float, sens: tuple[float, float],
                      spec: tuple[float, float], pi_base: np.ndarray | None, pi_cand: np.ndarray | None,
                      margin: float, alpha: float, estimand: str, method: str, lambda_mode: str = "per_arm",
                      sims: int = 2000, seed: int = 0) -> dict[str, float]:
    """Run the estimator + decision `sims` times on synthetic data shaped like the real design.
    sens/spec are per arm (base, cand). π arrays are per item (case-major, repeat-minor) or None (no labels)."""
    rng = np.random.default_rng(seed)
    n = len(p_base)
    p_cand = _shift_to_mean(p_base, true_delta)
    case_b = np.repeat(np.arange(n), k_base)
    case_c = np.repeat(np.arange(n), k_cand)
    counts = {"PASS": 0, "REGRESSION": 0, "INCONCLUSIVE": 0}
    covered = 0
    for s in range(sims):
        arms = []
        for p, case, (se_, sp_), pi in ((p_base, case_b, (sens[0], spec[0]), pi_base),
                                        (p_cand, case_c, (sens[1], spec[1]), pi_cand)):
            y = (rng.random(len(case)) < p[case]).astype(float)
            f = np.where(y > 0, rng.random(len(case)) < se_, rng.random(len(case)) > sp_).astype(float)
            xi: np.ndarray
            pis: np.ndarray
            if pi is None:
                xi = np.zeros(len(case))
                pis = np.ones(len(case))
            else:
                pis = np.asarray(pi, dtype=float)[: len(case)]
                xi = (rng.random(len(case)) < pis).astype(float)
            arms.append(ArmData(case, f, xi, pis, y))
        res = estimate(arms[0], arms[1], n, alpha, estimand, method, lambda_mode, seed=s)
        dec = decide(res.delta.lo, res.delta.hi, res.delta.estimate, margin, estimand)
        counts[dec.verdict] += 1
        covered += res.delta.lo <= true_delta <= res.delta.hi
    return {k.lower(): v / sims for k, v in counts.items()} | {"coverage": covered / sims}


def design_digest(**design: Any) -> str:
    def norm(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return [round(float(x), 4) for x in v.tolist()]
        if isinstance(v, float):
            return round(v, 6)
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v
    blob = json.dumps({k: norm(v) for k, v in sorted(design.items())}, sort_keys=True)
    return "sha256:" + hashlib.sha256(blob.encode()).hexdigest()[:16]


def coverage_receipt(p_base: np.ndarray, k_base: int, k_cand: int, sens: tuple[float, float],
                     spec: tuple[float, float], pi_base: np.ndarray | None, pi_cand: np.ndarray | None,
                     margin: float, alpha: float, estimand: str, method: str, lambda_mode: str = "per_arm",
                     sims: int = 2000, seed: int = 11, cache: dict[str, Any] | None = None) -> dict[str, Any]:
    """How often *this* design wrongly approves a change that is exactly `margin` worse, and how often it blocks
    a change that does nothing. Cached by a digest of the design."""
    p_base = np.clip((np.asarray(p_base, dtype=float) * max(k_base, 1) + 0.5) / (max(k_base, 1) + 1), 0.02, 0.98)
    digest = design_digest(p=p_base, kb=k_base, kc=k_cand, sens=sens, spec=spec,
                           pib=pi_base if pi_base is not None else [], pic=pi_cand if pi_cand is not None else [],
                           margin=margin, alpha=alpha, estimand=estimand, method=method, lam=lambda_mode, sims=sims)
    if cache is not None and digest in cache:
        return cache[digest]
    common: dict[str, Any] = dict(k_base=k_base, k_cand=k_cand, sens=sens, spec=spec, pi_base=pi_base,
                                  pi_cand=pi_cand, margin=margin, alpha=alpha, estimand=estimand, method=method,
                                  lambda_mode=lambda_mode, sims=sims)
    boundary = simulate_verdicts(p_base, true_delta=-margin, seed=seed, **common)
    null = simulate_verdicts(p_base, true_delta=0.0, seed=seed + 1, **common)
    out = {"false_pass_at_boundary": boundary["pass"], "false_block_at_null": null["regression"],
           "inconclusive_at_null": null["inconclusive"], "coverage_at_null": null["coverage"],
           "coverage_at_boundary": boundary["coverage"], "sims": sims, "design_digest": digest,
           "target_alpha": alpha,
           "plain": f"designs like this wrongly approve a {100 * margin:.0f}-pt regression "
                    f"{100 * boundary['pass']:.1f}% of the time ({sims:,} simulations)"}
    if cache is not None:
        cache[digest] = out
    return out
