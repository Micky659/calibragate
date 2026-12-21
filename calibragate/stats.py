"""Statistics for an LLM-judged regression gate.

The estimand is the change in *true* pass rate between two agent versions, Δ = θ_cand − θ_base, measured on
the same test cases (a paired design) when the only scalable grader is an imperfect LLM judge.

Three estimators, chosen by what evidence exists:

PPI++ (preferred; `ppi`)
    Per-version prediction-powered inference with a small human-labelled probability sample of *each* run
    (Angelopoulos et al. 2023, PPI++ 2024), with inverse-probability weights so the sample can be drawn
    actively (Zrnic & Candès 2024): θ̂ = mean_j [λ f_j + (y_j − λ f_j) ξ_j / π_j]. It does not assume the
    judge errs the same way on both versions, which a pull request can break (Fiedler 2026, arXiv
    2605.06939: shared-calibration corrections can flip the sign of a comparison when Youden's J shifts).

Rogan–Gladen with shared calibration (`rg`)
    Uses one human-labelled calibration set: θ̂ = (p̂ + q̂0 − 1)/(q̂0 + q̂1 − 1) with q0 = specificity and q1 =
    sensitivity. Per-version intervals are the Lang–Reiczigel adjusted Wald intervals as given by Lee et al.
    (arXiv 2511.21140, eqs. 8–12). The paired difference Δ̂ = (p̂_c − p̂_b)/Ĵ uses the delta-method variance of
    Fiedler (App. B). Valid only if the judge's error rates transfer across versions, so the report shows ΔJ
    whenever labels for both versions exist.

Raw (`raw`)
    The judge's own paired pass-rate difference, flagged uncalibrated.

Repeats of a case are averaged first: the case is the independent unit, so nothing here treats k noisy
repeats as k independent samples.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np


def z_value(alpha: float = 0.05) -> float:
    return NormalDist().inv_cdf(1 - alpha / 2)


def clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def wilson(k: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z = z_value(alpha)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return clip01(centre - half), clip01(centre + half)


# -----------------------------------------------------------------------------------------------------
# Judge quality
# -----------------------------------------------------------------------------------------------------
@dataclass
class JudgeQuality:
    m0: int  # human-negative items
    m1: int  # human-positive items
    q0: float  # specificity  P(judge=0 | human=0)
    q1: float  # sensitivity  P(judge=1 | human=1)
    q0_ci: tuple[float, float]
    q1_ci: tuple[float, float]
    youden: float  # J = q0 + q1 - 1
    youden_ci: tuple[float, float]
    kappa: float
    agreement: float
    n: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def cohen_kappa(y: np.ndarray, yhat: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    po = float(np.mean(y == yhat))
    p1, p2 = float(np.mean(y)), float(np.mean(yhat))
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def judge_quality(human: Sequence[int] | np.ndarray, judge: Sequence[int] | np.ndarray, alpha: float = 0.05,
                  weights: np.ndarray | None = None) -> JudgeQuality:
    y = np.asarray(human, dtype=int)
    yh = np.asarray(judge, dtype=int)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    m1, m0 = int((y == 1).sum()), int((y == 0).sum())
    tp = float(w[(y == 1) & (yh == 1)].sum())
    tn = float(w[(y == 0) & (yh == 0)].sum())
    w1, w0 = float(w[y == 1].sum()), float(w[y == 0].sum())
    q1 = tp / w1 if w1 else float("nan")
    q0 = tn / w0 if w0 else float("nan")
    # Youden's J with the same +1/+2 adjustment used in the interval, delta-method normal CI
    q0t, q1t = (m0 * (q0 if m0 else 0) + 1) / (m0 + 2), (m1 * (q1 if m1 else 0) + 1) / (m1 + 2)
    jt = q0t + q1t - 1
    se_j = math.sqrt(q0t * (1 - q0t) / (m0 + 2) + q1t * (1 - q1t) / (m1 + 2))
    z = z_value(alpha)
    j = (q0 + q1 - 1) if (m0 and m1) else float("nan")
    return JudgeQuality(
        m0=m0, m1=m1, q0=q0, q1=q1,
        q0_ci=wilson(q0 * m0, m0, alpha) if m0 else (0.0, 1.0),
        q1_ci=wilson(q1 * m1, m1, alpha) if m1 else (0.0, 1.0),
        youden=j, youden_ci=(max(-1.0, jt - z * se_j), min(1.0, jt + z * se_j)),
        kappa=cohen_kappa(y, yh), agreement=float(np.mean(y == yh)) if len(y) else float("nan"), n=len(y),
    )


def delta_youden(a: JudgeQuality, b: JudgeQuality, alpha: float = 0.05) -> dict[str, float]:
    """ΔJ = J_cand − J_base with a normal CI: a CI excluding 0 means shared calibration is not defensible."""
    def comp(q: JudgeQuality) -> tuple[float, float]:
        q0t, q1t = (q.m0 * q.q0 + 1) / (q.m0 + 2), (q.m1 * q.q1 + 1) / (q.m1 + 2)
        return q0t + q1t - 1, q0t * (1 - q0t) / (q.m0 + 2) + q1t * (1 - q1t) / (q.m1 + 2)
    ja, va = comp(a)
    jb, vb = comp(b)
    z = z_value(alpha)
    d, se = jb - ja, math.sqrt(va + vb)
    return {"delta": d, "lo": d - z * se, "hi": d + z * se}


# -----------------------------------------------------------------------------------------------------
# Rogan–Gladen / Lang–Reiczigel (Lee et al. 2025)
# -----------------------------------------------------------------------------------------------------
def rogan_gladen(p: float, q0: float, q1: float) -> float:
    j = q0 + q1 - 1
    if j <= 0:
        return float("nan")
    return clip01((p + q0 - 1) / j)


@dataclass
class Estimate:
    method: str
    estimate: float
    lo: float
    hi: float
    se: float = float("nan")
    n: int = 0
    notes: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def lang_reiczigel(p_hat: float, n: int, q0_hat: float, m0: int, q1_hat: float, m1: int,
                   alpha: float = 0.05) -> Estimate:
    """Bias-corrected pass rate and the adjusted CI of Lee et al. (2025), eqs. (7)–(12)."""
    z = z_value(alpha)
    z2 = z * z
    n_t, m0_t, m1_t = n + z2, m0 + 2, m1 + 2
    p_t = (n * p_hat + z2 / 2) / (n + z2)
    q0_t = (m0 * q0_hat + 1) / (m0 + 2)
    q1_t = (m1 * q1_hat + 1) / (m1 + 2)
    j_t = q0_t + q1_t - 1
    notes = []
    if j_t <= 0.05:
        return Estimate("rg", float("nan"), 0.0, 1.0, n=n,
                        notes=["judge is no better than chance on the calibration set (J <= 0.05); "
                               "a bias correction is undefined"])
    theta_t = (p_t + q0_t - 1) / j_t
    d_theta = 2 * z2 * (-(1 - theta_t) * q0_t * (1 - q0_t) / m0_t + theta_t * q1_t * (1 - q1_t) / m1_t)
    var = (p_t * (1 - p_t) / n_t + (1 - theta_t) ** 2 * q0_t * (1 - q0_t) / m0_t
           + theta_t ** 2 * q1_t * (1 - q1_t) / m1_t) / j_t ** 2
    se = math.sqrt(var)
    centre = theta_t + d_theta
    if min(m0, m1) < 10:
        notes.append(f"small calibration set (m0={m0}, m1={m1}); the interval is wide by design")
    # the point estimate uses the same smoothed q's as `rg_delta`, so arm estimates and Δ agree
    point = clip01((p_hat + q0_t - 1) / j_t)
    return Estimate("rg", point, clip01(centre - z * se), clip01(centre + z * se), se=se, n=n, notes=notes,
                    extra={"p_hat": p_hat, "q0": q0_hat, "q1": q1_hat, "m0": m0, "m1": m1})


def rg_delta(base_case_means: np.ndarray, cand_case_means: np.ndarray, quality: JudgeQuality,
             alpha: float = 0.05, repeats: int = 1) -> Estimate:
    """Paired RG difference with a shared judge (Fiedler 2026, App. B): Δ̂ = Δp̂/Ĵ and
    SE² = Var(d)/(N Ĵ²) + Δp̂² [q0(1−q0)/m0 + q1(1−q1)/m1] / Ĵ⁴. The q0 terms cancel in Δp̂."""
    d = cand_case_means - base_case_means
    n = len(d)
    q0t = (quality.m0 * quality.q0 + 1) / (quality.m0 + 2)
    q1t = (quality.m1 * quality.q1 + 1) / (quality.m1 + 2)
    j = q0t + q1t - 1
    if j <= 0.05 or n < 2:
        return Estimate("rg", float("nan"), -1.0, 1.0, n=n, notes=["judge J too small for a correction"])
    dp = float(d.mean())
    # floor the case-level variance by the run-to-run noise of smoothed per-case rates, so identical or
    # deterministic runs never give a zero-width interval
    from .engine import smoothed_case_rates

    k = max(int(repeats), 1)
    tb = smoothed_case_rates(np.clip(base_case_means, 0, 1), k)
    tc = smoothed_case_rates(np.clip(cand_case_means, 0, 1), k)
    floor = float((tb * (1 - tb) + tc * (1 - tc)).sum()) / (max(k - 1, 1) * n * n)
    var = max(float(d.var(ddof=1)) / n, floor) / (j * j) + dp * dp * (q0t * (1 - q0t) / (quality.m0 + 2)
                                                          + q1t * (1 - q1t) / (quality.m1 + 2)) / j ** 4
    se = math.sqrt(max(var, 0.0))
    z = z_value(alpha)
    est = dp / j
    return Estimate("rg", est, max(-1.0, est - z * se), min(1.0, est + z * se), se=se, n=n,
                    notes=["assumes the judge's error rates are the same for both versions (shared calibration)"],
                    extra={"delta_p": dp, "youden": j})


# -----------------------------------------------------------------------------------------------------
# PPI++ with inverse-probability weights (per version), and the paired difference
# -----------------------------------------------------------------------------------------------------
@dataclass
class ArmData:
    """Item-level data of one version: one row per (case, repeat)."""

    case: np.ndarray  # case index (int)
    f: np.ndarray  # judge score in [0, 1]
    labelled: np.ndarray  # ξ: 1 if a human label from this run's probability sample exists
    pi: np.ndarray  # inclusion probability of the item in that sample
    y: np.ndarray  # human label (0/1); ignored where labelled == 0


def _cluster_means(case: np.ndarray, values: np.ndarray, n_cases: int) -> np.ndarray:
    sums = np.bincount(case, weights=values, minlength=n_cases)
    counts = np.bincount(case, minlength=n_cases)
    return sums / np.maximum(counts, 1)


def ppi_components(arm: ArmData, n_cases: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-case A_c and B_c so that the per-case influence is ψ_c(λ) = λ A_c + B_c."""
    w = np.where(arm.labelled > 0, 1.0 / np.maximum(arm.pi, 1e-9), 0.0)
    a = arm.f * (1.0 - w)
    b = np.where(arm.labelled > 0, arm.y * w, 0.0)
    return _cluster_means(arm.case, a, n_cases), _cluster_means(arm.case, b, n_cases)


def ppi_lambda(a: np.ndarray, b: np.ndarray) -> float:
    var_a = float(np.var(a, ddof=1)) if len(a) > 1 else 0.0
    if var_a <= 1e-12:
        return 1.0
    cov = float(np.cov(a, b, ddof=1)[0, 1])
    return float(min(1.0, max(0.0, -cov / var_a)))


def ppi_arm(arm: ArmData, n_cases: int, alpha: float = 0.05, lam: float | None = None) -> Estimate:
    a, b = ppi_components(arm, n_cases)
    lam = ppi_lambda(a, b) if lam is None else lam
    psi = lam * a + b
    est = float(psi.mean())
    se = float(psi.std(ddof=1) / math.sqrt(n_cases)) if n_cases > 1 else float("nan")
    z = z_value(alpha)
    m = int(arm.labelled.sum())
    return Estimate("ppi", clip01(est), clip01(est - z * se), clip01(est + z * se), se=se, n=n_cases,
                    extra={"lambda": lam, "labels": m, "raw_estimate": est})


def ppi_delta(base: ArmData, cand: ArmData, n_cases: int, alpha: float = 0.05) -> Estimate:
    ab, bb = ppi_components(base, n_cases)
    ac, bc = ppi_components(cand, n_cases)
    lb, lc = ppi_lambda(ab, bb), ppi_lambda(ac, bc)
    d = (lc * ac + bc) - (lb * ab + bb)
    est = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n_cases)) if n_cases > 1 else float("nan")
    z = z_value(alpha)
    # how much of the variance is the labelling (vs. the finite test set): compare with the judge-only diff
    judge_only = _cluster_means(cand.case, cand.f, n_cases) - _cluster_means(base.case, base.f, n_cases)
    v_j = float(judge_only.var(ddof=1)) if n_cases > 1 else 0.0
    v_t = float(d.var(ddof=1)) if n_cases > 1 else 0.0
    label_share = clip01(1 - v_j / v_t) if v_t > 0 else 0.0
    return Estimate("ppi", est, max(-1.0, est - z * se), min(1.0, est + z * se), se=se, n=n_cases,
                    extra={"lambda_base": lb, "lambda_cand": lc, "labels_base": int(base.labelled.sum()),
                           "labels_cand": int(cand.labelled.sum()), "label_variance_share": label_share})


def raw_delta(base_case_means: np.ndarray, cand_case_means: np.ndarray, alpha: float = 0.05) -> Estimate:
    d = cand_case_means - base_case_means
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    z = z_value(alpha)
    est = float(d.mean())
    return Estimate("raw", est, max(-1.0, est - z * se), min(1.0, est + z * se), se=se, n=n,
                    notes=["uncalibrated: the judge's own errors are not corrected"])


def raw_arm(case_means: np.ndarray, alpha: float = 0.05) -> Estimate:
    n = len(case_means)
    est = float(case_means.mean()) if n else float("nan")
    se = float(case_means.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    z = z_value(alpha)
    return Estimate("raw", est, clip01(est - z * se), clip01(est + z * se), se=se, n=n,
                    notes=["uncalibrated"])


# -----------------------------------------------------------------------------------------------------
# Decision
# -----------------------------------------------------------------------------------------------------
@dataclass
class Decision:
    verdict: str  # PASS | REGRESSION | INCONCLUSIVE
    reason: str
    margin: float
    needed_cases: int | None = None
    needed_labels: int | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide(delta: Estimate, margin: float, n_cases: int, floor: float | None = None,
           cand: Estimate | None = None, labels: int | None = None) -> Decision:
    """Non-inferiority gate on the paired difference.

    PASS          lower bound ≥ −margin: any drop is within tolerance.
    REGRESSION    upper bound < 0: the candidate is worse, with confidence.
    INCONCLUSIVE  neither; the report says how much more evidence would decide it.
    """
    lo, hi, est = delta.lo, delta.hi, delta.estimate

    def pts(x: float) -> str:
        return f"{'+' if x >= 0 else '−'}{abs(100 * x):.1f}"

    if math.isnan(est):
        return Decision("INCONCLUSIVE", "the difference could not be estimated", margin)
    if lo >= -margin:
        if hi < 0:
            verdict, reason = "PASS", (f"a small drop is detectable ({pts(est)} pts), but it stays within the "
                                       f"{100 * margin:.0f}-point non-inferiority margin")
        else:
            verdict, reason = "PASS", (f"non-inferior: the lower bound {pts(lo)} pts is above the "
                                       f"−{100 * margin:.0f}-point margin")
    elif hi < 0:
        verdict, reason = "REGRESSION", (f"the pass rate dropped: the whole 95% interval [{pts(lo)}, {pts(hi)}] "
                                         "pts lies below zero")
    else:
        verdict, reason = "INCONCLUSIVE", (f"the interval [{pts(lo)}, {pts(hi)}] pts spans both the "
                                           f"−{100 * margin:.0f}-point margin and zero; the evidence cannot yet "
                                           "separate a regression from noise")
    d = Decision(verdict, reason, margin)
    if floor is not None and cand is not None and not math.isnan(cand.estimate):
        if cand.hi < floor:
            d.checks.append({"check": "floor", "status": "fail",
                             "message": f"candidate pass rate {cand.estimate:.1%} (CI up to {cand.hi:.1%}) "
                                        f"is below the floor {floor:.0%}"})
            if d.verdict == "PASS":
                d.verdict, d.reason = "REGRESSION", d.checks[-1]["message"]
        elif cand.lo < floor:
            d.checks.append({"check": "floor", "status": "uncertain",
                             "message": f"the floor {floor:.0%} lies inside the candidate interval "
                                        f"[{cand.lo:.1%}, {cand.hi:.1%}]"})
            if d.verdict == "PASS":
                d.verdict, d.reason = "INCONCLUSIVE", d.checks[-1]["message"]
        else:
            d.checks.append({"check": "floor", "status": "pass",
                             "message": f"candidate lower bound {cand.lo:.1%} ≥ floor {floor:.0%}"})
    if d.verdict == "INCONCLUSIVE" and not math.isnan(delta.se) and delta.se > 0:
        half = (hi - lo) / 2
        targets = []
        if est > -margin:
            targets.append(est + margin)  # half-width at which lo reaches −margin
        if est < 0:
            targets.append(-est)  # half-width at which hi drops below 0
        target = max(targets) if targets else 0.0
        if target > 1e-4 and half > 0:
            factor = (half / target) ** 2
            d.needed_cases = max(0, math.ceil(n_cases * factor) - n_cases)
            share = float(delta.extra.get("label_variance_share", 0.0))
            if labels and share > 0.25:
                d.needed_labels = max(0, math.ceil(labels * (1 + (factor - 1) * share)) - labels)
    return d


# -----------------------------------------------------------------------------------------------------
# Active labelling (Neyman allocation over judge strata) and power
# -----------------------------------------------------------------------------------------------------
def inclusion_probabilities(f: np.ndarray, budget: int, error_given_pass: float = 0.1,
                            error_given_fail: float = 0.1, boost: np.ndarray | None = None,
                            floor_share: float = 0.25, pi_min: float = 0.2, blend: float = 0.2) -> np.ndarray:
    """Robust Neyman allocation: `_neyman` (below), mixed with the uniform design and floored.

    The Neyman weights are only optimal if the assumed grader error rates are right; with a new grader they are
    guesses, and items the design thought were safe get tiny π and huge 1/π weights. Two guards (both keep the
    expected number of labels at `budget`): a mixture π = (1 − blend)·π_Neyman + blend·budget/n, which bounds the
    variance loss against uniform sampling by 1/(1 − blend) whatever the error rates; and a floor π ≥ π_min
    (absolute, when the budget allows it: budget/n ≥ π_min), which caps every inverse-probability weight at
    1/π_min = 5."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    if n == 0 or budget <= 0:
        return np.zeros(n)
    if budget >= n:
        return np.ones(n)
    ney = _neyman(f, budget, error_given_pass, error_given_fail, boost, floor_share)
    uni = budget / n
    pi = (1 - blend) * ney + blend * uni
    floor = pi_min if uni >= pi_min else floor_share * uni
    if (pi < floor).any():  # lift the low ones to the floor, take the difference proportionally from the rest
        low = pi < floor
        need = float((floor - pi[low]).sum())
        room = pi[~low] - floor
        if room.sum() > need > 0:
            pi[~low] -= need * room / room.sum()
        pi[low] = floor
    return np.clip(pi, 1e-6, 1)


def _neyman(f: np.ndarray, budget: int, error_given_pass: float = 0.1,
            error_given_fail: float = 0.1, boost: np.ndarray | None = None,
            floor_share: float = 0.25) -> np.ndarray:
    """π_j ∝ sd of the judge residual (y − f) in the item's stratum, the Neyman-optimal weight for the PPI
    correction term. For a binary judge the residual sd is sqrt(e(1−e)) with e the judge's error rate in
    that stratum; for a probabilistic judge it is sqrt(f(1−f)). `boost` up-weights informative items
    (pairs where the versions disagree). A floor keeps every π positive, which unbiasedness requires."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    if n == 0 or budget <= 0:
        return np.zeros(n)
    if budget >= n:
        return np.ones(n)
    binary = np.all((f == 0) | (f == 1))
    if binary:
        e = np.where(f >= 0.5, error_given_pass, error_given_fail)
        sd = np.sqrt(np.clip(e * (1 - e), 1e-4, None))
    else:
        sd = np.sqrt(np.clip(f * (1 - f), 1e-4, None))
    if boost is not None:
        sd = sd * np.asarray(boost, dtype=float)
    floor = floor_share * budget / n
    pi = np.full(n, floor)
    remaining = budget - floor * n
    # water-filling so nothing exceeds 1
    weights = sd.copy()
    free = np.ones(n, dtype=bool)
    for _ in range(50):
        alloc = remaining * weights * free / max(float((weights * free).sum()), 1e-12)
        trial = pi + alloc
        over = (trial > 1) & free
        if not over.any():
            return np.clip(trial, 1e-6, 1)
        pi[over] = 1.0
        free &= ~over
        remaining = budget - float(pi[~free].sum()) - floor * float(free.sum())
    return np.clip(pi, 1e-6, 1)


def power(n: int, base_rate: float, drop: float, youden: float = 1.0, discordance: float | None = None,
          margin: float = 0.0, alpha: float = 0.05) -> float:
    """Approximate probability that a paired test with n cases flags a true drop of `drop` (one-sided at the
    margin), with a judge of Youden J (noise inflates the SE by 1/J)."""
    p_b, p_c = base_rate, base_rate - drop
    disc = discordance if discordance is not None else p_b * (1 - p_c) + p_c * (1 - p_b)
    sd = math.sqrt(max(disc - drop * drop, 1e-9))
    se = sd / (math.sqrt(n) * max(youden, 1e-3))
    z = z_value(alpha)
    return 1 - NormalDist().cdf(z - (drop - margin) / se) if se > 0 else 1.0


def cases_for_power(base_rate: float, drop: float, target: float = 0.8, **kw: Any) -> int:
    n = 4
    while n < 100_000 and power(n, base_rate, drop, **kw) < target:
        n = int(n * 1.15) + 1
    return n
