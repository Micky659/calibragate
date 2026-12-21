import math

import numpy as np
import pytest

from calibragate import stats as S


def test_rogan_gladen_uses_specificity_not_false_positive_rate():
    # q0 is specificity P(judge=0 | human=0). With a perfect judge the correction is the identity.
    assert S.rogan_gladen(0.73, 1.0, 1.0) == pytest.approx(0.73)
    assert S.rogan_gladen(0.8, 0.9, 0.85) == pytest.approx((0.8 + 0.9 - 1) / 0.75)
    # a judge with 20% false positives inflates p; the correction removes it
    theta, q0, q1 = 0.6, 0.8, 0.95
    p = theta * q1 + (1 - theta) * (1 - q0)
    assert S.rogan_gladen(p, q0, q1) == pytest.approx(theta)


def test_rogan_gladen_undefined_for_chance_judge():
    assert math.isnan(S.rogan_gladen(0.5, 0.5, 0.5))


def test_lang_reiczigel_matches_lee_et_al_equations():
    p, n, q0, m0, q1, m1 = 0.7, 200, 0.85, 40, 0.9, 60
    z = S.z_value(0.05)
    nt, m0t, m1t = n + z * z, m0 + 2, m1 + 2
    pt = (n * p + z * z / 2) / nt
    q0t, q1t = (m0 * q0 + 1) / m0t, (m1 * q1 + 1) / m1t
    jt = q0t + q1t - 1
    th = (pt + q0t - 1) / jt
    dth = 2 * z * z * (-(1 - th) * q0t * (1 - q0t) / m0t + th * q1t * (1 - q1t) / m1t)
    se = math.sqrt((pt * (1 - pt) / nt + (1 - th) ** 2 * q0t * (1 - q0t) / m0t + th ** 2 * q1t * (1 - q1t) / m1t) / jt ** 2)
    e = S.lang_reiczigel(p, n, q0, m0, q1, m1)
    assert e.lo == pytest.approx(max(0, th + dth - z * se))
    assert e.hi == pytest.approx(min(1, th + dth + z * se))
    # the point estimate uses the same smoothed sensitivity/specificity as the paired Δ (consistency fix)
    assert e.estimate == pytest.approx((p + q0t - 1) / jt)


def test_lang_reiczigel_coverage():
    rng = np.random.default_rng(0)
    theta, q0, q1, n, m0, m1 = 0.75, 0.8, 0.9, 300, 50, 50
    hits = 0
    sims = 600
    for _ in range(sims):
        y = rng.random(n) < theta
        yhat = np.where(y, rng.random(n) < q1, rng.random(n) > q0)
        q1_hat = (rng.random(m1) < q1).mean()
        q0_hat = (rng.random(m0) < q0).mean()
        e = S.lang_reiczigel(yhat.mean(), n, q0_hat, m0, q1_hat, m1)
        hits += e.lo <= theta <= e.hi
    assert hits / sims >= 0.92


def test_judge_quality_definitions():
    human = [1, 1, 1, 1, 0, 0, 0, 0]
    judge = [1, 1, 1, 0, 1, 0, 0, 0]
    q = S.judge_quality(human, judge)
    assert q.q1 == pytest.approx(0.75) and q.q0 == pytest.approx(0.75)
    assert q.m1 == 4 and q.m0 == 4 and q.youden == pytest.approx(0.5)


def _simulate_arm(rng, truth, judge_fp, judge_fn, pi):
    n_cases = len(truth)
    y = (rng.random(n_cases) < truth).astype(float)
    f = np.where(y == 1, rng.random(n_cases) > judge_fn, rng.random(n_cases) < judge_fp).astype(float)
    labelled = (rng.random(n_cases) < pi).astype(float)
    return S.ArmData(case=np.arange(n_cases), f=f, labelled=labelled, pi=np.full(n_cases, pi), y=y), y


def test_ppi_is_unbiased_and_covers_under_a_version_specific_judge_bias():
    """The judge is lenient on the candidate only: raw and shared corrections are biased; PPI is not."""
    rng = np.random.default_rng(1)
    n, sims = 400, 300
    true_b, true_c = 0.9, 0.75
    deltas, covered = [], 0
    for _ in range(sims):
        tb = rng.random(n) < true_b
        tc = np.where(tb, rng.random(n) < true_c / true_b, False)
        b, _ = _simulate_arm(rng, tb.astype(float), 0.05, 0.05, 0.15)
        c, _ = _simulate_arm(rng, tc.astype(float), 0.40, 0.05, 0.15)
        b.y, c.y = tb.astype(float), tc.astype(float)
        b.f = np.where(tb, rng.random(n) > 0.05, rng.random(n) < 0.05).astype(float)
        c.f = np.where(tc, rng.random(n) > 0.05, rng.random(n) < 0.40).astype(float)
        e = S.ppi_delta(b, c, n)
        truth = tc.mean() - tb.mean()
        deltas.append(e.estimate - truth)
        covered += e.lo <= truth <= e.hi
    assert abs(np.mean(deltas)) < 0.01
    assert covered / sims >= 0.92


def test_ppi_with_no_labels_falls_back_to_judge_mean():
    arm = S.ArmData(case=np.arange(4), f=np.array([1, 0, 1, 1.0]), labelled=np.zeros(4), pi=np.ones(4), y=np.zeros(4))
    assert S.ppi_arm(arm, 4, lam=1.0).estimate == pytest.approx(0.75)


@pytest.mark.parametrize("lo,hi,verdict", [(-0.02, 0.03, "PASS"), (-0.2, -0.05, "REGRESSION"), (-0.1, 0.02, "INCONCLUSIVE")])
def test_three_way_decision(lo, hi, verdict):
    est = (lo + hi) / 2
    d = S.decide(S.Estimate("ppi", est, lo, hi, se=(hi - lo) / 3.92, n=100), margin=0.03, n_cases=100)
    assert d.verdict == verdict
    if verdict == "INCONCLUSIVE":
        assert d.needed_cases and d.needed_cases > 0


def test_floor_turns_pass_into_regression():
    d = S.decide(S.Estimate("ppi", 0.0, -0.01, 0.01, se=0.005), 0.03, 100, floor=0.9,
                 cand=S.Estimate("ppi", 0.7, 0.65, 0.75))
    assert d.verdict == "REGRESSION"


def test_inclusion_probabilities_respect_budget_and_bounds():
    f = np.r_[np.ones(80), np.zeros(20)]
    pi = S.inclusion_probabilities(f, budget=30)
    assert np.all((pi > 0) & (pi <= 1))
    assert pi.sum() == pytest.approx(30, rel=0.05)


def test_power_grows_with_cases():
    assert S.power(50, 0.9, 0.1) < S.power(500, 0.9, 0.1)
    n = S.cases_for_power(0.9, 0.1, 0.8)
    assert S.power(n, 0.9, 0.1) >= 0.8
