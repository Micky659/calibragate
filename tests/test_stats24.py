"""Phase 2.4 statistics: spending boundaries, decide-until, betting CS, hierarchy, judge swap, drift, holdout."""

from __future__ import annotations

import json

import numpy as np
import pytest

from calibragate import hierarchy, holdout, judgeswap, sequential
from calibragate.cli import decompose, main
from calibragate.stats import inclusion_probabilities
from tests import synth


def test_obf_boundaries_match_the_published_values():
    c = sequential.boundaries([0.2, 0.4, 0.6, 0.8, 1.0], 0.025)
    assert abs(c[-1] - 2.04) < 0.04 and abs(c[-2] - 2.28) < 0.05 and c[1] > 3.1  # Jennison & Turnbull, Table 2.3
    assert sum(sequential.look_alphas([0.2, 0.4, 0.6, 0.8, 1.0], 0.025)) == pytest.approx(0.025, abs=1e-9)


def test_decide_until_keeps_the_false_pass_rate_and_saves_evidence():
    r = sequential.simulate(true_delta=-0.05, sims=500, design="asym", seed=3)
    assert r["pass"] <= 0.025 + 3 * (0.025 * 0.975 / 500) ** 0.5
    clear = sequential.simulate(true_delta=-0.2, sims=200, design="asym", seed=4)
    assert clear["regression"] > 0.95 and clear["evidence_saved"] > 0.3  # clear harm stops early


def test_betting_cs_covers_and_shrinks():
    rng = np.random.default_rng(0)
    covered = 0
    for _ in range(60):
        cs = sequential.BettingCS(alpha=0.05, lo=-1, hi=1)
        lo, hi = cs.update(rng.choice([-1.0, 0.0, 0.0, 1.0], 400) * 0.5 + 0.1)
        covered += lo <= 0.1 <= hi
    assert covered >= 55
    assert hi - lo < 0.3


def test_benjamini_hochberg():
    assert hierarchy.benjamini_hochberg([0.001, 0.02, 0.03, 0.5], 0.05) == [True, True, True, False]
    assert hierarchy.benjamini_hochberg([0.04, 0.5], 0.05) == [False, False]


def test_secondaries_are_gatekept_behind_the_primary():
    base = synth.run("base", {f"c{i}": [True, True] for i in range(20)})
    cand = synth.run("cand", {f"c{i}": [True, True] for i in range(20)})
    spec = [{"metric": "latency", "max_increase": 0.1}, {"metric": "tool_calls", "max_increase": 0.5, "absolute": True}]
    out = hierarchy.secondaries(base, cand, spec, 0.025, "PASS", {})
    assert [e["metric"] for e in out["endpoints"]] == ["latency", "tool_calls"]
    assert out["pareto_noninferior"] is True  # identical runs: non-inferior on every endpoint
    held = hierarchy.secondaries(base, cand, spec, 0.025, "INCONCLUSIVE", {})
    assert "not tested" in held["gate"] and held["pareto_noninferior"] is False
    with pytest.raises(ValueError):
        hierarchy.secondaries(base, cand, [{"metric": "vibes"}], 0.025, "PASS", {})


def test_traffic_estimate_is_report_only():
    t = hierarchy.traffic_estimate({"a": -0.5, "b": 0.0, "c": 0.0}, {"a": 8, "b": 1, "c": 1}, 0.025)
    assert t and t["estimate"] == pytest.approx(-0.4) and "report-only" in t["note"]


def test_judge_swap_anchor_audit():
    rng = np.random.default_rng(1)
    y = (rng.random(600) < 0.7).astype(int)
    old = np.where(rng.random(600) < 0.9, y, 1 - y)
    # a close swap: same accuracy, and 85 % of its errors on the items the old grader also got wrong
    err = np.where(rng.random(600) < 0.85, old != y, rng.random(600) < 0.1)
    same = np.where(err, 1 - y, y)
    worse = np.where(rng.random(600) < 0.7, y, 1 - y)
    ok = judgeswap.anchor_audit(y, old, same, {"model": ("a", "b")})
    bad = judgeswap.anchor_audit(y, old, worse, {"temperature": (0, 1)})
    assert ok["transfers"] and ok["kind"] == "origin" and "transfers ✓" in ok["plain"]
    assert not bad["transfers"] and bad["kind"] == "geometry" and bad["labels_needed"] >= 0
    idx = judgeswap.stratified_anchor_sample([{"arm": a, "old": o, "human": None} for a in ("b", "c")
                                              for o in (True,) * 95 + (False,) * 5], size=40)
    assert sum(1 for i in idx if i % 100 >= 95) >= 10  # rare grader failures are not crowded out


def test_drift_monitor_alarms_on_drift_only():
    rng = np.random.default_rng(2)
    false_alarms = 0
    for _ in range(200):
        m = judgeswap.DriftMonitor(p0=0.1, alpha=0.05)
        for _ in range(150):
            m.update(1, int(rng.random() > 0.1))
        false_alarms += m.drifted
    assert false_alarms / 200 <= 0.05 + 0.03  # Ville: P(alarm) ≤ α under no drift
    m = judgeswap.DriftMonitor(p0=0.1, alpha=0.05)
    for _ in range(150):
        m.update(1, int(rng.random() > 0.35))
    assert m.drifted


def test_sealed_split_and_budget(tmp_path):
    ids = [f"case-{i}" for i in range(2000)]
    dev, sealed = holdout.split(ids, "salt", 0.3)
    assert 0.27 < len(sealed) / len(ids) < 0.33 and not set(dev) & set(sealed)
    assert holdout.split(ids, "salt", 0.3)[1] == sealed  # stable
    b = holdout.Budget(tmp_path / "budget.jsonl", queries=2)
    base = {c: 1.0 for c in sealed}
    ans = holdout.query(base, dict(base), sealed, 0.05, b, "ev1")
    assert set(ans) == {"decision", "queries_left"} and ans["decision"] == "PROMOTE" and ans["queries_left"] == 1
    assert holdout.query(base, dict(base), sealed, 0.05, b, "ev1")["queries_left"] == 1  # same evidence: same query
    holdout.query(base, {c: 0.0 for c in sealed}, sealed, 0.05, b, "ev2")
    assert holdout.query(base, dict(base), sealed, 0.05, b, "ev3") == {"decision": "HOLD", "queries_left": 0,
                                                                       "exhausted": True}


def test_robust_sampler_keeps_the_budget_and_floor():
    f = (np.random.default_rng(0).random(500) < 0.85).astype(float)
    pi = inclusion_probabilities(f, 150, 0.01, 0.45)
    assert pi.sum() == pytest.approx(150, rel=1e-6) and pi.min() >= 0.2 - 1e-9
    starved = inclusion_probabilities(f, 150, 0.01, 0.45, blend=0.0, pi_min=0.0)
    assert starved.min() < pi.min()


def _gate(tmp_path, extra=""):
    cfg = tmp_path / "gate.toml"
    cfg.write_text('alpha = 0.025\ntolerance = 10\nreceipt_sims = 0\nprobes = false\n' + extra +
                   '[grader]\ntype = "python"\nfunction = "tests.synth:grade"\n', encoding="utf-8")
    return cfg


def test_power_decompose_prices_the_options(tmp_path):
    base = synth.run("base", {f"c{i}": [True, i % 5 != 0] for i in range(40)})
    cand = synth.run("cand", {f"c{i}": [i % 4 != 0, True] for i in range(40)})
    b, c = base.save(tmp_path / "b.jsonl"), cand.save(tmp_path / "c.jsonl")
    out = tmp_path / "r.json"
    main(["check", str(b), str(c), "--config", str(_gate(tmp_path)), "--baseline-ref", "none", "--json", str(out)])
    doc = decompose(json.loads(out.read_text(encoding="utf-8")))
    assert {o["option"] for o in doc["options"]} >= {"double the repeats", "double the cases"}
    assert main(["power", "--decompose", str(out)]) == 0


def test_check_until_decided_records_more_runs(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}"}) + "\n" for i in range(30)),
                     encoding="utf-8")
    assert main(["record", "tests.agents_for_tests:always_ok", "--cases", str(cases), "--out",
                 str(tmp_path / "base.jsonl"), "--repeats", "1"]) == 0
    assert main(["record", "tests.agents_for_tests:mostly_ok", "--cases", str(cases), "--out",
                 str(tmp_path / "cand.jsonl"), "--repeats", "1"]) == 0
    out = tmp_path / "r.json"
    code = main(["check", str(tmp_path / "base.jsonl"), str(tmp_path / "cand.jsonl"), "--config",
                 str(_gate(tmp_path)), "--baseline-ref", "none", "--until", "decided", "--agent",
                 "tests.agents_for_tests:mostly_ok", "--cases", str(cases), "--json", str(out)])
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["sequential"]["looks"] >= 1 and code in (0, 1, 2, 10)
    grown = (tmp_path / "cand.until.jsonl").read_text(encoding="utf-8")
    assert grown.count('"case_id"') >= 30
