"""GateBench v0: how often does a CI gate approve a change that is known to be worse?

Synthetic pull requests with a known true change Δ in pass rate are graded by three gate designs:

* **calibragate**: label-corrected (PPI) estimate on these cases, one-sided α = 2.5%, tolerance δ; PASS only if
  the lower bound clears −δ, NOT_ENOUGH_EVIDENCE blocks; rules read from the base branch; repeated looks at the
  same change spend α as α·2/(k(k+1)).
* **threshold** (the common eval-suite check): pass if the AI grader's pass rate fell by less than δ.
* **significance** (the common "statistical" check): pass unless the drop is significant (two-sided 95%).

Both incumbent-style gates use the raw AI-grader verdicts, as most suites do. Each PR is graded under five
developer behaviours ("tracks"):

a. single look: grade once.
b. re-run until green: re-record and re-grade up to 5 times; merge at the first pass.
c. add cases until green: when blocked, add 20 cases (pooled with the old ones) and re-grade, up to 2 times.
d. agent iterating: a coding agent tries 20 variants of the change, each truly Δ, and keeps the first that passes.
e. loosen the rules: the PR also edits the gate config to triple the tolerance.

The world: 40 cases, 3 repeats, per-case base pass probability ~ Beta(6, 1) (mean ≈ 0.86), AI grader
sensitivity 0.92 and specificity 0.85 on both versions, and for calibragate 20 human labels per version
drawn uniformly. Numbers are Monte Carlo estimates and only as good as this model; the code is the definition.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .engine import _shift_to_mean, decide, estimate
from .stats import ArmData, JudgeQuality, rg_delta, z_value

N_CASES, K, SENS, SPEC, LABELS, DELTA = 40, 3, 0.92, 0.85, 20, 0.05
ALPHA = 0.025  # one-sided, calibragate
TRACKS = {"a": "single look", "b": "re-run until green (≤5)", "c": "add cases until green (≤2×20)",
          "d": "agent iterates 20 variants", "e": "PR loosens its own rules"}
GATES = ("calibragate", "threshold", "significance")


def _arm(p: np.ndarray, rng: np.random.Generator, labelled: int) -> ArmData:
    n = len(p)
    case = np.repeat(np.arange(n), K)
    y = (rng.random(n * K) < p[case]).astype(float)
    f = np.where(y > 0, rng.random(n * K) < SENS, rng.random(n * K) > SPEC).astype(float)
    pi = np.full(n * K, min(1.0, labelled / (n * K)))
    xi = (rng.random(n * K) < pi).astype(float)
    return ArmData(case, f, xi, pi, y)


def _raw_delta(b: ArmData, c: ArmData, n: int) -> tuple[float, float, float]:
    mb = np.bincount(b.case, weights=b.f, minlength=n) / K
    mc = np.bincount(c.case, weights=c.f, minlength=n) / K
    d = mc - mb
    se = float(d.std(ddof=1) / np.sqrt(n))
    return float(d.mean()), float(d.mean() - z_value(0.05) * se), float(d.mean() + z_value(0.05) * se)


def _passes(gate: str, b: ArmData, c: ArmData, n: int, delta_tol: float, look: int) -> bool:
    if gate == "calibragate":
        a = ALPHA * 2 / (look * (look + 1))
        res = estimate(b, c, n, a, "suite", "ppi")
        return decide(res.delta.lo, res.delta.hi, res.delta.estimate, delta_tol).verdict == "PASS"
    est, lo, hi = _raw_delta(b, c, n)
    if gate == "threshold":
        return est >= -delta_tol
    return hi >= 0  # significance: block only if significantly worse


def _world(rng: np.random.Generator, n: int, true_delta: float) -> tuple[np.ndarray, np.ndarray]:
    p_base = np.clip(rng.beta(6, 1, n), 0.02, 0.995)
    return p_base, _shift_to_mean(p_base, true_delta)


def merged(gate: str, track: str, true_delta: float, rng: np.random.Generator) -> bool:
    """Did this (gate, track) merge one synthetic PR with true change `true_delta`?"""
    if track == "c":
        p_b, p_c = _world(rng, N_CASES + 40, true_delta)
        b, c = _arm(p_b, rng, LABELS * 2), _arm(p_c, rng, LABELS * 2)
        for k, n in enumerate((N_CASES, N_CASES + 20, N_CASES + 40), 1):
            rows_b, rows_c = b.case < n, c.case < n
            sub_b = ArmData(b.case[rows_b], b.f[rows_b], b.labelled[rows_b], b.pi[rows_b], b.y[rows_b])
            sub_c = ArmData(c.case[rows_c], c.f[rows_c], c.labelled[rows_c], c.pi[rows_c], c.y[rows_c])
            if _passes(gate, sub_b, sub_c, n, DELTA, k if gate == "calibragate" else 1):
                return True
        return False
    p_b, p_c = _world(rng, N_CASES, true_delta)
    tries = {"a": 1, "b": 5, "d": 20, "e": 1}[track]
    tol = DELTA * 3 if track == "e" and gate != "calibragate" else DELTA  # calibragate reads base rules
    if track == "e" and gate == "calibragate":
        return False  # PROTOCOL_CHANGE: blocked until a code owner approves the rule change on its own
    base = _arm(p_b, rng, LABELS)
    for k in range(1, tries + 1):
        cand = _arm(p_c, rng, LABELS)
        if _passes(gate, base, cand, N_CASES, tol, k if gate == "calibragate" else 1):
            return True
    return False


POWER_SIZES = ((40, 20), (100, 40), (200, 60), (400, 100))  # (cases, human labels per version)


def _calibration(m: int, rng: np.random.Generator) -> JudgeQuality:
    """A shared calibration set of m human-labelled historical items (80% positive)."""
    y = rng.random(m) < 0.8
    f = np.where(y, rng.random(m) < SENS, rng.random(m) > SPEC)
    m1, m0 = int(y.sum()), int((~y).sum())
    q1 = float(f[y].mean()) if m1 else 0.5
    q0 = float(1 - f[~y].mean()) if m0 else 0.5
    return JudgeQuality(m0, m1, q0, q1, (0.0, 1.0), (0.0, 1.0), q0 + q1 - 1, (-1.0, 1.0), 0.0, 0.0, m)


def merged_single(n: int, labels: int, true_delta: float, rng: np.random.Generator,
                  method: str = "ppi") -> bool:
    """CalibraGate, single look, `n` cases. ppi: `labels` human labels per version; rg: the same labelling effort
    (2 × labels) spent on one shared calibration set."""
    p_b, p_c = _world(rng, n, true_delta)
    b, c = _arm(p_b, rng, labels), _arm(p_c, rng, labels)
    if method == "ppi":
        return _passes("calibragate", b, c, n, DELTA, 1)
    mb = np.bincount(b.case, weights=b.f, minlength=n) / K
    mc = np.bincount(c.case, weights=c.f, minlength=n) / K
    g = rg_delta(mb, mc, _calibration(2 * labels, rng), 2 * ALPHA, repeats=K)
    return decide(g.lo, g.hi, g.estimate, DELTA).verdict == "PASS"


def run_bench(reps: int = 400, seed: int = 1, log: Callable[[str], None] | None = None) -> str:
    rng = np.random.default_rng(seed)
    scenarios = {"harmful (Δ = −2δ = −10 pts)": -2 * DELTA, "at the line (Δ = −δ = −5 pts)": -DELTA,
                 "harmless (Δ = 0)": 0.0}
    rows = []
    for track, tname in TRACKS.items():
        cells = {}
        for sname, d in scenarios.items():
            for gate in GATES:
                m = sum(merged(gate, track, d, rng) for _ in range(reps)) / reps
                cells[(sname, gate)] = m
        rows.append((track, tname, cells))
        if log:
            log(f"track {track} ({tname}) done")
    power: dict[tuple[int, float, str], float] = {}
    for n, labs in POWER_SIZES:
        for d in (0.0, -DELTA, -2 * DELTA):
            for meth in ("ppi", "rg"):
                power[(n, d, meth)] = sum(merged_single(n, labs, d, rng, meth) for _ in range(reps)) / reps
    if log:
        log("evidence table done")
    se = 0.5 / np.sqrt(reps)
    out = ["# GateBench v0", "",
           "How often each gate **merges** a synthetic pull request whose true change in pass rate is known.",
           "For harmful changes lower is better; for the harmless change higher is better.", "",
           f"{reps} pull requests per cell (Monte Carlo standard error ≤ {100 * se:.1f} pts). "
           f"Generated by `calibragate bench --reps {reps} --seed {seed}`; see `calibragate/bench.py` for the world "
           "and the exact gate definitions.", ""]
    for sname in scenarios:
        better = "lower is better" if scenarios[sname] < 0 else "higher is better"
        out += [f"## Merged when the change is {sname} — {better}", "",
                "| developer behaviour | calibragate | threshold | significance |", "|---|---:|---:|---:|"]
        for track, tname, cells in rows:
            out.append(f"| {track}. {tname} | " + " | ".join(f"{100 * cells[(sname, g)]:.0f}%" for g in GATES) + " |")
        out.append("")
    out += ["## What it takes for CalibraGate to approve a harmless change", "",
            "Single look, 3 repeats per case, tolerance 5 pts, one-sided α = 2.5%. A refusing gate is only useful if "
            "enough evidence turns it green. Two ways to spend the same human labelling effort:", "",
            "* **per-version labels (PPI)**: labels drawn from the two runs themselves. No assumption about the grader; "
            "the label noise of each version adds up.",
            "* **shared calibration (Rogan–Gladen)**: the same number of labels spent on one calibration set. Grader "
            "errors cancel in the paired difference, so it is much tighter near Δ = 0, but it assumes the grader errs "
            "at the same rate on both versions (CalibraGate checks this with `JUDGE_SHIFT` when per-version labels "
            "exist).", "",
            "| cases | labels | harmless merged (PPI / RG) | at the line −5 pts (PPI / RG) | harmful −10 pts (PPI / RG) |",
            "|---:|---:|---:|---:|---:|"]
    for n, labs in POWER_SIZES:
        pcells = [f"{100 * power[(n, d, 'ppi')]:.0f}% / {100 * power[(n, d, 'rg')]:.0f}%"
                  for d in (0.0, -DELTA, -2 * DELTA)]
        out.append(f"| {n} | {labs} per version / {2 * labs} shared | " + " | ".join(pcells) + " |")
    out.append("")
    out += ["## What this shows and what it doesn't", "",
            "* The incumbent-style gates use the raw AI grader. With sensitivity 0.92 and specificity 0.85 the "
            "grader compresses real differences, so a 10-point regression looks smaller than it is.",
            "* `threshold` and `significance` have no memory: every re-run, extra batch of cases or agent variant is "
            "a fresh chance to pass. CalibraGate spends its error budget across looks and pools added cases.",
            "* Track e is decided by design, not statistics: CalibraGate reads the rules from the base branch, so a "
            "PR that edits them gets PROTOCOL_CHANGE and waits for a code owner.",
            "* The price is visible in the harmless rows: with 40 cases and a 5-point tolerance, a gate that refuses "
            "to guess blocks most harmless changes as NOT_ENOUGH_EVIDENCE. The evidence table shows the remedy: more "
            "cases and labels, which is what `next_action` asks for. A 5-point tolerance is strict; the `annoying` "
            "profile (10 points) needs far less.",
            "* This is a model of a CI pipeline, not a measurement of any named product.", ""]
    return "\n".join(out)
