"""pytest integration: the same verdicts, exit codes and rules as `calibragate check`, inside pytest.

Zero configuration beyond evals/gate.toml:

    pytest --calibragate                      # compares evals/run.jsonl with main's, like `cg check`
    pytest --calibragate --cg-baseline main.jsonl --cg-candidate pr.jsonl

adds one test item, `calibragate::gate`, and makes the session exit with CalibraGate's exit code (1 REGRESSION,
2 NOT_ENOUGH_EVIDENCE, 4 STALE, ...), so a CI step that runs pytest blocks exactly like the Action does.

Per test:

    @pytest.mark.agent_eval(agent="app.agent:run", cassette="evals/run.jsonl",
                            baseline="main.jsonl", min_calibrated_pass=0.85)
    def test_support_agent(agent_run):
        ...                                   # with `baseline`, the gate verdict is asserted automatically

    agent_run.assert_fresh() / assert_contract() / assert_pass_rate() / assert_gate(baseline)

Replays need no network and no API key: model and tool calls are served from the cassette. A stale cassette
(prompt, model or inputs changed) fails the test with the step that changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from .model import RunSet, load_cases

EXIT_KEY = pytest.StashKey[int]()


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("calibragate", "CalibraGate merge gate")
    g.addoption("--calibragate", action="store_true", help="add the CalibraGate gate as a test and exit with its code")
    g.addoption("--cg-baseline", default=None, help="baseline cassette (default: found as `cg check` does)")
    g.addoption("--cg-candidate", default=None, help="candidate cassette (default: found as `cg check` does)")
    g.addoption("--cg-config", default=None, help="evals/gate.toml or calibragate.yaml (default: auto-detect)")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "agent_eval(agent, cassette, cases=None, contract=None, min_pass=None, "
                                       "baseline=None, min_calibrated_pass=None, judge=None, strict=True): replay an "
                                       "agent cassette offline and gate it like `calibragate check`")


class GateItem(pytest.Item):
    """`calibragate::gate`: the full verdict, failing the item on any blocking outcome."""

    def runtest(self) -> None:
        from .cli import main

        opt = self.config.getoption
        root = Path(str(self.config.rootpath))
        old = [root / "evals" / "runs" / n for n in ("main.jsonl", "pr.jsonl")]
        if opt("--cg-baseline") or opt("--cg-candidate") or all(p.exists() for p in old):
            runs = [opt("--cg-baseline") or str(old[0]), opt("--cg-candidate") or str(old[1])]
        else:
            runs = []  # `check` finds evals/run.jsonl and main's version of it
        args = ["check", *runs, "--receipt-sims", "500"]
        if opt("--cg-config"):
            args += ["--config", opt("--cg-config")]
        code = main(args)
        self.config.stash[EXIT_KEY] = code
        if code not in (0, 10):
            raise GateFailed(code)

    def repr_failure(self, excinfo: Any, style: Any = None) -> str:
        if isinstance(excinfo.value, GateFailed):
            return f"CalibraGate blocked this change (exit {excinfo.value.code}); see the verdict above."
        return str(super().repr_failure(excinfo))

    def reportinfo(self) -> tuple[Any, int | None, str]:
        return self.path, None, "calibragate::gate"


class GateFailed(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


def pytest_collection_modifyitems(session: pytest.Session, config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--calibragate", default=False):
        items.append(GateItem.from_parent(session, name="calibragate::gate"))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    code = session.config.stash.get(EXIT_KEY, None)
    if code is not None and code not in (0, 10) and session.config.getoption("--calibragate", default=False):
        session.exitstatus = code  # the CalibraGate exit code, not pytest's generic 1


@dataclass
class AgentRun:
    run: RunSet
    report: dict[str, Any]
    contract: str | None = None
    min_pass: float | None = None
    judge_config: str | None = None
    _verdicts: dict[str, Any] = field(default_factory=dict)

    @property
    def fresh(self) -> bool:
        return bool(self.report["fresh"])

    @property
    def traces(self) -> list[Any]:
        return self.run.traces

    def assert_fresh(self) -> None:
        if self.report["stale"]:
            s = self.report["stale"][0]
            pytest.fail(f"stale cassette: {len(self.report['stale'])} run(s) made unrecorded model requests, e.g. "
                        f"{s['case_id']}#{s['repeat']}: {s['error']}. Re-record with `calibragate record`.",
                        pytrace=False)
        if self.report["output_changed"]:
            pytest.fail(f"replayed outputs changed for {self.report['output_changed'][:5]}", pytrace=False)

    def violations(self, path: str | None = None) -> list[str]:
        from . import contract as C

        doc = C.load(path or self.contract or "contract.yaml")
        out = []
        for (case, rep), vs in C.check_run(self.run, doc).items():
            out += [f"{case}#{rep} {v.rule}: {v.message}" for v in vs if v.severity == "error"]
        return out

    def assert_contract(self, path: str | None = None) -> None:
        v = self.violations(path)
        if v:
            pytest.fail(f"{len(v)} contract violation(s):\n  " + "\n  ".join(v[:20]), pytrace=False)

    def _config(self) -> Any:
        from .evaluate import Config

        return Config.load(self.judge_config)

    def pass_rate(self) -> tuple[float, float, float]:
        """AI-grader pass rate with the gate's own interval (suite estimand, Beta(½,½)-smoothed per case)."""
        import numpy as np

        from .engine import estimate
        from .judge import Judge
        from .stats import ArmData

        cfg = self._config()
        judge = Judge(cfg.judge, cfg.judgments)
        by_case = self.run.by_case()
        case, f = [], []
        for i, ts in enumerate(by_case.values()):
            for t in ts:
                case.append(i)
                f.append(1.0 if judge.judge_trace(t).passed else 0.0)
        arm = ArmData(np.array(case), np.array(f), np.zeros(len(f)), np.ones(len(f)), np.zeros(len(f)))
        res = estimate(arm, arm, len(by_case), cfg.protocol.alpha, cfg.protocol.estimand, "raw")
        return res.cand.estimate, res.cand.lo, res.cand.hi

    def assert_pass_rate(self, minimum: float | None = None) -> None:
        minimum = minimum if minimum is not None else self.min_pass
        if minimum is None:
            return
        est, lo, hi = self.pass_rate()
        if lo < minimum:
            pytest.fail(f"grader pass rate {est:.1%} (CI {lo:.1%}–{hi:.1%}): lower bound below {minimum:.0%}",
                        pytrace=False)

    def gate(self, baseline: str) -> dict[str, Any]:
        """The full `calibragate check` result for this run against a baseline cassette: same engine, same
        profile rules, same outcome and exit code."""
        from .evaluate import evaluate
        from .judge import Judge

        cfg = self._config()
        base = RunSet.load(baseline)
        return evaluate(base, self.run, cfg, Judge(cfg.judge, cfg.judgments), receipt=False)

    def assert_gate(self, baseline: str) -> dict[str, Any]:
        r = self.gate(baseline)
        o = r["outcome"]
        if o["blocking"]:
            pytest.fail(f"CalibraGate {o['outcome']} (exit {r['exit_code']}): {o['plain_language']} "
                        + "; ".join(o["reasons"]), pytrace=False)
        return r

    def calibrated_pass_rate(self, baseline: str | None = None) -> dict[str, Any]:
        """This run's true pass rate as the gate estimates it (label-corrected when labels exist; raw otherwise),
        with the gate's interval."""
        r = self.gate(baseline) if baseline else None
        if r is None:  # no baseline: grade the run against itself; only its own arm is used
            from .evaluate import evaluate
            from .judge import Judge

            cfg = self._config()
            twin = RunSet(label=self.run.label + "-self", traces=self.run.traces, meta=self.run.meta)
            r = evaluate(twin, self.run, cfg, Judge(cfg.judge, cfg.judgments), receipt=False)
        return {**r["estimate"]["cand"], "method": r["method"], "calibrated": r["calibrated"]}

    def assert_calibrated_pass(self, minimum: float, baseline: str | None = None) -> None:
        est = self.calibrated_pass_rate(baseline)
        if est["lo"] < minimum:
            what = "label-corrected" if est["calibrated"] else "AI-grader (uncalibrated)"
            pytest.fail(f"{what} pass rate {est['estimate']:.1%} (lower bound {est['lo']:.1%}) is below "
                        f"{minimum:.0%}", pytrace=False)


@pytest.fixture
def agent_run(request: pytest.FixtureRequest) -> AgentRun:
    marker = request.node.get_closest_marker("agent_eval")
    if marker is None:
        pytest.fail("agent_run needs @pytest.mark.agent_eval(agent=..., cassette=...)", pytrace=False)
    kw = dict(marker.kwargs)
    root = Path(str(request.config.rootpath))

    def resolve(p: str | None) -> str | None:
        return None if p is None else str(p if Path(p).is_absolute() else root / p)

    from .runner import replay

    cassette = RunSet.load(str(resolve(kw["cassette"])))
    cases = {c["id"]: c for c in load_cases(str(resolve(kw["cases"])))} if kw.get("cases") else None
    strict = kw.get("strict", True)
    run, report = replay(kw["agent"], cassette, cases, tool_miss="strict" if strict else "nearest")
    result = AgentRun(run, report, resolve(kw.get("contract")), kw.get("min_pass"), resolve(kw.get("judge")))
    if strict:
        result.assert_fresh()
    if kw.get("min_calibrated_pass") is not None:
        result.assert_calibrated_pass(float(kw["min_calibrated_pass"]), resolve(kw.get("baseline")))
    if kw.get("baseline"):
        result.assert_gate(str(resolve(kw["baseline"])))
    return result
