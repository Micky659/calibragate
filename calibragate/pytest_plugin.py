"""pytest integration: replay agent cassettes offline inside ordinary tests.

    @pytest.mark.agent_eval(agent="app.agent:run", cassette="tests/cassettes/main.jsonl",
                            contract="contract.yaml", min_pass=0.85, judge="calibragate.yaml")
    def test_support_agent(agent_run):
        assert agent_run.fresh               # code still makes exactly the recorded model calls
        agent_run.assert_contract()          # no error-level contract violations
        agent_run.assert_pass_rate()         # grader pass rate (lower bound) >= min_pass
        agent_run.assert_gate("tests/cassettes/main.jsonl")   # the full `calibragate check` verdict vs a baseline

Replays need no network and no API key: model and tool calls are served from the cassette. A stale cassette
(prompt, model or inputs changed) fails the test with the step that changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from .model import RunSet, load_cases


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "agent_eval(agent, cassette, cases=None, contract=None, min_pass=None, "
                                       "judge=None, strict=True): replay an agent cassette offline")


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
        """The full `calibragate check` result for this run against a baseline cassette."""
        from .evaluate import evaluate
        from .judge import Judge

        cfg = self._config()
        base = RunSet.load(baseline)
        return evaluate(base, self.run, cfg, Judge(cfg.judge, cfg.judgments), receipt=False)

    def assert_gate(self, baseline: str) -> dict[str, Any]:
        r = self.gate(baseline)
        o = r["outcome"]
        if o["blocking"]:
            pytest.fail(f"CalibraGate {o['outcome']}: {o['plain_language']} " + "; ".join(o["reasons"]),
                        pytrace=False)
        return r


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

    cassette = RunSet.load(resolve(kw["cassette"]))
    cases = {c["id"]: c for c in load_cases(resolve(kw["cases"]))} if kw.get("cases") else None
    strict = kw.get("strict", True)
    run, report = replay(kw["agent"], cassette, cases, tool_miss="strict" if strict else "nearest")
    result = AgentRun(run, report, resolve(kw.get("contract")), kw.get("min_pass"), resolve(kw.get("judge")))
    if strict:
        result.assert_fresh()
    return result
