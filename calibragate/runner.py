"""Run an agent over a test set: live (record a cassette) or replayed from a cassette (check it is fresh)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from .judge import load_callable
from .model import RunSet, Trace
from .sdk import Fault, Session, run_case


def git_meta() -> dict[str, Any]:
    meta: dict[str, Any] = {"created": time.time(), "python": sys.version.split()[0]}
    try:
        meta["git_sha"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                         timeout=5).stdout.strip() or None
        meta["git_branch"] = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                                            text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    for key in ("GITHUB_SHA", "GITHUB_REF_NAME", "GITHUB_RUN_ID"):
        if os.environ.get(key):
            meta[key.lower()] = os.environ[key]
    return meta


def resolve_agent(spec: str | Callable[[Any], Any], capture: Any = None) -> Callable[[Any], Any]:
    """`module:function` -> the function, with an error that says what to fix. Zero-decorator capture is installed
    first, so model clients the module creates at import time are recorded too (`CALIBRAGATE_CAPTURE=0` opts out)."""
    from . import capture as cap

    cap.install(capture)
    if callable(spec):
        return spec
    return load_callable(str(spec), "agent")


def record(agent: str | Callable[[Any], Any], cases: list[dict[str, Any]], label: str, repeats: int = 1,
           faults: list[Fault] | None = None, progress: Callable[[int, int], None] | None = None,
           seed: int = 0, workers: int = 1) -> RunSet:
    """Run every case `repeats` times live and return the recorded run. `workers` > 1 runs cases in threads
    (each run has its own session context); the agent's own code must then be thread-safe."""
    fn = resolve_agent(agent)
    run = RunSet(label=label, meta={**git_meta(), "agent": agent if isinstance(agent, str) else
                                    f"{fn.__module__}:{fn.__qualname__}", "repeats": repeats,
                                    "faults": [f.__dict__ for f in faults or []]})
    jobs = [(case, r) for case in cases for r in range(repeats)]

    def one(job: tuple[dict[str, Any], int]) -> Trace:
        case, r = job
        return run_case(fn, case, Session(mode="live", faults=list(faults or []), seed=seed), repeat=r)

    results: list[Trace | None] = [None] * len(jobs)
    if workers <= 1:
        for k, job in enumerate(jobs):
            results[k] = one(job)
            if progress:
                progress(k + 1, len(jobs))
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(one, job): k for k, job in enumerate(jobs)}
            for done, fut in enumerate(as_completed(futures), 1):
                results[futures[fut]] = fut.result()
                if progress:
                    progress(done, len(jobs))
    run.traces = [t for t in results if t is not None]  # case order, independent of completion order
    return run


def replay(agent: str | Callable[[Any], Any], cassette: RunSet, cases: dict[str, dict[str, Any]] | None = None,
           label: str | None = None, tool_miss: str = "strict", llm_miss: str = "strict",
           faults: list[Fault] | None = None, progress: Callable[[int, int], None] | None = None
           ) -> tuple[RunSet, dict[str, Any]]:
    """Re-run the agent against its own cassette. Returns the replayed run and a freshness report: a model
    request missing from the cassette means the code or prompts changed after recording."""
    fn = resolve_agent(agent)
    out = RunSet(label=label or cassette.label, meta={**cassette.meta, "replayed": True})
    stats: Counter = Counter()
    stale: list[dict[str, str]] = []
    changed: list[str] = []
    cut_points: list[str] = []
    crashed: list[dict[str, str]] = []
    for k, t in enumerate(cassette.traces):
        case = (cases or {}).get(t.case_id) or {"id": t.case_id, "input": t.input, "expected": t.expected,
                                                "tags": t.tags}
        session = Session(mode="replay", recorded=t, tool_miss=tool_miss, llm_miss=llm_miss,
                          faults=list(faults or []))
        new = run_case(fn, case, session, repeat=t.repeat)
        stats.update(session.stats)
        cut_points += [f"{t.case_id}#{t.repeat}: {w}" for w in session.cut_points]
        if new.error and ("StaleCassette" in new.error or "StaleRecording" in new.error):
            stale.append({"case_id": t.case_id, "repeat": str(t.repeat), "error": new.error[:300]})
        elif new.error and not t.error and not faults:
            crashed.append({"case_id": t.case_id, "repeat": str(t.repeat), "error": new.error[:300]})
            changed.append(t.case_id)
        elif new.output_text != t.output_text and not faults:
            changed.append(t.case_id)
        out.traces.append(new)
        if progress:
            progress(k + 1, len(cassette.traces))
    after = int(stats.get("after_cut", 0))
    validity = {"replayed": int(stats.get("capture_replayed", 0)) + int(stats.get("llm_recorded", 0)),
                "cut_points": cut_points[:20], "after_cut": after, "after_cut_live": int(stats.get("after_cut_live", 0)),
                "replay_validity": (int(stats.get("after_cut_live", 0)) / after) if after else None,
                "serving_mismatch": int(stats.get("serving_mismatch", 0))}
    report = {"traces": len(cassette.traces), "stale": stale, "output_changed": sorted(set(changed)),
              "crashed": crashed,
              "replay_validity": validity,
              "stats": dict(stats), "substituted": int(stats.get("tool_nearest", 0)),
              "legacy_llm_spans": int(stats.get("llm_legacy", 0)),
              "fresh": not stale and not changed and not stats.get("tool_nearest", 0)}
    return out, report


def record_paired(agent: str | Callable[[Any], Any], cases: list[dict[str, Any]], repeats: int,
                  env_base: dict[str, str], env_cand: dict[str, str],
                  progress: Callable[[int, int], None] | None = None) -> tuple[RunSet, RunSet]:
    """Record both arms live, interleaved case by case and repeat by repeat (base, cand, base, cand ...), each
    under its own environment variables. Interleaving is the concurrent control: provider drift, rate limits
    and time of day hit both arms alike instead of masquerading as a model difference. Never replays."""
    fn = resolve_agent(agent)
    meta = {**git_meta(), "agent": agent if isinstance(agent, str) else f"{fn.__module__}:{fn.__qualname__}",
            "repeats": repeats, "interleaved": True, "live": True}
    base = RunSet(label="current", meta={**meta, "env": env_base})
    cand = RunSet(label="candidate", meta={**meta, "env": env_cand})
    jobs = [(case, r) for case in cases for r in range(repeats)]
    saved = {k: os.environ.get(k) for k in set(env_base) | set(env_cand)}
    try:
        for k, (case, r) in enumerate(jobs):
            for env, run in ((env_base, base), (env_cand, cand)) if k % 2 == 0 else ((env_cand, cand), (env_base, base)):
                for key, value in saved.items():  # each arm starts from the original environment
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                os.environ.update(env)
                run.traces.append(run_case(fn, case, Session(mode="live"), repeat=r))
            if progress:
                progress(k + 1, len(jobs))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return base, cand
