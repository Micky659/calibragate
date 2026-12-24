"""Compare a candidate run with a baseline run and decide.

Everything the report shows comes from the dict `evaluate` returns (also written as result.json), so the HTML,
the Markdown PR comment, the Gate Verdict Record and the exit code can never disagree.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from . import contract as contract_mod
from . import engine as E
from .align import align, first_divergence
from .judge import Judge, JudgeConfig, JudgeError, Verdict, describe_probes, run_probes
from .labels import Label, load_labels
from .model import RunSet, Span, Trace, read_json, text_of
from .protocol import Protocol, ProtocolDiff, build, find_config
from .stats import (
    ArmData,
    Estimate,
    JudgeQuality,
    delta_youden,
    judge_quality,
    lang_reiczigel,
    rg_delta,
    z_value,
)

DEFAULT_PRICING = {  # USD per million tokens; override in evals/gate.toml [pricing]
    "claude-opus-5-5": {"input": 4.0, "output": 20.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}

# Exit codes: one meaning each. 64-78 follow sysexits.h for errors (not verdicts).
EXIT = {"PASS": 0, "REGRESSION": 1, "NOT_ENOUGH_EVIDENCE": 2, "JUDGE_UNTRUSTED": 3, "STALE": 4,
        "CONTRACT_VIOLATION": 5, "PROTOCOL_CHANGE": 6, "ENVIRONMENT_DRIFT": 7, "ADVISORY": 10,
        "USAGE": 64, "DATAERR": 65, "NOINPUT": 66, "UNAVAILABLE": 69, "SOFTWARE": 70, "CONFIG": 78}
OUTCOMES = ("PASS", "REGRESSION", "NOT_ENOUGH_EVIDENCE", "JUDGE_UNTRUSTED", "CONTRACT_VIOLATION",
            "PROTOCOL_CHANGE", "ADVISORY")


@dataclass
class Config:
    """Grading rules (the protocol), the grader, and file locations, resolved from evals/gate.toml (or the
    0.2-style calibragate.yaml)."""

    judge: JudgeConfig = field(default_factory=JudgeConfig)
    protocol: Protocol = field(default_factory=Protocol)
    contract: str | None = None
    calibration: str | None = None
    labels: str | None = None
    judgments: str | None = None
    cases: str | None = None
    agent: str | None = None
    repeats: int = 3
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    title: str = ""
    path: str | None = None
    grader_set: bool = False  # the config names a grader (imported results then do not bring their own)

    @property
    def gate(self) -> Protocol:  # 0.2 name
        return self.protocol

    @classmethod
    def load(cls, path: str | Path | None = None, data: dict[str, Any] | None = None) -> Config:
        """Load `path`, or auto-detect evals/gate.toml then calibragate.yaml in the working directory."""
        found = find_config(str(path) if path else None)
        proto, plumb, grader = build(found, data)
        where = str(found) if found else "defaults"
        cfg = cls(judge=JudgeConfig.from_dict(grader, where), protocol=proto, contract=plumb.contract,
                  calibration=plumb.calibration, labels=plumb.labels, judgments=plumb.judgments, cases=plumb.cases,
                  agent=plumb.agent, repeats=plumb.repeats, pricing=plumb.pricing, title=proto.title,
                  path=str(found) if found else None, grader_set=bool(grader))
        return cfg

    def anchored(self, diff: ProtocolDiff) -> Config:
        """This config with the grading rules, grader and protocol files taken from the merge base."""
        base_cfg = diff.base_files.get("config")
        if not base_cfg or not self.path:
            return self
        from .protocol import load_raw_config

        data = load_raw_config(Path(base_cfg))
        proto, _plumb, grader = build(Path(self.path), data)
        proto.source = f"{Path(self.path).name} @ {diff.commit[:12]}"
        out = Config(**{**self.__dict__})
        out.protocol, out.judge = proto, JudgeConfig.from_dict(grader, proto.source)
        out.title = self.title or proto.title
        if "contract" in diff.base_files:
            out.contract = diff.base_files["contract"]
        if "labels" in diff.base_files and any(r.startswith(("existing label", "new label"))
                                               or "label(s) were not drawn" in r for r in diff.reasons):
            out.labels = diff.base_files["labels"]  # the PR's label edits are not used for grading
        if "judgments" in diff.base_files and any("cached grader verdicts" in r for r in diff.reasons):
            out.judgments = diff.base_files["judgments"]  # edited verdicts are ignored; missing ones are re-judged
        return out


# --------------------------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------------------------
def calibrate(judge: Judge, labels: list[Label], out: str | Path | None = None) -> dict[str, Any]:
    """Judge every calibration-labelled item and measure the judge against the humans."""
    usable = [lab for lab in labels if lab.human is not None and (lab.output or lab.output == "")]
    human: list[int] = []
    pred: list[int] = []
    weights: list[float] = []
    disagreements = []
    for lab in usable:
        v = judge.judge(lab.input, lab.output, lab.expected)
        human.append(int(lab.human or 0))
        pred.append(int(v.passed))
        weights.append(1.0 / lab.pi if lab.pi else 1.0)  # actively sampled labels count by inverse probability
        if int(v.passed) != lab.human:
            disagreements.append({"case_id": lab.case_id, "human": lab.human, "judge": int(v.passed),
                                  "reason": v.reason, "output": lab.output[:400]})
    q = judge_quality(human, pred, weights=np.array(weights) if weights else None)
    doc = {"fingerprint": judge.fp, "judge": {"type": judge.config.type, "model": judge.config.model,
                                               "function": judge.config.function},
           "created": time.time(), "quality": q.as_dict(), "disagreements": disagreements[:50]}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def _quality_from(doc: dict[str, Any]) -> JudgeQuality:
    q = dict(doc["quality"])
    for k in ("q0_ci", "q1_ci", "youden_ci"):
        q[k] = tuple(q[k])
    return JudgeQuality(**q)


# --------------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------------
def _pct(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def _cost(t: Trace, pricing: dict[str, dict[str, float]]) -> float:
    total = 0.0
    for s in t.llm_calls():
        model = str(s.attributes.get("gen_ai.response.model") or s.attributes.get("gen_ai.request.model") or "")
        price = pricing.get(model) or next((v for k, v in pricing.items() if model.startswith(k)), None)
        if price:
            tin, tout = s.tokens
            total += tin * price.get("input", 0) / 1e6 + tout * price.get("output", 0) / 1e6
    return total


def _case_weights(cfg: Config) -> dict[str, float]:
    """Traffic weights from the cases file (`weight` per case), for the report-only traffic estimand."""
    if not cfg.cases or not Path(cfg.cases).exists():
        return {}
    try:
        from .model import load_cases

        return {str(c["id"]): float(c["weight"]) for c in load_cases(cfg.cases) if c.get("weight") is not None}
    except (ValueError, KeyError, TypeError, OSError):
        return {}


def run_metrics(run: RunSet, pricing: dict[str, dict[str, float]]) -> dict[str, Any]:
    tr = run.traces
    tokens = [sum(t.tokens) for t in tr]
    lat = [t.latency_ms for t in tr]
    costs = [_cost(t, pricing) for t in tr]
    replay: Counter = Counter()
    for t in tr:
        if t.root is not None:
            replay.update(t.root.attributes.get("calibragate.replay.stats") or {})
    return {
        "traces": len(tr), "errors": sum(1 for t in tr if t.error),
        "tokens_mean": float(np.mean(tokens)) if tokens else 0.0, "tokens_p95": _pct(tokens, 95),
        "latency_p50": _pct(lat, 50), "latency_p95": _pct(lat, 95),
        "cost_mean": float(np.mean(costs)) if costs else 0.0, "cost_total": float(np.sum(costs)),
        "tool_calls_mean": float(np.mean([len(t.tool_calls()) for t in tr])) if tr else 0.0,
        "llm_calls_mean": float(np.mean([len(t.llm_calls()) for t in tr])) if tr else 0.0,
        "replay": dict(replay),
    }


# --------------------------------------------------------------------------------------------------------
# Serialisation for the report
# --------------------------------------------------------------------------------------------------------
def _short(value: Any, limit: int = 4000) -> str:
    s = text_of(value) if not isinstance(value, str) else value
    return s if len(s) <= limit else s[:limit] + f"\n… ({len(s) - limit} more characters)"


def span_view(s: Span, t0: int) -> dict[str, Any]:
    a = s.attributes
    attrs = {k: a[k] for k in ("gen_ai.request.model", "gen_ai.provider.name", "gen_ai.tool.name",
                               "gen_ai.agent.name", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
                               "calibragate.replay", "calibragate.fault", "error.type", "calibragate.step")
             if k in a}
    return {"id": s.span_id, "parent": s.parent_id, "label": s.label, "name": s.name, "op": s.op,
            "start": (s.start_ns - t0) / 1e6, "end": (s.end_ns - t0) / 1e6, "status": s.status,
            "input": _short(s.input, 2500), "output": _short(s.output, 2500), "attrs": attrs}


def trace_view(t: Trace) -> dict[str, Any]:
    t0 = min((s.start_ns for s in t.spans), default=0)
    return {"trace_id": t.trace_id, "repeat": t.repeat, "error": t.error, "latency": t.latency_ms,
            "tokens": sum(t.tokens), "spans": [span_view(s, t0) for s, _ in t.walk()]}


# --------------------------------------------------------------------------------------------------------
# Evaluate
# --------------------------------------------------------------------------------------------------------
def _distinct_labels(base: RunSet, cand: RunSet) -> None:
    """Two recordings made with the same file name share a label; show their git branches instead."""
    if base.label != cand.label:
        return
    b, c = base.meta.get("git_branch"), cand.meta.get("git_branch")
    if b and c and b != c and "HEAD" not in (b, c):
        base.label, cand.label = b, c
    else:
        base.label, cand.label = "base", "candidate"


def tool_usage_shift(base_cases: dict[str, list[Trace]], cand_cases: dict[str, list[Trace]], paired: list[str],
                     alpha: float = 0.05, min_shift: float = 0.2) -> list[dict[str, Any]]:
    """Per tool, the share of runs that call it, before and after, compared case by case (repeats of a case are
    one cluster). A shift counts when it is at least `min_shift` and its confidence interval excludes zero."""
    tools = sorted({s.attributes.get("gen_ai.tool.name") or s.name for c in paired
                    for t in base_cases[c] + cand_cases[c] for s in t.tool_calls()})
    out = []
    for tool in tools:
        def share(traces: list[Trace], name: str = tool) -> float:
            return float(np.mean([any((s.attributes.get("gen_ai.tool.name") or s.name) == name
                                      for s in t.tool_calls()) for t in traces]))
        b = np.array([share(base_cases[c]) for c in paired])
        c_ = np.array([share(cand_cases[c]) for c in paired])
        d = c_ - b
        n = len(d)
        half = float(z_value(alpha) * d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std() > 0 else 0.0
        mean = float(d.mean())
        out.append({"tool": tool, "base": float(b.mean()), "cand": float(c_.mean()), "delta": mean,
                    "ci": [max(-1.0, mean - half), min(1.0, mean + half)],
                    "significant": abs(mean) >= min_shift and (mean - half > 0 or mean + half < 0)})
    return out




def _serving_drift(base: RunSet, cand: RunSet) -> list[str]:
    """Requested model -> served model per run. A different served snapshot for the same requested model means
    the provider changed underneath the recordings, so part of the difference is not the code change."""
    def served(run: RunSet) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for t in run.traces:
            for s_ in t.llm_calls():
                req = s_.attributes.get("gen_ai.request.model")
                resp = s_.attributes.get("gen_ai.response.model")
                if req and resp:
                    out[str(req)].add(str(resp))
        return out
    b, c = served(base), served(cand)
    return [f"{m}: served {', '.join(sorted(b[m]))} on the baseline, {', '.join(sorted(c[m]))} on the PR"
            for m in sorted(set(b) & set(c)) if b[m] != c[m]]


def _probe_cache(cfg: Config) -> Path | None:
    return Path(cfg.judgments).with_name("probes.json") if cfg.judgments else None


def _probes(cfg: Config, judge: Judge, traces: list[Trace], verdicts: dict[str, Verdict]) -> tuple[Any, str]:
    """Invariance probes cost ~2 × sample model calls, so by default they run once per judge fingerprint and
    are cached next to the judgments. Returns (report dict or None, how)."""
    mode = cfg.protocol.probes
    if mode == "off" or judge.config.is_truth or judge.config.type == "imported":
        return None, "off"  # nothing to probe: code and people define the truth, and imported verdicts are fixed
    cache_path = _probe_cache(cfg)
    cache: dict[str, Any] = {}
    if cache_path and cache_path.exists():
        try:
            cache = read_json(cache_path)
        except ValueError:
            cache = {}
    if mode == "on_change" and judge.fp in cache:
        return cache[judge.fp], "cached"
    try:
        rep = run_probes(judge, traces, verdicts).as_dict()
    except JudgeError as exc:
        return {"error": str(exc)}, "unavailable"
    if cache_path:
        cache[judge.fp] = rep
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return rep, "ran"


def sensitivity_bound(raw_base: Estimate, raw_cand: Estimate, eps: float) -> dict[str, float]:
    """Interval for the true Δ when the grader's sensitivity and specificity are only known to be ≥ 1 − eps, each
    version separately (the grader may be harsher on one). Uses the raw pass-rate intervals and inverts
    p = s·θ + (1 − t)(1 − θ) at every corner of the error box."""
    lo_s = 1.0 - eps

    def theta(p: float, s: float, t: float) -> float:
        return float(np.clip((p - (1 - t)) / (s + t - 1), 0.0, 1.0))

    corners = [(s, t) for s in (lo_s, 1.0) for t in (lo_s, 1.0)]
    cand_hi = max(theta(raw_cand.hi, s, t) for s, t in corners)
    cand_lo = min(theta(raw_cand.lo, s, t) for s, t in corners)
    base_hi = max(theta(raw_base.hi, s, t) for s, t in corners)
    base_lo = min(theta(raw_base.lo, s, t) for s, t in corners)
    return {"lo": cand_lo - base_hi, "hi": cand_hi - base_lo, "eps": eps}


def _grace(proto: Protocol, ctx: dict[str, Any]) -> dict[str, Any]:
    """Whether an unlabelled grader's grace period (profile `grace_days`) is over."""
    days = proto.grace_days
    if days is None or proto.zero_labels == "block":
        return {"days": days, "ends": None, "expired": False}
    started = ctx.get("grace_started")
    now = float(ctx.get("now") or time.time())
    if started is None:
        started = now  # unknown setup date: the grace period is running
    ends = float(started) + days * 86400
    return {"days": days, "ends": time.strftime("%Y-%m-%d", time.gmtime(ends)), "expired": now >= ends}


def _impute(arm: ArmData, mask: np.ndarray, value: float | None) -> ArmData:
    """A copy of the arm with the interval labels in `mask` set to `value` (None: the grader's verdict)."""
    if not mask.any():
        return arm
    y = arm.y.copy()
    y[mask] = arm.f[mask] if value is None else value
    return ArmData(arm.case, arm.f, arm.labelled, arm.pi, y)


def _skip_mask(run: RunSet, cases: dict[str, list[Trace]], paired: list[str], by_key: dict[str, list[Label]],
               status: str) -> np.ndarray:
    out = []
    for c in paired:
        for t in cases[c]:
            sample = [lab for lab in by_key.get(t.item_key, []) if lab.run_id == run.run_id and lab.pi
                      and lab.case_id == t.case_id and lab.repeat == t.repeat]
            out.append(bool(sample) and sample[-1].status == status)
    return np.array(out, dtype=bool)


def _no_overlap(base: RunSet, cand: RunSet, paired: list[str]) -> str:
    def some(run: RunSet) -> str:
        ids = run.case_ids
        return (", ".join(repr(c[:30]) for c in ids[:3]) + (", …" if len(ids) > 3 else "")) if ids else "no cases at all"

    return (f"nothing to compare: only {len(paired)} case(s) appear in both runs, and at least two are needed. "
            f"{base.label}: {len(base.case_ids)} case(s) ({some(base)}). {cand.label}: {len(cand.case_ids)} case(s) "
            f"({some(cand)}). The case ids have to be the same in both.")


def look_alpha(alpha: float, look: int) -> float:
    """Error budget for the k-th look at the same change (k = 1, 2, ...): α·2/(k(k+1)). The first look gets the
    full α; the family-wise error over any number of looks stays below 2α, so re-running until green stops
    being a lottery ticket."""
    k = max(1, int(look))
    return alpha * 2 / (k * (k + 1))


def evaluate(base: RunSet, cand: RunSet, cfg: Config, judge: Judge | None = None,
             labels: list[Label] | None = None, blame: dict[str, Any] | None = None,
             progress: Any = None, protocol_diff: ProtocolDiff | None = None, look: int = 1,
             receipt: bool = True, context: dict[str, Any] | None = None,
             alpha_override: float | None = None) -> dict[str, Any]:
    """Grade `cand` against `base`. `context` carries facts about the repository the profile may require:
    `grace_started` (epoch seconds the gate was set up), `now`, `codeowners` (bool: CODEOWNERS protects the rules),
    `signed` (bool: the verdict record will be signed), `kind` ("pull_request" | "release" | ...)."""
    ctx = dict(context or {})
    proto = cfg.protocol
    if ctx.get("kind") == "release" and proto.release_estimand and proto.estimand != proto.release_estimand:
        proto = replace(proto, estimand=proto.release_estimand)  # a release claims more than these cases
    judge = judge or Judge(cfg.judge, cfg.judgments)
    labels = labels if labels is not None else load_labels(cfg.labels)
    _distinct_labels(base, cand)
    base_cases, cand_cases = base.by_case(), cand.by_case()
    paired = [c for c in base.case_ids if c in cand_cases]
    only_base = [c for c in base.case_ids if c not in cand_cases]
    only_cand = [c for c in cand.case_ids if c not in base_cases]
    if len(paired) < 2:
        raise ValueError(_no_overlap(base, cand, paired))
    idx = {c: i for i, c in enumerate(paired)}
    n = len(paired)
    alpha = alpha_override if alpha_override else look_alpha(proto.alpha, look)  # one-sided
    alpha2 = 2 * alpha  # the two-sided level the interval helpers take

    # 1. judge every trace (cached)
    verdicts: dict[str, Verdict] = {}
    all_traces = [t for c in paired for t in base_cases[c] + cand_cases[c]]
    for i, t in enumerate(all_traces):
        verdicts[t.trace_id] = judge.judge_trace(t)
        if progress:
            progress(i + 1, len(all_traces))

    # 2. per-arm item data
    by_key: dict[str, list[Label]] = defaultdict(list)
    for lab in labels:
        by_key[lab.key].append(lab)
    unsure = {"base": 0, "cand": 0}
    skipped = {"base": 0, "cand": 0}
    interval_masks: dict[str, np.ndarray] = {}

    def arm(run: RunSet, cases: dict[str, list[Trace]], side: str
            ) -> tuple[ArmData, np.ndarray, list[tuple[int, int, float]]]:
        rows_case, f, xi, pi, y, judged_pairs, iv = [], [], [], [], [], [], []
        for c in paired:
            for t in cases[c]:
                rows_case.append(idx[c])
                v = verdicts[t.trace_id]
                f.append(1.0 if v.passed else 0.0)
                # a sampled label belongs to exactly one item of exactly one run (inclusion probabilities are
                # per item); calibration labels and labels from other runs never enter the estimator
                sample = [lab for lab in by_key.get(t.item_key, []) if lab.run_id == run.run_id and lab.pi
                          and lab.case_id == t.case_id and lab.repeat == t.repeat]
                if sample:
                    lab = sample[-1]
                    xi.append(1)
                    pi.append(float(lab.pi or 1.0))
                    if lab.human is None:  # interval label: imputed at the bound that is worst for each test
                        (skipped if lab.status == "skipped" else unsure)[side] += 1
                        y.append(1 if side == "base" else 0)  # PASS-test bound; the REGRESSION test reverses it
                        iv.append(True)
                    else:
                        y.append(lab.human)
                        iv.append(False)
                        judged_pairs.append((lab.human, int(v.passed), 1.0 / float(lab.pi or 1.0)))
                else:
                    xi.append(0)
                    pi.append(1.0)
                    y.append(0)
                    iv.append(False)
        data = ArmData(np.array(rows_case), np.array(f), np.array(xi), np.array(pi), np.array(y, dtype=float))
        interval_masks[side] = np.array(iv, dtype=bool)
        sums = np.bincount(data.case, weights=data.f, minlength=n)
        counts = np.bincount(data.case, minlength=n)
        return data, sums / np.maximum(counts, 1), judged_pairs

    base_arm, base_means, base_pairs = arm(base, base_cases, "base")
    cand_arm, cand_means, cand_pairs = arm(cand, cand_cases, "cand")
    m_base, m_cand = int(base_arm.labelled.sum()), int(cand_arm.labelled.sum())

    # 3. calibration
    calib_status = "missing"
    quality: JudgeQuality | None = None
    if cfg.calibration and Path(cfg.calibration).exists():
        calib_doc = read_json(cfg.calibration)
        if calib_doc.get("fingerprint") == judge.fp:
            calib_status = "current"
            quality = _quality_from(calib_doc)
        else:
            calib_status = "stale"

    # 4. estimates (every available estimator is reported; one is used)
    est: dict[str, Estimate] = {}
    import functools

    _est = functools.partial(E.estimate, interval=proto.interval)
    raw = _est(base_arm, cand_arm, n, alpha, proto.estimand, "raw")
    est.update(raw_base=raw.base, raw_cand=raw.cand, raw_delta=raw.delta)
    if quality is not None and quality.m0 and quality.m1:
        p_b, p_c = float(base_arm.f.mean()), float(cand_arm.f.mean())
        est["rg_base"] = lang_reiczigel(p_b, n, quality.q0, quality.m0, quality.q1, quality.m1, alpha2)
        est["rg_cand"] = lang_reiczigel(p_c, n, quality.q0, quality.m0, quality.q1, quality.m1, alpha2)
        kb_ = Counter(len(v) for v in base_cases.values()).most_common(1)[0][0]
        est["rg_delta"] = rg_delta(base_means, cand_means, quality, alpha2, repeats=kb_)
    ppi: E.EngineResult | None = None
    interval_effect: dict[str, Any] | None = None
    # a draw nobody has started grading carries no information either way: same as having no labels yet
    graded = m_base + m_cand - skipped["base"] - skipped["cand"]
    if graded and m_base >= proto.min_labels and m_cand >= proto.min_labels:
        how = "labels_only" if proto.method == "labels_only" else "ppi"
        ppi = _est(base_arm, cand_arm, n, alpha, proto.estimand, how, proto.lambda_mode)
        ib, ic = interval_masks["base"], interval_masks["cand"]
        if ib.any() or ic.any():
            # PASS test: worst case for the change (base 1, PR 0), which is how y was filled. REGRESSION test: the
            # reverse. A third fit imputes the grader's verdict, to report how much the open items widen the CI.
            rev_b, rev_c = _impute(base_arm, ib, 0.0), _impute(cand_arm, ic, 1.0)
            reg = _est(rev_b, rev_c, n, alpha, proto.estimand, how, proto.lambda_mode)
            mid = _est(_impute(base_arm, ib, None), _impute(cand_arm, ic, None), n, alpha, proto.estimand,
                             how, proto.lambda_mode)
            lo, hi = ppi.delta.lo, reg.delta.hi
            interval_effect = {"unsure": dict(unsure), "skipped": dict(skipped),
                               "widening": float((mid.delta.lo - lo) + (hi - mid.delta.hi)),
                               "widening_from_skips": 0.0}
            if skipped["base"] or skipped["cand"]:
                sb = _skip_mask(base, base_cases, paired, by_key, "skipped")
                sc = _skip_mask(cand, cand_cases, paired, by_key, "skipped")
                lo_if_done = _est(_impute(base_arm, sb, None), _impute(cand_arm, sc, None), n, alpha,
                                        proto.estimand, how, proto.lambda_mode).delta.lo
                interval_effect["widening_from_skips"] = float(max(0.0, lo_if_done - lo))
            ppi.delta = replace(ppi.delta, estimate=mid.delta.estimate, lo=lo, hi=hi)
        est.update(ppi_base=ppi.base, ppi_cand=ppi.cand, ppi_delta=ppi.delta)

    method = proto.method
    if method in ("auto", "labels_only"):
        method = "ppi" if "ppi_delta" in est else "rg" if "rg_delta" in est else "raw"
    truth = judge.config.is_truth
    if truth:
        method = "raw"  # nothing to correct
    method_reason = ""
    if f"{method}_delta" not in est:
        method_reason = f"requested method '{method}' is unavailable (too few labels or no current calibration); "
        method = "raw"
    if method == "ppi" and ppi is not None:
        method_reason += (f"{m_base} + {m_cand} human labels drawn from these two runs correct the AI grader on each "
                          f"version separately ({ppi.selection_reason})")
    elif method == "rg" and quality is not None:
        method_reason += (f"Rogan–Gladen correction from a shared calibration set (m0={quality.m0}, m1={quality.m1}); "
                          "assumes the grader errs the same way on both versions")
    elif truth:
        method_reason = (f"pass/fail was decided by {'people' if judge.config.graded_by == 'human' else 'code'}, not by an AI "
                         "grader, so there is nothing to correct")
    else:
        method_reason += "no human labels: the AI grader's verdicts are taken as truth (uncalibrated, advisory)"
    calibrated = truth or method in ("ppi", "rg")
    delta, cand_est, base_est = est[f"{method}_delta"], est[f"{method}_cand"], est[f"{method}_base"]
    decision = E.decide(delta.lo, delta.hi, delta.estimate, proto.margin, proto.estimand)
    robust: dict[str, Any] | None = None
    if not calibrated:
        # An unlabelled grader may simply be harsher on the PR's style. A drop only counts as a regression if it
        # survives the worst grader error we allow (each direction, independently per version).
        robust = sensitivity_bound(est["raw_base"], est["raw_cand"], proto.sensitivity_eps)
        if decision.verdict == "REGRESSION" and robust["hi"] >= 0:
            decision = E.Decision("INCONCLUSIVE", f"the AI grader's pass rate dropped, but a grader {100 * proto.sensitivity_eps:.0f}% "
                                                  "wrong in each direction could explain it (no human labels)",
                                  proto.margin, "The AI grader says this got worse, but without human labels that "
                                                "could be the grader reacting to a style change. Label a few answers "
                                                "to find out.")
        elif decision.verdict != "REGRESSION" and robust["hi"] < 0:
            decision = E.Decision("REGRESSION", "the drop survives worst-case grader error", proto.margin,
                                  "Worse than main, even if the AI grader were wrong a fair share of the time.")
    if proto.floor is not None and decision.verdict != "REGRESSION":
        if cand_est.hi < proto.floor:
            decision = E.Decision("REGRESSION", f"the PR's pass rate (≤ {cand_est.hi:.0%}) is below the "
                                                f"{proto.floor:.0%} floor", proto.margin,
                                  f"Below the minimum quality bar: at most {cand_est.hi:.0%} of answers pass "
                                  f"(the floor is {proto.floor:.0%}).")
        elif cand_est.lo < proto.floor and decision.verdict == "PASS":
            decision = E.Decision("INCONCLUSIVE", f"the PR's pass rate may be below the {proto.floor:.0%} floor "
                                                  f"(lower bound {cand_est.lo:.0%})", proto.margin,
                                  f"Can't confirm the PR stays above the {proto.floor:.0%} quality floor yet.")
    reps = Counter(len(v) for v in cand_cases.values())
    repeats = reps.most_common(1)[0][0] if reps else 1
    cost_per_run = 0.0
    if decision.verdict == "INCONCLUSIVE":
        pricing = cfg.pricing or DEFAULT_PRICING
        costs = [_cost(t, pricing) for t in cand.traces]
        cost_per_run = float(np.mean(costs)) if costs else 0.0
        gradable = not truth and all(r.meta.get("has_outputs", True) for r in (base, cand))
        decision.next_action = E.next_action(delta, proto.margin, n, repeats, m_base + m_cand, proto.estimand,
                                             cost_per_run, gradable=gradable)

    # 5. coverage receipt: how often this exact design would wrongly approve a change that is `margin` worse
    receipt_doc: dict[str, Any] | None = None
    if receipt and proto.receipt_sims > 0 and method in ("raw", "ppi"):
        q_any = quality
        sens = (q_any.q1, q_any.q1) if q_any and not math.isnan(q_any.q1) else (1.0, 1.0)
        spec = (q_any.q0, q_any.q0) if q_any and not math.isnan(q_any.q0) else (1.0, 1.0)
        pib = pic = None
        if method == "ppi":
            pib = np.full(len(base_arm.f), max(m_base / max(len(base_arm.f), 1), 1e-3))
            pic = np.full(len(cand_arm.f), max(m_cand / max(len(cand_arm.f), 1), 1e-3))
        kb = Counter(len(v) for v in base_cases.values()).most_common(1)[0][0]
        rcache_path = Path(cfg.path).parent / "receipts.json" if cfg.path else None
        rcache: dict[str, Any] = {}
        if rcache_path and rcache_path.exists():
            try:
                rcache = json.loads(rcache_path.read_text(encoding="utf-8"))
            except ValueError:
                rcache = {}
        known = len(rcache)
        receipt_doc = dict(E.coverage_receipt(base_means, kb, repeats, sens, spec, pib, pic, proto.margin, alpha,
                                              proto.estimand, method, proto.lambda_mode, sims=proto.receipt_sims,
                                              cache=rcache))
        if rcache_path and len(rcache) > known:  # cached by design digest: the same design is never re-simulated
            try:
                keep = dict(list(rcache.items())[-200:])
                rcache_path.write_text(json.dumps(keep, indent=0, sort_keys=True), encoding="utf-8")
            except OSError:
                pass
        receipt_doc["assumes"] = "the recorded pass/fail values are right" if truth else ("grader accuracy from the calibration set" if q_any else
                                  "a perfectly accurate grader (no calibration set): real error is higher") + \
                                 ("; labels modelled as a uniform sample at the observed rate" if method == "ppi" else "")
    elif receipt and proto.receipt_sims > 0:
        receipt_doc = {"unavailable": "not simulated for the shared-calibration (Rogan–Gladen) estimator"}

    # 6. judge health
    checks: list[dict[str, Any]] = []
    if receipt_doc and "false_pass_at_boundary" in receipt_doc:
        fp, sims_ = receipt_doc["false_pass_at_boundary"], receipt_doc["sims"]
        if fp > alpha + 2 * math.sqrt(alpha * (1 - alpha) / max(sims_, 1)):
            checks.append({"id": "RECEIPT_ABOVE_TARGET", "status": "warn",
                           "message": f"this design wrongly approves a {100 * proto.margin:.0f}-point regression "
                                      f"{100 * fp:.1f}% of the time, above the {100 * alpha:.1f}% target (pass rates "
                                      "near 0 or 100% skew the interval); more repeats or cases bring it down"})
    if truth:
        pass  # no AI grader, so no calibration to miss or go stale
    elif calib_status == "stale":
        checks.append({"id": "CALIBRATION_STALE", "status": "fail" if method == "rg" else "warn",
                       "message": "the grader changed since calibration (model, rubric, prompt or function); "
                                  "re-run `calibragate calibrate`"})
    elif calib_status == "missing" and method != "ppi":
        checks.append({"id": "CALIBRATION_MISSING", "status": "warn",
                       "message": "no human labels: the AI grader's accuracy is unknown, so this result is advisory"})
    if quality is not None and not truth:
        if not math.isnan(quality.kappa) and quality.kappa < proto.min_kappa:
            checks.append({"id": "JUDGE_AGREEMENT_LOW", "status": "fail",
                           "message": f"Cohen's κ = {quality.kappa:.2f} < {proto.min_kappa:.2f} against human labels"})
        else:
            checks.append({"id": "JUDGE_AGREEMENT", "status": "pass",
                           "message": f"κ = {quality.kappa:.2f}, sensitivity {quality.q1:.0%}, "
                                      f"specificity {quality.q0:.0%} (m = {quality.n})"})
        if quality.youden_ci[0] < proto.min_youden:
            checks.append({"id": "JUDGE_WEAK", "status": "warn",
                           "message": f"Youden's J lower bound {quality.youden_ci[0]:.2f} < {proto.min_youden:.2f}: "
                                      "corrections will have wide intervals"})
    if unsure["base"] or unsure["cand"]:
        checks.append({"id": "LABELS_UNSURE", "status": "warn",
                       "message": f"{unsure['base'] + unsure['cand']} label(s) marked '?' count at their worst case "
                                  "for each test (pass before and fail after when testing safety; the reverse when "
                                  "testing for a regression)"})
    if (skipped["base"] or skipped["cand"]) and not graded:
        if not truth:
            checks.append({"id": "LABELS_SKIPPED", "status": "warn",
                           "message": f"{skipped['base'] + skipped['cand']} answers were drawn for a person to grade; none "
                                      "is graded yet. Continue with `calibragate label`"})
    elif skipped["base"] or skipped["cand"]:
        widen = (interval_effect or {}).get("widening_from_skips", 0.0)
        checks.append({"id": "LABELS_SKIPPED", "status": "warn",
                       "message": f"{skipped['base'] + skipped['cand']} drawn item(s) were never labelled; they count "
                                  f"at their worst case both ways, widening the interval by {100 * widen:.1f} pts. "
                                  "Finish them with `calibragate label` (it resumes)"})

    def weighted_quality(pairs: list[tuple[int, int, float]]) -> JudgeQuality | None:
        if len(pairs) < 6:
            return None
        h, j, w = zip(*pairs, strict=True)
        return judge_quality(h, j, alpha2, weights=np.array(w))

    q_base_s, q_cand_s = weighted_quality(base_pairs), weighted_quality(cand_pairs)
    dj = None
    if q_base_s and q_cand_s and q_base_s.m0 and q_base_s.m1 and q_cand_s.m0 and q_cand_s.m1:
        dj = delta_youden(q_base_s, q_cand_s, alpha2)
        # TOST: "no significant shift" is not evidence of no shift. Equivalence within ±0.10 must be shown before
        # one shared calibration may correct both versions (relevant to the shared-calibration estimator).
        dj["tost_delta"] = 0.10
        dj["equivalent"] = bool(dj["lo"] > -0.10 and dj["hi"] < 0.10)
        if dj["lo"] > 0 or dj["hi"] < 0:
            checks.append({"id": "JUDGE_SHIFT", "status": "warn",
                           "message": f"the grader's accuracy differs between versions (ΔJ = {dj['delta']:+.2f}, "
                                      f"CI [{dj['lo']:+.2f}, {dj['hi']:+.2f}]); shared-calibration corrections are not "
                                      "trustworthy here" + ("" if method == "ppi" else " — collect sampled labels")})
    probes, probes_how = _probes(cfg, judge, [t for c in paired for t in cand_cases[c]], verdicts)
    if probes and "error" not in probes:
        when = " (cached for this grader)" if probes_how == "cached" else ""
        if probes["drift"]:
            checks.append({"id": "JUDGE_DRIFT_DETECTED", "status": "fail",
                           "message": f"grader flipped on invariance probes{when}: {describe_probes(probes)} "
                                      f"(tolerance {probes['max_flip_rate']:.0%})"})
        else:
            checks.append({"id": "JUDGE_PROBES", "status": "pass",
                           "message": f"invariance probes held{when}: {describe_probes(probes)}"})
    elif probes_how == "unavailable":
        checks.append({"id": "JUDGE_PROBES", "status": "warn",
                       "message": "invariance probes not run: no cached probe verdicts for this grader (offline)"})
    drift = _serving_drift(base, cand)
    if drift:
        checks.append({"id": "ENVIRONMENT_DRIFT", "status": "warn",
                       "message": "the provider served a different model snapshot between the two recordings ("
                                  + "; ".join(drift[:3]) + "): part of the difference may not be your change"})

    # 7. contracts
    contract_path = cfg.contract
    if not (contract_path and Path(contract_path).exists()):  # auto-detect a mined contract at the usual places
        root = Path(cfg.path).resolve().parent if cfg.path else Path.cwd()
        for guess in (root / "contract.yaml", root / "evals" / "contract.yaml", root.parent / "contract.yaml"):
            if guess.exists():
                contract_path = str(guess)
                break
    if base.meta.get("imported_from") and cand.meta.get("imported_from"):
        contract_path = None  # a table of results holds no steps, so behaviour rules cannot be checked against it
    contract_doc = contract_mod.load(contract_path) if contract_path and Path(contract_path).exists() else None
    cfg = replace(cfg, contract=contract_path)
    contract_part: dict[str, Any] = {"path": cfg.contract, "present": contract_doc is not None}
    new_errors: list[dict[str, Any]] = []
    viol_b: dict[tuple[str, int], list[contract_mod.Violation]] = {}
    viol_c: dict[tuple[str, int], list[contract_mod.Violation]] = {}
    if contract_doc:
        viol_b = contract_mod.check_run(base, contract_doc)
        viol_c = contract_mod.check_run(cand, contract_doc)
        base_rules: defaultdict[str, set[str]] = defaultdict(set)
        for (c, _r), vs in viol_b.items():
            base_rules[c].update(v.rule for v in vs)
        for (c, r), vs in viol_c.items():
            for v in vs:
                if v.severity == "error" and v.rule not in base_rules[c]:
                    new_errors.append({"case_id": c, "repeat": r, "rule": v.rule, "message": v.message, "span": v.span})
        contract_part.update(base=contract_mod.summarize(viol_b), cand=contract_mod.summarize(viol_c),
                             new_errors=new_errors[:200], new_error_cases=len({e["case_id"] for e in new_errors}))
    shift_sev = ((contract_doc or {}).get("tools") or {}).get("severity", {}).get("usage_shift", "warn") \
        if contract_doc else "warn"
    shifts = tool_usage_shift(base_cases, cand_cases, paired, alpha2)
    contract_part["usage_shift"] = {"severity": shift_sev, "tools": shifts}
    shift_fail = [x for x in shifts if x["significant"]] if shift_sev == "error" else []

    # 8. cases
    cases_out = []
    traces_out: dict[str, Any] = {}
    status_count: Counter = Counter()
    for c in paired:
        bt, ct = base_cases[c], cand_cases[c]
        bp = [verdicts[t.trace_id].passed for t in bt]
        cp = [verdicts[t.trace_id].passed for t in ct]
        rb, rc = sum(bp) / len(bp), sum(cp) / len(cp)
        status = ("regressed" if rc < rb and rc < 0.5 <= rb else "improved" if rc > rb and rb < 0.5 <= rc
                  else "flaky" if 0 < rb < 1 or 0 < rc < 1 else "same_pass" if rb == 1 else "same_fail")
        status_count[status] += 1
        b_rep = next((t for t in bt if verdicts[t.trace_id].passed), bt[0])
        c_rep = next((t for t in ct if not verdicts[t.trace_id].passed), ct[0])
        pairs = align(b_rep, c_rep)
        fd = first_divergence(pairs)
        cv = [v for t in ct for v in viol_c.get((t.case_id, t.repeat), [])]
        case_new = [e for e in new_errors if e["case_id"] == c]

        def human_of(t: Trace) -> int | None:
            labs = by_key.get(t.item_key)
            return labs[-1].human if labs else None

        cases_out.append({
            "case_id": c, "input": _short(bt[0].input, 600), "expected": _short(bt[0].expected, 600)
            if bt[0].expected is not None else None, "status": status,
            "base": {"rate": rb, "verdicts": [{**verdicts[t.trace_id].as_dict(), "repeat": t.repeat,
                                               "human": human_of(t)} for t in bt]},
            "cand": {"rate": rc, "verdicts": [{**verdicts[t.trace_id].as_dict(), "repeat": t.repeat,
                                               "human": human_of(t)} for t in ct]},
            "violations": [{"rule": v.rule, "severity": v.severity, "message": v.message, "span": v.span}
                           for v in cv][:20],
            "new_errors": len(case_new),
            "first_divergence": fd.cand_addr or fd.base_addr if fd else None,
            "tokens": [sum(b_rep.tokens), sum(c_rep.tokens)], "latency": [b_rep.latency_ms, c_rep.latency_ms],
        })
        if status != "same_pass" or case_new or len(traces_out) < 25:
            traces_out[c] = {
                "base": trace_view(b_rep), "cand": trace_view(c_rep),
                "pairs": [{"b": p.base.span_id if p.base else None, "c": p.cand.span_id if p.cand else None,
                           "status": p.status, "depth": p.depth, "label": p.label, "site": p.site,
                           "addr": p.cand_addr or p.base_addr} for p in pairs],
            }

    # 9. outcome
    reasons: list[str] = []
    contract_fail = bool(new_errors or shift_fail)
    if new_errors:
        reasons.append(f"{contract_part['new_error_cases']} case(s) break error-level contract rules that held on "
                       "the baseline")
    for x in shift_fail:
        reasons.append(f"tool '{x['tool']}' usage shifted {x['base']:.0%} → {x['cand']:.0%} of runs")
    if protocol_diff is not None and protocol_diff.judge_swap:
        checks.append({"id": "JUDGE_SWAP", "status": "warn",
                       "message": "the grader changed (" + "; ".join(protocol_diff.judge_swap[:3]) + "). A grader swap "
                       "is not a rule change, but the old grader's calibration only carries over once an anchor audit "
                       "shows it transfers (`cg x judge-swap`)."})
    judge_fail = [c for c in checks if c["status"] == "fail"]
    reasons += [c["message"] for c in judge_fail]
    changed = bool(protocol_diff and protocol_diff.changed)
    if changed:
        reasons += [f"protocol: {r}" for r in protocol_diff.reasons]  # type: ignore[union-attr]
    governance: list[str] = []
    if proto.require_codeowners and ctx.get("codeowners") is False:
        governance.append(f"the '{proto.profile}' profile needs a CODEOWNERS entry covering the grading rules "
                          "(evals/); without it anyone with write access can change them")
    if proto.require_signed and ctx.get("signed") is False:
        governance.append(f"the '{proto.profile}' profile needs signed verdict records (`--sign`, Actions OIDC)")
    reasons += governance
    grace = _grace(proto, ctx)
    stat = decision.verdict
    if stat == "REGRESSION":
        outcome = "REGRESSION"
    elif contract_fail:
        outcome = "CONTRACT_VIOLATION"
    elif judge_fail:
        outcome = "JUDGE_UNTRUSTED"
    elif changed or governance:
        outcome = "PROTOCOL_CHANGE"
    elif stat == "INCONCLUSIVE" and calibrated:
        outcome = "NOT_ENOUGH_EVIDENCE"
    elif not calibrated:
        block = proto.zero_labels == "block" or grace["expired"]
        outcome = "JUDGE_UNTRUSTED" if block else "ADVISORY"
        if outcome == "JUDGE_UNTRUSTED" and grace["expired"] and proto.zero_labels != "block":
            reasons.append(f"the {proto.grace_days}-day grace period for an unlabelled grader ended on "
                           f"{grace['ends']}; label a few answers (`calibragate label`) to unblock")
        elif outcome == "JUDGE_UNTRUSTED":
            reasons.append(f"the '{proto.profile}' profile needs a human-checked grader, but this verdict rests on "
                           "raw AI-grader verdicts (no usable labels or calibration)")
    else:
        outcome = "PASS"
    # 9b. the decision hierarchy: secondaries behind the primary (gatekept, BH), Pareto IUT, traffic (report-only)
    from . import hierarchy

    secondary_doc = hierarchy.secondaries(base, cand, proto.secondary, alpha, outcome if outcome != "ADVISORY"
                                          or stat != "PASS" else "PASS", cfg.pricing or DEFAULT_PRICING)
    if secondary_doc["blocking"] and outcome in ("PASS", "ADVISORY"):
        outcome = "REGRESSION"
        reasons += [f"secondary endpoint: {x}" for x in secondary_doc["blocking"]]
    weights = _case_weights(cfg)
    traffic = None
    if weights:
        deltas = {c: float(np.mean([verdicts[t.trace_id].passed for t in cand_cases[c]]))
                  - float(np.mean([verdicts[t.trace_id].passed for t in base_cases[c]])) for c in paired}
        traffic = hierarchy.traffic_estimate(deltas, weights, alpha)
    fail_on = set(proto.fail_on)
    blocking = {
        "PASS": False, "ADVISORY": False, "PROTOCOL_CHANGE": True,
        "REGRESSION": "regression" in fail_on, "CONTRACT_VIOLATION": "contract" in fail_on,
        "JUDGE_UNTRUSTED": "judge" in fail_on or (not calibrated and (proto.zero_labels == "block"
                                                                     or grace["expired"])),
        "NOT_ENOUGH_EVIDENCE": proto.inconclusive == "block" or "inconclusive" in fail_on,
    }[outcome]
    exit_code = EXIT[outcome] if blocking else (0 if outcome == "PASS" else EXIT["ADVISORY"])
    certifying = outcome == "PASS" and calibrated and not changed
    plain = {
        "PASS": decision.plain,
        "REGRESSION": decision.plain if stat == "REGRESSION" else "Worse: see the reasons below.",
        "NOT_ENOUGH_EVIDENCE": decision.plain,
        "CONTRACT_VIOLATION": "The agent broke a rule it followed before (see below), whatever the pass rate says.",
        "JUDGE_UNTRUSTED": "The AI grader can't be trusted for this change, so no verdict was certified.",
        "PROTOCOL_CHANGE": "This PR changes the code that grades it, so its pass rate proves nothing; a code owner has to "
                           "approve the new grader." if any("grader's code changed" in x for x in reasons) else
                           "This PR changes how it is graded. It was graded under main's rules instead; a code owner "
                           "has to approve the rule change.",
        "ADVISORY": (decision.plain.replace("Safe to merge", "Looks fine") if stat == "PASS" else decision.plain)
                    + " No human has checked the AI grader yet, so this is advisory, not a certified verdict"
                    + (f" (grace period until {grace['ends']})." if grace["ends"] and cfg.path else "."),
    }[outcome]

    def run_info(run: RunSet, cases: dict[str, list[Trace]]) -> dict[str, Any]:
        reps_ = Counter(len(v) for v in cases.values())
        return {"label": run.label, "run_id": run.run_id, "meta": run.meta, "traces": len(run.traces),
                "cases": len(cases), "repeats": reps_.most_common(1)[0][0] if reps_ else 0}

    decision_dict = {"verdict": stat, "reason": decision.reason, "plain": decision.plain, "margin": proto.margin,
                     "next_action": decision.next_action}
    if decision.next_action and decision.next_action.get("type") == "add_cases":
        decision_dict["needed_cases"] = decision.next_action["quantity"]
    return {
        "tool": {"name": "calibragate", "version": __version__},
        "title": cfg.title, "created": time.time(),
        "base": run_info(base, base_cases), "cand": run_info(cand, cand_cases),
        "cases_paired": n, "cases_only_base": only_base, "cases_only_cand": only_cand,
        "alpha": alpha, "alpha_nominal": proto.alpha, "look": look, "margin": proto.margin, "floor": proto.floor,
        "estimand": proto.estimand, "profile": proto.profile, "grace": grace, "sensitivity_bound": robust,
        "governance": governance,
        "method": method, "method_reason": method_reason, "calibrated": calibrated, "exact": truth,
        "resolution": {"half_width": delta.estimate - delta.lo, "too_coarse": bool(delta.estimate - delta.lo > proto.margin)},
        "estimates": {k: v.as_dict() for k, v in est.items()},
        "estimate": {"base": base_est.as_dict(), "cand": cand_est.as_dict(), "delta": delta.as_dict()},
        "decision": decision_dict,
        "verdict": outcome, "blocking": reasons if blocking else [], "exit_code": exit_code,
        "secondary_endpoints": secondary_doc, "traffic": traffic,
        "outcome": {"outcome": outcome, "certifying": certifying, "blocking": blocking, "reasons": reasons,
                    "next_action": decision.next_action, "plain_language": plain},
        "protocol": {"digest": proto.digest, "source": proto.source, "layout": proto.layout,
                     "read_from": f"merge-base {protocol_diff.commit[:12]}" if protocol_diff and protocol_diff.base_files
                     else "working tree", "changed_in_this_change": changed,
                     "reasons": protocol_diff.reasons if protocol_diff else [], "rules": proto.as_dict()},
        "receipt": receipt_doc,
        "judge": {
            "fingerprint": judge.fp, "type": cfg.judge.type, "model": {"llm": cfg.judge.model, "python": cfg.judge.function}.get(
                cfg.judge.type, "the results file's own pass/fail"), "calls": judge.calls,
            "graded_by": cfg.judge.graded_by or ("code" if cfg.judge.exact else ""),
            "calibration": {"status": calib_status, "quality": quality.as_dict() if quality else None},
            "sample_quality": {"base": q_base_s.as_dict() if q_base_s else None,
                               "cand": q_cand_s.as_dict() if q_cand_s else None, "delta_j": dj},
            "labels": {"base": m_base, "cand": m_cand, "total": len(labels), "unsure": unsure, "skipped": skipped,
                       "interval_effect": interval_effect},
            "probes": probes, "probes_run": probes_how, "checks": checks,
        },
        "contract": contract_part,
        "metrics": {"base": run_metrics(base, cfg.pricing or DEFAULT_PRICING),
                    "cand": run_metrics(cand, cfg.pricing or DEFAULT_PRICING)},
        "case_status": dict(status_count),
        "cases": cases_out, "traces": traces_out,
        "blame": blame,
    }
