"""Compare a candidate run with a baseline run and decide.

Everything the report shows comes from the dict `evaluate` returns (also written as result.json), so the HTML,
the Markdown PR comment and the exit code can never disagree.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import __version__
from . import contract as contract_mod
from .align import align, first_divergence
from .judge import Judge, JudgeConfig, Verdict, run_probes
from .labels import Label, load_labels
from .model import RunSet, Span, Trace, text_of
from .stats import (
    ArmData,
    Estimate,
    JudgeQuality,
    decide,
    delta_youden,
    judge_quality,
    lang_reiczigel,
    ppi_arm,
    ppi_delta,
    raw_arm,
    raw_delta,
    rg_delta,
    z_value,
)

DEFAULT_PRICING = {  # USD per million tokens; override in calibragate.yaml
    "claude-opus-5-5": {"input": 4.0, "output": 20.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}

EXIT = {"PASS": 0, "REGRESSION": 1, "INCONCLUSIVE": 2, "JUDGE": 3}


@dataclass
class GateConfig:
    margin: float = 0.03
    alpha: float = 0.05
    floor: float | None = None
    method: str = "auto"  # auto | ppi | rg | raw
    min_labels: int = 8
    fail_on: list[str] = field(default_factory=lambda: ["regression", "contract", "judge"])
    min_kappa: float = 0.6
    min_youden: float = 0.4
    probes: bool = True


def _gate_config(values: dict[str, Any], path: Any) -> GateConfig:
    """Build the gate settings, rejecting unknown keys and values of the wrong type with a readable error."""
    defaults = GateConfig()
    out: dict[str, Any] = {}
    for key, value in values.items():
        if key not in GateConfig.__dataclass_fields__:
            raise ValueError(f"{path}: unknown gate setting '{key}'")
        default = getattr(defaults, key)
        ok = (value is None and key == "floor") or (
            isinstance(value, bool) if isinstance(default, bool) else
            isinstance(value, (int, float)) and not isinstance(value, bool) if isinstance(default, (int, float))
            or key == "floor" else isinstance(value, type(default)))
        if not ok:
            raise ValueError(f"{path}: gate.{key} should be {type(default).__name__ if default is not None else 'a number'}"
                             f", got {value!r}")
        out[key] = value
    return GateConfig(**out)


@dataclass
class Config:
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    contract: str | None = None
    calibration: str | None = ".calibragate/calibration.json"
    labels: str | None = "labels.jsonl"
    judgments: str | None = ".calibragate/judgments.jsonl"
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    title: str = ""

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        data: dict[str, Any] = {}
        if path and Path(path).exists():
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        gate = dict(data.get("gate") or {})
        health = gate.pop("judge_health", {}) or {}
        gate.update({k: v for k, v in health.items() if k in ("min_kappa", "min_youden")})
        cfg = cls(judge=JudgeConfig.from_dict(data.get("judge")), gate=_gate_config(gate, path),
                  pricing=data.get("pricing") or {}, title=data.get("title", ""))
        base_dir = Path(path).resolve().parent if path and Path(path).exists() else Path.cwd()
        for key in ("contract", "calibration", "labels", "judgments"):
            if key in data:
                setattr(cfg, key, data[key])
        for key in ("contract", "calibration", "labels", "judgments"):  # paths are relative to the config file
            value = getattr(cfg, key)
            if value and not Path(value).is_absolute():
                setattr(cfg, key, str(base_dir / value))
        return cfg


# --------------------------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------------------------
def calibrate(judge: Judge, labels: list[Label], out: str | Path | None = None) -> dict[str, Any]:
    """Judge every calibration-labelled item and measure the judge against the humans."""
    usable = [lab for lab in labels if lab.output or lab.output == ""]
    human, pred, weights = [], [], []
    disagreements = []
    for lab in usable:
        v = judge.judge(lab.input, lab.output, lab.expected)
        human.append(lab.human)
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
def _pct(values: list[float], q: float) -> float:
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


def evaluate(base: RunSet, cand: RunSet, cfg: Config, judge: Judge | None = None,
             labels: list[Label] | None = None, blame: dict[str, Any] | None = None,
             progress: Any = None) -> dict[str, Any]:
    gate = cfg.gate
    judge = judge or Judge(cfg.judge, cfg.judgments)
    labels = labels if labels is not None else load_labels(cfg.labels)
    _distinct_labels(base, cand)
    base_cases, cand_cases = base.by_case(), cand.by_case()
    paired = [c for c in base.case_ids if c in cand_cases]
    only_base = [c for c in base.case_ids if c not in cand_cases]
    only_cand = [c for c in cand.case_ids if c not in base_cases]
    if len(paired) < 2:
        raise ValueError("need at least two cases present in both runs")
    idx = {c: i for i, c in enumerate(paired)}
    n = len(paired)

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

    def arm(run: RunSet, cases: dict[str, list[Trace]]) -> tuple[ArmData, np.ndarray, list[tuple[int, int]]]:
        rows_case, f, xi, pi, y, judged_pairs = [], [], [], [], [], []
        for c in paired:
            for t in cases[c]:
                rows_case.append(idx[c])
                v = verdicts[t.trace_id]
                f.append(1.0 if v.passed else 0.0)
                # a sampled label belongs to exactly one item of exactly one run (inclusion probabilities are
                # per item); calibration labels and labels from other runs never enter the PPI estimator
                sample = [lab for lab in by_key.get(t.item_key, []) if lab.run_id == run.run_id and lab.pi
                          and lab.case_id == t.case_id and lab.repeat == t.repeat]
                if sample:
                    xi.append(1)
                    pi.append(float(sample[-1].pi or 1.0))
                    y.append(sample[-1].human)
                    # judge accuracy on this version, inverse-probability weighted: the sample over-draws the
                    # items the judge is likely to get wrong, so unweighted rates would be biased
                    judged_pairs.append((sample[-1].human, int(v.passed), 1.0 / float(sample[-1].pi or 1.0)))
                else:
                    xi.append(0)
                    pi.append(1.0)
                    y.append(0)
        data = ArmData(np.array(rows_case), np.array(f), np.array(xi), np.array(pi), np.array(y, dtype=float))
        sums = np.bincount(data.case, weights=data.f, minlength=n)
        counts = np.bincount(data.case, minlength=n)
        return data, sums / np.maximum(counts, 1), judged_pairs

    base_arm, base_means, base_pairs = arm(base, base_cases)
    cand_arm, cand_means, cand_pairs = arm(cand, cand_cases)
    m_base, m_cand = int(base_arm.labelled.sum()), int(cand_arm.labelled.sum())

    # 3. calibration
    calib_doc = None
    calib_status = "missing"
    quality: JudgeQuality | None = None
    if cfg.calibration and Path(cfg.calibration).exists():
        calib_doc = json.loads(Path(cfg.calibration).read_text(encoding="utf-8"))
        if calib_doc.get("fingerprint") == judge.fp:
            calib_status = "current"
            quality = _quality_from(calib_doc)
        else:
            calib_status = "stale"

    # 4. estimates
    est: dict[str, Estimate] = {
        "raw_base": raw_arm(base_means, gate.alpha), "raw_cand": raw_arm(cand_means, gate.alpha),
        "raw_delta": raw_delta(base_means, cand_means, gate.alpha),
    }
    if quality is not None and quality.m0 and quality.m1:
        p_b = float(base_arm.f.mean())
        p_c = float(cand_arm.f.mean())
        est["rg_base"] = lang_reiczigel(p_b, n, quality.q0, quality.m0, quality.q1, quality.m1, gate.alpha)
        est["rg_cand"] = lang_reiczigel(p_c, n, quality.q0, quality.m0, quality.q1, quality.m1, gate.alpha)
        est["rg_delta"] = rg_delta(base_means, cand_means, quality, gate.alpha)
    if m_base >= gate.min_labels and m_cand >= gate.min_labels:
        est["ppi_base"] = ppi_arm(base_arm, n, gate.alpha)
        est["ppi_cand"] = ppi_arm(cand_arm, n, gate.alpha)
        est["ppi_delta"] = ppi_delta(base_arm, cand_arm, n, gate.alpha)

    method = gate.method
    if method == "auto":
        method = "ppi" if "ppi_delta" in est else "rg" if "rg_delta" in est else "raw"
    if f"{method}_delta" not in est:
        method_reason = f"requested method '{method}' is unavailable; fell back to raw"
        method = "raw"
    else:
        method_reason = {
            "ppi": f"per-version PPI++ with {m_base} + {m_cand} human labels sampled from these runs; does not assume "
                   "the judge errs the same way on both versions",
            "rg": f"Rogan–Gladen with a shared calibration set (m0={quality.m0}, m1={quality.m1}); assumes the judge's "
                  "error rates transfer to both versions" if quality else "",
            "raw": "no current calibration and too few sampled labels: the judge's verdicts are used as truth "
                   "(uncalibrated)",
        }[method]
    delta, cand_est, base_est = est[f"{method}_delta"], est[f"{method}_cand"], est[f"{method}_base"]
    decision = decide(delta, gate.margin, n, gate.floor, cand_est, labels=m_base + m_cand or None)

    # 5. judge health
    checks: list[dict[str, Any]] = []
    if calib_status == "stale":
        checks.append({"id": "CALIBRATION_STALE", "status": "fail" if method == "rg" else "warn",
                       "message": "the judge changed since calibration (model, rubric, prompt or function); "
                                  "re-run `calibragate calibrate`"})
    elif calib_status == "missing":
        checks.append({"id": "CALIBRATION_MISSING", "status": "warn",
                       "message": "no calibration set: the judge's sensitivity and specificity are unknown"})
    if quality is not None:
        if not math.isnan(quality.kappa) and quality.kappa < gate.min_kappa:
            checks.append({"id": "JUDGE_AGREEMENT_LOW", "status": "fail",
                           "message": f"Cohen's κ = {quality.kappa:.2f} < {gate.min_kappa:.2f} against human labels"})
        else:
            checks.append({"id": "JUDGE_AGREEMENT", "status": "pass",
                           "message": f"κ = {quality.kappa:.2f}, sensitivity {quality.q1:.0%}, "
                                      f"specificity {quality.q0:.0%} (m = {quality.n})"})
        if quality.youden_ci[0] < gate.min_youden:
            checks.append({"id": "JUDGE_WEAK", "status": "warn",
                           "message": f"Youden's J lower bound {quality.youden_ci[0]:.2f} < {gate.min_youden:.2f}: "
                                      "corrections will have wide intervals"})
    def weighted_quality(pairs: list[tuple[int, int, float]]) -> JudgeQuality | None:
        if len(pairs) < 6:
            return None
        h, j, w = zip(*pairs, strict=True)
        return judge_quality(h, j, gate.alpha, weights=np.array(w))

    q_base_s, q_cand_s = weighted_quality(base_pairs), weighted_quality(cand_pairs)
    dj = None
    if q_base_s and q_cand_s and q_base_s.m0 and q_base_s.m1 and q_cand_s.m0 and q_cand_s.m1:
        dj = delta_youden(q_base_s, q_cand_s, gate.alpha)
        if dj["lo"] > 0 or dj["hi"] < 0:
            checks.append({"id": "JUDGE_SHIFT", "status": "warn",
                           "message": f"the judge's accuracy differs between versions (ΔJ = {dj['delta']:+.2f}, "
                                      f"CI [{dj['lo']:+.2f}, {dj['hi']:+.2f}]); shared-calibration corrections are not "
                                      "trustworthy here" + ("" if method == "ppi" else " — collect sampled labels")})
    probes = None
    if gate.probes:
        probes = run_probes(judge, [t for c in paired for t in cand_cases[c]], verdicts)
        if probes.drift:
            checks.append({"id": "JUDGE_DRIFT_DETECTED", "status": "fail",
                           "message": f"judge flipped on invariance probes: verbosity {probes.verbosity_rate:.0%}, "
                                      f"consistency {probes.consistency_rate:.0%} "
                                      f"(tolerance {probes.max_flip_rate:.0%})"})
        else:
            checks.append({"id": "JUDGE_PROBES", "status": "pass",
                           "message": f"invariance probes held: verbosity {probes.verbosity_flips}/{probes.verbosity_n} "
                                      f"flips, consistency {probes.consistency_flips}/{probes.consistency_n}"})

    # 6. contracts
    contract_doc = contract_mod.load(cfg.contract) if cfg.contract and Path(cfg.contract).exists() else None
    contract_part: dict[str, Any] = {"path": cfg.contract, "present": contract_doc is not None}
    new_errors: list[dict[str, Any]] = []
    viol_b: dict[tuple[str, int], list[contract_mod.Violation]] = {}
    viol_c: dict[tuple[str, int], list[contract_mod.Violation]] = {}
    if contract_doc:
        viol_b = contract_mod.check_run(base, contract_doc)
        viol_c = contract_mod.check_run(cand, contract_doc)
        base_rules = defaultdict(set)
        for (c, _r), vs in viol_b.items():
            base_rules[c].update(v.rule for v in vs)
        for (c, r), vs in viol_c.items():
            for v in vs:
                if v.severity == "error" and v.rule not in base_rules[c]:
                    new_errors.append({"case_id": c, "repeat": r, "rule": v.rule, "message": v.message, "span": v.span})
        contract_part.update(base=contract_mod.summarize(viol_b), cand=contract_mod.summarize(viol_c),
                             new_errors=new_errors[:200], new_error_cases=len({e["case_id"] for e in new_errors}))

    # 6b. behaviour shift: tools the agent stopped (or started) using, run-level and paired by case
    shift_sev = ((contract_doc or {}).get("tools") or {}).get("severity", {}).get("usage_shift", "warn") \
        if contract_doc else "warn"
    shifts = tool_usage_shift(base_cases, cand_cases, paired, gate.alpha)
    contract_part["usage_shift"] = {"severity": shift_sev, "tools": shifts}
    shift_fail = [x for x in shifts if x["significant"]] if shift_sev == "error" else []

    # 7. cases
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
        # representative pair for the diff view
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

    # 8. overall verdict
    blocking = []
    overall = decision.verdict
    contract_fail = bool(new_errors or shift_fail) and "contract" in gate.fail_on
    if contract_fail:
        if new_errors:
            blocking.append(f"{contract_part['new_error_cases']} case(s) break error-level contract rules that held on "
                            "the baseline")
        for x in shift_fail:
            blocking.append(f"tool '{x['tool']}' usage shifted {x['base']:.0%} → {x['cand']:.0%} of runs")
        overall = "REGRESSION"
    judge_fail = [c for c in checks if c["status"] == "fail"]
    if judge_fail and "judge" in gate.fail_on:
        blocking.extend(c["message"] for c in judge_fail)
    if overall == "REGRESSION":
        exit_code = EXIT["REGRESSION"]
    elif judge_fail and "judge" in gate.fail_on:
        exit_code = EXIT["JUDGE"]
    elif overall == "INCONCLUSIVE" and "inconclusive" in gate.fail_on:
        exit_code = EXIT["INCONCLUSIVE"]
    else:
        exit_code = 0

    def run_info(run: RunSet, cases: dict[str, list[Trace]]) -> dict[str, Any]:
        reps = Counter(len(v) for v in cases.values())
        return {"label": run.label, "run_id": run.run_id, "meta": run.meta, "traces": len(run.traces),
                "cases": len(cases), "repeats": reps.most_common(1)[0][0] if reps else 0}

    return {
        "tool": {"name": "calibragate", "version": __version__},
        "title": cfg.title, "created": time.time(),
        "base": run_info(base, base_cases), "cand": run_info(cand, cand_cases),
        "cases_paired": n, "cases_only_base": only_base, "cases_only_cand": only_cand,
        "alpha": gate.alpha, "margin": gate.margin, "floor": gate.floor,
        "method": method, "method_reason": method_reason,
        "estimates": {k: v.as_dict() for k, v in est.items()},
        "estimate": {"base": base_est.as_dict(), "cand": cand_est.as_dict(), "delta": delta.as_dict()},
        "decision": decision.as_dict(),
        "verdict": overall, "blocking": blocking, "exit_code": exit_code,
        "judge": {
            "fingerprint": judge.fp, "type": cfg.judge.type, "model": cfg.judge.model if cfg.judge.type == "llm"
            else cfg.judge.function, "calls": judge.calls,
            "calibration": {"status": calib_status, "quality": quality.as_dict() if quality else None},
            "sample_quality": {"base": q_base_s.as_dict() if q_base_s else None,
                               "cand": q_cand_s.as_dict() if q_cand_s else None, "delta_j": dj},
            "labels": {"base": m_base, "cand": m_cand, "total": len(labels)},
            "probes": probes.as_dict() if probes else None, "checks": checks,
        },
        "contract": contract_part,
        "metrics": {"base": run_metrics(base, cfg.pricing or DEFAULT_PRICING),
                    "cand": run_metrics(cand, cfg.pricing or DEFAULT_PRICING)},
        "case_status": dict(status_count),
        "cases": cases_out, "traces": traces_out,
        "blame": blame,
    }
