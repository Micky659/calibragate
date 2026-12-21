"""Behavioural contracts mined from passing runs, checked deterministically on every run.

`mine` learns, from N runs that passed:

* the tool-transition graph (which tool may follow which, including START and END), with edge support;
* precedence invariants that held in every run (`search_kb` always precedes `issue_refund`);
* tools that every run used, and the most times any run called each tool (loop bound);
* a JSON schema for each tool's arguments and for the final output (when it is JSON);
* budgets for tokens, latency, tool calls and model calls: a distribution-free upper tolerance bound
  (the k-th largest of N observations, so a fresh run from the same distribution exceeds it with
  probability at most 1/(N+1)), widened by a slack factor;
* the citation rule, if the outputs cite sources: every cited id must appear in a tool result of that run.

The contract is plain YAML, meant to be read and edited. Every rule has a severity: `error` fails the
gate, `warn` is reported.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from .model import RunSet, Trace, canonical_json, text_of

START, END = "START", "END"
DEFAULT_CITATION = r"\[(?:doc|source|ref)[:# ]?([A-Za-z0-9_\-\.]+)\]"


def _tool_seq(t: Trace) -> list[str]:
    return [str(s.attributes.get("gen_ai.tool.name")) for s in t.tool_calls()]


def _schema_of(values: list[Any], depth: int = 0) -> dict[str, Any]:
    """Smallest JSON schema covering all values (types, required keys, small enums of strings are NOT inferred:
    they overfit test data)."""
    types = set()
    for v in values:
        if v is None:
            types.add("null")
        elif isinstance(v, bool):
            types.add("boolean")
        elif isinstance(v, int):
            types.add("integer")
        elif isinstance(v, float):
            types.add("number")
        elif isinstance(v, str):
            types.add("string")
        elif isinstance(v, list):
            types.add("array")
        elif isinstance(v, dict):
            types.add("object")
    if {"integer", "number"} <= types:
        types.discard("integer")
    schema: dict[str, Any] = {"type": sorted(types)[0] if len(types) == 1 else sorted(types)}
    if depth >= 3:
        return schema
    objs = [v for v in values if isinstance(v, dict)]
    if objs and types == {"object"}:
        keys = set().union(*(o.keys() for o in objs))
        schema["properties"] = {k: _schema_of([o[k] for o in objs if k in o], depth + 1) for k in sorted(keys)}
        required = sorted(k for k in keys if all(k in o for o in objs))
        if required:
            schema["required"] = required
    arrs = [x for v in values if isinstance(v, list) for x in v]
    if arrs and types == {"array"}:
        schema["items"] = _schema_of(arrs, depth + 1)
    return schema


def validate(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Tiny JSON-schema subset validator (type, properties, required, items)."""
    errors: list[str] = []
    t = schema.get("type")
    allowed = t if isinstance(t, list) else [t] if t else []
    actual = ("null" if value is None else "boolean" if isinstance(value, bool) else "integer" if isinstance(value, int)
              else "number" if isinstance(value, float) else "string" if isinstance(value, str)
              else "array" if isinstance(value, list) else "object" if isinstance(value, dict) else "unknown")
    ok = not allowed or actual in allowed or (actual == "integer" and "number" in allowed)
    if not ok:
        return [f"{path}: expected {'/'.join(allowed)}, got {actual}"]
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                errors.append(f"{path}: missing required key '{k}'")
        for k, sub in (schema.get("properties") or {}).items():
            if k in value:
                errors.extend(validate(value[k], sub, f"{path}.{k}"))
    if isinstance(value, list) and "items" in schema:
        for i, x in enumerate(value[:50]):
            errors.extend(validate(x, schema["items"], f"{path}[{i}]"))
    return errors


def _upper_bound(values: Sequence[float], slack: float) -> float:
    """Distribution-free upper tolerance: the max of N i.i.d. runs is exceeded by a new run w.p. <= 1/(N+1)."""
    if not values:
        return 0.0
    return round(max(values) * slack, 1)


def _final_json(t: Trace) -> Any:
    root = t.root
    if root is None:
        return None
    raw = root.attributes.get("calibragate.output")
    if isinstance(raw, (dict, list)):
        return raw
    s = text_of(root.output).strip()
    if s[:1] in "[{":
        import json

        try:
            return json.loads(s)
        except ValueError:
            return None
    return None


def mine(run: RunSet, passed: set[tuple[str, int]] | None = None, slack: float = 1.25,
         min_runs: int = 5) -> dict[str, Any]:
    traces = [t for t in run.traces if not t.error and (passed is None or (t.case_id, t.repeat) in passed)]
    if len(traces) < min_runs:
        raise ValueError(f"need at least {min_runs} passing runs to mine a contract, got {len(traces)}")
    n = len(traces)
    seqs = [_tool_seq(t) for t in traces]
    tools = sorted({x for s in seqs for x in s})

    edges: Counter[tuple[str, str]] = Counter()
    for seq in seqs:
        path = [START, *seq, END]
        for a, b in set(zip(path, path[1:], strict=False)):
            edges[(a, b)] += 1
    graph: dict[str, dict[str, Any]] = {a: {} for a in [START, *tools]}
    for (a, b), c in sorted(edges.items()):
        graph.setdefault(a, {})[b] = round(c / n, 3)

    required = [x for x in tools if all(x in s for s in seqs)]
    max_calls = {x: max(s.count(x) for s in seqs) for x in tools}

    precedence = []
    for a in tools:
        for b in tools:
            if a == b:
                continue
            both = [s for s in seqs if b in s]
            if len(both) < max(3, n // 50):
                continue
            if all(a in s and s.index(a) < s.index(b) for s in both):
                precedence.append({"before": a, "after": b, "support": len(both), "severity": "error"})

    arg_schemas = {}
    for x in tools:
        vals = [s.attributes.get("gen_ai.tool.call.arguments") for t in traces for s in t.tool_calls()
                if s.attributes.get("gen_ai.tool.name") == x]
        arg_schemas[x] = _schema_of(vals)
    finals = [_final_json(t) for t in traces]
    output_schema = _schema_of(finals) if all(f is not None for f in finals) else None

    tok = [sum(t.tokens) for t in traces]
    lat = [t.latency_ms for t in traces]
    ntools = [len(t.tool_calls()) for t in traces]
    nllm = [len(t.llm_calls()) for t in traces]

    cites = [re.findall(DEFAULT_CITATION, t.output_text) for t in traces]
    citation = None
    if sum(1 for c in cites if c) >= max(3, n // 2):
        citation = {"pattern": DEFAULT_CITATION, "must_appear_in_tool_results": True,
                    "min_citations": 1 if all(cites) else 0, "severity": "error"}

    return {
        "version": 1,
        "mined_from": {"runs": n, "label": run.label, "slack": slack,
                       "note": f"budgets are the max of {n} passing runs x {slack}; a fresh run from the same "
                               f"distribution exceeds a bound with probability <= {1 / (n + 1):.3f}"},
        "tools": {
            "allowed": tools,
            "required": required,
            "max_calls": max_calls,
            "transitions": graph,
            "precedence": precedence,
            "arguments": arg_schemas,
            # per-rule severity; precedence rules carry their own
            "severity": {"allowed": "error", "required": "warn", "max_calls": "warn", "transitions": "warn",
                         "arguments": "warn", "usage_shift": "warn"},
        },
        "output": {"schema": output_schema, "severity": "error"} if output_schema else None,
        "citations": citation,
        "budgets": _budgets({"tokens": tok, "latency_ms": lat, "tool_calls": ntools, "llm_calls": nllm}, slack),
        "errors": {"agent_exception": "error", "tool_error_unhandled": "warn"},
    }


def _budgets(values: dict[str, Sequence[float]], slack: float) -> dict[str, Any]:
    """Distribution-free budgets, skipping degenerate ones: a metric that was never measured (all zero, e.g. token
    usage the SDK did not report) would otherwise become `max: 0.0` and flag every future run."""
    out: dict[str, Any] = {}
    skipped = []
    for key, vals in values.items():
        if not vals or max(vals) <= 0:
            skipped.append(key)
            continue
        bound = _upper_bound(vals, slack)
        out[key] = {"max": math.ceil(bound) if key in ("tool_calls", "llm_calls") else bound, "severity": "warn"}
    if skipped:
        out["_skipped"] = {"metrics": skipped, "why": "never measured in the baseline runs (all zero)"}
    return out


def dump(contract: dict[str, Any]) -> str:
    header = ("# CalibraGate behavioural contract. Mined from passing runs; edit freely.\n"
              "# severity: error fails the gate, warn is reported. Remove a rule to disable it.\n")
    return header + yaml.safe_dump({k: v for k, v in contract.items() if v is not None}, sort_keys=False,
                                   allow_unicode=True, width=110)


def load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class Violation:
    rule: str
    severity: str
    message: str
    case_id: str
    repeat: int = 0
    span: str = ""


def check(t: Trace, contract: dict[str, Any]) -> list[Violation]:
    out: list[Violation] = []

    def v(rule: str, sev: str, msg: str, span: str = "") -> None:
        out.append(Violation(rule, sev, msg, t.case_id, t.repeat, span))

    errors = contract.get("errors") or {}
    if t.error:
        v("agent_exception", errors.get("agent_exception", "error"), t.error[:300])
    for s in t.tool_calls():
        if s.status == "error" and errors.get("tool_error_unhandled") and t.error:
            v("tool_error_unhandled", errors["tool_error_unhandled"],
              f"{s.attributes.get('gen_ai.tool.name')} failed and the agent did not recover", s.label)

    tools = contract.get("tools") or {}
    sev_of = {"allowed": "error", "required": "warn", "max_calls": "warn",
              "transitions": tools.get("unknown_transition", "warn"), "arguments": "warn",
              **(tools.get("severity") or {})}
    seq = _tool_seq(t)
    allowed = set(tools.get("allowed") or [])
    if allowed:
        for x in sorted(set(seq) - allowed):
            v("tools.allowed", sev_of["allowed"], f"called tool '{x}', which no passing run ever used", f"execute_tool:{x}")
    for x in tools.get("required") or []:
        if x not in seq and not t.error:
            v("tools.required", sev_of["required"], f"never called '{x}', which every passing run used", f"execute_tool:{x}")
    for x, limit in (tools.get("max_calls") or {}).items():
        if seq.count(x) > limit:
            v("tools.max_calls", sev_of["max_calls"], f"called '{x}' {seq.count(x)}x (passing runs: at most {limit}x)",
              f"execute_tool:{x}")
    graph = tools.get("transitions") or {}
    if graph:
        path = [START, *seq, END]
        sev = sev_of["transitions"]
        for a, b in zip(path, path[1:], strict=False):
            if a in graph and b not in (graph.get(a) or {}) and (a in allowed or a == START) and \
                    (b in allowed or b == END):
                v("tools.transitions", sev, f"unseen transition {a} -> {b}", f"execute_tool:{b}" if b != END else "")
    for rule in tools.get("precedence") or []:
        a, b = rule["before"], rule["after"]
        if b in seq and (a not in seq or seq.index(a) > seq.index(b)):
            v("tools.precedence", rule.get("severity", "error"), f"'{b}' ran without '{a}' before it",
              f"execute_tool:{b}")
    for x, schema in (tools.get("arguments") or {}).items():
        for s in t.tool_calls():
            if s.attributes.get("gen_ai.tool.name") == x:
                errs = validate(s.attributes.get("gen_ai.tool.call.arguments"), schema)
                if errs:
                    v("tools.arguments", sev_of["arguments"], f"{x}: {errs[0]}", s.label)
                    break

    out_rule = contract.get("output") or {}
    if out_rule.get("schema") and not t.error:
        value = _final_json(t)
        errs = ["output is not JSON"] if value is None else validate(value, out_rule["schema"])
        if errs:
            v("output.schema", out_rule.get("severity", "error"), errs[0])

    cit = contract.get("citations") or {}
    if cit and not t.error:
        cited = re.findall(cit.get("pattern", DEFAULT_CITATION), t.output_text)
        if len(cited) < int(cit.get("min_citations", 0)):
            v("citations.min", cit.get("severity", "error"), "answer cites no source")
        if cit.get("must_appear_in_tool_results"):
            evidence = " ".join(canonical_json(s.attributes.get("gen_ai.tool.call.result")) for s in t.tool_calls())
            missing = sorted({c for c in cited if c not in evidence})
            if missing:
                v("citations.grounded", cit.get("severity", "error"),
                  f"cites {', '.join(missing[:4])} but no tool returned {'it' if len(missing) == 1 else 'them'}")

    budgets = contract.get("budgets") or {}
    metrics = {"tokens": sum(t.tokens), "latency_ms": t.latency_ms, "tool_calls": len(seq),
               "llm_calls": len(t.llm_calls())}
    for key, rule in budgets.items():
        if key.startswith("_") or not isinstance(rule, dict):
            continue
        if float(rule.get("max", math.inf)) <= 0:  # 0.2/0.3 contracts may carry degenerate budgets: ignore them
            continue
        if key in metrics and rule and metrics[key] > float(rule.get("max", math.inf)):
            v(f"budgets.{key}", rule.get("severity", "warn"),
              f"{key} {metrics[key]:.0f} > budget {float(rule['max']):.0f}")
    return out


def check_run(run: RunSet, contract: dict[str, Any]) -> dict[tuple[str, int], list[Violation]]:
    return {(t.case_id, t.repeat): check(t, contract) for t in run.traces}


def summarize(violations: dict[tuple[str, int], list[Violation]]) -> dict[str, Any]:
    by_rule: dict[str, Counter] = defaultdict(Counter)
    runs_with_error = 0
    for vs in violations.values():
        if any(x.severity == "error" for x in vs):
            runs_with_error += 1
        for x in vs:
            by_rule[x.rule][x.severity] += 1
    return {"runs": len(violations), "runs_with_error": runs_with_error,
            "by_rule": {k: dict(v) for k, v in sorted(by_rule.items())}}


def as_text(value: Any) -> str:
    return canonical_json(value)
