"""Differential counterfactual blame: which step of the candidate caused the regression?

For every case that passed on the baseline and fails on the candidate:

1. Align the two traces span by span and collect the aligned spans whose output changed.
2. Re-run the *candidate's code* in replay mode, reproducing the failing run from its cassette.
3. For each changed span, intervene: force that span to return the baseline's output (a do-operation on the
   span's value) and let everything downstream re-execute. Model calls downstream are answered from the
   candidate cassette, then the baseline cassette (an intervention often restores a request the baseline
   already made), and only then live, if allowed.
4. Judge the result. A span whose intervention turns the failure into a pass is a *sufficient* repair site.

Across cases, a site's score is the share of reproduced regressions that its intervention repairs. This is
differential (baseline vs candidate on the same input), which is what a pull request needs; single-trace
attribution methods (AgenTracer, Causal Agent Replay) answer a different question.

Without the agent's code, `heuristic_blame` reports the first diverging span on the path to the output.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from itertools import combinations
from typing import Any

from .align import Pair, align, depends_on, first_divergence, same_output
from .judge import Judge, Verdict
from .model import RunSet, Trace, text_of
from .sdk import Session, run_case


def _raw_output(span: Any) -> Any:
    a = span.attributes
    if span.op == "execute_tool":
        return a.get("gen_ai.tool.call.result")
    return a.get("calibragate.output", a.get("gen_ai.output.messages"))


def _regressed(base: RunSet, cand: RunSet, verdicts: dict[str, Verdict]) -> list[tuple[str, Trace, Trace]]:
    out = []
    bc, cc = base.by_case(), cand.by_case()
    for case_id, ct in cc.items():
        bt = bc.get(case_id)
        if not bt:
            continue
        rb = sum(verdicts[t.trace_id].passed for t in bt) / len(bt)
        rc = sum(verdicts[t.trace_id].passed for t in ct) / len(ct)
        if rb >= 0.5 > rc:
            b_rep = next(t for t in bt if verdicts[t.trace_id].passed)
            c_rep = next(t for t in ct if not verdicts[t.trace_id].passed)
            out.append((case_id, b_rep, c_rep))
    return out


def _candidates(pairs: list[Pair], limit: int) -> list[Pair]:
    changed = [p for p in pairs if p.status == "changed" and p.depth > 0 and p.base is not None
               and p.cand is not None]
    return changed[:limit]


def heuristic_blame(base: RunSet, cand: RunSet, verdicts: dict[str, Verdict]) -> dict[str, Any]:
    sites: dict[str, dict[str, Any]] = {}
    cases = []
    regressed = _regressed(base, cand, verdicts)
    for case_id, b, c in regressed:
        fd = first_divergence(align(b, c))
        site = fd.site if fd else "(no divergence before the output)"
        entry = sites.setdefault(site, {"site": site, "label": fd.label if fd else "", "fixed": 0, "tried": 0,
                                        "cases": []})
        entry["fixed"] += 1
        entry["tried"] += 1
        entry["cases"].append(case_id)
        cases.append({"case_id": case_id, "first_divergence": fd.cand_addr if fd else None})
    n = len(regressed)
    ranked = sorted(sites.values(), key=lambda s: -s["fixed"])
    for s in ranked:
        s["share"] = s["fixed"] / n if n else 0.0
    head = (f"{ranked[0]['share']:.0%} of regressions first diverge at {short_site(ranked[0]['site'])} (heuristic: no "
            "interventions were run)") if ranked else "no regressed cases"
    return {"method": "first-divergence", "regressed_cases": n, "reproduced": n, "unresolved": 0,
            "sites": ranked, "cases": cases, "headline": head}


def _ablation_value(span: Any) -> Any:
    """Output that makes an added step a no-op: a model step returns its last user message, an agent its input."""
    if span.op in ("chat", "text_completion", "generate_content"):
        msgs = span.attributes.get("gen_ai.input.messages") or []
        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        return text_of(users[-1:]) if users else None
    if span.op in ("invoke_agent", "plan"):
        call = span.attributes.get("calibragate.input") or {}
        return next(iter(call.values())) if isinstance(call, dict) and len(call) == 1 else None
    return None


def _interventions(pairs: list[Pair], final_text: str, limit: int) -> list[dict[str, Any]]:
    # restoring a step only makes sense where its output differs (an edited prompt with the same answer is inert)
    changed = [p for p in pairs if p.status == "changed" and p.depth > 0 and p.base is not None
               and p.cand is not None and not same_output(p.base, p.cand)]
    addrs = [p.cand_addr or "" for p in changed]
    out = []
    for p in changed:
        if any(a.startswith((p.cand_addr or "") + "/") for a in addrs):
            continue  # a more specific step inside it changed too: intervene there
        assert p.cand is not None
        proximal = " ".join(text_of(p.cand.output).split()) == " ".join(final_text.split())
        out.append({"kind": "restore", "pair": p, "value": _raw_output(p.base), "proximal": proximal,
                    "start": p.cand.start_ns})
    for p in pairs:
        if p.status == "added" and p.cand is not None and p.depth > 0:
            value = _ablation_value(p.cand)
            if value is not None:
                out.append({"kind": "remove", "pair": p, "value": value, "proximal": False,
                            "start": p.cand.start_ns})
    out.sort(key=lambda x: (x["proximal"], x["start"]))
    return out[:limit]


def counterfactual_blame(base: RunSet, cand: RunSet, agent_fn: Callable[[Any], Any], cases: dict[str, dict],
                         judge: Judge, verdicts: dict[str, Verdict], max_sites: int = 6, allow_live: bool = False,
                         max_cases: int = 40, pairs_if_needed: bool = True,
                         progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Intervene on each changed (or newly added) step of every regressed case and keep the earliest
    intervention that turns the failure into a pass: the most upstream sufficient repair."""
    regressed = _regressed(base, cand, verdicts)[:max_cases]
    site_stats: dict[str, dict[str, Any]] = {}
    case_out = []
    reproduced = unresolved = 0
    llm_miss = "live" if allow_live else "strict"
    tool_miss = "live" if allow_live else "nearest"

    def run_with(c_rep: Trace, b_rep: Trace, patches: dict[str, Any]) -> tuple[Trace, Verdict]:
        case = cases.get(c_rep.case_id) or {"id": c_rep.case_id, "input": c_rep.input, "expected": c_rep.expected}
        session = Session(mode="replay", recorded=c_rep, fallbacks=[b_rep], tool_miss=tool_miss,
                          llm_miss=llm_miss, patches=patches)
        t = run_case(agent_fn, case, session, repeat=c_rep.repeat)
        return t, judge.judge_trace(t)

    def stat(site: str, label: str, kind: str) -> dict[str, Any]:
        return site_stats.setdefault(f"{kind}:{site}", {"site": site, "label": label, "kind": kind, "fixed": 0,
                                                        "root_cause": 0, "tried": 0, "unresolved": 0, "cases": [],
                                                        "upstream": {}})

    for k, (case_id, b_rep, c_rep) in enumerate(regressed):
        if progress:
            progress(k + 1, len(regressed))
        pairs = align(b_rep, c_rep)
        fd = first_divergence(pairs)
        entry: dict[str, Any] = {"case_id": case_id, "repeat": c_rep.repeat, "interventions": [],
                                 "first_divergence": fd.cand_addr or fd.base_addr if fd else None}
        replayed, v0 = run_with(c_rep, b_rep, {})
        if replayed.error and "StaleCassette" in replayed.error:
            entry.update(reproduced=False, note="the candidate cassette does not reproduce with the current code")
            case_out.append(entry)
            continue
        if v0.passed:
            entry.update(reproduced=False, note="the failure did not reproduce on replay")
            case_out.append(entry)
            continue
        entry["reproduced"] = True
        reproduced += 1
        plan = _interventions(pairs, c_rep.output_text, max_sites)
        fixes = []
        for item in plan:
            p: Pair = item["pair"]
            t, v = run_with(c_rep, b_rep, {p.cand_addr or "": item["value"]})
            resolved = not (t.error and "StaleCassette" in t.error)
            fixed = bool(v.passed and resolved)
            entry["interventions"].append({"kind": item["kind"], "site": p.site, "address": p.cand_addr,
                                           "label": p.label, "fixed": fixed, "resolved": resolved,
                                           "proximal": item["proximal"], "reason": v.reason[:200]})
            st = stat(p.site, p.label, item["kind"])
            st["tried"] += 1
            st["unresolved"] += int(not resolved)
            if fixed:
                st["fixed"] += 1
                fixes.append((item, st))
        # the root cause is the earliest non-proximal sufficient repair (patching the final answer always "works")
        real = [f for f in fixes if not f[0]["proximal"]] or fixes
        if real:
            item, st = real[0]
            st["root_cause"] += 1
            st["cases"].append(case_id)
            entry["root_cause"] = {"kind": item["kind"], "site": item["pair"].site, "address": item["pair"].cand_addr}
            p = item["pair"]
            if item["kind"] == "restore" and p.base is not None and text_of(p.base.input) != text_of(p.cand.input):
                ups = [q for q in pairs if q.cand is not None and q.cand.start_ns < p.cand.start_ns
                       and q.status in ("added", "changed") and q.depth > 0 and depends_on(p.cand, q.cand)]
                for q in ups[-1:]:
                    st["upstream"][q.site] = st["upstream"].get(q.site, 0) + 1
                    entry["root_cause"]["input_from"] = {"site": q.site, "status": q.status}
        elif pairs_if_needed and len(plan) >= 2:
            for a, b in combinations([x for x in plan if not x["proximal"]][:4], 2):
                t, v = run_with(c_rep, b_rep, {a["pair"].cand_addr: a["value"], b["pair"].cand_addr: b["value"]})
                if v.passed and not t.error:
                    key = f"{a['pair'].site} + {b['pair'].site}"
                    st = stat(key, "joint", "joint")
                    st["fixed"] += 1
                    st["root_cause"] += 1
                    st["tried"] += 1
                    st["cases"].append(case_id)
                    entry["root_cause"] = {"kind": "joint", "site": key}
                    break
        if entry["interventions"] and all(not i["resolved"] for i in entry["interventions"]):
            unresolved += 1
        case_out.append(entry)

    ranked = sorted(site_stats.values(), key=lambda s: (-s["root_cause"], -s["fixed"], s["unresolved"],
                                                        -s["site"].count("/"), s["site"]))
    for s in ranked:
        s["share"] = s["root_cause"] / reproduced if reproduced else 0.0
        s["sufficient_share"] = s["fixed"] / reproduced if reproduced else 0.0
        s["cases"] = s["cases"][:30]
    # roll root causes up to the agent that owns them
    agents: dict[str, dict[str, Any]] = {}
    for c in case_out:
        rc = c.get("root_cause")
        if not rc:
            continue
        agent = owning_agent(rc["site"])
        a = agents.setdefault(agent, {"agent": agent, "cases": 0, "sites": {}})
        a["cases"] += 1
        a["sites"][rc["site"]] = a["sites"].get(rc["site"], 0) + 1
    agent_list = sorted(agents.values(), key=lambda a: -a["cases"])
    for a in agent_list:
        a["share"] = a["cases"] / reproduced if reproduced else 0.0
    if agent_list and len(agent_list[0]["sites"]) > 1 and ranked and ranked[0]["root_cause"]:
        a = agent_list[0]
        parts = []
        for st in ranked:
            if st["site"] in a["sites"] and st["root_cause"]:
                verb = "removing the new step" if st["kind"] == "remove" else "restoring"
                parts.append(f"{verb} {short_site(st['site'])} fixes {st['root_cause']}")
        head = (f"{a['cases']} of {reproduced} reproduced regressions are repaired inside the {a['agent']} agent: "
                + "; ".join(parts) + ".")
    elif ranked and ranked[0]["root_cause"]:
        top = ranked[0]
        verb = "Removing the new step" if top["kind"] == "remove" else "Restoring"
        tail = "" if top["kind"] == "remove" else " to main's output"
        head = (f"{verb} {short_site(top['site'])}{tail} repairs {top['root_cause']} of {reproduced} reproduced "
                f"regressions ({top['share']:.0%}), and it is the earliest step that does.")
        if top.get("upstream"):
            up = max(top["upstream"], key=top["upstream"].get)
            head += f" Its input changed because of {short_site(up)}."
    elif reproduced:
        head = "No single-step intervention repaired the regressions."
    else:
        head = "No regression reproduced on replay."
    return {"method": "counterfactual", "runs": {"base": base.run_id, "cand": cand.run_id},
            "judge": judge.fp, "regressed_cases": len(regressed), "reproduced": reproduced,
            "unresolved": unresolved, "allow_live": allow_live, "sites": ranked, "agents": agent_list,
            "cases": case_out, "headline": head}


def owning_agent(site: str) -> str:
    agents = [seg.split(":", 1)[1] for seg in site.split("/") if seg.startswith("invoke_agent:")]
    return agents[-1] if agents else "top-level"


def short_site(site: str) -> str:
    """`invoke_workflow:case/invoke_agent:support/invoke_agent:retriever/execute_tool:search_kb` ->
    `support › retriever › tool search_kb`; `invoke_agent:resolver/chat:resolver` -> `resolver (model call)`.
    Says what kind of step it is, and never repeats the agent name for its own model call."""
    pretty: list[str] = []
    for seg in site.split("/"):
        if seg.startswith("invoke_workflow:case") or not seg:
            continue
        op, _, name = seg.partition(":")
        name = (name or op).split("#")[0]
        idx = seg.split("#", 1)[1] if "#" in seg else ""
        suffix = f" #{idx}" if idx and idx != "0" else ""
        if op == "execute_tool":
            label = f"tool {name}{suffix}"
        elif op in ("chat", "text_completion", "generate_content"):
            label = f"{name} (model call{suffix})"
        else:
            label = f"{name}{suffix}"
        if pretty and pretty[-1] == name and label.startswith(name + " ("):
            pretty[-1] = label  # "resolver › resolver (model call)" -> "resolver (model call)"
        elif not pretty or pretty[-1] != label:
            pretty.append(label)
    return " › ".join(pretty[-3:]) if pretty else site


def judge_all(judge: Judge, runs: list[RunSet]) -> dict[str, Verdict]:
    return {t.trace_id: judge.judge_trace(t) for r in runs for t in r.traces}


def sites_by_case(result: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for c in result.get("cases", []):
        for i in c.get("interventions", []):
            if i.get("fixed"):
                out[c["case_id"]].append(i["address"])
    return dict(out)
