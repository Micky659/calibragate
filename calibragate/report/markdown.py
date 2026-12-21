"""Markdown for the sticky pull-request comment and the GitHub job summary.

Every outcome gets a plain-language headline written for the person who has to decide whether to merge; the
statistics are one click away in a details block. STALE (the recording no longer matches the code) and ERROR
(the gate could not run) have their own templates, so a PR always gets a comment and an error never looks like
a verdict.
"""

from __future__ import annotations

import math
from typing import Any

MARKER = "<!-- calibragate:report -->"
ICON = {"PASS": "🟢", "REGRESSION": "🔴", "NOT_ENOUGH_EVIDENCE": "🟡", "INCONCLUSIVE": "🟡", "JUDGE_UNTRUSTED": "🟠",
        "CONTRACT_VIOLATION": "🔴", "PROTOCOL_CHANGE": "🔵", "ADVISORY": "⚪"}
TITLE = {"PASS": "Safe to merge", "REGRESSION": "Worse than main", "NOT_ENOUGH_EVIDENCE": "Not enough evidence yet",
         "INCONCLUSIVE": "Not enough evidence yet", "JUDGE_UNTRUSTED": "Grader not trusted",
         "CONTRACT_VIOLATION": "Breaks a rule it used to follow", "PROTOCOL_CHANGE": "Changes its own grading",
         "ADVISORY": "Looks fine (advisory)"}
METHOD = {"ppi": "corrected with human labels drawn from both runs", "rg": "corrected with a shared calibration set",
          "raw": "AI grader only, not checked by a human"}
WHAT_NOW = {
    "PASS": "Nothing to do.",
    "REGRESSION": "Fix the change, or if the drop is intended, raise the tolerance in a separate PR that a code owner "
                  "approves.",
    "NOT_ENOUGH_EVIDENCE": "Add the evidence below and push again. Re-running the same job will not help: the "
                           "recording replays identically.",
    "JUDGE_UNTRUSTED": "Grade a few answers yourself (`calibragate label BASE PR`) or fix the grader, then push again.",
    "CONTRACT_VIOLATION": "Look at the broken rule below: either the agent regressed, or the rule needs a reviewed "
                          "update (`calibragate mine`) in its own PR.",
    "PROTOCOL_CHANGE": "Split the change to `evals/` into its own PR for a code owner to approve. Until then this PR "
                       "is graded under main's rules (shown below).",
    "ADVISORY": "Optional: `calibragate label BASE PR` (about 10 minutes) turns this into a certified verdict.",
}


def _p(x: float | None, d: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def _pts(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{'+' if x >= 0 else '−'}{abs(100 * x):.1f} pts"


def _rel(a: float, b: float) -> str:
    if not a:
        return "–"
    r = (b - a) / a
    return f"{'+' if r >= 0 else '−'}{abs(100 * r):.0f}%"


def _short(site: str | None) -> str:
    if not site:
        return "–"
    segs = [s.split(":", 1)[-1].split("#")[0] for s in site.split("/") if not s.startswith("invoke_workflow:case")]
    return " › ".join(segs[-2:])


def render_markdown(r: dict[str, Any], report_url: str | None = None) -> str:
    e, dec, m = r["estimate"], r["decision"], r["metrics"]
    v = r["verdict"]
    o = r.get("outcome") or {"outcome": v, "blocking": bool(r.get("blocking")), "reasons": r.get("blocking") or [],
                             "plain_language": dec.get("reason", ""), "next_action": None, "certifying": False}
    level = round(100 * (1 - 2 * r.get("alpha", 0.025)))
    badge = "blocks merge" if o["blocking"] else "does not block"
    lines = [MARKER, f"## {ICON.get(v, '')} {TITLE.get(v, v)} · `{v}` · {badge}", "", f"**{o['plain_language']}**", ""]
    what = "True pass rate" if r["method"] != "raw" else "AI-grader pass rate"
    lines.append(f"{what} **{_p(e['base']['estimate'])} → {_p(e['cand']['estimate'])}** "
                 f"({_pts(e['delta']['estimate'])}; {level}% CI {_pts(e['delta']['lo'])} to {_pts(e['delta']['hi'])}). "
                 f"You allow a drop of {100 * r['margin']:.0f} pts. _{METHOD.get(r['method'], r['method'])}; "
                 f"{r['cases_paired']} cases × {r['cand']['repeats']} runs._")
    if o["reasons"]:
        lines += ["", "**Why**"] + [f"- {x}" for x in o["reasons"]]
    na = o.get("next_action")
    lines += ["", f"**What now:** {WHAT_NOW.get(v, '')}"]
    if na:
        lines.append(f"**Cheapest next step:** {na['plain']}.")
    blame = r.get("blame")
    if blame and blame.get("headline"):
        lines += ["", f"**Where it broke:** {blame['headline']}"]
    b, c = m["base"], m["cand"]
    ests = r["estimates"]
    rows = [f"| AI-grader pass rate | {_p(ests['raw_base']['estimate'])} | {_p(ests['raw_cand']['estimate'])} | "
            f"{_pts(ests['raw_delta']['estimate'])} |"]
    if r["method"] != "raw":
        rows.insert(0, f"| **True pass rate** | {_p(e['base']['estimate'])} | {_p(e['cand']['estimate'])} | "
                       f"**{_pts(e['delta']['estimate'])}** |")
    lines += ["", f"| | `{r['base']['label']}` | `{r['cand']['label']}` | change |", "|---|---:|---:|---:|", *rows,
              f"| Tokens per run | {b['tokens_mean']:,.0f} | {c['tokens_mean']:,.0f} | {_rel(b['tokens_mean'], c['tokens_mean'])} |",
              f"| Cost per 1k runs | ${1000 * b['cost_mean']:,.2f} | ${1000 * c['cost_mean']:,.2f} | "
              f"{_rel(b['cost_mean'], c['cost_mean'])} |",
              f"| Latency p95 | {b['latency_p95']:,.0f} ms | {c['latency_p95']:,.0f} ms | "
              f"{_rel(b['latency_p95'], c['latency_p95'])} |"]
    if r.get("ground_truth"):
        lines.append(f"| _Ground truth (demo)_ | {_p(r['ground_truth']['base'])} | {_p(r['ground_truth']['cand'])} | "
                     f"{_pts(r['ground_truth']['delta'])} |")
    cs = r.get("case_status") or {}
    lines += ["", f"Cases: {cs.get('regressed', 0)} regressed · {cs.get('improved', 0)} improved · "
                  f"{cs.get('flaky', 0)} flaky · {cs.get('same_fail', 0)} fail on both."]
    for x in [x for x in ((r.get("contract") or {}).get("usage_shift") or {}).get("tools", []) if x["significant"]]:
        verb = "stopped calling" if x["cand"] < 0.05 <= x["base"] else "started calling" if x["base"] < 0.05 <= x[
            "cand"] else "changed how often it calls"
        lines.append(f"Behaviour: the agent {verb} `{x['tool']}` ({x['base']:.0%} → {x['cand']:.0%} of runs).")

    details = ["**How this was decided**", "",
               f"- Question: {'the change on these cases' if r.get('estimand') == 'suite' else 'the change on cases like these'} "
               f"({r.get('estimand', 'population')} estimand), paired by case.",
               f"- Rule: PASS if the lower {level}% bound ≥ −{100 * r['margin']:.0f} pts; REGRESSION if the upper bound < 0; "
               f"otherwise not enough evidence. Statistical verdict: **{dec['verdict']}** ({dec['reason']}).",
               f"- Estimator: {r['method_reason']}."]
    rc = r.get("receipt") or {}
    if rc.get("plain"):
        details.append(f"- Coverage receipt: {rc['plain']}; assumes {rc.get('assumes')}.")
    proto = r.get("protocol") or {}
    if proto:
        details.append(f"- Rules: `{proto.get('source')}` read from {proto.get('read_from')} (profile "
                       f"`{r.get('profile')}`, digest `{(proto.get('digest') or '')[7:19]}`)"
                       + (f"; look {r['look']} at this change, α {100 * r['alpha']:.2f}%" if r.get("look", 1) > 1 else "")
                       + ".")
    checks = r["judge"]["checks"]
    if checks:
        details += ["", "**Grader health**", ""] + [f"- `{x['id']}` ({x['status']}): {x['message']}" for x in checks]
    con = r.get("contract") or {}
    if con.get("present") and con.get("new_errors"):
        details += ["", "**New contract violations**", ""]
        seen: set[tuple[str, str]] = set()
        for x in con["new_errors"]:
            if (x["case_id"], x["rule"]) in seen:
                continue
            seen.add((x["case_id"], x["rule"]))
            details.append(f"- `{x['case_id']}` `{x['rule']}`: {x['message']}")
            if len(seen) >= 8:
                break
    regressed = [x for x in r["cases"] if x["status"] == "regressed"][:10]
    if regressed:
        details += ["", "**Regressed cases**", "", "| case | input | first divergence |", "|---|---|---|"]
        for x in regressed:
            inp = x["input"].replace("|", "\\|").replace("\n", " ")[:90]
            details.append(f"| `{x['case_id']}` | {inp} | `{_short(x['first_divergence'])}` |")
    lines += ["", "<details><summary>Details: method, grader health, cases</summary>", "", *details, "", "</details>"]
    if report_url:
        lines += ["", f"[Open the interactive report]({report_url})"]
    gid = (r.get("gvr") or {}).get("id")
    lines += ["", f"<sub>calibragate {r['tool']['version']} · exit {r['exit_code']} · grader `{r['judge']['fingerprint']}` · "
                  f"runs `{r['base']['run_id']}` → `{r['cand']['run_id']}`" + (f" · record `{gid}`" if gid else "") + "</sub>"]
    return "\n".join(lines) + "\n"


def render_stale(report: dict[str, Any], cassette: str, fix: str | None = None, run_url: str | None = None) -> str:
    """The recording no longer matches the code: no quality verdict is possible."""
    lines = [MARKER, "## ⛔ Recording is out of date · `STALE` · blocks merge", "",
             f"**This PR changes what the agent sends to the model, but `{cassette}` was not re-recorded, so it is no "
             "longer evidence for this code. The quality gate did not run.**", "", "```"]
    for s in report.get("stale", [])[:6]:
        lines.append(f"{s['case_id']}#{s['repeat']}: {s['error'][:200]}")
    lines += ["```", "", f"**What now:** {fix or 're-record with `calibragate record` and commit the cassette.'}"]
    if run_url:
        lines += ["", f"[CI run]({run_url})"]
    return "\n".join(lines) + "\n"


def render_error(message: str, run_url: str | None = None, exit_code: int | None = None) -> str:
    """The gate could not run. Never a verdict, and never silently green."""
    lines = [MARKER, f"## ⚠️ CalibraGate could not run · `ERROR`{f' (exit {exit_code})' if exit_code else ''}", "",
             "**This is not a verdict: nothing was graded.** Fix the problem below and push again.", "", "```",
             message.strip()[-3000:], "```"]
    if run_url:
        lines += ["", f"[CI run]({run_url})"]
    return "\n".join(lines) + "\n"
