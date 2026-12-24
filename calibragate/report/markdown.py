"""Markdown for the sticky pull-request comment and the GitHub job summary.

Every outcome gets a plain-language headline written for the person who has to decide whether to merge; the
statistics are one click away in a details block. STALE (the recording no longer matches the code) and ERROR
(the gate could not run) have their own templates, so a PR always gets a comment and an error never looks like
a verdict.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..looks import state_marker

MARKER = "<!-- calibragate:report -->"
ICON = {"PASS": "🟢", "REGRESSION": "🔴", "NOT_ENOUGH_EVIDENCE": "🟡", "INCONCLUSIVE": "🟡", "JUDGE_UNTRUSTED": "🟠",
        "CONTRACT_VIOLATION": "🔴", "PROTOCOL_CHANGE": "🔵", "ADVISORY": "⚪", "ENVIRONMENT_DRIFT": "🟣"}
TITLE = {"PASS": "Safe to merge", "REGRESSION": "Worse than main", "NOT_ENOUGH_EVIDENCE": "Not enough evidence yet",
         "INCONCLUSIVE": "Not enough evidence yet", "JUDGE_UNTRUSTED": "Grader not trusted",
         "CONTRACT_VIOLATION": "Breaks a rule it used to follow", "PROTOCOL_CHANGE": "Changes its own grading",
         "ADVISORY": "Unchecked result (advisory)", "ENVIRONMENT_DRIFT": "The model behind the agent changed"}
METHOD = {"ppi": "corrected with human labels drawn from both runs", "rg": "corrected with a shared calibration set",
          "raw": "AI grader only, not checked by a human", "exact": "pass/fail as recorded; no AI grader to correct"}
# Exactly one next step per outcome (rule 3). Commands a maintainer can type in the PR thread come after it.
WHAT_NOW = {
    "PASS": "Nothing to do.",
    "REGRESSION": "Fix the change. If the drop is intended, raise the tolerance in a separate PR that a code owner "
                  "approves.",
    "NOT_ENOUGH_EVIDENCE": "{cheapest}. Re-running the same job will not help: the recording replays identically.",
    "JUDGE_UNTRUSTED": "Grade a few answers yourself (`calibragate label BASE PR`, about 10 minutes), then push again.",
    "CONTRACT_VIOLATION": "Look at the broken rule below: either the agent regressed, or the rule needs a reviewed "
                          "update (`calibragate mine`) in its own PR.",
    "PROTOCOL_CHANGE": "Move the change to the grading rules into its own PR for a code owner to approve.",
    "ADVISORY": "Grade a few answers (`calibragate label BASE PR`, about 10 minutes) to turn this into a certified "
                "verdict.",
    "ENVIRONMENT_DRIFT": "Re-record main's baseline (`calibragate x record`) so both runs use the same model build.",
}
COMMANDS = {
    "REGRESSION": ['`/cg accept "reason"`: a maintainer who is not the author can accept the drop; it is recorded'],
    "NOT_ENOUGH_EVIDENCE": ["`/cg more`: CI collects the cheapest extra evidence within the budget",
                            "`/cg grade 1p 2f 3?`: grade the items CalibraGate drew, right in this thread",
                            '`/cg accept "reason"`: a maintainer who is not the author can merge anyway; it is recorded'],
    "CONTRACT_VIOLATION": ['`/cg accept "reason"`: a maintainer who is not the author can accept the new behaviour'],
    "PROTOCOL_CHANGE": ["`/cg approve-protocol`: a code owner approves the new rules; this PR is then graded under them"],
    "ADVISORY": ["`/cg grade 1p 2f 3?`: grade the drawn items right in this thread"],
    "JUDGE_UNTRUSTED": ["`/cg grade 1p 2f 3?`: grade the drawn items right in this thread"],
}
NO_CHANGE = "⚪ no real change"



def _display_path(p: Any) -> str:
    """A rules path as a reader of the PR comment knows it: relative to the repo, never a local absolute path."""
    if not p:
        return "?"
    path = Path(str(p))
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        parts = path.parts
        for anchor in ("evals", ".github"):
            if anchor in parts:
                return Path(*parts[parts.index(anchor):]).as_posix()
        return path.name

def _p(x: float | None, d: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def _n100(x: float | None) -> str:
    """0.962 -> '96 out of 100'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{round(100 * x):.0f} out of 100"


def _pts(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{'+' if x >= 0 else '−'}{abs(100 * x):.1f} pts"


def _rel(a: float, b: float, quiet: float = 0.03) -> str:
    """Relative change, or '⚪ no real change' when it is within ±3% (no interval for operational metrics)."""
    if not a:
        return "–"
    r = (b - a) / a
    if abs(r) < quiet:
        return NO_CHANGE
    return f"{'+' if r >= 0 else '−'}{abs(100 * r):.0f}%"


def _delta_cell(d: dict[str, Any]) -> str:
    """A pass-rate change: '⚪ no real change' when the interval spans zero and the estimate is under 1 point."""
    lo, hi, est = d.get("lo"), d.get("hi"), d.get("estimate")
    if lo is not None and hi is not None and lo <= 0 <= hi and abs(est or 0) < 0.01:
        return NO_CHANGE
    return f"**{_pts(est)}**"


def _short(site: str | None) -> str:
    if not site:
        return "–"
    from ..blame import short_site

    return short_site(site)


def _scope(r: dict[str, Any]) -> str:
    """Rule 4, first non-removable phrase: what the verdict is about."""
    n = r["cases_paired"]
    return f"for these {n} cases" if r.get("estimand") == "suite" else f"for cases like these {n}"


def _cause(r: dict[str, Any]) -> str | None:
    """Rule 3: where it broke, as `file:line` when the recording knows the calling frame."""
    blame = r.get("blame") or {}
    sites = blame.get("sites") or []
    if not sites:
        return blame.get("headline")
    top = sites[0]
    where = top.get("code_location") or top.get("where")
    step = _short(top.get("site"))
    share = top.get("share")
    lead = f"{share:.0%} of regressions trace to " if isinstance(share, (int, float)) else ""
    return f"{lead}**{step}**" + (f" at `{where}`" if where else "") + \
        (f" ({blame['method']})" if blame.get("method") == "first-divergence" else "")


def _cell(x: Any) -> str:
    return str(x).replace("\r", " ").replace("\n", " ").replace("<", "&lt;").strip()


def too_coarse(r: dict[str, Any]) -> str | None:
    """Say it when the test set could not have passed even an identical agent; otherwise people re-run or give up."""
    res = r.get("resolution") or {}
    if r["verdict"] not in ("NOT_ENOUGH_EVIDENCE", "ADVISORY") or not res.get("too_coarse"):
        return None
    return (f"This test set has a margin of error of about ±{100 * res['half_width']:.0f} points, so it cannot confirm a limit "
            f"of {100 * r['margin']:.0f} points, even for a change that does nothing. More runs or cases shrink it.")


def _usd(m: dict[str, Any]) -> str:
    return f"${1000 * m['cost_mean']:,.2f}" if m["cost_mean"] else "–"


def wanted_next(r: dict[str, Any]) -> str:
    """The one next step for this verdict (rule 3)."""
    v = r["verdict"]
    na = (r.get("outcome") or {}).get("next_action")
    step = WHAT_NOW.get(v, "")
    if "{cheapest}" in step:
        step = step.format(cheapest=(f"Cheapest way to settle it: {na['plain']}" if na else "Add evidence"))
    skipped = sum((((r.get("judge") or {}).get("labels") or {}).get("interval_effect") or {}).get("skipped", {}).values())
    if skipped and v == "NOT_ENOUGH_EVIDENCE":
        return f"Finish grading: {skipped} of the drawn answers have no grade yet. Run the same `cg label` command again."
    source = (r["cand"].get("meta") or {}).get("imported_from")
    if source and v in ("ADVISORY", "JUDGE_UNTRUSTED"):
        ai = ("grade about 12 answers yourself: `cg label` with the same files" if (r["cand"]["meta"]).get("has_outputs")
              else "add the answers in an `output` column, then grade a few with `cg label`")
        return f"If code or a person decided pass or fail, add `--graded-by code` (or `human`). If an AI did, {ai}."
    if source and v == "REGRESSION":
        return "Fix the change, starting with the cases that got worse."
    if source and v == "NOT_ENOUGH_EVIDENCE":
        return step.split(". Re-running")[0] + "."
    return step


def render_markdown(r: dict[str, Any], report_url: str | None = None) -> str:
    e, dec, m = r["estimate"], r["decision"], r["metrics"]
    v = r["verdict"]
    o = r.get("outcome") or {"outcome": v, "blocking": bool(r.get("blocking")), "reasons": r.get("blocking") or [],
                             "plain_language": dec.get("reason", ""), "next_action": None, "certifying": False}
    level = round(100 * (1 - 2 * r.get("alpha", 0.025)))
    badge = "blocks merge" if o["blocking"] else "does not block"
    calibrated = r["calibrated"]
    head = MARKER + (" " + state_marker(r["looks_state"]) if r.get("looks_state") else "")
    lines = [head, f"## {ICON.get(v, '')} {TITLE.get(v, v)} · `{v}` · {badge}", ""]
    # rule 1: the decision in words. Rule 4: scope, and calibration status when unchecked, can't be removed.
    status = "" if calibrated else " The AI grader has not been checked by a human."
    lines += [f"**{o['plain_language']}** This verdict holds {_scope(r)}.{status}", ""]
    coarse = too_coarse(r)
    if coarse:
        lines += [coarse, ""]
    # rule 2: "N out of 100" and the worst case
    what = "pass" if calibrated else "pass by the AI grader's judgement"
    worst = e["delta"]["lo"]
    worst_txt = (f"In the worst case ({level}% confidence) the PR loses {abs(100 * worst):.0f} of every 100 answers "
                 "that pass on main." if worst < 0 else
                 f"Even in the worst case ({level}% confidence) the PR is no worse than main.")
    lines.append(f"About **{_n100(e['cand']['estimate'])}** answers {what} with this PR, against "
                 f"{_n100(e['base']['estimate'])} on main. {worst_txt} You allow a drop of "
                 f"{100 * r['margin']:.0f} in 100.")
    if o["reasons"]:
        lines += ["", "**Why**"] + [f"- {x}" for x in o["reasons"][:6]]
    cause = _cause(r) if v in ("REGRESSION", "CONTRACT_VIOLATION", "NOT_ENOUGH_EVIDENCE") else None
    if cause and (r.get("case_status") or {}).get("regressed", 0):
        lines += ["", f"**Where it broke:** {cause}"]
    lines += ["", f"**Next step:** {wanted_next(r)}"]
    cmds = COMMANDS.get(v)
    if cmds and o["blocking"] or v in ("ADVISORY",):
        lines += [""] + [f"- {c}" for c in (cmds or [])]
    if r.get("accepted"):
        a = r["accepted"]
        lines += ["", f"> ✋ **Accepted by @{a['by']}** for this exact evidence: \"{a['reason']}\". Recorded as an "
                      "oversight override, not a pass; a new push needs a new acceptance."]
    if r.get("protocol_approved"):
        a = r["protocol_approved"]
        lines += ["", f"> 🔏 The new grading rules were approved by @{a['by']} (code owner); graded under them."]
    drawn = r.get("thread_draw") or []
    if drawn:
        graded = {int(g["n"]) for g in ((r.get("looks_state") or {}).get("labels") or [])}
        todo = [d for d in drawn if d["n"] not in graded]
        if todo and "input" in todo[0]:
            lines += ["", f"<details><summary>Grade {len(todo)} answer(s) here to calibrate the AI grader "
                          "(reply <code>/cg grade 1p 2f 3?</code>)</summary>", "",
                      "Blind: you don't see which version wrote an answer or what the AI grader said. "
                      "p = correct, f = wrong, ? = unsure. You can't grade your own PR.", ""]
            for d in todo:
                exp = f"<br>**Must:** {_cell(d['expected'])}" if d.get("expected") else ""
                lines.append(f"**{d['n']}.** {_cell(d['input'])}{exp}<br>**Answer:** {_cell(d['output'])}")
                lines.append("")
            lines += ["</details>"]
    q = (r.get("agent_queries") or {}).get("count")
    if q and int(q) >= 10:
        lines += ["", f"> ⚠️ A coding agent asked CalibraGate for a verdict {q} times on this branch. Repeated "
                      "asking is counted: each new look gets a smaller error budget."]
    b, c = m["base"], m["cand"]
    ests = r["estimates"]
    exact = bool(r.get("exact"))
    rows = [] if exact else [
            f"| AI-grader pass rate | {_p(ests['raw_base']['estimate'])} | {_p(ests['raw_cand']['estimate'])} | "
            f"{_delta_cell(ests['raw_delta'])} |"]
    if calibrated:
        rows.insert(0, f"| **{'Pass rate' if exact else 'True pass rate'}** | {_p(e['base']['estimate'])} | {_p(e['cand']['estimate'])} | "
                       f"{_delta_cell(e['delta'])} |")
    lines += ["", f"| | `{r['base']['label']}` (main) | `{r['cand']['label']}` (PR) | change |", "|---|---:|---:|---:|",
              *rows]
    if b["tokens_mean"] or c["tokens_mean"]:
        lines.append(f"| Tokens per run | {b['tokens_mean']:,.0f} | {c['tokens_mean']:,.0f} | "
                     f"{_rel(b['tokens_mean'], c['tokens_mean'])} |")
        if b["cost_mean"] or c["cost_mean"]:
            lines.append(f"| Cost per 1k runs | {_usd(b)} | {_usd(c)} | {_rel(b['cost_mean'], c['cost_mean'])} |")
        else:  # $0.00 would read as "free"
            lines.append("| Cost per 1k runs | – | – | add `[pricing]` for this model |")
    if b["latency_p95"] >= 1 or c["latency_p95"] >= 1:
        lines.append(f"| Latency p95 | {b['latency_p95']:,.0f} ms | {c['latency_p95']:,.0f} ms | "
                     f"{_rel(b['latency_p95'], c['latency_p95'])} |")
    if r.get("ground_truth"):
        lines.append(f"| _Ground truth (demo)_ | {_p(r['ground_truth']['base'])} | {_p(r['ground_truth']['cand'])} | "
                     f"{_pts(r['ground_truth']['delta'])} |")
    cs = r.get("case_status") or {}
    lines += ["", f"Cases: {cs.get('regressed', 0)} regressed · {cs.get('improved', 0)} improved · "
                  f"{cs.get('flaky', 0)} flaky · {cs.get('same_fail', 0)} fail on both."]
    from .terminal import missing

    lines += [f"⚠️ {x}." for x in missing(r)]
    for x in [x for x in ((r.get("contract") or {}).get("usage_shift") or {}).get("tools", []) if x["significant"]]:
        verb = "stopped calling" if x["cand"] < 0.05 <= x["base"] else "started calling" if x["base"] < 0.05 <= x[
            "cand"] else "changed how often it calls"
        lines.append(f"Behaviour: the agent {verb} `{x['tool']}` ({x['base']:.0%} → {x['cand']:.0%} of runs).")

    details = ["**How this was decided**", "",
               f"- Question: {'the change on these cases' if r.get('estimand') == 'suite' else 'the change on cases like these'} "
               f"({r.get('estimand', 'population')} estimand), paired by case; {r['cases_paired']} cases × "
               f"{r['cand']['repeats']} runs.",
               f"- Interval: {_pts(e['delta']['lo'])} to {_pts(e['delta']['hi'])} ({level}% confidence), "
               f"{METHOD['exact'] if exact else METHOD.get(r['method'], r['method'])}.",
               f"- Rule: PASS if the lower bound ≥ −{100 * r['margin']:.0f} pts; REGRESSION if the upper bound < 0; "
               f"otherwise not enough evidence. Statistical verdict: **{dec['verdict']}** ({dec['reason']}).",
               f"- Estimator: {r['method_reason']}."]
    if not calibrated:
        sb = r.get("sensitivity_bound") or {}
        if sb:
            details.append(f"- Without labels, a drop only blocks if it survives a grader that is "
                           f"{100 * sb.get('eps', 0.15):.0f}% wrong in each direction: true change between "
                           f"{_pts(sb.get('lo'))} and {_pts(sb.get('hi'))}.")
        details.append("- High agreement between a grader and humans elsewhere (even κ ≈ 0.95) does not remove the "
                       "need for labels here: a grader can still err differently on the two versions.")
    rc = r.get("receipt") or {}
    if rc.get("plain"):
        details.append(f"- Coverage receipt: {rc['plain']}; assumes {rc.get('assumes')}.")
    lab = (r.get("judge") or {}).get("labels") or {}
    eff = lab.get("interval_effect") or {}
    if eff:
        details.append(f"- Open labels: {sum((eff.get('unsure') or {}).values())} unsure and "
                       f"{sum((eff.get('skipped') or {}).values())} skipped item(s) count at their worst case for "
                       f"each test, widening the interval by {100 * eff.get('widening', 0):.1f} pts.")
    proto = r.get("protocol") or {}
    if proto:
        details.append(f"- Rules: `{_display_path(proto.get('source'))}` read from {proto.get('read_from')} (profile "
                       f"`{r.get('profile')}`, digest `{(proto.get('digest') or '')[7:19]}`); look {r.get('look', 1)} "
                       f"at this evidence, α {100 * r['alpha']:.2f}%. Re-running the same evidence is the same look.")
    ri = r.get("replay_integrity") or {}
    if ri.get("nearest_substitutions") or ri.get("stale_spans"):
        details.append(f"- Replay: {ri.get('nearest_substitutions', 0)} substituted tool call(s), "
                       f"{ri.get('stale_spans', 0)} stale span(s).")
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
    lines += ["", "<details><summary>Can I trust this? Method, grader health, cases</summary>", "", *details, "",
              "</details>"]
    if report_url:
        lines += ["", f"[Open the interactive report]({report_url})"]
    gid = (r.get("gvr") or {}).get("id")
    lines += ["", f"<sub>calibragate {r['tool']['version']} · exit {r['exit_code']} · grader `{r['judge']['fingerprint']}` · "
                  f"runs `{r['base']['run_id']}` → `{r['cand']['run_id']}`" + (f" · record `{gid}`" if gid else "") + "</sub>"]
    return "\n".join(lines) + "\n"


def render_stale(report: dict[str, Any], cassette: str, fix: str | None = None, run_url: str | None = None) -> str:
    """The recording no longer matches the code: no quality verdict is possible."""
    first = (report.get("stale") or [{}])[0]
    where = first.get("code_location") or (f"case `{first.get('case_id')}`" if first.get("case_id") else None)
    lines = [MARKER, "## ⛔ Recording is out of date · `STALE` · blocks merge", "",
             f"**No verdict: this PR changes what the agent sends to the model, but `{cassette}` was not "
             "re-recorded, so it is not evidence for this code.** Nothing was graded "
             f"for these {report.get('traces', 0)} recorded runs.", ""]
    if where:
        lines += [f"**Where it changed:** {where}", ""]
    lines.append("```")
    for s in report.get("stale", [])[:6]:
        lines.append(f"{s['case_id']}#{s['repeat']}: {s['error'][:200]}")
    lines += ["```", "", f"**Next step:** {fix or 're-record with `calibragate x record` and commit the cassette.'}"]
    if run_url:
        lines += ["", f"[CI run]({run_url})"]
    return "\n".join(lines) + "\n"


def render_error(message: str, run_url: str | None = None, exit_code: int | None = None) -> str:
    """The gate could not run. Never a verdict, and never silently green."""
    lines = [MARKER, f"## ⚠️ CalibraGate could not run · `ERROR`{f' (exit {exit_code})' if exit_code else ''} · blocks merge",
             "", "**No verdict: nothing was graded, so this PR is neither safe nor unsafe yet.**", "", "```",
             message.strip()[-3000:], "```", "", "**Next step:** fix the problem above and push again."]
    if run_url:
        lines += ["", f"[CI run]({run_url})"]
    return "\n".join(lines) + "\n"


def render_certificate(r: dict[str, Any], record: dict[str, Any], models: Any = None,
                       estimate: dict[str, Any] | None = None) -> str:
    """The Migration Certificate: what switching the agent's model does, decided from two live, interleaved arms."""
    e = r["estimate"]
    level = round(100 * (1 - 2 * r.get("alpha", 0.025)))
    cur, new = (models or (r["base"]["label"], r["cand"]["label"]))[:2]
    verdict = r["verdict"]
    lines = [f"# Migration Certificate: {cur} → {new}", "",
             f"**Verdict: {verdict}** ({TITLE.get(verdict, verdict)}). {(r.get('outcome') or {}).get('plain_language', '')}",
             "", f"About **{_n100(e['cand']['estimate'])}** answers pass with {new}, against "
             f"{_n100(e['base']['estimate'])} with {cur}, for cases like these {r['cases_paired']} "
             f"(population estimand). {level}% interval for the change: {_pts(e['delta']['lo'])} to "
             f"{_pts(e['delta']['hi'])}; tolerance {100 * r['margin']:.0f} points.", "",
             "| | current | new | change |", "|---|---:|---:|---:|"]
    m = r["metrics"]
    lines += [f"| Pass rate | {_p(e['base']['estimate'])} | {_p(e['cand']['estimate'])} | {_pts(e['delta']['estimate'])} |",
              f"| Tokens per run | {m['base']['tokens_mean']:,.0f} | {m['cand']['tokens_mean']:,.0f} | "
              f"{_rel(m['base']['tokens_mean'], m['cand']['tokens_mean'])} |",
              f"| Cost per 1k runs | ${1000 * m['base']['cost_mean']:,.2f} | ${1000 * m['cand']['cost_mean']:,.2f} | "
              f"{_rel(m['base']['cost_mean'], m['cand']['cost_mean'])} |",
              f"| Latency p95 | {m['base']['latency_p95']:,.0f} ms | {m['cand']['latency_p95']:,.0f} ms | "
              f"{_rel(m['base']['latency_p95'], m['cand']['latency_p95'])} |", "",
              "## How it was decided", "",
              "- Both models answered every case live, interleaved case by case and repeat by repeat, so provider "
              "drift and time of day hit both arms alike (a concurrent control). Nothing was replayed.",
              f"- {METHOD.get(r['method'], r['method'])}; {r['method_reason']}.",
              "- Secondary endpoints (cost, latency, tokens) are reported, not part of the decision unless the "
              "protocol lists them under `secondary`."]
    if estimate and estimate.get("total_usd") is not None:
        lines.append(f"- Estimated spend before the run: ${estimate['total_usd']:,.2f} for "
                     f"{estimate['runs_per_arm']} runs per arm.")
    if r["method"] == "raw":
        lines.append("- **The AI grader has not been checked by a human for this switch**; label a sample "
                     "(`cg label migration/base.jsonl migration/cand.jsonl`) before relying on it.")
    lines += ["", f"Record `{record.get('id')}` (digest `{(record.get('integrity') or {}).get('digest', '')[:19]}`), "
                  f"calibragate {r['tool']['version']}."]
    return "\n".join(lines) + "\n"
