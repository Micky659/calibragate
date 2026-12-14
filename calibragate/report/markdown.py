"""Markdown summary for the sticky pull-request comment and the GitHub job summary."""

from __future__ import annotations

import math
from typing import Any

ICON = {"PASS": "🟢", "REGRESSION": "🔴", "INCONCLUSIVE": "🟡"}
METHOD = {"ppi": "PPI++ with per-version human labels", "rg": "Rogan–Gladen with a shared calibration set",
          "raw": "raw judge verdicts (uncalibrated)"}
MARKER = "<!-- calibragate:report -->"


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
    lines = [MARKER, f"## {ICON.get(v, '')} CalibraGate: **{v}**", ""]
    what = "Judge pass rate" if r["method"] == "raw" else "True pass rate"
    lines.append(f"**{what} {_p(e['base']['estimate'])} → {_p(e['cand']['estimate'])} "
                 f"({_pts(e['delta']['estimate'])}, 95% CI {_pts(e['delta']['lo'])} to {_pts(e['delta']['hi'])})**  ")
    if v != dec["verdict"]:  # quality alone would have given another verdict; the checks below override it
        lines.append(f"Quality alone: **{dec['verdict']}**. The blocking checks below make it {v}.  ")
    lines.append(f"{dec['reason'][:1].upper()}{dec['reason'][1:]}. Method: {METHOD.get(r['method'], r['method'])}; margin {_p(r['margin'], 0)}; "
                 f"{r['cases_paired']} paired cases.")
    if r.get("blocking"):
        lines += ["", "**Blocking**"] + [f"- {b}" for b in r["blocking"]]
    if dec.get("needed_cases"):
        extra = f" or ~{dec['needed_labels']} more sampled labels" if dec.get("needed_labels") else ""
        lines += ["", f"_~{dec['needed_cases']} more cases{extra} would likely decide this._"]
    b, c = m["base"], m["cand"]
    ests = r["estimates"]
    rows = [f"| Pass rate (judge, uncalibrated) | {_p(ests['raw_base']['estimate'])} | "
            f"{_p(ests['raw_cand']['estimate'])} | {_pts(ests['raw_delta']['estimate'])} |"]
    if r["method"] != "raw":
        rows.insert(0, f"| True pass rate (calibrated) | {_p(e['base']['estimate'])} | {_p(e['cand']['estimate'])} | "
                       f"{_pts(e['delta']['estimate'])} |")
    lines += ["", f"| | `{r['base']['label']}` | `{r['cand']['label']}` | change |", "|---|---:|---:|---:|", *rows,
              f"| Tokens per run | {b['tokens_mean']:,.0f} | {c['tokens_mean']:,.0f} | {_rel(b['tokens_mean'], c['tokens_mean'])} |",
              f"| Cost per 1k runs | ${1000 * b['cost_mean']:,.2f} | ${1000 * c['cost_mean']:,.2f} | "
              f"{_rel(b['cost_mean'], c['cost_mean'])} |",
              f"| Latency p95 | {b['latency_p95']:,.0f} ms | {c['latency_p95']:,.0f} ms | "
              f"{_rel(b['latency_p95'], c['latency_p95'])} |"]
    if r.get("ground_truth"):
        lines.append(f"| _Ground truth (demo)_ | {_p(r['ground_truth']['base'])} | {_p(r['ground_truth']['cand'])} | "
                     f"{_pts(r['ground_truth']['delta'])} |")
    blame = r.get("blame")
    if blame and blame.get("headline"):
        lines += ["", f"**Why:** {blame['headline']}"]
    cs = r.get("case_status") or {}
    lines += ["", f"Cases: {cs.get('regressed', 0)} regressed · {cs.get('improved', 0)} improved · "
                  f"{cs.get('flaky', 0)} flaky · {cs.get('same_fail', 0)} fail on both."]
    for x in [x for x in ((r.get("contract") or {}).get("usage_shift") or {}).get("tools", []) if x["significant"]]:
        verb = "stopped calling" if x["cand"] < 0.05 <= x["base"] else "started calling" if x["base"] < 0.05 <= x[
            "cand"] else "changed how often it calls"
        lines.append(f"Behaviour: the agent {verb} `{x['tool']}` ({x['base']:.0%} → {x['cand']:.0%} of runs).")
    details = []
    checks = r["judge"]["checks"]
    if checks:
        details += ["**Judge health**", ""] + [f"- `{x['id']}` ({x['status']}): {x['message']}" for x in checks]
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
    shifts = [x for x in (con.get("usage_shift") or {}).get("tools", []) if x["significant"]]
    if shifts:
        sev = con["usage_shift"]["severity"]
        details += ["", f"**Tool usage shift** ({sev})", ""]
        details += [f"- `{x['tool']}` called in {x['base']:.0%} → {x['cand']:.0%} of runs "
                    f"({_pts(x['delta'])}, 95% CI {_pts(x['ci'][0])} to {_pts(x['ci'][1])})" for x in shifts]
    regressed = [x for x in r["cases"] if x["status"] == "regressed"][:10]
    if regressed:
        details += ["", "**Regressed cases**", "", "| case | input | first divergence |", "|---|---|---|"]
        for x in regressed:
            inp = x["input"].replace("|", "\\|").replace("\n", " ")[:90]
            details.append(f"| `{x['case_id']}` | {inp} | `{_short(x['first_divergence'])}` |")
    if details:
        lines += ["", "<details><summary>Details</summary>", "", *details, "", "</details>"]
    if report_url:
        lines += ["", f"[Open the interactive report]({report_url})"]
    lines += ["", f"<sub>calibragate {r['tool']['version']} · judge `{r['judge']['fingerprint']}` · runs "
                  f"`{r['base']['run_id']}` → `{r['cand']['run_id']}`</sub>"]
    return "\n".join(lines) + "\n"
