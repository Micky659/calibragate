"""The verdict in the terminal: the decision first, in words, then what changed and what to do. The statistics are one
flag away (`--details`)."""

from __future__ import annotations

import os
from typing import Any

from rich.markup import escape
from rich.table import Table

from .markdown import TITLE, too_coarse, wanted_next

COLORS = {"PASS": "green", "REGRESSION": "red", "INCONCLUSIVE": "yellow", "NOT_ENOUGH_EVIDENCE": "yellow",
          "ADVISORY": "blue", "JUDGE_UNTRUSTED": "red", "CONTRACT_VIOLATION": "red", "PROTOCOL_CHANGE": "cyan",
          "ENVIRONMENT_DRIFT": "magenta"}


def scale(lo: float, hi: float, est: float, margin: float, width: int = 56, ascii_only: bool = False) -> list[str]:
    """The likely range of the change drawn on a line, with 0 and the limit marked."""
    left, right = min(lo, -margin) - 0.01, max(hi, 0.0) + 0.01
    line, dot, tick = ("-", "o", "|") if ascii_only else ("━", "●", "┆")

    def at(x: float) -> int:
        return min(width - 1, max(0, round((x - left) / (right - left) * (width - 1))))

    bar = [" "] * width
    for x in (-margin, 0.0):
        bar[at(x)] = tick
    for i in range(at(lo), at(hi) + 1):
        bar[i] = line
    bar[at(est)] = dot
    marks = [" "] * (width + 14)
    limit, zero = at(-margin), at(0.0)
    text = f"limit {-100 * margin:.0f}"
    start = max(0, min(limit - len(text) + 1, zero - len(text) - 2))
    marks[start:start + len(text)] = text
    word = "no change"
    marks[zero:zero + len(word)] = word
    return ["".join(bar).rstrip(), "".join(marks).rstrip()]


def _share(case: dict[str, Any], side: str) -> str:
    v = case[side]["verdicts"]
    return f"{sum(x['pass'] for x in v)}/{len(v)}"


def worse_cases(r: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """(case, before, after, reason) for every case that passes less often, biggest drop first."""
    hit = sorted((c for c in r["cases"] if c["cand"]["rate"] < c["base"]["rate"]),
                 key=lambda c: c["cand"]["rate"] - c["base"]["rate"])
    out = []
    for c in hit:
        why = next((str(v.get("reason") or "") for v in c["cand"]["verdicts"] if not v["pass"]), "")
        out.append((c["case_id"], _share(c, "base"), _share(c, "cand"), "" if why == "imported score" else " ".join(why.split())))
    return out


def print_result(console: Any, r: dict[str, Any], details: bool = False) -> None:
    v, e, o = r["verdict"], r["estimate"], r.get("outcome") or {}
    color, d = COLORS.get(v, "white"), e["delta"]
    level = round(100 * (1 - 2 * r["alpha"]))
    would = "" if os.environ.get("CI") else "would "
    state = ("would block a merge" if would else "blocks the merge") if o.get("blocking") else f"{would or 'does '}not block"
    say = console.print
    say(f"\n[bold {color}]{TITLE.get(v, v)}[/]  [dim]{v} · exit {r['exit_code']} · {state}[/]")
    say(escape(o.get("plain_language") or r["decision"]["reason"]))
    who = "pass" if r["calibrated"] else "pass, says the unchecked grader"
    n, k = r["cases_paired"], r["cand"]["repeats"]
    say(f"\n  before  [bold]{100 * e['base']['estimate']:.0f}[/] of 100 answers {who}\n"
        f"  after   [bold]{100 * e['cand']['estimate']:.0f}[/] of 100"
        f"   [dim]{n} cases × {k} run{'s' if k != 1 else ''} each[/]")
    ascii_only = not str(getattr(console, "encoding", "utf-8")).lower().startswith("utf")
    for row in scale(d["lo"], d["hi"], d["estimate"], r["margin"], ascii_only=ascii_only):
        say("  " + row, markup=False, highlight=False)
    say(f"  [dim]The real change is likely between {100 * d['lo']:+.0f} and {100 * d['hi']:+.0f} points ({level}% "
        f"confidence). You allow {-100 * r['margin']:.0f}.[/]")
    coarse = too_coarse(r)
    if coarse:
        say(f"  {escape(coarse)}")

    worse = worse_cases(r)
    if worse:
        say(f"\n[bold]Got worse[/] ({len(worse)} of {n} cases)")
        for case, b, c, why in worse[:5]:
            say(f"  {escape(case)}  [dim]passed {b}, now {c}{' · ' + escape(why[:90]) if why else ''}[/]")
        if len(worse) > 5:
            say(f"  [dim]… and {len(worse) - 5} more (--open shows them all)[/]")
    for text in missing(r):
        say(f"[yellow]![/] {escape(text)}")
    if o.get("reasons"):
        say("\n[bold]Why[/]")
        for x in o["reasons"][:6]:
            say(f"  {escape(x)}")
    blame = r.get("blame") or {}
    if blame.get("headline") and blame.get("sites"):
        say(f"\n[bold]Where it broke[/]\n  {escape(blame['headline'])}")
    say(f"\n[bold]Next[/]  {escape(wanted_next(r).replace('`', ''))}")
    if details:
        _details(console, r, level)
    else:
        word = v.lower().replace("_", "-")
        say(f"[dim]More: --details for the statistics · --open for the full report · cg explain {word}[/]")


def missing(r: dict[str, Any]) -> list[str]:
    """Cases that could not be compared: silence here would let a change drop its hard cases."""
    out = []
    for key, where, other in (("cases_only_base", "before", "after"), ("cases_only_cand", "after", "before")):
        ids = r.get(key) or []
        if ids:
            out.append(f"{len(ids)} case(s) only in {where}, not in {other}, so not compared: "
                       f"{', '.join(ids[:4])}{', …' if len(ids) > 4 else ''}")
    return out


def _details(console: Any, r: dict[str, Any], level: int) -> None:
    console.print(f"\n[bold]Statistics[/]\n  {escape(r['decision']['reason'])} · {r['estimand']} estimand · tolerance "
                  f"{100 * r['margin']:.0f} pts\n  method: {r['method']} · {escape(r['method_reason'])}")
    rc = r.get("receipt") or {}
    if rc.get("plain"):
        console.print(f"  receipt: {escape(rc['plain'])}")
    for c in r["judge"]["checks"]:
        console.print(f"  {c['id']} ({c['status']}): {escape(c['message'])}")
    t = Table("estimator", "before", "after", f"change ({level}% interval)", box=None, header_style="bold dim")
    raw = "pass/fail as given" if r.get("exact") else "AI grader (uncorrected)"
    for key, name in (("raw", raw), ("rg", "Rogan–Gladen (shared calibration)"), ("ppi", "corrected with human labels")):
        es = r["estimates"]
        if f"{key}_delta" in es:
            d = es[f"{key}_delta"]
            t.add_row(name + (" ◀" if key == r["method"] else ""), f"{es[key + '_base']['estimate']:.1%}",
                      f"{es[key + '_cand']['estimate']:.1%}",
                      f"{100 * d['estimate']:+.1f} ({100 * d['lo']:+.1f}, {100 * d['hi']:+.1f})")
    if r.get("ground_truth"):
        g = r["ground_truth"]
        t.add_row("[dim]ground truth (demo)[/]", f"{g['base']:.1%}", f"{g['cand']:.1%}", f"{100 * g['delta']:+.1f}")
    console.print(t)
