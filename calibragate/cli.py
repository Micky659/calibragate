"""`calibragate` command line."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .judge import JudgeError

console = Console(stderr=True)
COLORS = {"PASS": "green", "REGRESSION": "red", "INCONCLUSIVE": "magenta"}


def _progress(desc: str) -> tuple[Progress, Any]:
    prog = Progress(TextColumn(f"[bold]{desc}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                    console=console, transient=True)
    task = prog.add_task(desc, total=None)
    return prog, lambda k, n: prog.update(task, completed=k, total=n)


def _cases(path: str | None) -> list[dict[str, Any]]:
    from .model import load_cases

    return load_cases(path) if path else []


def _cfg(args: argparse.Namespace) -> Any:
    from .evaluate import Config

    if args.config != "calibragate.yaml" and not Path(args.config).exists():
        raise FileNotFoundError(f"config file not found: {args.config}")
    cfg = Config.load(args.config)
    for key in ("contract", "calibration", "labels"):
        if getattr(args, key, None):
            setattr(cfg, key, getattr(args, key))
    if getattr(args, "margin", None) is not None:
        cfg.gate.margin = args.margin
    if getattr(args, "floor", None) is not None:
        cfg.gate.floor = args.floor
    if getattr(args, "method", None):
        cfg.gate.method = args.method
    if getattr(args, "no_probes", False):
        cfg.gate.probes = False
    if getattr(args, "fail_on_inconclusive", False) and "inconclusive" not in cfg.gate.fail_on:
        cfg.gate.fail_on.append("inconclusive")
    return cfg


# ----------------------------------------------------------------------------------------------------------
def cmd_demo(args: argparse.Namespace) -> int:
    from .demo.run import build_demo

    out = Path(args.out)
    console.print(Panel.fit("[bold]CalibraGate demo[/]\nA support agent, a pull request that cuts tokens by a third, and the "
                            "question every reviewer asks: did it get worse?\nEverything runs offline with a simulated "
                            "model, judge and annotator.", border_style="cyan"))
    result = build_demo(out, log=lambda m: console.print(f"  [dim]•[/] {m}"))
    _print_result(result)
    report = (out / "report.html").resolve()
    console.print(f"\n[bold]Report:[/] {report}\n[bold]PR comment:[/] {out / 'summary.md'}")
    console.print("\nRe-run any step yourself, e.g.:\n"
                  f"  calibragate eval {out}/baseline.jsonl {out}/candidate.jsonl --config {out}/calibragate.yaml "
                  f"--report {out}/report.html")
    if args.open:
        webbrowser.open(report.as_uri())
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    from .redact import Redactor
    from .runner import record
    from .sdk import load_faults

    cases = _cases(args.cases)
    prog, cb = _progress("recording")
    with prog:
        run = record(args.agent, cases, args.label or Path(args.out).stem, args.repeats, load_faults(args.faults),
                     progress=cb, workers=args.workers)
    if not args.no_redact:
        r = Redactor()
        r.run(run)
        if r.counts:
            console.print(f"redacted: {', '.join(f'{k}×{v}' for k, v in sorted(r.counts.items()))}")
    run.save(args.out)
    errors = sum(1 for t in run.traces if t.error)
    console.print(f"[green]✓[/] recorded {len(run.traces)} traces ({len(cases)} cases × {args.repeats}) → {args.out}"
                  + (f"  [yellow]{errors} agent errors[/]" if errors else ""))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .runner import replay
    from .sdk import load_faults

    cassette = RunSet.load(args.cassette)
    cases = {c["id"]: c for c in _cases(args.cases)} if args.cases else None
    prog, cb = _progress("replaying")
    with prog:
        run, rep = replay(args.agent, cassette, cases, tool_miss="strict" if args.strict else "nearest",
                          llm_miss="live" if args.live else "strict", faults=load_faults(args.faults), progress=cb)
    if args.out:
        run.save(args.out)
    st = rep["stats"]
    console.print(f"replayed {rep['traces']} traces · model calls from cassette {st.get('llm_recorded', 0)} · "
                  f"tools recorded {st.get('tool_recorded', 0)}, nearest {st.get('tool_nearest', 0)}, live "
                  f"{st.get('tool_live', 0)}")
    if rep["stale"]:
        console.print(f"[red]✗ stale cassette:[/] {len(rep['stale'])} trace(s) made model requests that are not recorded "
                      "(prompt, model or inputs changed). Re-record with `calibragate record`.")
        for s in rep["stale"][:5]:
            console.print(f"   {s['case_id']}#{s['repeat']}: {s['error'][:160]}")
        return 4
    if rep["output_changed"] and not args.faults:
        console.print(f"[yellow]! outputs changed on replay for {len(rep['output_changed'])} case(s): code outside the "
                      "recorded calls is non-deterministic or changed.[/]")
        return 4 if args.strict else 0
    console.print("[green]✓ cassette is fresh: the code reproduces every recorded run[/]")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from .model import RunSet

    run = RunSet.load(args.input, label=args.label)
    run.save(args.out)
    console.print(f"[green]✓[/] imported {len(run.traces)} traces ({len(run.case_ids)} cases) → {args.out}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .otel import export_otlp

    run = RunSet.load(args.input)
    Path(args.out).write_text(json.dumps(export_otlp(run, args.service)), encoding="utf-8")
    console.print(f"[green]✓[/] wrote OTLP/JSON with {sum(len(t.spans) for t in run.traces)} spans → {args.out}")
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .otel import lint

    findings = lint(RunSet.load(args.input))
    if not findings:
        console.print("[green]✓ no findings: the traces carry everything CalibraGate needs[/]")
        return 0
    t = Table("severity", "rule", "span", "message", box=None, header_style="bold dim")
    for f in findings:
        t.add_row({"error": "[red]error[/]", "warn": "[yellow]warn[/]"}.get(f.severity, f.severity), f.rule, f.span,
                  f.message)
    console.print(t)
    return 1 if any(f.severity == "error" for f in findings) else 0


def cmd_redact(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .redact import Redactor, load_patterns

    run = RunSet.load(args.input)
    r = Redactor(load_patterns(args.patterns, args.disable), salt=args.salt or "")
    r.run(run)
    out = args.input if args.in_place else (args.out or args.input.replace(".jsonl", ".redacted.jsonl"))
    run.save(out)
    console.print(f"[green]✓[/] redacted {sum(r.counts.values())} value(s) "
                  f"({', '.join(f'{k}×{v}' for k, v in sorted(r.counts.items())) or 'none'}) → {out}")
    return 0


def cmd_mine(args: argparse.Namespace) -> int:
    from . import contract
    from .judge import Judge
    from .model import RunSet

    run = RunSet.load(args.input)
    passed = None
    if not args.all:
        cfg = _cfg(args)
        judge = Judge(cfg.judge, cfg.judgments)
        passed = {(t.case_id, t.repeat) for t in run.traces if judge.judge_trace(t).passed}
        console.print(f"mining from {len(passed)} of {len(run.traces)} runs the judge passed")
    doc = contract.mine(run, passed, slack=args.slack)
    Path(args.out).write_text(contract.dump(doc), encoding="utf-8")
    tools = doc["tools"]
    console.print(f"[green]✓[/] {args.out}: {len(tools['allowed'])} tools, {sum(len(v) for v in tools['transitions'].values())} "
                  f"transitions, {len(tools['precedence'])} precedence rules"
                  + (", output schema" if doc.get("output") else "") + (", citation rule" if doc.get("citations") else ""))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from . import contract
    from .model import RunSet

    doc = contract.load(args.contract)
    viol = contract.check_run(RunSet.load(args.input), doc)
    t = Table("case", "severity", "rule", "message", box=None, header_style="bold dim")
    n_err = 0
    for (case, rep), vs in viol.items():
        for v in vs:
            n_err += v.severity == "error"
            t.add_row(f"{case}#{rep}", "[red]error[/]" if v.severity == "error" else "[yellow]warn[/]", v.rule, v.message)
    console.print(t if t.row_count else "[green]✓ every run satisfies the contract[/]")
    return 1 if n_err else 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .evaluate import calibrate
    from .judge import Judge
    from .labels import load_labels

    cfg = _cfg(args)
    labels = [lab for lab in load_labels(cfg.labels) if not (args.calibration_only and lab.run_id)]
    if not labels:
        console.print(f"[red]no labels in {cfg.labels}[/]")
        return 2
    judge = Judge(cfg.judge, cfg.judgments)
    doc = calibrate(judge, labels, cfg.calibration)
    q = doc["quality"]
    t = Table(box=None, show_header=False)
    t.add_row("judge fingerprint", judge.fp)
    t.add_row("labels", f"{q['n']} ({q['m1']} human-pass, {q['m0']} human-fail)")
    t.add_row("sensitivity", f"{q['q1']:.1%}  CI {q['q1_ci'][0]:.1%}–{q['q1_ci'][1]:.1%}")
    t.add_row("specificity", f"{q['q0']:.1%}  CI {q['q0_ci'][0]:.1%}–{q['q0_ci'][1]:.1%}")
    t.add_row("Youden's J", f"{q['youden']:.2f}  CI {q['youden_ci'][0]:.2f}–{q['youden_ci'][1]:.2f}")
    t.add_row("Cohen's κ", f"{q['kappa']:.2f}")
    console.print(Panel(t, title="judge calibration", border_style="cyan"))
    console.print(f"[green]✓[/] {cfg.calibration}  ({len(doc['disagreements'])} disagreements saved for review)")
    return 0


def cmd_sample_labels(args: argparse.Namespace) -> int:
    from .blame import judge_all
    from .evaluate import _quality_from
    from .judge import Judge
    from .labels import export_csv, label_interactively, sample_items
    from .model import RunSet

    cfg = _cfg(args)
    base, cand = RunSet.load(args.baseline), RunSet.load(args.candidate)
    judge = Judge(cfg.judge, cfg.judgments)
    verdicts = judge_all(judge, [base, cand])
    quality = None
    if cfg.calibration and Path(cfg.calibration).exists():
        doc = json.loads(Path(cfg.calibration).read_text(encoding="utf-8"))
        if doc.get("fingerprint") == judge.fp:
            quality = _quality_from(doc)
    queue = sample_items(base, cand, verdicts, args.budget, quality, seed=args.seed, which=args.which)
    console.print(f"drew {len(queue)} items (Neyman-allocated Poisson sample; inclusion probabilities are stored with "
                  "each label so the estimate stays unbiased)")
    if args.csv:
        export_csv(queue, args.csv)
        console.print(f"[green]✓[/] {args.csv}: fill the 'human' column with 1/0, then `calibragate label --import "
                      f"{args.csv}`")
        return 0
    n = label_interactively(queue, cfg.labels, show_judge=args.show_judge, verdicts=verdicts, by=args.by or "")
    console.print(f"[green]✓[/] {n} label(s) appended to {cfg.labels}")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    from .labels import import_csv

    cfg = _cfg(args)
    n = import_csv(args.import_csv, cfg.labels, by=args.by or "")
    console.print(f"[green]✓[/] imported {n} label(s) into {cfg.labels}")
    return 0


def _blame(args: argparse.Namespace, base: Any, cand: Any, judge: Any) -> dict[str, Any] | None:
    from .blame import counterfactual_blame, heuristic_blame, judge_all
    from .runner import resolve_agent

    verdicts = judge_all(judge, [base, cand])
    if not getattr(args, "agent", None):
        return heuristic_blame(base, cand, verdicts)
    cases = {c["id"]: c for c in _cases(args.cases)} if args.cases else {}
    prog, cb = _progress("counterfactual blame")
    with prog:
        return counterfactual_blame(base, cand, resolve_agent(args.agent), cases, judge, verdicts,
                                    allow_live=args.live, max_sites=args.max_sites, progress=cb)


def cmd_blame(args: argparse.Namespace) -> int:
    from .judge import Judge
    from .model import RunSet

    cfg = _cfg(args)
    base, cand = RunSet.load(args.baseline), RunSet.load(args.candidate)
    res = _blame(args, base, cand, Judge(cfg.judge, cfg.judgments))
    assert res is not None
    console.print(Panel(res["headline"], title=f"blame · {res['method']}", border_style="red"))
    t = Table("intervention", "site", "root cause", "sufficient", "tried", box=None, header_style="bold dim")
    for s in res["sites"][:10]:
        t.add_row(s.get("kind", "first-divergence"), s["site"], str(s.get("root_cause", s["fixed"])), str(s["fixed"]),
                  str(s["tried"]))
    console.print(t)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


def _load_blame(path: str, base: Any, cand: Any, judge: Any) -> dict[str, Any] | None:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = doc.get("runs") or {}
    if runs.get("base") != base.run_id or runs.get("cand") != cand.run_id:
        console.print(f"[yellow]! ignoring {path}: it was computed for different runs (re-run `calibragate blame`)[/]")
        return None
    if doc.get("judge") and doc["judge"] != judge.fp:
        console.print(f"[yellow]! ignoring {path}: it was computed with a different judge[/]")
        return None
    return doc


def cmd_judge(args: argparse.Namespace) -> int:
    """Judge every trace (and the invariance probes `eval` will run) so CI can gate offline from the cache."""
    from .judge import Judge, run_probes
    from .model import RunSet

    cfg = _cfg(args)
    judge = Judge(cfg.judge, cfg.judgments)
    total = passed = 0
    for path in args.runs:
        run = RunSet.load(path)
        verdicts = {}
        prog, cb = _progress(f"judging {Path(path).name}")
        with prog:
            for k, t in enumerate(run.traces):
                verdicts[t.trace_id] = judge.judge_trace(t)
                passed += verdicts[t.trace_id].passed
                total += 1
                cb(k + 1, len(run.traces))
        if cfg.gate.probes and not args.no_probes:
            rep = run_probes(judge, run.traces, verdicts)
            console.print(f"  probes on {Path(path).name}: verbosity {rep.verbosity_flips}/{rep.verbosity_n} flipped, "
                          f"consistency {rep.consistency_flips}/{rep.consistency_n} flipped")
    console.print(f"[green]✓[/] {total} verdicts ({passed} pass), {judge.calls} new model call(s); cache: {cfg.judgments}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import evaluate
    from .judge import Judge
    from .model import RunSet
    from .report import render_html, render_markdown

    cfg = _cfg(args)
    base, cand = RunSet.load(args.baseline, args.baseline_label), RunSet.load(args.candidate, args.candidate_label)
    judge = Judge(cfg.judge, cfg.judgments, offline=True if args.offline else None)
    blame = None
    if args.blame_file:
        blame = _load_blame(args.blame_file, base, cand, judge)
    elif args.agent or args.blame:
        blame = _blame(args, base, cand, judge)
    prog, cb = _progress("judging")
    with prog:
        result = evaluate(base, cand, cfg, judge, blame=blame, progress=cb)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_html(result), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown(result, args.report_url), encoding="utf-8")
    _print_result(result)
    if args.report:
        console.print(f"\n[bold]report:[/] {Path(args.report).resolve()}")
    return int(result["exit_code"]) if not args.no_fail else 0


def cmd_power(args: argparse.Namespace) -> int:
    from .stats import cases_for_power, power

    kw = {"youden": args.judge_j, "margin": args.margin, "alpha": args.alpha}
    n = cases_for_power(args.base, args.drop, args.target, **kw)
    console.print(f"To detect a true drop of {args.drop:.0%} from {args.base:.0%} with {args.target:.0%} power "
                  f"(α = {args.alpha}, judge J = {args.judge_j}): [bold]≈ {n} paired cases[/]")
    t = Table("cases", "power", box=None, header_style="bold dim")
    for k in sorted({max(10, n // 4), max(10, n // 2), n, n * 2}):
        t.add_row(str(k), f"{power(k, args.base, args.drop, **kw):.0%}")
    console.print(t)
    return 0


def _print_result(r: dict[str, Any]) -> None:
    v = r["verdict"]
    e = r["estimate"]
    color = COLORS.get(v, "white")
    what = "judge pass rate" if r["method"] == "raw" else "true pass rate"
    body = (f"[bold {color}]{v}[/]  ·  {what} {e['base']['estimate']:.1%} → {e['cand']['estimate']:.1%}  "
            f"(Δ {100 * e['delta']['estimate']:+.1f} pts, 95% CI {100 * e['delta']['lo']:+.1f} to {100 * e['delta']['hi']:+.1f})\n"
            f"{r['decision']['reason']}\n[dim]method: {r['method']} — {r['method_reason']}[/]")
    for b in r.get("blocking") or []:
        body += f"\n[red]• {b}[/]"
    if r.get("blame") and r["blame"].get("headline"):
        body += f"\n[bold]why:[/] {r['blame']['headline']}"
    console.print(Panel(body, title="CalibraGate", border_style=color))
    t = Table("estimator", "main", "PR", "Δ (95% CI)", box=None, header_style="bold dim")
    for key, name in (("raw", "judge (uncorrected)"), ("rg", "Rogan–Gladen (shared cal.)"), ("ppi", "PPI++ (per-version)")):
        es = r["estimates"]
        if f"{key}_delta" in es:
            d = es[f"{key}_delta"]
            mark = " ◀" if key == r["method"] else ""
            t.add_row(name + mark, f"{es[key + '_base']['estimate']:.1%}", f"{es[key + '_cand']['estimate']:.1%}",
                      f"{100 * d['estimate']:+.1f} ({100 * d['lo']:+.1f}, {100 * d['hi']:+.1f})")
    if r.get("ground_truth"):
        g = r["ground_truth"]
        t.add_row("[dim]ground truth (demo)[/]", f"{g['base']:.1%}", f"{g['cand']:.1%}", f"{100 * g['delta']:+.1f}")
    console.print(t)


# ----------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="calibragate", description="Statistically honest CI gates for AI agents.")
    p.add_argument("--version", action="version", version=f"calibragate {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def config_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", default="calibragate.yaml", help="config file (default: calibragate.yaml)")

    sp = sub.add_parser("demo", help="build the offline demo and its report")
    sp.add_argument("--out", default="calibragate-demo")
    sp.add_argument("--open", action="store_true", help="open the report in a browser")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("record", help="run an agent over test cases live and record a cassette")
    sp.add_argument("agent", help="module:function taking the case input")
    sp.add_argument("--cases", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--label")
    sp.add_argument("--repeats", type=int, default=3)
    sp.add_argument("--faults", help="YAML fault profile to inject into tool calls")
    sp.add_argument("--no-redact", action="store_true", help="skip secret/PII scrubbing")
    sp.add_argument("--workers", type=int, default=1, help="run cases in parallel threads")
    sp.set_defaults(fn=cmd_record)

    sp = sub.add_parser("replay", help="re-run an agent against its cassette; fails if the cassette is stale")
    sp.add_argument("agent")
    sp.add_argument("cassette")
    sp.add_argument("--cases")
    sp.add_argument("--out")
    sp.add_argument("--strict", action="store_true", help="unrecorded tool calls and changed outputs fail")
    sp.add_argument("--live", action="store_true", help="allow model calls that are not in the cassette")
    sp.add_argument("--faults")
    sp.set_defaults(fn=cmd_replay)

    sp = sub.add_parser("import", help="convert OTLP JSON or span JSONL (incl. OpenInference) into a cassette")
    sp.add_argument("input")
    sp.add_argument("--out", required=True)
    sp.add_argument("--label")
    sp.set_defaults(fn=cmd_import)

    sp = sub.add_parser("export", help="write a cassette as OTLP/JSON")
    sp.add_argument("input")
    sp.add_argument("--out", required=True)
    sp.add_argument("--service", default="calibragate")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("lint", help="check traces against the OpenTelemetry GenAI conventions")
    sp.add_argument("input")
    sp.set_defaults(fn=cmd_lint)

    sp = sub.add_parser("redact", help="scrub secrets and PII from a cassette")
    sp.add_argument("input")
    sp.add_argument("--out")
    sp.add_argument("--in-place", action="store_true")
    sp.add_argument("--patterns", help="YAML of extra NAME: regex patterns")
    sp.add_argument("--disable", nargs="*", default=[], help="built-in patterns to turn off, e.g. IPV4 PHONE")
    sp.add_argument("--salt", help="salt for the replacement digests")
    sp.set_defaults(fn=cmd_redact)

    sp = sub.add_parser("mine", help="mine a behavioural contract from passing baseline runs")
    sp.add_argument("input")
    sp.add_argument("--out", default="contract.yaml")
    sp.add_argument("--all", action="store_true", help="use every run, not only judge-passed ones")
    sp.add_argument("--slack", type=float, default=1.25)
    config_args(sp)
    sp.set_defaults(fn=cmd_mine)

    sp = sub.add_parser("check", help="check runs against a contract")
    sp.add_argument("input")
    sp.add_argument("--contract", default="contract.yaml")
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("calibrate", help="measure the judge against human labels")
    config_args(sp)
    sp.add_argument("--labels")
    sp.add_argument("--calibration")
    sp.add_argument("--calibration-only", action="store_true", help="ignore labels sampled from specific runs")
    sp.set_defaults(fn=cmd_calibrate)

    sp = sub.add_parser("sample-labels", help="draw the most informative items to label, then label them blind")
    sp.add_argument("baseline")
    sp.add_argument("candidate")
    sp.add_argument("--budget", type=int, default=30)
    sp.add_argument("--which", choices=["both", "base", "cand"], default="both")
    sp.add_argument("--csv", help="export to CSV instead of labelling in the terminal")
    sp.add_argument("--show-judge", action="store_true", help="show the judge's verdict (not blind)")
    sp.add_argument("--by", help="annotator name stored with each label")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--labels")
    config_args(sp)
    sp.set_defaults(fn=cmd_sample_labels)

    sp = sub.add_parser("label", help="import labels from a filled-in CSV")
    sp.add_argument("--import", dest="import_csv", required=True)
    sp.add_argument("--by")
    sp.add_argument("--labels")
    config_args(sp)
    sp.set_defaults(fn=cmd_label)

    def blame_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--agent", help="module:function of the candidate agent, for counterfactual replay")
        sp.add_argument("--cases")
        sp.add_argument("--live", action="store_true", help="allow live model/tool calls during interventions")
        sp.add_argument("--max-sites", type=int, default=6)

    sp = sub.add_parser("blame", help="attribute a regression to the step that caused it")
    sp.add_argument("baseline")
    sp.add_argument("candidate")
    sp.add_argument("--json")
    blame_args(sp)
    config_args(sp)
    sp.set_defaults(fn=cmd_blame)

    sp = sub.add_parser("judge", help="judge every trace of one or more runs and cache the verdicts")
    sp.add_argument("runs", nargs="+")
    sp.add_argument("--no-probes", action="store_true", help="skip the judge invariance probes")
    config_args(sp)
    sp.set_defaults(fn=cmd_judge)

    sp = sub.add_parser("eval", help="compare two runs and decide: PASS, REGRESSION or INCONCLUSIVE")
    sp.add_argument("baseline")
    sp.add_argument("candidate")
    sp.add_argument("--baseline-label")
    sp.add_argument("--candidate-label")
    sp.add_argument("--report", help="write the interactive HTML report")
    sp.add_argument("--json", help="write result.json")
    sp.add_argument("--md", help="write the Markdown summary (PR comment)")
    sp.add_argument("--report-url", help="link to the hosted report, used in the Markdown")
    sp.add_argument("--blame", action="store_true", help="include blame (heuristic unless --agent is given)")
    sp.add_argument("--margin", type=float)
    sp.add_argument("--floor", type=float)
    sp.add_argument("--method", choices=["auto", "ppi", "rg", "raw"])
    sp.add_argument("--contract")
    sp.add_argument("--labels")
    sp.add_argument("--calibration")
    sp.add_argument("--no-probes", action="store_true")
    sp.add_argument("--offline", action="store_true",
                    help="never call the judge model: every verdict must be in the committed judgment cache")
    sp.add_argument("--blame-file", help="blame.json from `calibragate blame --json`, computed where models are "
                                         "reachable; used only if it was computed for these exact runs")
    sp.add_argument("--fail-on-inconclusive", action="store_true")
    sp.add_argument("--no-fail", action="store_true", help="always exit 0 (report only)")
    blame_args(sp)
    config_args(sp)
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("power", help="how many cases you need to detect a given drop")
    sp.add_argument("--base", type=float, required=True, help="baseline pass rate, e.g. 0.9")
    sp.add_argument("--drop", type=float, required=True, help="drop to detect, e.g. 0.05")
    sp.add_argument("--judge-j", type=float, default=1.0, help="judge Youden J (1 = perfect judge)")
    sp.add_argument("--margin", type=float, default=0.0)
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--target", type=float, default=0.8)
    sp.set_defaults(fn=cmd_power)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except (FileNotFoundError, ValueError, JudgeError) as exc:
        console.print(f"[red]error:[/] {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
