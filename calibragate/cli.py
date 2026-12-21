"""`calibragate` command line.

Golden path: `calibragate init`, `calibragate check BASE PR`, `calibragate label BASE PR`. Everything else is
for experts and keeps its 0.2 name.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .judge import JudgeError

console = Console(stderr=True)
COLORS = {"PASS": "green", "REGRESSION": "red", "INCONCLUSIVE": "magenta", "NOT_ENOUGH_EVIDENCE": "magenta",
          "ADVISORY": "yellow", "JUDGE_UNTRUSTED": "red", "CONTRACT_VIOLATION": "red", "PROTOCOL_CHANGE": "cyan"}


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

    cfg = Config.load(getattr(args, "config", None))
    for key in ("contract", "calibration", "labels"):
        if getattr(args, key, None):
            setattr(cfg, key, getattr(args, key))
    proto = cfg.protocol
    if getattr(args, "margin", None) is not None:
        proto.margin = args.margin
    if getattr(args, "tolerance", None) is not None:
        proto.margin = args.tolerance / 100
    if getattr(args, "floor", None) is not None:
        proto.floor = args.floor
    if getattr(args, "method", None):
        proto.method = args.method
    if getattr(args, "estimand", None):
        proto.estimand = args.estimand
    if getattr(args, "no_probes", False):
        proto.probes = "off"
    if getattr(args, "fail_on_inconclusive", False):
        proto.inconclusive = "block"
        if "inconclusive" not in proto.fail_on:
            proto.fail_on.append("inconclusive")
    if getattr(args, "receipt_sims", None) is not None:
        proto.receipt_sims = args.receipt_sims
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
                  f"  calibragate check {out}/baseline.jsonl {out}/candidate.jsonl --config {out}/evals/gate.toml "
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
        run, rep = replay(args.agent, cassette, cases, tool_miss="nearest" if args.nearest else "strict",
                          llm_miss="live" if args.live else "strict", faults=load_faults(args.faults), progress=cb)
    if args.out:
        run.save(args.out)
    st = rep["stats"]
    console.print(f"replayed {rep['traces']} traces · model calls from cassette {st.get('llm_recorded', 0)} · "
                  f"tools recorded {st.get('tool_recorded', 0)}, nearest {st.get('tool_nearest', 0)}, live "
                  f"{st.get('tool_live', 0)}")
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if rep["stale"]:
        console.print(f"[red]✗ stale cassette:[/] {len(rep['stale'])} trace(s) made model requests that are not recorded "
                      "(prompt, model, code or inputs changed). Re-record with `calibragate record`.")
        for s in rep["stale"][:5]:
            console.print(f"   {escape(s['case_id'])}#{s['repeat']}: {escape(s['error'][:160])}")
        if args.md:
            from .report.markdown import render_stale

            Path(args.md).write_text(render_stale(rep, args.cassette, args.fix_hint, args.run_url), encoding="utf-8")
        return 4
    if rep.get("substituted"):
        console.print(f"[yellow]! {rep['substituted']} tool call(s) were answered with a similar recorded call "
                      "(--nearest): the replay is an approximation, not evidence[/]")
    if rep.get("legacy_llm_spans"):
        console.print(f"[dim]{rep['legacy_llm_spans']} model call(s) were recorded before code hashing (0.2): only "
                      "their request is checked; re-record to also catch module-constant edits[/]")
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


def cmd_check_contract(args: argparse.Namespace) -> int:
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


def cmd_label(args: argparse.Namespace) -> int:
    """`label --import file.csv`, or `label BASE PR`: draw the most informative answers and grade them blind."""
    from .labels import import_csv

    cfg = _cfg(args)
    if args.import_csv:
        n = import_csv(args.import_csv, cfg.labels, by=args.by or "")
        console.print(f"[green]✓[/] imported {n} label(s) into {cfg.labels}")
        return 0
    if not (args.baseline and args.candidate):
        console.print("[red]error:[/] give two runs (`calibragate label BASE.jsonl PR.jsonl`) or --import FILE.csv")
        return 64
    return _sample_and_label(args, cfg)


def _sample_and_label(args: argparse.Namespace, cfg: Any) -> int:
    from .blame import judge_all
    from .evaluate import _quality_from
    from .judge import Judge
    from .labels import export_csv, label_interactively, load_labels, pending, sample_items
    from .model import RunSet

    base, cand = RunSet.load(args.baseline), RunSet.load(args.candidate)
    judge = Judge(cfg.judge, cfg.judgments)
    verdicts = judge_all(judge, [base, cand])
    quality = None
    if cfg.calibration and Path(cfg.calibration).exists():
        doc = json.loads(Path(cfg.calibration).read_text(encoding="utf-8"))
        if doc.get("fingerprint") == judge.fp:
            quality = _quality_from(doc)
    queue = sample_items(base, cand, verdicts, args.budget, quality, seed=args.seed, which=args.which)
    todo = pending(queue, load_labels(cfg.labels))
    console.print(f"drew {len(queue)} answers to grade ({len(queue) - len(todo)} already done). They are shuffled and "
                  "shown without the version or the AI grader's verdict. Grade every one: press ? when unsure.")
    if args.csv:
        export_csv(todo, args.csv)
        console.print(f"[green]✓[/] {args.csv}: fill the 'human' column with 1, 0 or ?, then "
                      f"`calibragate label --import {args.csv}`")
        return 0
    n = label_interactively(todo, cfg.labels, show_judge=args.show_judge, verdicts=verdicts, by=args.by or "")
    left = len(todo) - n
    console.print(f"[green]✓[/] {n} label(s) appended to {cfg.labels}"
                  + (f" · {left} left: run the same command again to resume" if left else ""))
    return 0


def cmd_sample_labels(args: argparse.Namespace) -> int:
    return _sample_and_label(args, _cfg(args))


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
    from .judge import Judge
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
        if cfg.protocol.probes != "off" and not args.no_probes:
            from .evaluate import _probes

            rep, how = _probes(cfg, judge, run.traces, verdicts)
            if rep and "error" not in rep:
                console.print(f"  probes ({how}): verbosity {rep['verbosity_flips']}/{rep['verbosity_n']} flipped, "
                              f"consistency {rep['consistency_flips']}/{rep['consistency_n']} flipped")
    console.print(f"[green]✓[/] {total} verdicts ({passed} pass), {judge.calls} new model call(s); cache: {cfg.judgments}")
    return 0


def _base_ref(args: argparse.Namespace, auto: bool) -> str | None:
    if getattr(args, "baseline_ref", None):
        return None if args.baseline_ref in ("none", "off", "") else args.baseline_ref
    if auto and os.environ.get("GITHUB_BASE_REF"):
        return f"origin/{os.environ['GITHUB_BASE_REF']}"
    return None


def cmd_check(args: argparse.Namespace, auto_anchor: bool = True) -> int:
    """The gate: grade the PR's run against the baseline's under the base branch's rules."""
    import tempfile

    from . import gvr
    from .evaluate import evaluate
    from .judge import Judge
    from .model import RunSet
    from .protocol import anchor
    from .report import render_html, render_markdown

    if args.candidate is None:  # 0.2 form: `calibragate check RUN --contract contract.yaml`
        console.print("[dim]`check RUN --contract` is now `check-contract`; running that.[/]")
        args.input = args.baseline
        return cmd_check_contract(args)
    cfg = _cfg(args)
    diff = None
    ref = _base_ref(args, auto_anchor)
    if ref and cfg.path:
        diff = anchor(Path(cfg.path), _plumb_of(cfg), ref, Path(tempfile.mkdtemp(prefix="calibragate-base-")))
        cfg = cfg.anchored(diff)
        if diff.changed:
            console.print(f"[cyan]protocol change:[/] {escape('; '.join(diff.reasons[:4]))}. Grading under the rules "
                          f"at {diff.commit[:12]}.")
    base, cand = RunSet.load(args.baseline, args.baseline_label), RunSet.load(args.candidate, args.candidate_label)
    judge = Judge(cfg.judge, cfg.judgments, offline=True if args.offline else None)
    blame = None
    if args.blame_file:
        blame = _load_blame(args.blame_file, base, cand, judge)
    elif args.agent or args.blame:
        blame = _blame(args, base, cand, judge)
    look = args.look or 1
    if args.ledger:
        from .gvr import prior_looks

        look = max(look, prior_looks(args.ledger, gvr.subject_from_env({"base": {"meta": base.meta, "label": base.label,
                                                                                    "run_id": base.run_id},
                                                                           "cand": {"meta": cand.meta, "label": cand.label,
                                                                                    "run_id": cand.run_id}})) + 1)
    prog, cb = _progress("grading")
    with prog:
        result = evaluate(base, cand, cfg, judge, blame=blame, progress=cb, protocol_diff=diff, look=look)
    record = gvr.build_record(result, previous=gvr.ledger_head(args.ledger) if args.ledger else None,
                              command=["calibragate", *sys.argv[1:]])
    result["gvr"] = {"id": record["id"], "digest": record["integrity"]["digest"]}
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    if args.gvr:
        Path(args.gvr).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.ledger:
        console.print(f"[dim]ledger: {gvr.append(args.ledger, record)}[/]")
    if args.sarif:
        Path(args.sarif).write_text(json.dumps(gvr.to_sarif(result, _rel(cfg.path)), indent=1), encoding="utf-8")
    if args.junit:
        Path(args.junit).write_text(gvr.to_junit(result), encoding="utf-8")
    if args.otel:
        Path(args.otel).write_text(json.dumps(gvr.to_otel_events(result)), encoding="utf-8")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_html(result), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown(result, args.report_url), encoding="utf-8")
    _print_result(result)
    if args.report:
        console.print(f"\n[bold]report:[/] {Path(args.report).resolve()}")
    return int(result["exit_code"]) if not args.no_fail else 0


def cmd_eval(args: argparse.Namespace) -> int:
    """0.2 name of `check`; anchors the protocol only when --baseline-ref is given."""
    return cmd_check(args, auto_anchor=False)


def _rel(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _plumb_of(cfg: Any) -> Any:
    from .protocol import Plumbing

    return Plumbing(cases=cfg.cases, contract=cfg.contract, labels=cfg.labels, judgments=cfg.judgments,
                    calibration=cfg.calibration)


def cmd_init(args: argparse.Namespace) -> int:
    from .scaffold import scaffold

    written = scaffold(Path(args.dir), profile=args.profile, agent=args.agent, provider=args.provider,
                       model=args.model, workflow=not args.no_workflow)
    for path, status in written:
        console.print(f"  {'[green]created[/]' if status == 'created' else '[dim]kept   [/]'} {path}")
    console.print("\nNext:\n  1. write a few cases in evals/cases.yaml\n  2. `calibragate record AGENT --cases "
                  "evals/cases.yaml --out evals/runs/main.jsonl` on main, and again on your branch\n"
                  "  3. `calibragate check evals/runs/main.jsonl evals/runs/pr.jsonl`\n"
                  "  4. protect evals/ with CODEOWNERS (see the comment at the top of evals/gate.toml)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from . import gvr

    target = Path(args.path)
    if target.is_dir():
        problems = gvr.verify_ledger(target)
        n = len(gvr.ledger_records(target))
    else:
        rec = json.loads(target.read_text(encoding="utf-8"))
        problems = [] if gvr.verify(rec) else [f"{rec.get('id')}: digest does not match its contents"]
        n = 1
    if problems:
        for p_ in problems:
            console.print(f"[red]✗[/] {escape(p_)}")
        return 65
    console.print(f"[green]✓[/] {n} record(s) verified")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import serve

    return serve(args.result, args.ledger)


def cmd_bench(args: argparse.Namespace) -> int:
    from .bench import run_bench

    md = run_bench(reps=args.reps, seed=args.seed, log=lambda m: console.print(f"  [dim]•[/] {m}"))
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        console.print(f"[green]✓[/] {args.out}")
    else:
        print(md)
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    """Model migration: run BOTH arms live, interleaved case by case, and certify the population estimand."""
    from . import gvr
    from .evaluate import evaluate
    from .judge import Judge
    from .report import render_html, render_markdown
    from .runner import record_paired

    cfg = _cfg(args)
    cfg.protocol.estimand = "population"
    agent = args.agent or cfg.agent
    cases_path = args.cases or cfg.cases
    if not agent or not cases_path:
        console.print("[red]error:[/] migrate needs an agent (module:function) and cases")
        return 64
    env_a = dict(kv.split("=", 1) for kv in args.base_env)
    env_b = dict(kv.split("=", 1) for kv in args.cand_env)
    prog, cb = _progress("recording both arms live, interleaved")
    with prog:
        base, cand = record_paired(agent, _cases(cases_path), args.repeats or cfg.repeats, env_a, env_b, progress=cb)
    base.save(Path(args.out) / "base.jsonl")
    cand.save(Path(args.out) / "cand.jsonl")
    judge = Judge(cfg.judge, cfg.judgments)
    result = evaluate(base, cand, cfg, judge)
    record = gvr.build_record(result, kind="model_migration", command=["calibragate", *sys.argv[1:]])
    out = Path(args.out)
    (out / "certificate.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "report.html").write_text(render_html(result), encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(result), encoding="utf-8")
    _print_result(result)
    console.print(f"[bold]certificate:[/] {out / 'certificate.json'}")
    return int(result["exit_code"])


def cmd_add(args: argparse.Namespace) -> int:
    """Turn a production trace (OTLP JSON or a cassette) into a test case."""
    import yaml

    from .model import RunSet

    run = RunSet.load(args.trace)
    path = Path(args.cases)
    existing = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None
    cases = list(existing.get("cases", []) if isinstance(existing, dict) else existing or [])
    ids = {str(c.get("id")) for c in cases}
    added = 0
    firsts = list({t.case_id: t for t in reversed(run.traces)}.values())[::-1]  # one trace per case (first repeat)
    for t in firsts:
        if added >= args.limit:
            break
        cid = args.id if args.id and len(firsts) == 1 else f"{args.prefix}{t.case_id}"
        if cid in ids:
            continue
        case = {"id": cid, "input": t.input}
        if args.expected is not None:
            case["expected"] = args.expected
        elif args.expect_output:
            case["expected"] = t.output_text
        cases.append(case)
        ids.add(cid)
        added += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"cases": cases} if isinstance(existing, dict) or existing is None else cases
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    console.print(f"[green]✓[/] added {added} case(s) to {path}"
                  + ("" if args.expected or args.expect_output else " (fill in `expected` before relying on them)"))
    return 0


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
    o = r.get("outcome") or {}
    color = COLORS.get(v, "white")
    what = "AI-grader pass rate" if r["method"] == "raw" else "true pass rate"
    level = round(100 * (1 - 2 * r["alpha"]))
    body = (f"[bold {color}]{v}[/]{'  (blocking)' if o.get('blocking') else ''}  ·  {what} "
            f"{e['base']['estimate']:.1%} → {e['cand']['estimate']:.1%}  (Δ {100 * e['delta']['estimate']:+.1f} pts, "
            f"{level}% CI {100 * e['delta']['lo']:+.1f} to {100 * e['delta']['hi']:+.1f})\n"
            f"{escape(o.get('plain_language') or r['decision']['reason'])}\n"
            f"[dim]{escape(r['decision']['reason'])} · {r['estimand']} estimand · tolerance {100 * r['margin']:.0f} pts\n"
            f"method: {r['method']} — {escape(r['method_reason'])}[/]")
    for b in o.get("reasons") or []:
        body += f"\n[red]• {escape(b)}[/]"
    na = o.get("next_action")
    if na:
        body += f"\n[bold]cheapest next step:[/] {escape(na['plain'])}"
    rc = r.get("receipt") or {}
    if rc.get("plain"):
        body += f"\n[dim]receipt: {escape(rc['plain'])}[/]"
    if r.get("blame") and r["blame"].get("headline"):
        body += f"\n[bold]why:[/] {escape(r['blame']['headline'])}"
    console.print(Panel(body, title=f"CalibraGate · exit {r['exit_code']}", border_style=color))
    t = Table("estimator", "main", "PR", f"Δ ({level}% CI)", box=None, header_style="bold dim")
    for key, name in (("raw", "AI grader (uncorrected)"), ("rg", "Rogan–Gladen (shared cal.)"),
                      ("ppi", "label-corrected (per version)")):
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
GOLDEN = """golden path:
  init                 scaffold evals/gate.toml, a cases file and the CI workflow
  check BASE PR        grade the PR's run against the baseline's (exit codes below)
  label BASE PR        grade a few answers yourself so the AI grader is checked

exit codes:
  0 PASS   1 REGRESSION   2 NOT_ENOUGH_EVIDENCE   3 JUDGE_UNTRUSTED   4 STALE (replay)
  5 CONTRACT_VIOLATION   6 PROTOCOL_CHANGE   10 ADVISORY (not blocking)
  64 usage  65 bad data  66 missing file  69 grader unavailable  70 internal error  78 bad config
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="calibragate", description="Statistically honest CI gates for AI agents.",
                                epilog=GOLDEN, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"calibragate {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def config_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", help="evals/gate.toml or calibragate.yaml (default: auto-detect)")

    def gate_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("baseline", help="cassette of the base branch (JSONL or OTLP JSON)")
        sp.add_argument("candidate", nargs="?", help="cassette of the pull request")
        sp.add_argument("--baseline-label")
        sp.add_argument("--candidate-label")
        sp.add_argument("--report", help="write the interactive HTML report")
        sp.add_argument("--json", help="write result.json")
        sp.add_argument("--md", help="write the Markdown summary (PR comment)")
        sp.add_argument("--gvr", help="write the Gate Verdict Record (GVR v0 JSON)")
        sp.add_argument("--sarif", help="write SARIF 2.1.0 for code scanning")
        sp.add_argument("--junit", help="write JUnit XML for test dashboards")
        sp.add_argument("--otel", help="write OTLP/JSON gen_ai.evaluation.result events")
        sp.add_argument("--ledger", help="directory of hash-chained verdict records; counts earlier looks at this change")
        sp.add_argument("--look", type=int, help="which look at this change this is (e.g. ${{ github.run_attempt }}); "
                                                 "later looks get a smaller error budget")
        sp.add_argument("--report-url", help="link to the hosted report, used in the Markdown")
        sp.add_argument("--baseline-ref", help="read the grading rules from the merge base with this ref "
                                               "(check: default origin/$GITHUB_BASE_REF in CI; 'none' to disable)")
        sp.add_argument("--blame", action="store_true", help="include blame (heuristic unless --agent is given)")
        sp.add_argument("--tolerance", type=float, help="points of pass rate a PR may lose (overrides the profile)")
        sp.add_argument("--margin", type=float, help=argparse.SUPPRESS)  # 0.2: tolerance as a fraction
        sp.add_argument("--floor", type=float, help="minimum PR pass rate (fraction)")
        sp.add_argument("--method", choices=["auto", "ppi", "labels_only", "rg", "raw"])
        sp.add_argument("--estimand", choices=["suite", "population"])
        sp.add_argument("--contract")
        sp.add_argument("--labels")
        sp.add_argument("--calibration")
        sp.add_argument("--no-probes", action="store_true", help="skip the grader invariance probes")
        sp.add_argument("--receipt-sims", type=int, help="Monte Carlo runs for the coverage receipt (0 = off)")
        sp.add_argument("--offline", action="store_true",
                        help="never call the grader model: every verdict must be in the committed judgment cache")
        sp.add_argument("--blame-file", help="blame.json from `calibragate blame --json`, used only if it was "
                                             "computed for these exact runs")
        sp.add_argument("--fail-on-inconclusive", action="store_true", help=argparse.SUPPRESS)  # now the default
        sp.add_argument("--no-fail", action="store_true", help="always exit 0 (report only)")
        sp.add_argument("--input", help=argparse.SUPPRESS)
        blame_args(sp)
        config_args(sp)

    def blame_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--agent", help="module:function of the candidate agent, for counterfactual replay")
        sp.add_argument("--cases")
        sp.add_argument("--live", action="store_true", help="allow live model/tool calls during interventions")
        sp.add_argument("--max-sites", type=int, default=6)

    def label_args(sp: argparse.ArgumentParser, positional: bool) -> None:
        if positional:
            sp.add_argument("baseline", nargs="?")
            sp.add_argument("candidate", nargs="?")
        else:
            sp.add_argument("baseline")
            sp.add_argument("candidate")
        sp.add_argument("--budget", type=int, default=30, help="how many answers to draw")
        sp.add_argument("--which", choices=["both", "base", "cand"], default="both")
        sp.add_argument("--csv", help="export to CSV instead of grading in the terminal")
        sp.add_argument("--show-judge", action="store_true", help="show the AI grader's verdict (not blind)")
        sp.add_argument("--by", help="your name, stored with each label (the PR author should not label their PR)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--labels")
        config_args(sp)

    # golden path ------------------------------------------------------------------------------------------
    sp = sub.add_parser("init", help="scaffold evals/gate.toml, a cases file and the CI workflow")
    sp.add_argument("--dir", default=".")
    sp.add_argument("--profile", choices=["annoying", "costly", "dangerous", "regulated"], default="costly",
                    help="annoying: 10 pts / 5%%; costly: 5 pts / 2.5%%; dangerous, regulated: 3 pts / 2.5%%")
    sp.add_argument("--agent", default="app.agent:run", help="module:function that answers one case input")
    sp.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    sp.add_argument("--model", default="claude-opus-5-5", help="grader model")
    sp.add_argument("--no-workflow", action="store_true")
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("check", help="the gate: grade a PR's run against the baseline's")
    gate_args(sp)
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("label", help="grade a few answers blind (or --import a filled CSV)")
    label_args(sp, positional=True)
    sp.add_argument("--import", dest="import_csv", help="import labels from a filled-in CSV")
    sp.set_defaults(fn=cmd_label)

    # everything else ----------------------------------------------------------------------------------------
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

    sp = sub.add_parser("replay", help="re-run an agent against its cassette; exit 4 if the cassette is stale")
    sp.add_argument("agent")
    sp.add_argument("cassette")
    sp.add_argument("--cases")
    sp.add_argument("--out")
    sp.add_argument("--strict", action="store_true", help="changed outputs fail too (unrecorded tool calls always do)")
    sp.add_argument("--nearest", action="store_true",
                    help="answer unrecorded tool calls with the most similar recorded one (counted; not evidence)")
    sp.add_argument("--live", action="store_true", help="allow model calls that are not in the cassette")
    sp.add_argument("--faults")
    sp.add_argument("--json", help="write the freshness report as JSON")
    sp.add_argument("--md", help="when stale, write the STALE PR comment here")
    sp.add_argument("--fix-hint", help="how to re-record, shown in the STALE comment")
    sp.add_argument("--run-url", help=argparse.SUPPRESS)
    sp.set_defaults(fn=cmd_replay)

    sp = sub.add_parser("eval", help="0.2 name of `check` (protocol not anchored unless --baseline-ref)")
    gate_args(sp)
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("migrate", help="certify a model/provider switch: both arms live, interleaved")
    sp.add_argument("agent", nargs="?", help="module:function (default: agent in gate.toml)")
    sp.add_argument("--cases")
    sp.add_argument("--base-env", nargs="+", required=True, metavar="K=V", help="environment for the current model")
    sp.add_argument("--cand-env", nargs="+", required=True, metavar="K=V", help="environment for the new model")
    sp.add_argument("--repeats", type=int)
    sp.add_argument("--out", default="migration")
    sp.add_argument("--receipt-sims", type=int)
    config_args(sp)
    sp.set_defaults(fn=cmd_migrate)

    sp = sub.add_parser("add", help="turn a production trace into a test case")
    sp.add_argument("trace", help="OTLP JSON or cassette")
    sp.add_argument("--cases", default="evals/cases.yaml")
    sp.add_argument("--id")
    sp.add_argument("--prefix", default="prod-")
    sp.add_argument("--expected", help="reference answer for the new case")
    sp.add_argument("--expect-output", action="store_true", help="use the trace's answer as the reference")
    sp.add_argument("--limit", type=int, default=50)
    sp.set_defaults(fn=cmd_add)

    sp = sub.add_parser("verify", help="check a GVR file or a ledger directory for edits")
    sp.add_argument("path")
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("mcp", help="read-only MCP server (stdio) so coding agents can read verdicts")
    sp.add_argument("--result", default="result.json")
    sp.add_argument("--ledger")
    sp.set_defaults(fn=cmd_mcp)

    sp = sub.add_parser("bench", help="GateBench: how often gates approve known regressions (simulation)")
    sp.add_argument("--reps", type=int, default=400)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_bench)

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
    sp.add_argument("--all", action="store_true", help="use every run, not only grader-passed ones")
    sp.add_argument("--slack", type=float, default=1.25)
    config_args(sp)
    sp.set_defaults(fn=cmd_mine)

    sp = sub.add_parser("check-contract", help="check runs against a contract")
    sp.add_argument("input")
    sp.add_argument("--contract", default="contract.yaml")
    sp.set_defaults(fn=cmd_check_contract)

    sp = sub.add_parser("calibrate", help="measure the AI grader against human labels")
    config_args(sp)
    sp.add_argument("--labels")
    sp.add_argument("--calibration")
    sp.add_argument("--calibration-only", action="store_true", help="ignore labels sampled from specific runs")
    sp.set_defaults(fn=cmd_calibrate)

    sp = sub.add_parser("sample-labels", help="0.2 name of `label BASE PR`")
    label_args(sp, positional=False)
    sp.set_defaults(fn=cmd_sample_labels)

    sp = sub.add_parser("blame", help="attribute a regression to the step that caused it")
    sp.add_argument("baseline")
    sp.add_argument("candidate")
    sp.add_argument("--json")
    blame_args(sp)
    config_args(sp)
    sp.set_defaults(fn=cmd_blame)

    sp = sub.add_parser("judge", help="grade every trace of one or more runs and cache the verdicts")
    sp.add_argument("runs", nargs="+")
    sp.add_argument("--no-probes", action="store_true", help="skip the grader invariance probes")
    config_args(sp)
    sp.set_defaults(fn=cmd_judge)

    sp = sub.add_parser("power", help="how many cases you need to detect a given drop")
    sp.add_argument("--base", type=float, required=True, help="baseline pass rate, e.g. 0.9")
    sp.add_argument("--drop", type=float, required=True, help="drop to detect, e.g. 0.05")
    sp.add_argument("--judge-j", type=float, default=1.0, help="grader Youden J (1 = perfect grader)")
    sp.add_argument("--margin", type=float, default=0.0)
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--target", type=float, default=0.8)
    sp.set_defaults(fn=cmd_power)
    return p


def main(argv: list[str] | None = None) -> int:
    from .judge import JudgeConfigError
    from .protocol import ConfigError

    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except (ConfigError, JudgeConfigError) as exc:
        console.print(f"[red]config error:[/] {escape(str(exc))}")
        return 78
    except FileNotFoundError as exc:
        console.print(f"[red]missing file:[/] {escape(str(exc))}")
        return 66
    except json.JSONDecodeError as exc:
        console.print(f"[red]bad data:[/] not valid JSON ({escape(str(exc))})")
        return 65
    except JudgeError as exc:
        console.print(f"[red]grader unavailable:[/] {escape(str(exc))}")
        return 69
    except ValueError as exc:
        console.print(f"[red]error:[/] {escape(str(exc))}")
        return 65
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - a bug in CalibraGate, not a verdict
        if os.environ.get("CALIBRAGATE_DEBUG"):
            raise
        console.print(f"[red]internal error:[/] {escape(type(exc).__name__)}: {escape(str(exc))}\n"
                      "This is a CalibraGate bug, not a verdict. Re-run with CALIBRAGATE_DEBUG=1 for the traceback "
                      "and report it at https://github.com/Micky659/calibragate/issues")
        return 70


if __name__ == "__main__":
    sys.exit(main())
