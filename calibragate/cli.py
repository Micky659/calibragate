"""`calibragate` command line.

Golden path: `calibragate init`, `calibragate check BASE PR`, `calibragate label BASE PR`. Everything else is
for experts and keeps its 0.2 name.
"""

from __future__ import annotations

import argparse
import json
import os
import re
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
from .model import read_json


def _make_console() -> Console:
    """Never hard-wrap at 80 columns in CI logs: when stderr is not a terminal and COLUMNS is unset, lines are
    soft-wrapped (left whole) so verdicts, paths and blame sites stay greppable."""
    if os.environ.get("COLUMNS") or sys.stderr.isatty():
        return Console(stderr=True)
    return Console(stderr=True, width=200, soft_wrap=True)


console = _make_console()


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
    result = build_demo(out, log=lambda m: console.print(f"  [dim]•[/] {escape(str(m))}"))
    _print_result(result, args.details)
    report = (out / "report.html").resolve()
    console.print(f"\n[bold]Report:[/] {escape(str(report))}\n[bold]PR comment:[/] {escape(str(out / 'summary.md'))}")
    console.print("\nNow with your own results, two files with a case id and a pass/fail column:\n"
                  "  cg check before.csv after.csv", highlight=False)
    if args.open:
        webbrowser.open(report.as_uri())
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    from .evaluate import Config
    from .locate import RUN, on_default_branch
    from .redact import Redactor
    from .runner import record
    from .sdk import load_faults

    cfg = Config.load(args.config)
    agent, cases_path = args.agent or cfg.agent, args.cases or cfg.cases
    repeats, out = args.repeats or cfg.repeats, args.out or RUN
    if not agent:
        console.print("[red]usage error:[/] which agent? Name it (cg record module:function) or set agent in "
                      "evals/gate.toml (cg init creates it)")
        return 64
    if not cases_path or not Path(cases_path).exists():
        console.print(f"[red]missing file:[/] no test cases at {escape(str(cases_path or 'evals/cases.yaml'))}. "
                      "cg init drafts some; cg add FILE imports them")
        return 66
    cases = _cases(cases_path)
    if not cases:
        console.print(f"[red]nothing to record:[/] {escape(str(_rel(cases_path)))} has no finished cases. Replace TODO in "
                      "`input` and `expected`, then run this again")
        return 65
    n = len(cases) * repeats
    console.print(f"[dim]running {escape(agent)} {n} times ({len(cases)} cases × {repeats}); this calls your model[/]")
    prog, cb = _progress("recording")
    with prog:
        run = record(agent, cases, args.label or Path(out).stem, repeats, load_faults(args.faults),
                     progress=cb, workers=args.workers)
    errors = sum(1 for t in run.traces if t.error)
    if errors == len(run.traces):  # a broken setup, not a bad agent: do not save it as a baseline
        console.print(f"[red]not saved:[/] every run failed. The first error: {escape(str(run.traces[0].error)[:300])}")
        return 65
    if not args.no_redact:
        r = Redactor()
        r.run(run)
        if r.counts:
            console.print(f"redacted: {', '.join(f'{k}×{v}' for k, v in sorted(r.counts.items()))}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    run.save(out)
    console.print(f"[green]✓[/] recorded {len(run.traces)} runs → {escape(str(out))}"
                  + (f"  [yellow]{errors} ended in an error; they count as failures[/]" if errors else ""))
    if args.out is None:
        first = on_default_branch(Path.cwd())
        console.print("[bold]Next[/]  " + ("commit it: this is the baseline. Then change your agent on a branch and run cg "
                                           "record again" if first else "cg check"))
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
    console.print(f"replayed {rep['traces']} traces · model calls from cassette "
                  f"{st.get('llm_recorded', 0) + st.get('capture_replayed', 0)} · "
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

    def changed_md(rows: list[dict[str, Any]]) -> None:
        if args.md:  # the Action posts this file; without it the comment would say "error"
            from .report.markdown import render_stale

            Path(args.md).write_text(render_stale({**rep, "stale": rows}, args.cassette, args.fix_hint, args.run_url),
                                     encoding="utf-8")

    if rep.get("substituted"):
        console.print(f"[yellow]! {rep['substituted']} tool call(s) were answered with a similar recorded call "
                      "(--nearest): the replay is an approximation, not evidence[/]")
    if rep.get("legacy_llm_spans"):
        console.print(f"[dim]{rep['legacy_llm_spans']} model call(s) were recorded before code hashing (0.2): only "
                      "their request is checked; re-record to also catch module-constant edits[/]")
    if rep.get("crashed") and not args.faults:
        console.print(f"[red]✗ the agent crashed on replay in {len(rep['crashed'])} trace(s) that ran cleanly when "
                      "recorded:[/]")
        for s in rep["crashed"][:5]:
            console.print(f"   {escape(s['case_id'])}#{s['repeat']}: {escape(s['error'][:160])}")
        changed_md(rep["crashed"])
        return 4
    if rep["output_changed"] and not args.faults:
        console.print(f"[yellow]! outputs changed on replay for {len(rep['output_changed'])} case(s): code outside the "
                      "recorded calls is non-deterministic or changed.[/]")
        if args.strict:
            changed_md([{"case_id": c, "repeat": "*", "error": "the answer differs from the recorded one"}
                        for c in rep["output_changed"]])
        return 4 if args.strict else 0
    console.print("[green]✓ cassette is fresh: the code reproduces every recorded run[/]")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from .model import RunSet

    run = RunSet.load(args.input, label=args.label)
    run.save(args.out)
    console.print(f"[green]✓[/] imported {len(run.traces)} traces ({len(run.case_ids)} cases) → {escape(str(args.out))}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .otel import export_otlp

    run = RunSet.load(args.input)
    Path(args.out).write_text(json.dumps(export_otlp(run, args.service)), encoding="utf-8")
    console.print(f"[green]✓[/] wrote OTLP/JSON with {sum(len(t.spans) for t in run.traces)} spans → {escape(str(args.out))}")
    return 0


def cmd_conformance(args: argparse.Namespace) -> int:
    from . import conformance

    doc = conformance.run(quick=args.quick)
    t = Table("criterion", "measured", "threshold", "met", box=None, header_style="bold dim")
    for r in doc["criteria"]:
        t.add_row(r["criterion"], r["measured"], r["threshold"], "[green]yes[/]" if r["met"] else "[red]no[/]")
    console.print(t)
    if args.md:
        Path(args.md).write_text(conformance.render_markdown(doc), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    return 0


def _grader_variant(cfg: Any, lock_path: str | None, ref: str | None = None) -> tuple[Any, dict[str, Any]]:
    """The grader config with a grader.lock applied: from a file, or from `ref:evals/grader.lock` via git."""
    import dataclasses
    import subprocess

    from .golden import apply_lock
    from .judge import JudgeConfig

    base = {k: v for k, v in dataclasses.asdict(cfg.judge).items() if v is not None}
    lock: dict[str, Any] | None = None
    if lock_path and Path(lock_path).exists():
        lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    elif ref:
        out = subprocess.run(["git", "show", f"{ref}:evals/grader.lock"], capture_output=True, text=True)
        if out.returncode == 0:
            lock = json.loads(out.stdout)
    grader = apply_lock(base, lock)
    return JudgeConfig.from_dict({k: v for k, v in grader.items() if k in base or k in ("model", "provider")},
                                 lock_path or ref or "grader"), grader


def cmd_judge_swap(args: argparse.Namespace) -> int:
    """Anchor audit for a grader swap: does the calibration transfer to the new grader?"""
    from .judge import Judge
    from .judgeswap import anchor_audit, stratified_anchor_sample
    from .labels import load_labels
    from .model import RunSet

    cfg = _cfg(args)
    old_cfg, old = _grader_variant(cfg, args.old, args.old_ref)
    new_cfg, new = _grader_variant(cfg, args.new or "evals/grader.lock", None)
    changes = {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
    runs = [RunSet.load(args.baseline), RunSet.load(args.candidate)]
    labels = {lab.key: lab.human for lab in load_labels(cfg.labels) if lab.human is not None} if cfg.labels else {}
    j_old, j_new = Judge(old_cfg, cfg.judgments), Judge(new_cfg, cfg.judgments)
    traces = [(arm, t) for arm, r in zip(("base", "cand"), runs, strict=True) for t in r.traces]
    items: list[dict[str, Any]] = [{"arm": arm, "old": j_old.judge_trace(t).passed, "human": labels.get(t.item_key)}
                                   for arm, t in traces]
    pick = stratified_anchor_sample(items, size=args.size, seed=args.seed)
    new_v = {i: j_new.judge_trace(traces[i][1]).passed for i in pick}
    anchored = [i for i in pick if items[i]["human"] is not None]
    doc = anchor_audit([int(items[i]["human"]) for i in anchored], [int(items[i]["old"]) for i in anchored],
                       [int(new_v[i]) for i in anchored], changes, delta=args.delta, alpha=cfg.protocol.alpha)
    doc["sampled"] = len(pick)
    doc["agreement_old_new_all"] = sum(items[i]["old"] == new_v[i] for i in pick) / max(len(pick), 1)
    console.print(f"grader swap ({doc['kind']}): {escape(', '.join(f'{k}: {a} → {b}' for k, (a, b) in changes.items())) or 'no change'}")
    console.print(f"{len(pick)} anchors drawn, {len(anchored)} with human labels · old/new agree on "
                  f"{doc['agreement_old_new_all']:.0%}")
    console.print(("[green]" if doc["transfers"] else "[yellow]") + escape(doc["plain"]) + "[/]")
    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0 if doc["transfers"] else 3


def cmd_holdout(args: argparse.Namespace) -> int:
    """Decision-only query of the sealed split: PROMOTE or HOLD, and the queries left. Never an estimate."""
    import numpy as np

    from .blame import judge_all
    from .holdout import MIN_CASES, Budget, query, split
    from .judge import Judge
    from .looks import evidence_key
    from .model import RunSet

    cfg = _cfg(args)
    base, cand = RunSet.load(args.baseline), RunSet.load(args.candidate)
    judge = Judge(cfg.judge, cfg.judgments, offline=True if args.offline else None)
    v = judge_all(judge, [base, cand])

    def means(run: Any) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for t in run.traces:
            acc.setdefault(t.case_id, []).append(float(v[t.trace_id].passed))
        return {c: float(np.mean(x)) for c, x in acc.items()}

    bm, cm = means(base), means(cand)
    if len(set(bm) & set(cm)) < MIN_CASES:
        console.print(f"[red]refused:[/] a sealed split needs at least {MIN_CASES} paired cases (have "
                      f"{len(set(bm) & set(cm))}); below that both splits lose too much power")
        return 64
    _dev, sealed = split(set(bm) & set(cm), args.salt, args.share)
    budget = Budget(Path(args.budget_file), queries=args.queries, alpha=cfg.protocol.alpha)
    key = evidence_key(args.baseline, args.candidate, protocol_digest=cfg.protocol.digest)
    ans = query(bm, cm, sealed, cfg.protocol.margin, budget, key)
    print(json.dumps({k: ans[k] for k in ("decision", "queries_left")}))
    return 0 if ans["decision"] == "PROMOTE" else 2


def cmd_drift(args: argparse.Namespace) -> int:
    """Experimental: the JUDGE_DRIFT e-process over labels in the order they were given (exit 3 on drift)."""
    from .judge import Judge
    from .judgeswap import DriftMonitor
    from .labels import load_labels
    from .model import RunSet

    cfg = _cfg(args)
    runs = [RunSet.load(p) for p in args.runs]
    by_key = {t.item_key: t for r in runs for t in r.traces}
    judge = Judge(cfg.judge, cfg.judgments, offline=True if args.offline else None)
    labs = sorted((lab for lab in load_labels(cfg.labels) if lab.human is not None and lab.key in by_key),
                  key=lambda lab: lab.ts)
    mon = DriftMonitor(p0=args.p0, alpha=cfg.protocol.alpha)
    for lab in labs:
        mon.update(int(lab.human), int(judge.judge_trace(by_key[lab.key]).passed))  # type: ignore[arg-type]
    console.print(escape(mon.as_dict()["plain"]))
    if args.json:
        Path(args.json).write_text(json.dumps(mon.as_dict(), indent=1), encoding="utf-8")
    return 3 if mon.drifted else 0


def cmd_control(args: argparse.Namespace) -> int:
    """Concurrent control arm: re-run a share of the baseline live with the base agent; exit 7 on drift."""
    from . import control
    from .blame import judge_all
    from .judge import Judge
    from .model import RunSet
    from .runner import record

    cfg = _cfg(args)
    base = RunSet.load(args.baseline)
    reasons = control.reasons_to_check(base, RunSet.load(args.candidate) if args.candidate else None,
                                       max_age_days=args.max_age)
    if not reasons and not args.force:
        console.print("[green]control arm not needed:[/] the baseline is recent and the served models are unchanged")
        return 0
    agent, cases_path = args.agent or cfg.agent, args.cases or cfg.cases
    if not agent or not cases_path:
        console.print("[red]usage error:[/] the control arm re-runs baseline cases, so it needs --agent (the BASE "
                      "agent) and --cases")
        return 64
    cases = {c["id"]: c for c in _cases(cases_path)}
    pick = control.sample_cases([c for c in {t.case_id for t in base.traces} if c in cases], args.share, args.seed)
    reps = 1 + max((t.repeat for t in base.traces), default=0)
    live = record(agent, [cases[c] for c in pick], "control", repeats=reps, seed=args.seed)
    judge = Judge(cfg.judge, cfg.judgments)
    v = judge_all(judge, [base, live])

    def rates(run: RunSet) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for t in run.traces:
            if t.case_id in pick:
                acc.setdefault(t.case_id, []).append(float(v[t.trace_id].passed))
        return {c: sum(x) / len(x) for c, x in acc.items()}

    doc = control.compare(rates(base), rates(live), alpha=2 * cfg.protocol.alpha)
    doc.update({"reasons": reasons or ["forced (--force)"], "share": args.share, "sampled": pick})
    console.print(f"control arm ({'; '.join(reasons) or 'forced'}): {escape(doc['plain'])}")
    if args.ledger:
        from . import ledger

        ledger.event(args.ledger, "control_arm", args.system, {k: doc[k] for k in doc if k != "sampled"})
    if doc["drift"] and args.refresh:
        fresh = record(agent, list(cases.values()), base.label, repeats=1, seed=args.seed)
        fresh.save(args.refresh)
        console.print(f"[cyan]baseline refreshed:[/] {escape(args.refresh)} (commit or `cg store put` it)")
    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 7 if doc["drift"] else 0


def cmd_evidence_pack(args: argparse.Namespace) -> int:
    from .assurance import evidence_pack

    path = evidence_pack(args.ledger, args.out, args.system)
    console.print(f"evidence pack: {escape(str(path))} [dim](pointers to evidence, not a compliance claim)[/]")
    return 0


def cmd_clr(args: argparse.Namespace) -> int:
    from . import clr

    if args.action == "export":
        verdicts = None
        if args.runs:
            from .blame import judge_all
            from .judge import Judge
            from .model import RunSet

            cfg = _cfg(args)
            runs = [RunSet.load(p) for p in args.runs]
            v = judge_all(Judge(cfg.judge, cfg.judgments, offline=True), runs)
            verdicts = {t.item_key: v[t.trace_id].passed for r in runs for t in r.traces if t.trace_id in v}
        n = clr.export(args.path, args.out, verdicts, rubric_version=args.rubric_version,
                       surface=args.surface, change_author=args.change_author)
        if not args.change_author:
            console.print("[yellow]is_change_author is false on every record:[/] pass --change-author NAME if one of "
                          "the annotators wrote the change")
        console.print(f"wrote {n} label record(s) to {escape(args.out)}")
        return 0
    problems = clr.validate(args.path)
    for p_ in problems[:50]:
        console.print(f"[red]✗[/] {escape(p_)}")
    if not problems:
        console.print("[green]✓ valid CLR v0, chain intact[/]")
    return 65 if problems else 0


def cmd_attest(args: argparse.Namespace) -> int:
    from . import gvr
    from .model import read_json

    rec = read_json(args.gvr)
    if not gvr.verify(rec):
        console.print("[red]bad data:[/] the record's digest does not match its contents")
        return 65
    arts = dict(a.split("=", 1) for a in args.artifact or [])
    Path(args.out).write_text(json.dumps(gvr.to_intoto(rec, arts), indent=1, ensure_ascii=False), encoding="utf-8")
    console.print(f"in-toto statement: {escape(args.out)} (predicate {gvr.PREDICATE_TYPE})")
    return 0


def cmd_gatebench(args: argparse.Namespace) -> int:
    from . import gatebench as G
    from .model import read_json

    pairs = None
    if args.track_f_pairs:
        files = args.track_f_pairs
        if len(files) % 2:
            console.print("[red]usage error:[/] --track-f-pairs takes REPLAY LIVE pairs of result.json files")
            return 64
        pairs = [(read_json(files[i]), read_json(files[i + 1])) for i in range(0, len(files), 2)]
    doc = G.run(reps=20 if args.quick else args.reps, seed=args.seed, track_f_pairs=pairs,
                track_f_note=args.track_f_note or "",
                log=lambda m: console.print(f"  [dim]•[/] {escape(str(m))}"))
    md = G.render_markdown(doc)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        console.print(f"[green]✓[/] {escape(str(args.out))}")
    if args.json:
        Path(args.json).write_text(json.dumps(G.to_json(doc), indent=1), encoding="utf-8")
    if not args.out and not args.json:
        console.print(md, markup=False)
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    """Round-trip labels through a Langfuse or LangSmith annotation queue (blind, drawn items only)."""
    from . import adapters

    try:
        client: Any = (adapters.Langfuse(args.queue, score_name=args.score_name) if args.to == "langfuse"
                       else adapters.LangSmith(args.queue, feedback_key=args.score_name))
        return _queue(args, client)
    except adapters.AdapterError as e:
        console.print(f"[red]{args.to} error:[/] {escape(str(e))}")
        return 69


def _queue(args: argparse.Namespace, client: Any) -> int:
    from . import adapters
    from .bot import draw_for_thread
    from .labels import Label, append_labels

    if args.action == "push":
        from .blame import judge_all
        from .judge import Judge
        from .model import RunSet

        if not (args.baseline and args.candidate):
            console.print("[red]usage error:[/] push draws from BASE and PR runs: `queue push BASE PR --to ...`")
            return 64
        cfg = _cfg(args)
        base, cand = RunSet.load(args.baseline), RunSet.load(args.candidate)
        drawn = draw_for_thread(base, cand, judge_all(Judge(cfg.judge, cfg.judgments), [base, cand]),
                                budget=args.budget, seed=args.seed)
        for d in drawn:
            d["seed"] = args.seed
        manifest = client.push(drawn)
        adapters.write_manifest(args.manifest, manifest)
        console.print(f"pushed {len(manifest)} blind item(s) to the {args.to} queue; manifest: {escape(args.manifest)}")
        return 0
    manifest = adapters.read_manifest(args.manifest)
    labels, other = client.pull(manifest)
    cfg = _cfg(args)
    out = args.labels or cfg.labels or "evals/labels.jsonl"
    got = {(lab.key, lab.run_id, lab.case_id, lab.repeat) for lab in labels}
    pushed = [Label(key=str(m["key"]), human=None, case_id=str(m.get("case_id") or ""), repeat=int(m.get("repeat") or 0),
                   run_id=str(m.get("run_id") or ""), pi=m.get("pi"), status="drawn", seed=m.get("seed"),
                   note=f"via {args.to}") for m in manifest]
    waiting = [d for d in pushed if (d.key, d.run_id, d.case_id, d.repeat) not in got]
    append_labels(out, labels + waiting)  # unanswered draws count at the worst case, never silently dropped
    if waiting:
        console.print(f"{len(waiting)} drawn item(s) have no usable label yet: counted at the worst case until graded")
    console.print(f"pulled {len(labels)} label(s) for drawn items into {escape(str(out))}"
                  + (f"; {len(other)} other label(s) are for agreement (κ) only" if other else ""))
    if other and args.other:
        Path(args.other).write_text(json.dumps(other, indent=1), encoding="utf-8")
    return 0


def cmd_import_graded(args: argparse.Namespace) -> int:
    from . import adapters

    try:
        return _import_graded(args)
    except adapters.AdapterError as e:
        console.print(f"[red]bad data:[/] {escape(str(e))}")
        return 65


def _import_graded(args: argparse.Namespace) -> int:
    from . import adapters, results

    if args.format == "auto":
        run = results.load(args.path, args.label)
    else:
        run = (adapters.import_inspect(args.path, args.label, args.scorer) if args.format == "inspect"
               else adapters.import_evalshift(args.path, args.label, args.role, args.scorer))
    run.save(args.out)
    if not any(t.root is not None and t.root.attributes.get(adapters.IMPORTED) is not None for t in run.traces):
        console.print(f"[yellow]!![/] {len(run.traces)} sample(s) imported as {escape(args.out)}, but the source has no "
                      "pass/fail score for them: grade them with your own grader")
        return 0
    console.print(f"imported {len(run.traces)} graded sample(s) as {escape(args.out)}; grade them with "
                  '[bold]function = "calibragate.adapters:imported_score"[/] under [grader] (type = "python")')
    return 0


BADGE_COLORS = {"PASS": "2e7d32", "REGRESSION": "c62828", "NOT_ENOUGH_EVIDENCE": "f9a825", "INCONCLUSIVE": "f9a825",
                "JUDGE_UNTRUSTED": "6a1b9a", "STALE": "757575", "CONTRACT_VIOLATION": "c62828",
                "PROTOCOL_CHANGE": "ef6c00", "ENVIRONMENT_DRIFT": "ef6c00", "ADVISORY": "1565c0"}


def badge(result: dict[str, Any]) -> dict[str, Any]:
    """A shields.io endpoint document for the last verdict ("Gated by CalibraGate")."""
    outcome = str(result.get("verdict") or result.get("outcome") or "unknown")
    msg = outcome.replace("_", " ").lower()
    d = (result.get("estimate") or {}).get("delta") or {}
    if outcome == "PASS" and d.get("lo") is not None:
        msg += f" (worst case {100 * float(d['lo']):+.1f} pts)"
    return {"schemaVersion": 1, "label": "gated by CalibraGate", "message": msg,
            "color": BADGE_COLORS.get(outcome, "9e9e9e"), "cacheSeconds": 600}


def cmd_badge(args: argparse.Namespace) -> int:
    from .model import read_json

    try:
        doc = badge(read_json(args.result))
    except (OSError, ValueError) as e:
        console.print(f"[red]error:[/] {escape(str(e))}")
        return 66
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    console.print(f"badge: {escape(doc['message'])} → {escape(args.out)} (serve it and point "
                  "https://img.shields.io/endpoint?url=<raw URL> at it)")
    return 0


def cmd_modelbot(args: argparse.Namespace) -> int:
    from . import modelbot

    feed = modelbot.load_feed(args.feed)
    current = args.current_model or os.environ.get("CALIBRAGATE_MODEL")
    if not current:
        console.print("[red]usage error:[/] which model does the agent use now? Pass --current-model")
        return 64
    p = modelbot.plan(feed, current, warn_days=args.warn_days)
    console.print(("[cyan]propose:[/] " if p["propose"] else "[green]no switch:[/] ")
                  + escape(f"{p['current']} → {p.get('target')}: {p['why']}"))
    if args.json:
        Path(args.json).write_text(json.dumps(p, indent=1), encoding="utf-8")
    if args.pr_body:
        cert = Path(args.certificate).read_text(encoding="utf-8") if args.certificate and Path(
            args.certificate).exists() else None
        Path(args.pr_body).write_text(modelbot.pr_body(p, cert), encoding="utf-8")
    return 0


def cmd_bot(args: argparse.Namespace) -> int:
    from .bot import GitHub, handle_event

    event = read_json(args.event)
    repo = args.repo or os.environ.get("GITHUB_REPOSITORY") or ""
    if not repo:
        console.print("[red]usage:[/] --repo owner/name (or $GITHUB_REPOSITORY)", markup=True)
        return 64
    if not (event.get("issue") or {}).get("pull_request"):
        console.print("not a pull-request comment: nothing to do")
        return 0
    res = handle_event(event, GitHub(repo), Path(args.root))
    console.print(escape(json.dumps({k: v for k, v in res.items() if k != "state"})))
    return 0


def cmd_store(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .store import BranchBackend, Store, StoreConflict, agent_fingerprint, open_backend

    backend = open_backend(args.backend)
    store = Store(backend)
    if args.action == "fingerprint":
        console.print(agent_fingerprint(args.paths, args.models), soft_wrap=True)
        return 0
    if args.action == "ls":
        fps = store.fingerprints()
        for fp in fps:
            idx = store.index(fp) or {}
            n = sum(len(v) for v in (idx.get("cases") or {}).values())
            console.print(f"{fp}  {idx.get('label', '')}  {n} runs  calibragate {idx.get('calibragate_version', '?')}")
        if not fps:
            console.print(f"[dim]the {backend.name} store is empty[/]")
        return 0
    if args.action in ("push", "pull"):
        if not isinstance(backend, BranchBackend):
            console.print("[red]usage error:[/] push/pull apply to the branch store only")
            return 64
        try:
            if args.action == "push":
                backend.push(args.remote)
            elif not backend.pull(args.remote, reset=args.reset):
                console.print(f"[yellow]no {backend.branch} branch on {args.remote} yet[/]")
        except StoreConflict as exc:
            console.print(f"[yellow]{escape(str(exc))}[/]: run `calibragate x store pull`, then push again")
            return 75
        return 0
    if not args.target:
        console.print(f"[red]usage error:[/] store {args.action} needs a target")
        return 64
    if args.action in ("ledger-get", "ledger-put"):
        n = store.ledger_out(args.target) if args.action == "ledger-get" else store.ledger_in(args.target)
        console.print(f"{n} ledger file(s) {'read from' if args.action == 'ledger-get' else 'added to'} the "
                      f"{backend.name} store")
        return 0
    if args.action == "put":
        run = RunSet.load(args.target)
        fp = args.fingerprint or agent_fingerprint(args.paths, args.models or sorted(
            {str(s.attributes.get("gen_ai.request.model")) for t in run.traces for s in t.llm_calls()}))
        idx = store.put_run(run, fp)
        console.print(f"stored {sum(len(v) for v in idx['cases'].values())} runs as [bold]{fp}[/] "
                      f"in the {backend.name} store; load it with store://{fp}", soft_wrap=True)
        if args.ref:
            uri = f"store://{fp}?digest={idx['digest']}"
            Path(args.ref).write_text(uri + "\n", encoding="utf-8", newline="\n")
            console.print(f"wrote {escape(args.ref)}: commit it, and push the recording with `calibragate x store push`")
        return 0
    run = store.get_run(args.target)
    out = args.out or f"{args.target}.jsonl"
    run.save(out)
    console.print(f"wrote {len(run.traces)} runs to {escape(out)}")
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    from .model import RunSet
    from .otel import lint

    findings = lint(RunSet.load(args.input), semconv=args.semconv)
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
    if not args.out:  # where `check` will look for it without being told
        cfg_ = _cfg(args)
        args.out = cfg_.contract or ("evals/contract.yaml" if Path("evals").is_dir() else "contract.yaml")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(contract.dump(doc), encoding="utf-8")
    tools = doc["tools"]
    console.print(f"[green]✓[/] {escape(str(args.out))}: {len(tools['allowed'])} tools, {sum(len(v) for v in tools['transitions'].values())} "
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
        console.print(f"[red]no labels in {escape(str(cfg.labels))}[/]")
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
    console.print(f"[green]✓[/] {escape(str(cfg.calibration))}  ({len(doc['disagreements'])} disagreements saved for review)")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    """`label --import file.csv`, or `label BASE PR`: draw the most informative answers and grade them blind."""
    from .labels import import_csv

    cfg = _cfg(args)
    if args.import_csv:
        n = import_csv(args.import_csv, cfg.labels, by=args.by or "")
        if not n:
            console.print(f"[red]nothing imported:[/] no row in {escape(str(args.import_csv))} has a grade. Fill the 'human' "
                          "column with 1 (correct), 0 (wrong) or ? (unsure)")
            return 65
        console.print(f"[green]✓[/] imported {n} label(s) into {escape(str(cfg.labels))}")
        return 0
    return _sample_and_label(args, cfg)


def _sample_and_label(args: argparse.Namespace, cfg: Any) -> int:
    from .blame import judge_all
    from .evaluate import _quality_from
    from .judge import Judge
    from .labels import export_csv, label_interactively, load_labels, pending, record_draws, sample_items
    from .onboard import grade_imported, load_pair, options

    pair = load_pair(args.baseline, args.candidate, options(args))
    base, cand = pair.base, pair.cand
    for note in pair.notes:
        console.print(f"[dim]{escape(note)}[/]")
    if not all(r.meta.get("has_outputs", True) for r in (base, cand)):
        console.print("[red]nothing to grade:[/] these files hold no answers. Add an `output` column with what the agent "
                      "said")
        return 65
    if pair.imported:
        cfg, _ = grade_imported(cfg, pair, "ai" if not cfg.grader_set else None)
    judge = Judge(cfg.judge, cfg.judgments)
    verdicts = judge_all(judge, [base, cand])
    quality = None
    if cfg.calibration and Path(cfg.calibration).exists():
        doc = read_json(cfg.calibration)
        if doc.get("fingerprint") == judge.fp:
            quality = _quality_from(doc)
    queue = sample_items(base, cand, verdicts, args.budget, quality, seed=args.seed, which=args.which)
    if cfg.labels:
        record_draws(queue, cfg.labels, seed=args.seed, by=args.by or "")
    todo = pending(queue, load_labels(cfg.labels))
    console.print(f"drew {len(queue)} answers to grade ({len(queue) - len(todo)} already done). They are shuffled and "
                  "shown without the version or the AI grader's verdict. Grade every one: press ? when unsure.")
    if getattr(args, "web", False):
        from .labeller import serve

        console.print(f"grading in the browser: http://127.0.0.1:{args.port}/  (Ctrl-C to stop; answers are saved "
                      "as you go)")
        _, session = serve(todo, cfg.labels, by=args.by or "", port=args.port)
        left = len(todo) - len(session.answers)
        console.print(f"[green]✓[/] {len(session.answers)} label(s) appended to {escape(str(cfg.labels))}"
                      + (f" · {left} left (counted as skipped until graded)" if left else ""))
        return 0
    if args.csv:
        export_csv(todo, args.csv)
        console.print(f"[green]✓[/] {escape(str(args.csv))}: fill the 'human' column with 1 (correct), 0 (wrong) or ? "
                      f"(unsure), then `cg label --import {escape(str(args.csv))}`")
        return 0
    n = label_interactively(todo, cfg.labels, show_judge=args.show_judge, verdicts=verdicts, by=args.by or "")
    left = len(todo) - n
    console.print(f"[green]✓[/] {n} label(s) appended to {escape(str(cfg.labels))}"
                  + (f" · {left} left: run the same command again to resume. Until then they count as skipped "
                     "(worst case both ways), which widens the interval" if left else ""))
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
    doc = read_json(path)
    runs = doc.get("runs") or {}
    if runs.get("base") != base.run_id or runs.get("cand") != cand.run_id:
        console.print(f"[yellow]! ignoring {escape(str(path))}: it was computed for different runs (re-run `calibragate blame`)[/]")
        return None
    if doc.get("judge") and doc["judge"] != judge.fp:
        console.print(f"[yellow]! ignoring {escape(str(path))}: it was computed with a different judge[/]")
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
                from .judge import describe_probes

                console.print(f"  probes ({how}): {describe_probes(rep)}")
    console.print(f"[green]✓[/] {total} verdicts ({passed} pass), {judge.calls} new model call(s); cache: {escape(str(cfg.judgments))}")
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
    from .protocol import anchor
    from .report import render_html, render_markdown

    if getattr(args, "model", None):
        return cmd_model_check(args)
    from . import onboard

    if args.baseline and args.candidate is None and args.contract and not args.agent:  # 0.2: check RUN --contract FILE
        console.print("[dim]`check RUN --contract` is now `check-contract`; running that.[/]")
        args.input = args.baseline
        return cmd_check_contract(args)
    cfg = _cfg(args)
    if getattr(args, "until", None) == "decided":
        if args.baseline is None or args.candidate is None:
            console.print("[red]usage error:[/] --until decided needs both runs: cg check BASE PR --until decided")
            return 64
        return _check_until(args, cfg)
    pair = onboard.load_pair(args.baseline, args.candidate, onboard.options(args), args.baseline_label,
                             args.candidate_label)
    args.baseline, args.candidate = pair.base_path, pair.cand_path
    for note in pair.notes:
        console.print(f"[dim]{escape(note)}[/]")
    if args.graded_by and not pair.imported:
        console.print("[red]usage error:[/] --graded-by is for tables of results. These are recordings: [grader] in "
                      "evals/gate.toml decides who grades them", markup=True)
        return 64
    diff = None
    ref = _base_ref(args, auto_anchor)
    from . import bot as _bot
    from .looks import read_state_file

    state = read_state_file(getattr(args, "prior_state", None))
    pr_digest = cfg.protocol.digest
    approved = (state.get("protocol_approved") or {}).get("digest") == pr_digest
    if approved:
        console.print(f"[cyan]protocol:[/] approved by @{escape(state['protocol_approved']['by'])}; grading under "
                      "this PR's rules")
        ref = None
    thread = _bot.thread_labels(state)
    if thread and cfg.labels is not None:
        from .labels import append_labels

        merged = Path(tempfile.mkdtemp(prefix="calibragate-thread-")) / "labels.jsonl"
        if Path(cfg.labels).exists():
            merged.write_bytes(Path(cfg.labels).read_bytes())
        append_labels(merged, thread)
        cfg.labels = str(merged)
        console.print(f"[cyan]labels:[/] {len(thread)} grade(s) from the PR thread joined the estimate")
    if ref and cfg.path:
        diff = anchor(Path(cfg.path), _plumb_of(cfg), ref, Path(tempfile.mkdtemp(prefix="calibragate-base-")))
        cfg = cfg.anchored(diff)
        if diff.changed:
            console.print(f"[cyan]protocol change:[/] {escape('; '.join(diff.reasons[:4]))}. Grading under the rules "
                          f"at {diff.commit[:12]}.")
    base, cand = pair.base, pair.cand
    if pair.imported:
        cfg, who = onboard.grade_imported(cfg, pair, args.graded_by)
        if who:
            console.print(f"[yellow]![/] {escape(who)}")
    _lock_warning(cfg)
    judge = Judge(cfg.judge, cfg.judgments, offline=True if args.offline else None)
    blame = None
    if pair.imported:
        pass  # a table has no steps to blame
    elif args.blame_file:
        blame = _load_blame(args.blame_file, base, cand, judge)
    elif args.agent or args.blame:
        blame = _blame(args, base, cand, judge)
    from .looks import evidence_key, look_for

    key = evidence_key(args.baseline, args.candidate, labels=cfg.labels, judgments=cfg.judgments,
                       protocol_digest=cfg.protocol.digest)
    seen = list(state.get("looks") or [])
    if args.ledger:
        seen = gvr.prior_evidence_keys(args.ledger, gvr.subject_from_env(
            {"base": {"meta": base.meta, "label": base.label, "run_id": base.run_id},
             "cand": {"meta": cand.meta, "label": cand.label, "run_id": cand.run_id}})) + seen
    look, seen = look_for(key, seen)
    if args.look:  # an explicit look number wins (and is the caller's responsibility)
        look = args.look
    prog, cb = _progress("grading")
    ctx = _repo_context(cfg, args)
    with prog:
        result = evaluate(base, cand, cfg, judge, blame=blame, progress=cb, protocol_diff=diff, look=look,
                          context=ctx)
    result["evidence_key"] = key
    result["context"] = {k: ctx.get(k) for k in ("codeowners", "signed", "kind")}
    _bot.settle(result, state, key)
    if approved:
        result["protocol_approved"] = state["protocol_approved"]
        result.setdefault("oversight", {})["protocol_approval"] = state["protocol_approved"]
    if getattr(args, "agent_queries", None):
        result["agent_queries"] = {"count": int(args.agent_queries),
                                   "warning": int(args.agent_queries) >= 10}
    drawn = state.get("drawn") or []
    gradable = not result["exact"] and all(r.meta.get("has_outputs", True) for r in (base, cand))
    if result["verdict"] in ("ADVISORY", "JUDGE_UNTRUSTED", "NOT_ENOUGH_EVIDENCE") and not drawn and gradable:
        from .blame import judge_all

        drawn = _bot.draw_for_thread(base, cand, judge_all(judge, [base, cand]),
                                     budget=int(getattr(args, "thread_budget", 8) or 8))
    result["thread_draw"] = drawn
    result["looks_state"] = {"looks": seen, "evidence_key": key, "verdict": result["verdict"],
                             "pr_protocol_digest": pr_digest, "head_sha": _bot.head_sha(),
                             "drawn": [{k: d[k] for k in ("n", "key", "run_id", "case_id", "repeat", "pi")}
                                       for d in drawn],
                             **{k: state[k] for k in ("labels", "audit", "accepted", "protocol_approved")
                                if k in state}}
    result["replay_integrity"] = _replay_integrity(cand, getattr(args, "replay_report", None))
    if result["replay_integrity"]["nearest_substitutions"] or result["replay_integrity"]["stale_spans"]:
        result["judge"]["checks"].append({
            "id": "REPLAY_APPROXIMATE", "status": "warn",
            "message": f"{result['replay_integrity']['nearest_substitutions']} tool call(s) were answered with a similar "
                       f"recorded call and {result['replay_integrity']['stale_spans']} span(s) were stale: parts of the "
                       "PR's run are approximations, not evidence"})
    batch = None
    system = gvr.subject_from_env(result).get("repository") or "local"
    if args.ledger:
        from . import ledger as _ledger

        sign = "sigstore" if getattr(args, "sign", False) else None
        if cfg.labels and Path(cfg.labels).exists():  # fix the labels this verdict rests on, before the verdict
            batch = _ledger.record_labels(args.ledger, system, cfg.labels, sign=sign)["body"]["batch_digest"]
        ov = (result.get("oversight") or {}).get("override")
        if ov:
            _ledger.override(args.ledger, system, verdict_id=str(ov.get("verdict") or ""),
                             outcome=str(ov.get("outcome") or result["decision"]["verdict"]), evidence_key=key,
                             by=str(ov.get("by") or "unknown"), reason=str(ov.get("reason") or ""), sign=sign)
        if approved and not any(r.get("kind") == "protocol_change"
                                and (r.get("body") or {}).get("protocol_digest_after") == pr_digest
                                for r in _ledger.records(args.ledger, system)):
            pa = state["protocol_approved"]  # recorded once per approved rule set
            _ledger.protocol_change(args.ledger, system, before=pa.get("base_digest"), after=pr_digest,
                                    reasons=list(pa.get("reasons") or []), approved_by=str(pa.get("by")),
                                    rationale=str(pa.get("reason") or ""), sign=sign)
    record = gvr.build_record(result, kind=str(ctx.get("kind") or "pull_request"),
                              previous=gvr.ledger_head(args.ledger, system) if args.ledger else None,
                              command=["calibragate", *sys.argv[1:]], system=system, labels_batch=batch)
    result["gvr"] = {"id": record["id"], "digest": record["integrity"]["digest"]}
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    if args.gvr:
        Path(args.gvr).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.ledger:
        console.print(f"[dim]ledger: {escape(str(gvr.append(args.ledger, record, sign=sign)))}[/]")
    if getattr(args, "attest", None):
        Path(args.attest).write_text(json.dumps(gvr.to_intoto(record), indent=1, ensure_ascii=False),
                                     encoding="utf-8")
    if getattr(args, "otel_span", None):
        Path(args.otel_span).write_text(json.dumps(gvr.to_otel_span(result, record), indent=1), encoding="utf-8")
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
    _print_result(result, args.details)
    if args.open and not args.report:
        args.report = str(Path(tempfile.mkdtemp(prefix="calibragate-report-")) / "report.html")
        Path(args.report).write_text(render_html(result), encoding="utf-8")
    if args.report:
        console.print(f"[dim]report: {escape(str(Path(args.report).resolve()))}[/]")
    if args.open:
        webbrowser.open(Path(args.report).resolve().as_uri())
    return int(result["exit_code"]) if not args.no_fail else 0


def _lock_warning(cfg: Any) -> None:
    """grader.lock wins over the model in gate.toml; say so when they differ, or the edit looks ignored."""
    from .golden import LOCK_FILE, read_lock
    from .protocol import load_raw_config

    if cfg.judge.type != "llm" or not cfg.path or not str(cfg.path).endswith(".toml"):
        return
    lock = read_lock(Path(cfg.path).parent / LOCK_FILE)
    asked = (load_raw_config(Path(cfg.path)).get("grader") or {}).get("model")
    if lock and asked and lock.get("model") not in (None, asked):
        console.print(f"[yellow]![/] evals/gate.toml asks for the grader {escape(str(asked))}, but evals/{LOCK_FILE} pins "
                      f"{escape(str(lock['model']))}, which is used. To switch, change it in both files")


def _repo_context(cfg: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Facts about the repository that profiles may require (see evaluate's `context`)."""
    import subprocess

    from .ledger import signing_available

    wants_sign = bool(getattr(args, "sign", False))
    ctx: dict[str, Any] = {"kind": getattr(args, "kind", None) or "pull_request",
                           "signed": wants_sign and bool(getattr(args, "ledger", None)) and signing_available() is None}
    if cfg.path:
        try:  # when the gate config was first committed: the start of the grace period
            out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", cfg.path],
                                 capture_output=True, text=True, timeout=20, cwd=Path(cfg.path).resolve().parent)
            stamps = [int(x) for x in out.stdout.split() if x.strip().isdigit()]
            if stamps:
                ctx["grace_started"] = min(stamps)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    ctx["codeowners"] = _codeowners_cover(Path(cfg.path).resolve().parent if cfg.path else Path.cwd(), cfg.path)
    return ctx


def _codeowners_cover(start: Path, config_path: str | None) -> bool:
    """True when a CODEOWNERS file has an entry covering the gate config (or evals/)."""
    import fnmatch

    root = start
    for parent in [start, *start.parents]:
        if (parent / ".git").exists():
            root = parent
            break
    target = Path(config_path).resolve().relative_to(root).as_posix() if config_path and \
        Path(config_path).resolve().is_relative_to(root) else "evals/gate.toml"
    for f in (root / ".github" / "CODEOWNERS", root / "CODEOWNERS", root / "docs" / "CODEOWNERS"):
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("#", 1)[0].split()
            if len(parts) < 2:
                continue
            pat = parts[0].lstrip("/")
            if pat in ("*", "**") or target.startswith(pat.rstrip("/") + "/") or target == pat or \
                    fnmatch.fnmatch(target, pat) or fnmatch.fnmatch(target, pat.rstrip("/") + "/*"):
                return True
    return False


def _replay_integrity(run: Any, report_path: str | None) -> dict[str, int]:
    """How much of the PR's run was produced by substitution rather than by the code: counted from the spans'
    `calibragate.replay` attribute, and from the freshness replay's report when one is given."""
    from .model import REPLAY

    counts = {"nearest_substitutions": 0, "stale_spans": 0, "live_spans": 0, "recorded_spans": 0}
    for t in run.traces:
        for sp in t.spans:
            how = sp.attributes.get(REPLAY)
            if how == "nearest":
                counts["nearest_substitutions"] += 1
            elif how == "live":
                counts["live_spans"] += 1
            elif how == "recorded":
                counts["recorded_spans"] += 1
        if t.error and "StaleCassette" in t.error:
            counts["stale_spans"] += 1
    if report_path and Path(report_path).exists():
        rep = read_json(report_path)
        counts["nearest_substitutions"] = max(counts["nearest_substitutions"], int(rep.get("substituted") or 0))
        counts["stale_spans"] = max(counts["stale_spans"], len(rep.get("stale") or []))
    return counts


def cmd_status(args: argparse.Namespace) -> int:
    from .onboard import next_step, status

    items = status()
    if not items:
        console.print(WELCOME, highlight=False)
        return 0
    mark = {"ok": "[green]✓[/]", "warn": "[yellow]![/]", "todo": "[red]✗[/]"}
    for i in items:
        console.print(f" {mark[i.state]} {i.name:<13} {escape(i.text)}" + (
            f"\n   {'':<13} [dim]{escape(i.fix)}[/]" if i.fix else ""), highlight=False)
    console.print(f"\n[bold]Next[/]  {escape(next_step(items))}", highlight=False)
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    from . import glossary

    word = " ".join(args.term)
    if not word:
        console.print("[bold]Verdicts[/]")
        for name, (code, meaning, _) in glossary.VERDICTS.items():
            console.print(f"  {code:>2}  {name:<20} {escape(meaning.split('. ')[0].rstrip('.'))}", highlight=False)
        console.print(f"\n[bold]Terms[/]\n  {', '.join(sorted(glossary.TERMS))}\n\ncg explain WORD tells you more",
                      highlight=False)
        return 0
    got = glossary.lookup(word)
    if got is None:
        near = glossary.nearest(word)
        console.print(f"no entry for {escape(repr(word))}" + (f"; did you mean {', '.join(near)}?" if near else
                                                              ". cg explain lists them all"))
        return 64
    name, meaning, todo = got
    console.print(f"[bold]{escape(name)}[/]\n{escape(meaning)}" + (f"\n[bold]What to do[/]  {escape(todo)}" if todo else ""),
                  highlight=False)
    return 0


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
    from .golden import choose_grader, detect
    from .scaffold import scaffold

    root = Path(args.dir)
    det = detect(root)
    if det.framework:
        console.print(f"found [bold]{det.framework}[/] ({escape('; '.join(det.evidence[:3]))})")
    if args.agent or det.agent:
        console.print(f"agent: [bold]{escape(str(args.agent or det.agent))}[/]"
                      + ("" if args.agent else " (a guess; change it in evals/gate.toml and the workflow)"))
    else:
        console.print("[yellow]![/] no function found that takes one question and returns the answer. Name yours in "
                      "evals/gate.toml and the workflow: agent = \"module:function\"")
    cases = None
    suite = next((root / n for n in ("promptfooconfig.yaml", "promptfooconfig.yml") if (root / n).exists()), None)
    if suite and not (root / "evals" / "cases.yaml").exists():
        import yaml

        from .golden import import_promptfoo

        found = import_promptfoo(suite)
        if found:
            cases = yaml.safe_dump({"cases": found}, sort_keys=False, allow_unicode=True)
            console.print(f"cases: {len(found)} taken from {suite.name}")
    written = scaffold(root, profile=args.profile, agent=args.agent, provider=args.provider, model=args.model,
                       workflow=not args.no_workflow, detection=det, cases=cases)
    for path, status in written:
        console.print(f"  {'[green]created[/]' if status == 'created' else '[dim]kept   [/]'} {escape(str(path))}")
    from .protocol import load_raw_config

    grader = load_raw_config(root / "evals" / "gate.toml").get("grader") or {}
    todo = []
    if not (args.agent or det.agent):
        todo.append("name your agent in evals/gate.toml")
    if grader.get("model") == "TODO":
        todo.append("choose the grader's model in evals/gate.toml")
    elif grader.get("type", "llm") == "llm":
        best, _ = choose_grader(n_items=60)
        why = "best value by list price" if grader.get("model") == best["model"] and not args.model else \
            "the model your code already uses" if grader.get("model") == det.model else "your choice"
        console.print(f"grader: [bold]{escape(str(grader.get('model')))}[/] ({why})")
    if not cases:
        todo.append("write your test cases in evals/cases.yaml (10 drafts are there; 3 are enough to try it)")
    todo += ["cg record, then commit evals/ and .github/ on main: that is the baseline",
             "change your agent on a branch, cg record again, then cg check"]
    console.print("\n[bold]Next[/]")
    for k, text in enumerate(todo, 1):
        console.print(f"  {k}. {escape(text)}", highlight=False)
    console.print("[dim]cg status shows where you are at any time[/]")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from . import gvr, ledger

    target = Path(args.path)
    signed, unchecked = 0, None
    if target.is_dir():
        problems = gvr.verify_ledger(target, args.identity)
        n = len(gvr.ledger_records(target))
        signed, unchecked = ledger.signatures(target)
    else:
        rec = read_json(target)
        problems = [] if gvr.verify(rec) else [f"{rec.get('id')}: digest does not match its contents"]
        n = 1
    if problems:
        for p_ in problems:
            console.print(f"[red]✗[/] {escape(p_)}")
        return 65
    console.print(f"[green]✓[/] {n} record(s) verified" + (f", {signed} signature(s)" if signed and not unchecked else ""))
    if unchecked:
        console.print(f"[yellow]! {signed} signature(s) not checked:[/] {escape(unchecked)}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import serve

    return serve(args.result, args.ledger, allow_rerecord=args.allow_rerecord)


def cmd_bench(args: argparse.Namespace) -> int:
    from .bench import run_bench

    md = run_bench(reps=args.reps, seed=args.seed, log=lambda m: console.print(f"  [dim]•[/] {escape(str(m))}"))
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        console.print(f"[green]✓[/] {escape(str(args.out))}")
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
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    (out / "report.html").write_text(render_html(result), encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(result), encoding="utf-8")
    from .report.markdown import render_certificate

    (out / "certificate.md").write_text(render_certificate(result, record, getattr(args, "models", None),
                                                           getattr(args, "estimate", None)), encoding="utf-8")
    for flag, name in (("json", "result.json"), ("gvr", "certificate.json"), ("report", "report.html"),
                       ("md", "certificate.md")):
        path = getattr(args, flag, None)
        if path and Path(path).resolve() != (out / name).resolve():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes((out / name).read_bytes())
    _print_result(result)
    console.print(f"[bold]certificate:[/] {escape(str(out / 'certificate.md'))} (record: certificate.json)")
    return int(result["exit_code"])


def _switch_problem(agent: str, case: dict[str, Any], env: str, current: str, new: str) -> str | None:
    """One live run on the new model before paying for all of them: did the agent really switch?

    An agent that reads its model once, at import, keeps the old one: both arms would then run the same model and the
    certificate would vouch for a switch that never happened."""
    from .runner import record_paired

    _, probe = record_paired(agent, [case], 1, {env: current}, {env: new})
    seen = {str(s.attributes[k]) for t in probe.traces for s in t.llm_calls()
            for k in ("gen_ai.request.model", "gen_ai.response.model") if s.attributes.get(k)}

    def short(m: str) -> str:
        return m.replace(":", "/").rsplit("/", 1)[-1].lower()

    dated = re.compile(re.escape(short(new)) + r"(?:[-@]\d{4}[\w.-]*|-latest)?")
    if not seen or any(dated.fullmatch(short(m)) for m in seen):
        return None  # served names may carry a date or a provider prefix; no names at all: nothing to compare
    return (f"with {env}={new} the agent still called {', '.join(sorted(seen))}. Read the model from {env} on every "
            "call (not once at import), or name the variable with --model-env")


def cmd_model_check(args: argparse.Namespace) -> int:
    """`cg check --model NEW`: a model switch, certified on the population estimand from two live arms."""
    from .golden import migration_cost
    from .model import RunSet

    cfg = _cfg(args)
    if args.candidate:
        console.print("[red]usage error:[/] a model switch cannot be judged from a recording: replay only shows what "
                      "the old model said. Drop the run files; both arms are recorded live.")
        return 64
    current = args.current_model or os.environ.get(args.model_env)
    if not current:
        console.print(f"[red]usage error:[/] which model does the agent use now? Pass --current-model or set "
                      f"{args.model_env} (the variable the agent reads its model from; --model-env to change it)")
        return 64
    cases = _cases(args.cases or cfg.cases) if (args.cases or cfg.cases) else []
    repeats = args.repeats or cfg.repeats
    prior = RunSet.load(args.baseline) if args.baseline else None
    est = migration_cost(len(cases), repeats, prior, cfg.pricing, current, args.model)
    usd = est["total_usd"]
    console.print(f"model switch [bold]{escape(current)}[/] → [bold]{escape(args.model)}[/]: {est['runs_per_arm']} live "
                  f"runs per arm (~{est['tokens_in_per_run']:,} in / {est['tokens_out_per_run']:,} out tokens each), "
                  + (f"estimated [bold]${usd:,.2f}[/]" if usd is not None else
                     "cost unknown (add both models to [pricing] in evals/gate.toml)"))
    if (usd is None or usd > args.max_usd) and not args.yes:
        console.print(f"[yellow]not started:[/] confirm the spend with --yes (limit without it: ${args.max_usd:,.2f})")
        return 64
    agent = args.agent or cfg.agent
    if agent and cases:
        problem = _switch_problem(agent, cases[0], args.model_env, current, args.model)
        if problem:
            console.print(f"[red]not started:[/] {escape(problem)}")
            return 64
    margs = argparse.Namespace(agent=args.agent, cases=args.cases, base_env=[f"{args.model_env}={current}"],
                               cand_env=[f"{args.model_env}={args.model}"], repeats=repeats, out=args.out,
                               receipt_sims=args.receipt_sims, config=args.config, models=(current, args.model),
                               estimate=est, json=args.json, gvr=args.gvr, report=args.report, md=args.md)
    return cmd_migrate(margs)


def cmd_add(args: argparse.Namespace) -> int:
    """Turn production traces, or another tool's eval suite, into test cases."""
    import yaml

    from .model import RunSet

    path = Path(args.cases)
    existing = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None
    cases = list(existing.get("cases", []) if isinstance(existing, dict) else existing or [])
    ids = {str(c.get("id")) for c in cases}
    added = 0
    src = Path(args.trace)
    kind = args.source
    if kind == "auto":
        from .golden import detect_suite

        kind = detect_suite(src)
        if kind != "csv":
            try:
                if RunSet.load(src).traces:
                    kind = "trace"
            except Exception:  # noqa: BLE001 - not a trace: use the eval-suite formats
                pass
    if kind != "trace":
        from . import golden

        imported = {"promptfoo": golden.import_promptfoo, "openai-evals": golden.import_openai_evals,
                    "langfuse": golden.import_langfuse, "csv": golden.cases_from_table}[kind](src)
        for c in imported[:args.limit]:
            if c["id"] in ids:
                continue
            cases.append(c)
            ids.add(c["id"])
            added += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"cases": cases} if isinstance(existing, dict) or existing is None else cases
        path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
        console.print(f"[green]✓[/] imported {added} case(s) from {kind} into {escape(str(path))}; the grader in "
                      "evals/gate.toml decides pass or fail from now on")
        todo = sum(c.get("expected") == "TODO" for c in cases)
        if todo:
            console.print(f"[yellow]![/] {todo} case(s) have no expected answer yet and are skipped until you write one")
        return 0
    run = RunSet.load(args.trace)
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
    console.print(f"[green]✓[/] added {added} case(s) to {escape(str(path))}"
                  + ("" if args.expected or args.expect_output else " (fill in `expected` before relying on them)"))
    return 0


def cmd_power(args: argparse.Namespace) -> int:
    from .stats import cases_for_power, power

    if args.decompose:
        return _power_decompose(read_json(args.decompose))
    if args.base is None or args.drop is None:
        console.print("[red]usage:[/] --base and --drop, or --decompose RESULT.json")
        return 64

    kw = {"youden": args.judge_j, "margin": args.margin, "alpha": args.alpha}
    n = cases_for_power(args.base, args.drop, args.target, **kw)
    console.print(f"To detect a true drop of {args.drop:.0%} from {args.base:.0%} with {args.target:.0%} power "
                  f"(α = {args.alpha}, judge J = {args.judge_j}): [bold]≈ {n} paired cases[/]")
    t = Table("cases", "power", box=None, header_style="bold dim")
    for k in sorted({max(10, n // 4), max(10, n // 2), n, n * 2}):
        t.add_row(str(k), f"{power(k, args.base, args.drop, **kw):.0%}")
    console.print(t)
    return 0


def _check_until(args: argparse.Namespace, cfg: Any) -> int:
    """`cg check BASE PR --until decided`: look, and while the answer is "not enough evidence", record one more
    run of every case for the PR and look again, under group-sequential spending (see calibragate.sequential:
    PASS side O'Brien–Fleming, REGRESSION side Pocock, exact boundaries). Stops at the first decided look or after
    `max_looks`; the overall false-PASS rate stays ≤ α (checked by `cg x conformance`)."""
    from statistics import NormalDist

    from .evaluate import evaluate
    from .judge import Judge
    from .model import RunSet
    from .report import render_markdown
    from .runner import record
    from .sequential import LookPlan, _t_crit

    agent = args.agent or cfg.agent
    cases_path = args.cases or cfg.cases
    if not agent or not cases_path:
        console.print("[red]usage error:[/] --until decided records more runs, so it needs the agent (--agent) and "
                      "the cases (--cases or evals/gate.toml)")
        return 64
    proto = cfg.protocol
    k_max = args.max_looks or proto.max_looks
    kind = proto.sequential if proto.sequential in ("obf", "pocock") else "obf"
    plan, harm = LookPlan(k_max, proto.alpha, kind), LookPlan(k_max, proto.alpha, "pocock")
    base, cand = RunSet.load(args.baseline), RunSet.load(args.candidate)
    judge = Judge(cfg.judge, cfg.judgments, offline=True if args.offline else None)
    cases = _cases(cases_path)
    result: dict[str, Any] = {}
    nd = NormalDist()
    for k in range(1, k_max + 1):
        z_pass = plan.z_at(k)
        a_k = 1 - nd.cdf(z_pass) if z_pass != float("inf") else 1e-9
        result = evaluate(base, cand, cfg, judge, look=1, receipt=False, alpha_override=a_k,
                          context=_repo_context(cfg, args))
        d = result["estimate"]["delta"]
        df = max(int(result["cases_paired"]) - 1, 1)
        hi_harm = d["estimate"] + _t_crit(harm.z_at(k), df) * (d.get("se") or 0.0)
        decided = result["decision"]["verdict"] in ("PASS", "REGRESSION")
        if not decided and proto.sequential == "asym" and hi_harm < 0:
            result["decision"]["verdict"] = result["verdict"] = "REGRESSION"
            result["outcome"]["outcome"] = "REGRESSION"
            result["outcome"]["blocking"] = True
            result["exit_code"] = 1
            decided = True
        console.print(f"look {k}/{k_max}: {result['decision']['verdict']} (Δ {100 * d['estimate']:+.1f} pts, "
                      f"PASS boundary z = {z_pass:.2f})")
        if decided or k == k_max:
            break
        more = record(agent, cases, cand.label, repeats=1, seed=1000 + k)
        offset = 1 + max((t.repeat for t in cand.traces), default=-1)
        for t in more.traces:
            t.repeat += offset
            t.trace_id = f"{t.trace_id}-u{k}"
        cand.traces.extend(more.traces)
    result["sequential"] = {"looks": k, "max_looks": k_max, "design": proto.sequential,
                            "boundary_z": plan.z_at(k)}
    grown = Path(args.candidate).with_suffix(".until.jsonl")
    cand.save(grown)
    console.print(f"[dim]evidence used: {escape(str(grown))}[/]")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown(result, args.report_url), encoding="utf-8")
    _print_result(result)
    return int(result["exit_code"]) if not args.no_fail else 0


def decompose(r: dict[str, Any]) -> dict[str, Any]:
    """Where the interval's width comes from, and what each kind of extra evidence would buy (estimate held)."""
    d = r["estimate"]["delta"]
    x = d.get("extra") or {}
    est, lo, margin = d["estimate"], d["lo"], r["margin"]
    se = d.get("se") or 0.0
    z = (est - lo) / se if se else 0.0
    label, repeat, case = x.get("label_var", 0.0), x.get("repeat_var", 0.0), x.get("case_var", 0.0)
    suite = r.get("estimand", "suite") == "suite"
    total = label + repeat + (0.0 if suite else case)
    parts = {"labels": label, "repeats": repeat, **({} if suite else {"cases": case})}
    opts = []
    for what, scale in (("double the labels", {"labels": 0.5}), ("double the repeats", {"repeats": 0.5}),
                        ("double the cases", {"labels": 0.5, "repeats": 0.5, "cases": 0.5})):
        v = sum(parts.get(k, 0.0) * scale.get(k, 1.0) for k in parts)
        new_lo = est - z * v ** 0.5
        opts.append({"option": what, "half_width_pts": 100 * z * v ** 0.5,
                     "would_pass": new_lo > -margin, "lower_bound_pts": 100 * new_lo})
    return {"shares": {k: (v / total if total else 0.0) for k, v in parts.items()}, "options": opts,
            "estimand": r.get("estimand"), "estimate_pts": 100 * est, "margin_pts": 100 * margin}


def _power_decompose(r: dict[str, Any]) -> int:
    doc = decompose(r)
    console.print(f"interval width by source ({doc['estimand']} estimand): " + ", ".join(
        f"{k} {v:.0%}" for k, v in doc["shares"].items()))
    t = Table("if you…", "half-width", "lower bound", "decides PASS?", box=None, header_style="bold dim")
    for o in doc["options"]:
        t.add_row(o["option"], f"{o['half_width_pts']:.1f} pts", f"{o['lower_bound_pts']:+.1f} pts",
                  "yes" if o["would_pass"] else "no")
    console.print(t)
    console.print(f"[dim]assumes the estimate stays at {doc['estimate_pts']:+.1f} pts; tolerance "
                  f"{doc['margin_pts']:.0f} pts[/]")
    return 0


def _print_result(r: dict[str, Any], details: bool = False) -> None:
    from .report.terminal import print_result

    print_result(console, r, details)


# ----------------------------------------------------------------------------------------------------------
WELCOME = """[bold]CalibraGate[/] tells you whether a change made your AI agent worse, or whether it was just noise.

  cg demo --open                 see it on a finished example, offline
  cg check before.csv after.csv  compare results you already have
  cg init                        set up this repository, then run it on every pull request
  cg explain WORD                what a verdict or a term means"""

GOLDEN = """golden path (`cg` is short for `calibragate`):
  init                 detect the framework; scaffold evals/gate.toml, ten draft cases, CI and grader.lock
  status               what is set up, what is missing, and the next step
  record               run your agent on the cases and save evals/run.jsonl
  check                compare it with main's (or: check BEFORE AFTER, recordings or result files)
  check --model NEW    certify a model switch: both arms live, interleaved; writes a Migration Certificate
  label                grade a few answers yourself (--web opens the browser labeller on :7801)
  add FILE             turn traces, a Promptfoo or OpenAI Evals suite, or a Langfuse export into cases

expert commands: `cg x COMMAND` (replay, store, mine, blame, calibrate, judge-swap, bot, mcp, ...);
the old names keep working without the `x`.

exit codes:
  0 PASS   1 REGRESSION   2 NOT_ENOUGH_EVIDENCE   3 JUDGE_UNTRUSTED   4 STALE (replay)
  5 CONTRACT_VIOLATION   6 PROTOCOL_CHANGE   7 ENVIRONMENT_DRIFT   10 ADVISORY (not blocking)
  64 usage  65 bad data  66 missing file  69 grader unavailable  70 internal error  78 bad config
"""


# Help for arguments whose meaning is the same across commands; `(command, dest)` entries override.
ARG_HELP: dict[str | tuple[str, str], str] = {
    "baseline_label": "name shown for the baseline run (default: the cassette's own label)",
    "candidate_label": "name shown for the PR's run (default: the cassette's own label)",
    "method": "estimator: auto (default), ppi, labels_only, rg or raw; overrides the config for this run only",
    "estimand": "suite (these cases) or population (cases like these); overrides the config for this run only",
    "contract": "behavioural contract YAML (default: from the config, else evals/contract.yaml if present)",
    "labels": "human labels JSONL (default: from the config)",
    "calibration": "calibration JSON written by `calibrate` (default: from the config)",
    "cases": "cases file (YAML or JSONL) with id, input and expected per case",
    "max_sites": "how many blamed steps to show",
    "config": "evals/gate.toml or calibragate.yaml (default: auto-detect)",
    "baseline": "cassette of the base branch (JSONL or OTLP JSON)",
    "candidate": "cassette of the pull request",
    "which": "draw from both runs (default), only the baseline, or only the candidate",
    "seed": "random seed, so the same draw can be reproduced",
    "out": "output path",
    "label": "name stored with the run",
    "repeats": "runs per case (more repeats separate run-to-run noise from real change)",
    "agent": "the agent as module:function",
    "cassette": "recorded run to replay (JSONL or OTLP JSON)",
    "faults": "fault profile YAML (timeouts, HTTP 500s, empty retrieval, malformed JSON) to inject on replay",
    "receipt_sims": "simulations for the coverage receipt (0 disables it)",
    "id": "case id to use (default: derived from the trace)",
    "prefix": "prefix for generated case ids",
    "limit": "add at most this many cases",
    "path": "a verdict record (JSON) or a ledger directory",
    "result": "result.json from `check --json` to serve",
    "ledger": "directory of hash-chained verdict records",
    "reps": "simulated pull requests per cell (1000 for the published tables)",
    "input": "input file",
    "service": "service.name for the exported OTLP resource",
    "in_place": "overwrite the input file",
    "slack": "multiply mined budgets by this factor",
    "json": "write the result as JSON",
    "runs": "cassettes whose traces to grade (fills the judgment cache)",
    "margin": "tolerated drop in pass rate (fraction, e.g. 0.05)",
    "alpha": "one-sided error rate",
    "target": "desired power (probability of a PASS when nothing changed)",
    "dir": "repository root to write into",
    "provider": "grader provider: anthropic or openai (any OpenAI-compatible endpoint)",
    "no_workflow": "do not write the GitHub workflow",
    ("migrate", "out"): "directory for both runs, the certificate and the report",
    ("demo", "out"): "directory for the demo cassettes, report and PR comment",
    ("bench", "out"): "write the GateBench Markdown report here",
    ("verify", "path"): "a verdict record (JSON) or a ledger directory of records",
}


def _fill_help(p: argparse.ArgumentParser) -> None:
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            for name, sp in a.choices.items():
                for b in sp._actions:
                    if not b.help and not isinstance(b, argparse._HelpAction):
                        b.help = ARG_HELP.get((name, b.dest)) or ARG_HELP.get(b.dest)


class _Parser(argparse.ArgumentParser):
    """Exit 64 on a usage error (2 means NOT_ENOUGH_EVIDENCE) and suggest the command that was probably meant."""

    def error(self, message: str) -> Any:
        import difflib

        m = re.search(r"invalid choice: '([^']*)'", message)
        if m and "COMMAND" in message:
            sub = next(a for a in self._actions if isinstance(a, argparse._SubParsersAction))
            near = difflib.get_close_matches(m.group(1), list(sub.choices), n=2)
            message = f"there is no command {m.group(1)!r}" + (f"; did you mean {' or '.join(near)}?" if near else
                                                               "; cg --help lists them")
            self.exit(64, f"calibragate: {message}\n")
        self.exit(64, f"calibragate: {message}\n{self.format_usage()}")


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="calibragate", description="Did a change make your AI agent worse, or was it just noise?",
                epilog=GOLDEN, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"calibragate {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def config_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", help="evals/gate.toml or calibragate.yaml (default: auto-detect)")

    def gate_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("baseline", nargs="?", metavar="BEFORE",
                        help="results or recording of the current version (default: found in evals/ and git)")
        sp.add_argument("candidate", nargs="?", metavar="AFTER", help="the same for the changed version")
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
        sp.add_argument("--sign", action="store_true",
                        help="sign ledger records with Sigstore (keyless; Actions needs `id-token: write`)")
        sp.add_argument("--attest", metavar="FILE", help="write an in-toto v1 Statement with the GVR as predicate")
        sp.add_argument("--otel-span", metavar="FILE", help="write OTLP/JSON with one calibragate.gate span")
        sp.add_argument("--agent-queries", type=int, metavar="N",
                        help="how many verdict queries an agent made on this branch (MCP); recorded, warned at ≥ 10")
        sp.add_argument("--look", type=int, help="override the look number. Default: counted from distinct evidence "
                                                 "(--prior-state / --ledger), so a re-run of the same evidence is the "
                                                 "same look")
        sp.add_argument("--kind", choices=["pull_request", "release", "nightly_aa", "local"], default=None,
                        help="what is being gated; the regulated profile grades releases on the population estimand")
        sp.add_argument("--replay-report", metavar="FILE",
                        help="JSON report of the freshness replay (`replay --json`); its substitution and stale "
                             "counts go into the verdict record")
        sp.add_argument("--prior-state", metavar="FILE",
                        help="previous PR comment or state JSON holding the evidence keys already seen for this change")
        sp.add_argument("--report-url", help="link to the hosted report, used in the Markdown")
        sp.add_argument("--until", choices=["decided"],
                        help="check: keep adding PR runs and looking again (group-sequential) until PASS or REGRESSION")
        sp.add_argument("--max-looks", type=int, help="--until: most looks (default: max_looks in gate.toml, 5)")
        sp.add_argument("--thread-budget", type=int, default=8,
                        help="answers drawn for reviewers to grade in the PR thread with /cg grade (default 8)")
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
        sp.add_argument("--open", action="store_true", help="open the full report in the browser")
        sp.add_argument("--details", action="store_true", help="also print the statistics behind the verdict")
        t = sp.add_argument_group("result tables (CSV, JSON, Promptfoo, DeepEval, Inspect, EvalShift, JUnit)",
                                  "Columns are detected; these settle what cannot be")
        t.add_argument("--graded-by", choices=["code", "human", "ai"],
                       help="who decided pass or fail. code and human are taken as correct; ai stays advisory")
        t.add_argument("--id-col", metavar="NAME", help="column that names the case")
        t.add_argument("--pass-col", metavar="NAME", help="column with pass/fail or a score")
        t.add_argument("--pass-at", type=float, metavar="SCORE", help="a score of at least this is a pass")
        t.add_argument("--by", metavar="NAME", help="one file with both versions: column that names the version")
        t.add_argument("--before", metavar="VERSION", help="one file with both versions: the current one")
        t.add_argument("--after", metavar="VERSION", help="one file with both versions: the changed one")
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
        sp.add_argument("--web", action="store_true", help="grade in the browser (keys p/f/?/j/k) instead")
        sp.add_argument("--port", type=int, default=7801, help="--web: local port (127.0.0.1 only)")
        sp.add_argument("--show-judge", action="store_true", help="show the AI grader's verdict (not blind)")
        sp.add_argument("--by", help="your name, stored with each label (the PR author should not label their PR)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--labels")
        config_args(sp)

    # golden path ------------------------------------------------------------------------------------------
    sp = sub.add_parser("init", help="set up this repository: rules, draft cases and the CI workflow")
    sp.add_argument("--dir", default=".")
    sp.add_argument("--profile", choices=["annoying", "costly", "dangerous", "regulated"], default="costly",
                    help="annoying: 10 pts / 5%%; costly: 5 pts / 2.5%%; dangerous, regulated: 3 pts / 2.5%%")
    sp.add_argument("--agent", help="module:function that answers one case input (default: detected)")
    sp.add_argument("--provider", choices=["anthropic", "openai"])
    sp.add_argument("--model", help="grader model (default: fits the provider your code uses)")
    sp.add_argument("--no-workflow", action="store_true")
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("check", help="did it get worse? compare two runs or two result files")
    gate_args(sp)
    sp.add_argument("--model", help="certify switching the agent to this model: both arms run live, interleaved")
    sp.add_argument("--current-model", help="the model the agent uses now (default: $MODEL_ENV)")
    sp.add_argument("--model-env", default=os.environ.get("CALIBRAGATE_MODEL_ENV", "CALIBRAGATE_MODEL"),
                    help="environment variable the agent reads its model from (default CALIBRAGATE_MODEL)")
    sp.add_argument("--repeats", type=int, help="--model: runs per case and arm (default: gate.toml repeats)")
    sp.add_argument("--max-usd", type=float, default=5.0, help="--model: spend above this needs --yes")
    sp.add_argument("--yes", action="store_true", help="--model: confirm the estimated spend")
    sp.add_argument("--out", default="migration", help="--model: folder for both runs and the certificate")
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("label", help="grade a few answers yourself, blind (or --import a filled CSV)")
    label_args(sp, positional=True)
    sp.add_argument("--import", dest="import_csv", help="import labels from a filled-in CSV")
    sp.set_defaults(fn=cmd_label)

    # everything else ----------------------------------------------------------------------------------------
    sp = sub.add_parser("demo", help="build the offline demo and its report")
    sp.add_argument("--out", default="calibragate-demo")
    sp.add_argument("--open", action="store_true", help="open the report in a browser")
    sp.add_argument("--details", action="store_true", help="also print the statistics behind the verdict")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("status", help="what is set up here, what is missing, and the next step")
    sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("explain", help="a verdict, an exit code or a term in plain words")
    sp.add_argument("term", nargs="*", help="e.g. regression, 2, tolerance, margin of error (nothing: list them)")
    sp.set_defaults(fn=cmd_explain)

    sp = sub.add_parser("record", help="run an agent over test cases live and record a cassette")
    sp.add_argument("agent", nargs="?", help="module:function taking the case input (default: from evals/gate.toml)")
    sp.add_argument("--cases")
    sp.add_argument("--out", help="where to write it (default: evals/run.jsonl)")
    sp.add_argument("--label")
    sp.add_argument("--repeats", type=int, help="runs per case (default: from evals/gate.toml, 3)")
    config_args(sp)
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

    sp = sub.add_parser("add", help="turn production traces or another eval suite into test cases")
    sp.add_argument("trace", help="OTLP JSON, a cassette, a Langfuse export, promptfooconfig.yaml or OpenAI Evals JSONL")
    sp.add_argument("--from", dest="source", choices=["auto", "trace", "promptfoo", "openai-evals", "langfuse", "csv"],
                    default="auto", help="what the file is (default: detect)")
    sp.add_argument("--cases", default="evals/cases.yaml")
    sp.add_argument("--id")
    sp.add_argument("--prefix", default="prod-")
    sp.add_argument("--expected", help="reference answer for the new case")
    sp.add_argument("--expect-output", action="store_true", help="use the trace's answer as the reference")
    sp.add_argument("--limit", type=int, default=50)
    sp.set_defaults(fn=cmd_add)

    sp = sub.add_parser("verify", help="check a GVR file or a ledger directory for edits")
    sp.add_argument("path")
    sp.add_argument("--identity", help="the signing workflow each certificate must name, e.g. https://github.com/OWNER/"
                    "REPO/.github/workflows/gate.yml@refs/pull/7/merge (default: any workflow of the record's repository)")
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("mcp", help="read-only MCP server (stdio) so coding agents can read verdicts")
    sp.add_argument("--result", default="result.json", help="result.json of the last `check --json`")
    sp.add_argument("--ledger", help="ledger directory, for status and history")
    sp.add_argument("--allow-rerecord", action="store_true",
                    help="let the rerecord tool spend model calls (off by default)")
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
    sp.add_argument("--semconv", choices=["1.36", "1.41", "genai-0.1", "openinference", "openllmetry"],
                    help="the GenAI convention generation this project emits; spans in another fail the lint")
    sp.set_defaults(fn=cmd_lint)

    sp = sub.add_parser("store", help="content-addressed recordings outside the PR (orphan branch, dir, s3, oci)")
    sp.add_argument("action", choices=["put", "get", "ls", "fingerprint", "push", "pull", "ledger-get", "ledger-put"],
                    help="put a run, get one by fingerprint, list fingerprints, compute the agent fingerprint, "
                         "push/pull the branch store, or copy a verdict ledger out of or into the store")
    sp.add_argument("target", nargs="?", help="put: a run file; get: an agent fingerprint; ledger-*: a directory")
    sp.add_argument("--ref", help="put: also write this pointer file (commit it instead of the recording)")
    sp.add_argument("--reset", action="store_true", help="pull: drop unpushed local commits of the store branch")
    sp.add_argument("--backend", help="branch (default), branch:NAME, dir:PATH, artifacts, s3://..., oci://...")
    sp.add_argument("--fingerprint", help="put: store under this fingerprint instead of computing one")
    sp.add_argument("--paths", nargs="*", default=["."], help="tracked files that make up the agent")
    sp.add_argument("--models", nargs="*", default=[], help="model IDs the agent uses")
    sp.add_argument("--out", help="get: write the run here (JSONL)")
    sp.add_argument("--remote", default="origin", help="push/pull: the git remote")
    sp.set_defaults(fn=cmd_store)

    sp = sub.add_parser("conformance", help="Monte Carlo checks of the statistics and the kill-criterion table")
    sp.add_argument("--quick", action="store_true", help="fewer simulations (CI smoke test)")
    sp.add_argument("--md", help="write the table as Markdown (e.g. docs/conformance.md)")
    sp.add_argument("--json", help="write every number as JSON")
    sp.set_defaults(fn=cmd_conformance)

    sp = sub.add_parser("judge-swap", help="anchor audit: does the calibration transfer to a new grader?")
    sp.add_argument("baseline", help="run file (anchor pool)")
    sp.add_argument("candidate", help="run file (anchor pool)")
    sp.add_argument("--old", help="the old grader.lock (default: --old-ref)")
    sp.add_argument("--old-ref", default="origin/main", help="git ref holding the old evals/grader.lock")
    sp.add_argument("--new", help="the new grader.lock (default evals/grader.lock)")
    sp.add_argument("--size", type=int, default=200, help="anchors to draw (stratified)")
    sp.add_argument("--delta", type=float, default=0.05, help="equivalence margin for sensitivity/specificity/J")
    sp.add_argument("--seed", type=int, default=0, help="sampling seed")
    sp.add_argument("--config", help="evals/gate.toml (default: auto-detect)")
    sp.add_argument("--json", help="write the audit as JSON")
    sp.set_defaults(fn=cmd_judge_swap)

    sp = sub.add_parser("holdout", help="decision-only query of the sealed split (PROMOTE / HOLD)")
    sp.add_argument("baseline", help="run file")
    sp.add_argument("candidate", help="run file")
    sp.add_argument("--salt", required=True, help="the split's salt ([holdout] salt in gate.toml)")
    sp.add_argument("--share", type=float, default=0.3, help="share of cases sealed (default 0.3)")
    sp.add_argument("--queries", type=int, default=20, help="query budget (α is split across it)")
    sp.add_argument("--budget-file", default="evals/holdout-budget.jsonl", help="where spent queries are recorded")
    sp.add_argument("--offline", action="store_true", help="use only cached grader verdicts")
    sp.add_argument("--config", help="evals/gate.toml (default: auto-detect)")
    sp.set_defaults(fn=cmd_holdout)

    sp = sub.add_parser("drift", help="experimental: JUDGE_DRIFT e-process over the labels (exit 3 on drift)")
    sp.add_argument("runs", nargs="+", help="run files the labels refer to")
    sp.add_argument("--p0", type=float, default=0.1, help="grader–human disagreement rate at calibration")
    sp.add_argument("--offline", action="store_true", help="use only cached grader verdicts")
    sp.add_argument("--config", help="evals/gate.toml (default: auto-detect)")
    sp.add_argument("--json", help="write the monitor state as JSON")
    sp.set_defaults(fn=cmd_drift)

    sp = sub.add_parser("control", help="control arm: re-run a share of the baseline live; exit 7 on drift")
    sp.add_argument("baseline", help="the recorded baseline run")
    sp.add_argument("candidate", nargs="?", help="the PR's run (to compare served models)")
    sp.add_argument("--agent", help="module:function of the BASE agent")
    sp.add_argument("--cases", help="the cases file (default: from evals/gate.toml)")
    sp.add_argument("--share", type=float, default=0.075, help="share of cases re-run live (default 7.5 %%)")
    sp.add_argument("--max-age", type=float, default=14.0, help="baseline age in days that triggers the check")
    sp.add_argument("--force", action="store_true", help="run the control arm even if nothing triggers it")
    sp.add_argument("--refresh", metavar="OUT", help="on drift, re-record the whole baseline to OUT")
    sp.add_argument("--seed", type=int, default=0, help="sampling seed")
    sp.add_argument("--ledger", help="record the control-arm result in this ledger")
    sp.add_argument("--system", default="local", help="the ledger chain (default local)")
    sp.add_argument("--config", help="evals/gate.toml (default: auto-detect)")
    sp.add_argument("--json", help="write the comparison as JSON")
    sp.set_defaults(fn=cmd_control)

    sp = sub.add_parser("evidence-pack", help="map a ledger to EU AI Act / ISO 42001 / NIST / SOC 2 clauses (pointers)")
    sp.add_argument("ledger", help="the ledger directory")
    sp.add_argument("--out", default="evidence-pack.md", help="where to write the Markdown pack")
    sp.add_argument("--system", help="only this chain")
    sp.set_defaults(fn=cmd_evidence_pack)

    sp = sub.add_parser("clr", help="export labels as Calibration Label Records, or validate a CLR file")
    sp.add_argument("action", choices=["export", "validate"], help="export a labels file, or validate CLR JSONL")
    sp.add_argument("path", help="labels file (export) or CLR JSONL (validate)")
    sp.add_argument("--out", default="labels.clr.jsonl", help="export: where to write")
    sp.add_argument("--runs", nargs="*", help="export: run files, to include the grader's cached verdicts")
    sp.add_argument("--rubric-version", help="export: the rubric the labels were given under")
    sp.add_argument("--change-author", help="export: flag labels by this person (the author of the change)")
    sp.add_argument("--surface", default="cli", help="export: where the labels were entered",
                    choices=["cli", "web", "pr_comment", "csv", "langfuse", "langsmith", "import"])
    sp.add_argument("--config", help="evals/gate.toml (default: auto-detect)")
    sp.set_defaults(fn=cmd_clr)

    sp = sub.add_parser("attest", help="wrap a verdict record (GVR) in an in-toto v1 Statement")
    sp.add_argument("gvr", help="the GVR JSON (from `check --gvr`)")
    sp.add_argument("--out", default="gvr.intoto.json", help="where to write the statement")
    sp.add_argument("--artifact", action="append", metavar="NAME=sha256:HEX",
                    help="an extra subject (e.g. the built wheel); repeatable")
    sp.set_defaults(fn=cmd_attest)

    sp = sub.add_parser("gatebench", help="GateBench v1: nine gates vs mutation-made PRs with known effects")
    sp.add_argument("--reps", type=int, default=120, help="PRs per operator, gate and track")
    sp.add_argument("--quick", action="store_true", help="20 PRs per cell (smoke test)")
    sp.add_argument("--seed", type=int, default=11, help="random seed")
    sp.add_argument("--out", help="write Markdown (e.g. docs/gatebench.md)")
    sp.add_argument("--json", help="write every number as JSON (for scripts/gatebench_charts.py)")
    sp.add_argument("--track-f-pairs", nargs="*", metavar="RESULT_JSON",
                    help="track f on real data: REPLAY LIVE pairs of result.json from `check`")
    sp.add_argument("--track-f-note", metavar="TEXT", help="where those runs come from: models, runs, date, cost")
    sp.set_defaults(fn=cmd_gatebench)

    sp = sub.add_parser("queue", help="label through a Langfuse or LangSmith annotation queue (blind, drawn items)")
    sp.add_argument("action", choices=["push", "pull"], help="push drawn items, or pull their labels back")
    sp.add_argument("baseline", nargs="?", help="push: the baseline run")
    sp.add_argument("candidate", nargs="?", help="push: the PR's run")
    sp.add_argument("--to", choices=["langfuse", "langsmith"], required=True, help="which tool holds the queue")
    sp.add_argument("--queue", help="the annotation queue id (default: LANGFUSE_ANNOTATION_QUEUE_ID or "
                                       "LANGSMITH_ANNOTATION_QUEUE_ID)")
    sp.add_argument("--score-name", help="the pass/fail score or feedback key (needed only if the queue has several)")
    sp.add_argument("--budget", type=int, default=20, help="push: how many items to draw")
    sp.add_argument("--seed", type=int, default=0, help="push: sampling seed (recorded with every label)")
    sp.add_argument("--manifest", default="evals/queue-manifest.json",
                    help="the drawn items and their inclusion probabilities (push writes it, pull reads it)")
    sp.add_argument("--labels", help="pull: labels file to append to (default: from gate.toml)")
    sp.add_argument("--other", help="pull: write labels for items that were not drawn here (κ diagnostics)")
    sp.add_argument("--config", help="evals/gate.toml (default: auto-detect)")
    sp.set_defaults(fn=cmd_queue)

    sp = sub.add_parser("import-graded", help="import runs graded elsewhere (Inspect AI log, EvalShift raw.jsonl)")
    sp.add_argument("format", choices=["auto", "inspect", "evalshift"],
                    help="the source format (auto: CSV, JSON, Promptfoo, DeepEval, JUnit, ...)")
    sp.add_argument("path", help="an Inspect .json/.eval log, or an EvalShift run folder or raw.jsonl")
    sp.add_argument("--out", required=True, help="where to write the CalibraGate run (JSONL)")
    sp.add_argument("--label", help="the run's label (default: task or folder name)")
    sp.add_argument("--scorer", help="which scorer's or evaluator's value to use (default: the first)")
    sp.add_argument("--role", choices=["source", "target"], default="target",
                    help="evalshift: which arm to import (default target; import both to compare them)")
    sp.set_defaults(fn=cmd_import_graded)

    sp = sub.add_parser("badge", help="write a shields.io endpoint JSON for the last verdict")
    sp.add_argument("result", help="result.json from `check --json`")
    sp.add_argument("--out", default="badge.json", help="where to write the endpoint JSON")
    sp.set_defaults(fn=cmd_badge)

    sp = sub.add_parser("modelbot", help="read a model deprecation/price feed and propose a certified switch")
    sp.add_argument("--feed", required=True, help="the models.yaml feed")
    sp.add_argument("--current-model", help="the model the agent uses now (default $CALIBRAGATE_MODEL)")
    sp.add_argument("--warn-days", type=int, default=60, help="propose when retirement is this close")
    sp.add_argument("--json", help="write the plan as JSON")
    sp.add_argument("--certificate", help="the certificate (Markdown) from `check --model`, for the PR body")
    sp.add_argument("--pr-body", help="write the pull request body here")
    sp.set_defaults(fn=cmd_modelbot)

    sp = sub.add_parser("bot", help="handle a /cg comment in a PR thread (GitHub issue_comment event)")
    sp.add_argument("--event", required=True, help="the event JSON ($GITHUB_EVENT_PATH)")
    sp.add_argument("--repo", help="owner/name (default $GITHUB_REPOSITORY)")
    sp.add_argument("--root", default=".", help="repository checkout, for CODEOWNERS (default .)")
    sp.set_defaults(fn=cmd_bot)

    sp = sub.add_parser("redact", help="scrub secrets and PII from a cassette")
    sp.add_argument("input")
    sp.add_argument("--out")
    sp.add_argument("--in-place", action="store_true")
    sp.add_argument("--patterns", help="YAML of extra NAME: regex patterns")
    sp.add_argument("--disable", nargs="*", default=[], help="built-in patterns to turn off, e.g. IPV4 PHONE")
    sp.add_argument("--salt", help="salt for the replacement digests")
    sp.set_defaults(fn=cmd_redact)

    sp = sub.add_parser("mine", help="mine a behavioural contract from passing baseline runs")
    sp.add_argument("input", help="baseline cassette (JSONL or OTLP JSON) to mine from")
    sp.add_argument("--out", default=None,
                    help="where to write it (default: the config's contract path, else evals/contract.yaml, where "
                         "`check` finds it automatically)")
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
    sp.add_argument("--base", type=float, help="baseline pass rate, e.g. 0.9")
    sp.add_argument("--drop", type=float, help="drop to detect, e.g. 0.05")
    sp.add_argument("--decompose", metavar="RESULT_JSON",
                    help="split a verdict's interval width into labels / repeats / cases and price each option")
    sp.add_argument("--judge-j", type=float, default=1.0, help="grader Youden J (1 = perfect grader)")
    sp.add_argument("--margin", type=float, default=0.0)
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--target", type=float, default=0.8)
    sp.set_defaults(fn=cmd_power)
    _fill_help(p)
    return p


def main(argv: list[str] | None = None) -> int:
    from .judge import JudgeConfigError, SpecError
    from .locate import NotFound
    from .onboard import Usage
    from .protocol import ConfigError
    from .store import StoreError

    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):  # a cp1252 console must not crash on κ, → or ✓ in help or output
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    if argv[:1] == ["x"]:  # `cg x COMMAND`: the expert commands; every one also works without the `x`
        argv = argv[1:]
    if not argv:
        argv = ["status"]
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except (ConfigError, JudgeConfigError) as exc:
        console.print(f"[red]config error:[/] {escape(str(exc))}")
        return 78
    except NotFound as exc:
        console.print(f"[yellow]nothing to compare:[/] {escape(str(exc))}")
        return 66
    except (SpecError, Usage) as exc:
        console.print(f"[red]usage error:[/] {escape(str(exc))}")
        return 64
    except StoreError as exc:
        console.print(f"[red]recording store:[/] {escape(str(exc))}")
        return 66
    except FileNotFoundError as exc:
        console.print(f"[red]missing file:[/] {escape(str(exc))}")
        return 66
    except json.JSONDecodeError as exc:
        where = getattr(exc, "calibragate_path", None) or "an input file"
        console.print(f"[red]bad data:[/] {escape(str(where))} is not valid JSON ({escape(str(exc))})")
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
