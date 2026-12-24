"""What a newcomer meets first: finding and reading the two runs for `cg check`, and `cg status`, which says what is set
up, what is missing and the one next step."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import locate, results
from .model import RunSet

CODE_KINDS = ("junit",)  # a unit test decides pass or fail in code


class Usage(ValueError):
    """The command line does not say what to compare (exit 64)."""


@dataclass
class Pair:
    base: RunSet
    cand: RunSet
    base_path: str
    cand_path: str
    notes: list[str] = field(default_factory=list)

    @property
    def imported(self) -> bool:
        return bool(self.base.meta.get("imported_from"))


def options(args: Any) -> results.Options:
    if not hasattr(args, "pass_at"):  # `cg label` has its own --by: the name of the person grading
        return results.Options()
    return results.Options(args.id_col, args.pass_col, args.pass_at, args.by, args.before, args.after)


def _missing(path: str) -> None:
    if not path.startswith("store://") and not Path(path).exists():
        near = sorted(p.name for p in Path(path).parent.glob("*") if p.suffix.lower() in (".csv", ".jsonl", ".json"))[:6] \
            if Path(path).parent.is_dir() else []
        raise FileNotFoundError(f"{path} does not exist" + (f". In that folder: {', '.join(near)}" if near else ""))


def load_pair(base: str | None, cand: str | None, opts: results.Options, base_label: str | None = None,
              cand_label: str | None = None) -> Pair:
    """The two runs to compare, from no, one or two paths."""
    notes: list[str] = []
    if base is None:
        found = locate.find_runs()
        base, cand = found.base, found.cand
        notes.append(found.note)
    for p in (base, cand):
        if p is not None:
            _missing(p)
    if cand is None:
        got = _one_file(base, opts, notes)
        if isinstance(got, Pair):
            return got
        base, cand = got
    assert base is not None and cand is not None
    kinds = [not p.startswith("store://") and results.is_results(p) for p in (base, cand)]
    if kinds[0] != kinds[1]:
        table, other = (base, cand) if kinds[0] else (cand, base)
        raise results.ResultsError(f"{table} is a table of results but {other} is a recording of the agent. Compare two of "
                                   "the same kind")
    if not kinds[0]:
        return Pair(RunSet.load(base, base_label), RunSet.load(cand, cand_label), base, cand, notes)
    b, c = results.load(base, base_label, opts), results.load(cand, cand_label, opts)
    if not base_label and not cand_label and b.label == c.label:
        b.label, c.label = "before", "after"
    extra = results.pair_up(b, c)
    return Pair(b, c, base, cand, notes + _describe(b, c) + extra)


def _one_file(path: str, opts: results.Options, notes: list[str]) -> Pair | tuple[str, str]:
    table = not path.startswith("store://") and results.is_results(path)
    if table:
        parsed = results.parse(path, opts)
        if len({r.variant for r in parsed.rows if r.variant is not None}) > 1:
            b, c = results.load_both(path, opts)
            return Pair(b, c, path, path, notes + _describe(b, c))
    found = locate.pair_for(path)
    if found:
        notes.append(found.note)
        return found.base, found.cand
    raise Usage(f"{path} is one run, and a check compares two. Give both: cg check BEFORE AFTER")


def _describe(b: RunSet, c: RunSet) -> list[str]:
    out = []
    for side, run in (("before", b), ("after", c)):
        n, rows = len(run.case_ids), len(run.traces)
        ok = sum(bool(t.root and t.root.attributes.get("calibragate.import.score")) for t in run.traces)
        what = results.KINDS.get(run.meta["imported_from"], "a table")
        out.append(f"{side}: {run.label} · {rows} result{'s' if rows != 1 else ''}, {n} case{'s' if n != 1 else ''}, "
                   f"{ok} passed (read as {what})")
    for run in (b, c):
        out += [x for x in run.meta.get("notes") or [] if x not in out]
    return out


def grade_imported(cfg: Any, pair: Pair, graded_by: str | None) -> tuple[Any, str | None]:
    """The config to grade results that came with their own pass/fail, and a note about who is trusted.

    A project whose rules name a grader keeps it: otherwise a pull request could swap its recording for a table of
    passes. Only the command line can say otherwise."""
    from .judge import JudgeConfig

    cfg = replace(cfg)
    if graded_by is None and cfg.grader_set and cfg.judge.type != "imported":
        if all(r.meta.get("has_outputs") for r in (pair.base, pair.cand)):
            return cfg, f"graded again by the grader in {cfg.path}; use --graded-by to keep the files' own pass/fail"
        raise results.ResultsError(f"{cfg.path} names a grader, but these files hold no answers for it to grade. To use the "
                                   "pass/fail they came with, say who decided it: --graded-by code, human or ai")
    who = graded_by or cfg.judge.graded_by
    if not who and all(r.meta["imported_from"] in CODE_KINDS for r in (pair.base, pair.cand)):
        who = "code"
    cfg.judge = JudgeConfig(type="imported", graded_by=who or "ai")
    note = None if who else ("nobody has said who decided pass or fail, so an AI grader is assumed. If code or a person "
                             "did, add --graded-by code (or human)")
    return cfg, note


# ----------------------------------------------------------------------------------------------------------------
# cg status
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Item:
    state: str  # ok | todo | warn
    name: str
    text: str
    fix: str = ""


def _agent_item(spec: str | None) -> Item:
    if not spec:
        return Item("todo", "agent", "not named", 'set agent = "module:function" in evals/gate.toml')
    mod, _, fn = spec.partition(":")
    root = Path.cwd()
    path = root.joinpath(*mod.split("."))
    src = next((p for p in (path.with_suffix(".py"), path / "__init__.py", root / "src" / path.relative_to(root).with_suffix(
        ".py")) if p.exists()), None)
    if src is None:
        try:
            if importlib.util.find_spec(mod) is not None:
                return Item("ok", "agent", spec)
        except (ImportError, ValueError):
            pass
        return Item("todo", "agent", f"{spec}: there is no module {mod}", 'point agent = "module:function" in '
                    "evals/gate.toml at a function that takes one question and returns the answer")
    import re

    text = src.read_text(encoding="utf-8", errors="replace")
    if not re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(fn)}\b|^{re.escape(fn)}\s*[:=]"
                     rf"|^\s*(?:from\s.*\s)?import\s[^\n]*\b{re.escape(fn)}\b|^\s+{re.escape(fn)},?\s*$", text, re.M):
        return Item("todo", "agent", f"{spec}: {src.name} has no {fn}", 'fix agent = "module:function" in evals/gate.toml')
    return Item("ok", "agent", spec)


def _grader_item(cfg: Any) -> Item:
    j = cfg.judge
    if j.type != "llm":
        how = "defines what is correct" if j.is_truth else "unchecked until people grade some answers"
        return Item("ok", "grader", f"{j.function or 'the pass/fail in the results file'} ({how})")
    module = {"anthropic": "anthropic", "openai": "openai"}.get(j.provider, j.provider)
    if importlib.util.find_spec(module) is None:
        return Item("todo", "grader", f"{j.model}: the {module} package is missing", f"pip install 'calibragate[{module}]'")
    env = j.api_key_env or {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(j.provider, "")
    if env and not os.environ.get(env):
        return Item("warn", "grader", f"{j.model} · {env} is not set in this shell",
                    f"set {env}, or change [grader] in evals/gate.toml")
    return Item("ok", "grader", f"{j.model}")


def _workflow_inputs() -> dict[str, str] | None:
    """What the repository's workflow passes to the Action (None: no workflow uses it). Older setups name the agent, the
    cases and the recording only there."""
    import yaml

    flows = sorted(Path(".github/workflows").glob("*.y*ml")) if Path(".github/workflows").is_dir() else []
    used: dict[str, str] | None = None
    for p in flows:
        text = p.read_text(encoding="utf-8", errors="replace")
        if "calibragate@" not in text:
            continue
        used = used or {}
        try:
            jobs = (yaml.safe_load(text) or {}).get("jobs") or {}
            for step in (st for job in jobs.values() for st in job.get("steps") or []):
                if "calibragate@" in str(step.get("uses", "")):
                    used = {**{k: str(v) for k, v in (step.get("with") or {}).items()}, **used}
        except (yaml.YAMLError, AttributeError):
            continue
    return used


def status() -> list[Item]:
    from .evaluate import Config
    from .labels import load_labels
    from .model import load_cases

    cfg = Config.load(None)
    if not cfg.path:
        return []
    items = [Item("ok", "rules", f"{_short(cfg.path)} · you allow a drop of {100 * cfg.protocol.margin:.0f} points "
                                 f"(profile {cfg.protocol.profile})")]
    flow = _workflow_inputs()
    named = flow or {}
    cfg.agent = cfg.agent or named.get("agent")
    cfg.cases = cfg.cases or named.get("cases")
    items.append(_agent_item(cfg.agent))
    if not cfg.cases or not Path(cfg.cases).exists():
        items.append(Item("todo", "cases", "no cases file", "cg add FILE, or write evals/cases.yaml"))
    else:
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            n = len(load_cases(cfg.cases))
        drafts = Path(cfg.cases).read_text(encoding="utf-8").count('input: "TODO"')
        where = _short(cfg.cases)
        if n == 0:
            items.append(Item("todo", "cases", f"{drafts} drafts, none written yet" if drafts else "the file is empty",
                              f"write real questions and answers in {where}"))
        else:
            small = " · 30 or more give clearer answers" if n < 30 else ""
            items.append(Item("ok", "cases", f"{n} ready" + (f", {drafts} still drafts" if drafts else "") + small))
    items.append(_grader_item(cfg))
    recording = _recording_item()
    if recording.text == "none yet" and named.get("candidate") and Path(named["candidate"]).exists():
        recording = Item("ok", "recordings", f"{named['candidate']}, compared in CI")
    items.append(recording)
    if not cfg.judge.is_truth:
        n = sum(1 for x in load_labels(cfg.labels) if x.human is not None) if cfg.labels and Path(cfg.labels).exists() else 0
        items.append(Item("ok" if n else "warn", "human labels", f"{n} answers graded by people",
                          "" if n else "after a check, grade about 12 answers: cg label"))
    has_ci = flow is not None
    items.append(Item("ok" if has_ci else "warn", "CI", "runs on pull requests" if has_ci else "no workflow uses the Action",
                      "" if has_ci else "cg init adds one"))
    return items


def _recording_item() -> Item:
    try:
        found = locate.find_runs()
        return Item("ok", "recordings", found.note)
    except locate.NotFound as exc:
        if exc.ready:
            return Item("ok", "recordings", "main's baseline is committed; change your agent on a branch and record again")
        here = next((p for p in locate.SINGLE if Path(p).exists()), None)
        if here is None:
            return Item("todo", "recordings", "none yet", "cg record")
        return Item("todo", "recordings", str(exc).split(". ")[0], str(exc).split(". ", 1)[-1])


def _short(p: str) -> str:
    try:
        return Path(p).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(p)


def next_step(items: list[Item]) -> str:
    todo = next((i for i in items if i.state == "todo"), None)
    if todo:
        return todo.fix
    if any(i.name == "recordings" and "baseline is committed" in i.text for i in items):
        return "change your agent on a branch, then cg record and cg check"
    return "cg check"
