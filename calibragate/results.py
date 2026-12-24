"""Pass/fail results you already have, read as runs: CSV or TSV, JSON or JSONL rows, Promptfoo, DeepEval, Inspect AI,
EvalShift and JUnit XML (pytest). The format and the columns are detected; every guess is reported as a note, and
anything ambiguous is an error that says which flag settles it. Nothing here calls a model.

One file per version (`cg check before.csv after.csv`), or one file that holds both (`cg check results.csv`): a
`version`-like column with two values, a pair of columns such as `before`/`after`, or two Promptfoo prompts.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import RunSet, stable_hash


class ResultsError(ValueError):
    """A results file that cannot be read without guessing (exit 65); the message says what to do."""


@dataclass
class Options:
    id_col: str | None = None
    pass_col: str | None = None
    pass_at: float | None = None  # a score at or above this is a pass
    by: str | None = None  # column that says which version a row belongs to
    before: str | None = None
    after: str | None = None


@dataclass
class Row:
    case: str | None
    passed: bool | None
    where: str  # "line 4", for messages
    input: Any = None
    expected: Any = None
    output: Any = None
    reason: str = ""
    variant: str | None = None
    skipped: bool = False
    error: bool = False


@dataclass
class Parsed:
    kind: str
    rows: list[Row]
    notes: list[str] = field(default_factory=list)
    by_order: bool = False  # no id and no input: rows are matched by position


ID = ("caseid", "testid", "exampleid", "itemid", "sampleid", "questionid", "id", "case", "test", "testcase", "testname",
      "name", "example", "key")
PASS = ("passed", "pass", "success", "succeeded", "correct", "iscorrect", "ispass", "passfail", "ok", "result", "verdict",
        "outcome", "status", "grade", "judgement", "judgment", "correctness", "score", "accuracy", "rating")
INPUT = ("input", "question", "query", "prompt", "userinput", "request", "message")
EXPECTED = ("expected", "expectedoutput", "reference", "referenceoutput", "groundtruth", "ideal", "target", "gold")
OUTPUT = ("output", "actualoutput", "response", "answer", "completion", "prediction", "modeloutput", "generated")
REASON = ("reason", "explanation", "comment")
VARIANT = ("version", "variant", "model", "arm", "branch", "experiment", "condition", "treatment")
BEFORE = ("before", "baseline", "base", "main", "master", "old", "control", "original", "current", "v1", "a")
AFTER = ("after", "candidate", "cand", "pr", "new", "treatment", "proposed", "challenger", "v2", "b")

TRUE = {"1", "1.0", "true", "t", "yes", "y", "pass", "passed", "correct", "right", "success", "succeeded", "ok", "c", "good",
        "✓", "✔", "✅"}
FALSE = {"0", "0.0", "false", "f", "no", "n", "fail", "failed", "incorrect", "wrong", "failure", "error", "i", "bad",
         "✗", "✘", "❌"}
LISTS = ("results", "rows", "data", "items", "examples", "samples", "testCases", "test_cases", "tests")


def _norm(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return True if s in TRUE else False if s in FALSE else None


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    s = str(v).strip()
    try:
        x = float(s.rstrip("%")) / (100 if s.endswith("%") else 1)
    except ValueError:
        try:
            x = float(s.replace(",", "."))  # decimal comma, as in a European spreadsheet export
        except ValueError:
            return None
    return x if x == x and abs(x) != float("inf") else None


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


# ----------------------------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------------------------
def _find(cols: list[str], names: Iterable[str]) -> str | None:
    full = {_norm(c): c for c in reversed(cols)}
    last = {_norm(str(c).rsplit(".", 1)[-1]): c for c in reversed(cols)}  # inputs.question, outputs.answer
    for n in names:
        if n in full:
            return full[n]
    for n in names:
        if n in last:
            return last[n]
    return None


def _named(cols: list[str], want: str, flag: str) -> str:
    if want in cols:
        return want
    for c in cols:
        if _norm(c) == _norm(want):
            return c
    raise ResultsError(f"{flag}: there is no column {want!r}. Columns: {', '.join(map(str, cols))}")


def _verdicts(values: list[Any], col: str, pass_at: float | None) -> tuple[list[bool | None], str | None]:
    """A column as pass/fail (blank cells stay None), and a note when a threshold was applied."""
    filled = [v for v in values if not _blank(v)]
    if not filled:
        raise ResultsError(f"the column {col!r} is empty")
    if pass_at is None and all(_bool(v) is not None for v in filled):
        return [None if _blank(v) else _bool(v) for v in values], None
    nums = [_number(v) for v in filled]
    if any(x is None for x in nums):
        odd = next(v for v, x in zip(filled, nums, strict=True) if x is None and (pass_at is not None or _bool(v) is None))
        raise ResultsError(f"the column {col!r} is not pass/fail: found {str(odd)[:40]!r}. Use 1/0, pass/fail or "
                           "true/false, or name another column with --pass-col")
    cut = pass_at
    if cut is None:
        top = max(x for x in nums if x is not None)
        if top > 1 or min(x for x in nums if x is not None) < 0:
            raise ResultsError(f"the column {col!r} holds scores up to {top:g}. Say which score counts as a pass, for "
                               "example --pass-at 4")
        cut = 0.5
    out = []
    for v in values:
        x = _number(v) if not _blank(v) else None
        out.append(None if x is None else x >= cut)
    how = "" if pass_at is not None else "; change it with --pass-at"
    return out, f"a score of {cut:g} or more in `{col}` counts as a pass{how}"


def _pass_column(cols: list[str], rows: list[dict[str, Any]], opts: Options) -> str:
    if opts.pass_col:
        return _named(cols, opts.pass_col, "--pass-col")
    usable = []
    for name in PASS:
        c = _find(cols, (name,))
        if c is None or c in usable:
            continue
        vals = [r.get(c) for r in rows if not _blank(r.get(c))]
        if vals and (all(_bool(v) is not None for v in vals) or all(_number(v) is not None for v in vals)):
            usable.append(c)
    if not usable:
        named = next((c for c in (_find(cols, (n,)) for n in PASS)
                      if c is not None and any(not _blank(r.get(c)) for r in rows)), None)
        if named is not None:
            return named  # the right column with values that can't be read: say which value, not "no column"
        raise ResultsError("no pass/fail column found. Name it with --pass-col, or call it `passed`. Columns: "
                           + ", ".join(map(str, cols)))
    return usable[0]


def _wide(cols: list[str]) -> dict[str, dict[str, str]]:
    """Columns that come in before/after pairs: {what is left of the name: {"before": col, "after": col}}."""
    found: dict[str, dict[str, str]] = {}
    for c in cols:
        toks = [t for t in re.split(r"[^a-z0-9]+", str(c).lower()) if t]
        for side, words in (("before", BEFORE), ("after", AFTER)):
            hit = [t for t in toks if t in words]
            if len(hit) == 1:
                rest = "".join(t for t in toks if t != hit[0])
                found.setdefault(rest, {}).setdefault(side, c)
                break
    return {k: v for k, v in found.items() if len(v) == 2}


def _flatten(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            for k2, v2 in v.items():
                out[f"{k}.{k2}"] = v2
        else:
            out[k] = v
    return out


def _table(records: list[dict[str, Any]], wheres: list[str], opts: Options) -> Parsed:
    records = [_flatten(r) for r in records]
    cols = list(dict.fromkeys(c for r in records for c in r if c is not None))
    if not records:
        raise ResultsError("the file has a header but no rows")
    notes: list[str] = []
    id_col = _named(cols, opts.id_col, "--id-col") if opts.id_col else _find(cols, ID)
    inp, exp = _find(cols, INPUT), _find(cols, EXPECTED)
    key = id_col or inp
    by_order = key is None
    cases: list[str | None] = [None if key is None or _blank(r.get(key)) else _case_name(r.get(key)) for r in records]
    if key is not None and any(c is None for c in cases):
        raise ResultsError(f"{wheres[cases.index(None)]}: the case id (column {key!r}) is empty")

    wide = {} if opts.by or opts.pass_col else _wide(cols)
    pair = next((w for k, w in wide.items() if k in ("", *PASS)), None)
    if pair:
        rows = []
        outs = next((w for k, w in wide.items() if k in OUTPUT), None)
        for side in ("before", "after"):
            col = pair[side]
            verdicts, note = _verdicts([r.get(col) for r in records], col, opts.pass_at)
            if note:
                notes.append(note)
            rows += [Row(c, v, w, r.get(inp) if inp else None, r.get(exp) if exp else None,
                         r.get(outs[side]) if outs else None, variant=col)
                     for c, v, w, r in zip(cases, verdicts, wheres, records, strict=True)]
        notes.insert(0, f"before = column `{pair['before']}`, after = column `{pair['after']}`")
        return Parsed("table", rows, notes, by_order)

    col = _pass_column(cols, records, opts)
    verdicts, note = _verdicts([r.get(col) for r in records], col, opts.pass_at)
    used = f"pass/fail from `{col}`" + (f", cases from `{key}`" if key else "")
    notes.append(used)
    if note:
        notes.append(note)
    var = _named(cols, opts.by, "--by") if opts.by else _find([c for c in cols if c not in (key, col)], VARIANT)
    out, why = _find([c for c in cols if c not in (key, col, var)], OUTPUT), _find(cols, REASON)
    return Parsed("table", [
        Row(c, v, w, r.get(inp) if inp else None, r.get(exp) if exp else None, r.get(out) if out else None,
            str(r.get(why) or "") if why else "", None if var is None or _blank(r.get(var)) else str(r.get(var)).strip())
        for c, v, w, r in zip(cases, verdicts, wheres, records, strict=True)], notes, by_order)


def _case_name(value: Any) -> str:
    text = " ".join((value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True,
                                                                     default=str)).split())
    return text if len(text) <= 80 else f"{text[:70]}… {stable_hash(text, 6)}"


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # an older Excel export


def _csv(text: str, opts: Options) -> Parsed:
    head = next((x for x in text.splitlines() if x.strip()), "")
    delim = max((",", ";", "\t", "|"), key=head.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    header: list[str] | None = None
    records, wheres = [], []
    start = 1
    for cells in reader:
        line, start = start, reader.line_num + 1
        if not any(c.strip() for c in cells):
            continue
        if header is None:
            header = [c.strip() for c in cells]
            if len(set(header)) != len(header):
                twice = next(h for h, n in Counter(header).items() if n > 1)
                pf = [c for c in header if re.match(r"\[.+\] ", c)]
                if not pf:
                    raise ResultsError(f"two columns are called {twice!r}")
            continue
        if len(cells) > len(header):
            raise ResultsError(f"line {line}: {len(cells)} values but only {len(header)} columns")
        records.append(cells + [""] * (len(header) - len(cells)))
        wheres.append(f"line {line}")
    if header is None:
        raise ResultsError("the file is empty")
    graded = [i for i, h in enumerate(header) if records and all(
        re.match(r"\s*\[(PASS|FAIL|ERROR)\]", r[i]) for r in records)]
    if graded:
        return _promptfoo_csv(header, records, wheres, graded)
    if len(header) == 1 and _bool(header[0]) is not None and _norm(header[0]) not in PASS:
        raise ResultsError("the first line must name the columns, for example: id,passed")
    return _table([dict(zip(header, r, strict=True)) for r in records], wheres, opts)


# ----------------------------------------------------------------------------------------------------------------
# tools' own formats
# ----------------------------------------------------------------------------------------------------------------
def _promptfoo_csv(header: list[str], records: list[list[str]], wheres: list[str], graded: list[int]) -> Parsed:
    vars_ = [i for i in range(len(header)) if i not in graded and i < graded[0]]
    rows = []
    for r, w in zip(records, wheres, strict=True):
        given = {header[i]: r[i] for i in vars_}
        inp: Any = next(iter(given.values())) if len(given) == 1 else given
        for n, i in enumerate(graded):
            m = re.match(r"\s*\[(PASS|FAIL|ERROR)\]\s*(?:\([\d.]+\))?\s*(.*)", r[i], re.S)
            assert m is not None
            text = m.group(2)
            text = text.split("\n---\n", 1)[1] if m.group(1) != "PASS" and "\n---\n" in text else text
            rows.append(Row(_case_name(inp) if given else None, m.group(1) == "PASS", w, inp,
                            output=re.split(r"\n\n(?:Pass|Fail) Reason:", text)[0].strip(),
                            variant=f"{n + 1}: {header[i]}", error=m.group(1) == "ERROR"))
    return Parsed("promptfoo", rows, by_order=not vars_)


def _promptfoo_json(items: list[dict[str, Any]]) -> Parsed:
    rows = []
    for k, r in enumerate(items):
        tc = r.get("testCase") or {}
        given = r.get("vars") or tc.get("vars") or {}
        inp: Any = next(iter(given.values())) if len(given) == 1 else given
        # with --repeat, testIdx counts repeats as new tests, so a case is its description and its variables
        name = _case_name(tc.get("description") or inp or f"test {r.get('testIdx', k)}")
        if tc.get("description") and given:
            name = f"{name} · {stable_hash(given, 6)}"
        prov = r.get("provider")
        prov = (prov.get("label") or prov.get("id")) if isinstance(prov, dict) else prov
        prompt = r.get("prompt")
        label = " ".join(str(prompt.get("label") or "").split())[:60] if isinstance(prompt, dict) else ""
        expected = "; ".join(str(a.get("value")) for a in tc.get("assert") or [] if a.get("value") is not None)
        rows.append(Row(name, bool(r["success"]), f"result {k + 1}", inp, expected or None,
                        (r.get("response") or {}).get("output"), str((r.get("gradingResult") or {}).get("reason") or ""),
                        f"{int(r.get('promptIdx') or 0) + 1}: [{prov}] {label}",
                        error=bool(r.get("error")) and not r.get("gradingResult")))
    return Parsed("promptfoo", rows)


def _deepeval(items: list[dict[str, Any]]) -> Parsed:
    rows = []
    for k, r in enumerate(items):
        name = str(r.get("name") or "")
        if not name or re.fullmatch(r"(?:conversational_)?test_case_\d+", name):  # DeepEval's own numbering
            name = _case_name(r.get("input")) if not _blank(r.get("input")) else name or f"test {k + 1}"
        why = "; ".join(str(m.get("reason")) for m in r.get("metricsData") or [] if m.get("reason"))
        ok = r.get("success")
        rows.append(Row(name, None if ok is None else bool(ok), f"test case {k + 1}", r.get("input"), r.get("expectedOutput"),
                        r.get("actualOutput"), why))
    return Parsed("deepeval", rows)


def _junit(text: str) -> Parsed:
    import xml.etree.ElementTree as ET

    if "<!ENTITY" in text:  # results never need entities; refusing them rules out expansion attacks
        raise ResultsError("this XML declares entities; it is not a plain JUnit report")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ResultsError(f"not valid XML ({exc})") from exc
    rows = []
    for tc in root.iter("testcase"):
        cls, name = tc.get("classname") or "", tc.get("name") or ""
        bad = tc.find("failure") if tc.find("failure") is not None else tc.find("error")
        rows.append(Row(f"{cls}.{name}" if cls else name, bad is None, name,
                        reason=str(bad.get("message") or "")[:300] if bad is not None else "",
                        skipped=tc.find("skipped") is not None))
    if not rows:
        raise ResultsError("no <testcase> in this XML; is it a JUnit report (pytest --junitxml=results.xml)?")
    return Parsed("junit", rows)


def _json_doc(doc: Any, opts: Options, wheres: list[str] | None = None) -> Parsed:
    items: Any = doc
    if isinstance(doc, dict):
        inner = doc.get("results")
        if isinstance(inner, dict) and isinstance(inner.get("results"), list):  # promptfoo -o results.json
            items = inner["results"]
        else:
            items = next((doc[k] for k in LISTS if isinstance(doc.get(k), list)), None)
            if doc.get("testCases") is not None or doc.get("conversationalTestCases") is not None:
                both = [*(doc.get("testCases") or []), *(doc.get("conversationalTestCases") or [])]
                return _deepeval(both)
    if not isinstance(items, list) or not all(isinstance(r, dict) for r in items):
        raise ResultsError("this JSON is neither a recording nor a list of results")
    if not items:
        raise ResultsError("the file holds no results")
    if all("success" in r and ("testCase" in r or "promptIdx" in r) for r in items):
        return _promptfoo_json(items)
    return _table(items, wheres or [f"row {k + 1}" for k in range(len(items))], opts)


def _adapted(run: RunSet, kind: str) -> Parsed:
    from .adapters import IMPORTED

    rows = []
    for t in run.traces:
        a = t.root.attributes if t.root is not None else {}
        rows.append(Row(t.case_id, a.get(IMPORTED), f"sample {t.case_id}", t.input, t.expected, t.output_text,
                        str(a.get("calibragate.import.explanation") or ""), run.label if kind == "evalshift" else None,
                        error=bool(t.error)))
    return Parsed(kind, rows)


# ----------------------------------------------------------------------------------------------------------------
# reading a file
# ----------------------------------------------------------------------------------------------------------------
def looks_like_spans(d: Any) -> bool:
    """One line or document of a recording or an OpenTelemetry export, as opposed to a result row."""
    if isinstance(d, list):
        return bool(d) and looks_like_spans(d[0])
    return isinstance(d, dict) and (
        "resourceSpans" in d or ("spans" in d and "case_id" in d) or str(d.get("format", "")).startswith("calibragate")
        or any(k in d for k in ("span_id", "spanId", "start_time_unix_nano", "startTimeUnixNano"))
        or (isinstance(d.get("context"), dict) and "span_id" in d["context"]))


def is_results(path: str | Path) -> bool:
    """Whether `path` holds pass/fail results rather than a recording. Decided by content; the name only helps."""
    p = Path(path)
    if p.is_dir():
        return (p / "raw.jsonl").exists()
    if p.suffix.lower() in (".csv", ".tsv", ".xml", ".eval", ".xlsx", ".xls"):
        return True
    with p.open("rb") as f:
        head = f.read(4096)
    if head[:4] == b"PK\x03\x04":
        return True
    text = _strip(head.decode("utf-16", "ignore") if head[:2] in (b"\xff\xfe", b"\xfe\xff")
                  else head.decode("utf-8", "ignore"))
    if not text or text.startswith("store://"):
        return False
    if text[0] == "<":
        return True
    if text[0] not in "{[":
        first = text.splitlines()[0]
        return any(d in first for d in ",;\t|")
    if p.suffix.lower() == ".jsonl" or "\n{" in text and text[0] == "{":
        try:
            return not looks_like_spans(json.loads(text.splitlines()[0]))
        except ValueError:
            pass
    try:
        return not looks_like_spans(json.loads(_read_text(p)))
    except ValueError:
        return False


def _strip(text: str) -> str:
    return text.lstrip("\ufeff \t\r\n")


def parse(path: str | Path, opts: Options | None = None) -> Parsed:
    p, opts = Path(path), opts or Options()
    try:
        return _parse(p, opts)
    except ResultsError as exc:
        raise ResultsError(f"{p}: {exc}") from None


def _parse(p: Path, opts: Options) -> Parsed:
    from . import adapters

    if p.is_dir() or (p.name == "raw.jsonl" and (p.parent / "scores.jsonl").exists()):
        try:
            src = _adapted(adapters.import_evalshift(p, "source", "source"), "evalshift")
            tgt = _adapted(adapters.import_evalshift(p, "target", "target"), "evalshift")
        except adapters.AdapterError as exc:
            raise ResultsError(str(exc)) from exc
        return Parsed("evalshift", src.rows + tgt.rows)
    if p.suffix.lower() in (".xlsx", ".xls"):
        raise ResultsError("Excel files are not read directly: save the sheet as CSV")
    if p.suffix.lower() == ".eval" or zipfile.is_zipfile(p):
        try:
            return _adapted(adapters.import_inspect(p), "inspect")
        except adapters.AdapterError as exc:
            raise ResultsError(str(exc)) from exc
    text = _strip(_read_text(p))
    if not text:
        raise ResultsError("the file is empty")
    if text[0] == "<":
        return _junit(text)
    if text[0] in "{[":
        try:
            doc = json.loads(text)
        except ValueError:
            items, wheres = [], []
            for n, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    items.append(json.loads(line))
                except ValueError as exc:
                    raise ResultsError(f"line {n}: not valid JSON ({exc})") from exc
                wheres.append(f"line {n}")
            return _json_doc(items, opts, wheres)
        if isinstance(doc, dict) and "samples" in doc and "eval" in doc:
            return _adapted(adapters.import_inspect(p), "inspect")
        if isinstance(doc, dict) and p.suffix.lower() == ".jsonl":
            doc = [doc]
        return _json_doc(doc, opts)
    return _csv(text, opts)


# ----------------------------------------------------------------------------------------------------------------
# rows -> runs
# ----------------------------------------------------------------------------------------------------------------
KINDS = {"table": "a table", "promptfoo": "Promptfoo", "deepeval": "DeepEval", "junit": "JUnit XML",
         "inspect": "Inspect AI", "evalshift": "EvalShift"}


def _run(rows: list[Row], label: str, kind: str, name: str, notes: list[str], by_order: bool = False) -> RunSet:
    from .adapters import _trace

    dropped = sum(r.skipped for r in rows)
    rows = [r for r in rows if not r.skipped]
    empty = [r.where for r in rows if r.passed is None]
    if empty:
        raise ResultsError(f"{name}: {len(empty)} row(s) have no pass/fail value ({', '.join(empty[:4])}"
                           f"{', …' if len(empty) > 4 else ''}). Fill them in: leaving them out could hide failures")
    notes = list(notes)
    if dropped:
        notes.append(f"{dropped} skipped test(s) left out")
    broken = sum(r.error for r in rows)
    if broken:
        notes.append(f"{broken} row(s) are errors, not answers; they count as failures")
    if by_order:
        notes.append("no case id column: rows are matched by their order. Add an `id` column to be safe")
    seen: Counter[str] = Counter()
    run = RunSet(label=label, meta={"imported_from": kind, "source": name})
    for k, r in enumerate(rows):
        case = r.case if r.case is not None else f"row {k + 1}"
        out = "" if r.output is None else r.output if isinstance(r.output, str) else json.dumps(r.output, ensure_ascii=False)
        run.traces.append(_trace(case, seen[case], label, r.input if r.input is not None else case, r.expected, out,
                                 r.passed, r.reason))
        seen[case] += 1
    run.meta["has_outputs"] = bool(rows) and all(not _blank(r.output) for r in rows)
    run.meta["notes"] = notes
    return run


def load(path: str | Path, label: str | None = None, opts: Options | None = None) -> RunSet:
    """One file as one version's run."""
    p = Path(path)
    got = parse(p, opts)
    kinds = list(dict.fromkeys(r.variant for r in got.rows if r.variant is not None))
    rows, notes = got.rows, got.notes
    if len(kinds) > 1:
        if got.kind == "promptfoo":  # each prompt x provider is compared with itself
            for r in rows:
                r.case = f"{r.case} ({(r.variant or '').split(' ', 1)[0].rstrip(':')})"
            notes = [*notes, f"{len(kinds)} prompt/provider combinations; each is compared with the same one in the other file"]
        elif got.kind == "evalshift" or got.notes and got.notes[0].startswith("before = column"):
            raise ResultsError(f"{p}: this file already holds both versions. Give it alone: cg check {p}")
        else:
            notes = [*notes, f"it holds {len(kinds)} versions ({', '.join(kinds[:4])}), counted here as repeats of one. "
                             f"To compare them with each other, give this file alone: cg check {p.name}"]
    return _run(rows, label or p.stem, got.kind, p.name, notes, got.by_order)


def _pick(kinds: list[str], want: str, flag: str) -> str:
    exact = [k for k in kinds if k.lower() == want.lower()]
    near = exact or [k for k in kinds if want.lower() in k.lower()]
    if len(near) == 1:
        return near[0]
    raise ResultsError(f"{flag} {want!r} matches {'more than one' if near else 'none'} of the versions: " + ", ".join(kinds))


def load_both(path: str | Path, opts: Options | None = None) -> tuple[RunSet, RunSet]:
    """One file that holds both versions."""
    p, opts = Path(path), opts or Options()
    got = parse(p, opts)
    kinds = list(dict.fromkeys(r.variant for r in got.rows if r.variant is not None))
    if len(kinds) < 2:
        raise ResultsError(f"{p}: this file holds one version. Give a second file to compare it with "
                           f"(cg check {p.name} OTHER), or add a `version` column that says which rows are which")
    if opts.before or opts.after:
        b = _pick(kinds, opts.before, "--before") if opts.before else None
        a = _pick(kinds, opts.after, "--after") if opts.after else None
        rest = [k for k in kinds if k not in (a, b)]
        if (a is None or b is None) and len(rest) != 1:
            raise ResultsError(f"{p}: there are {len(kinds)} versions ({', '.join(kinds)}). Name both: --before X --after Y")
        b, a = b or rest[0], a or rest[0]
    elif got.kind == "evalshift" or (got.notes and got.notes[0].startswith("before = column")):
        b, a = kinds[0], kinds[1]
    else:
        old = [k for k in kinds if _norm(k) in BEFORE]
        new = [k for k in kinds if _norm(k) in AFTER]
        if len(kinds) == 2 and (len(old) == 1 or len(new) == 1) and old != new:
            b = old[0] if len(old) == 1 else next(k for k in kinds if k != new[0])
            a = next(k for k in kinds if k != b)
        else:
            shown = "\n  ".join(kinds[:12])
            pick = kinds[0].split(" ", 1)[0] if got.kind == "promptfoo" else kinds[0][:40]
            raise ResultsError(f"{p}: which version came first? This file holds:\n  {shown}\n"
                               f"Say which one is the current version: --before \"{pick}\""
                               + (" --after …" if len(kinds) > 2 else ""))
    if a == b:
        raise ResultsError(f"{p}: --before and --after name the same version ({a})")
    lone = [r.where for r in got.rows if r.variant is None]
    if lone:
        raise ResultsError(f"{p}: {len(lone)} row(s) do not say which version they belong to ({', '.join(lone[:4])})")
    base = _run([r for r in got.rows if r.variant == b], b, got.kind, p.name, got.notes, got.by_order)
    cand = _run([r for r in got.rows if r.variant == a], a, got.kind, p.name, [], got.by_order)
    return base, cand


def pair_up(base: RunSet, cand: RunSet) -> list[str]:
    """Make sure two imported runs are about the same cases. Ids that never match (a fresh id per run) fall back to
    the input text. Returns notes; `evaluate` explains itself when too few cases still match."""
    if not (base.meta.get("imported_from") and cand.meta.get("imported_from")):
        return []
    if any("matched by their order" in n for r in (base, cand) for n in r.meta.get("notes") or []) and \
            len(base.traces) != len(cand.traces):
        raise ResultsError(f"{base.meta['source']} has {len(base.traces)} rows and {cand.meta['source']} has "
                           f"{len(cand.traces)}, and neither names its cases: add an `id` column to both")
    if len(set(base.case_ids) & set(cand.case_ids)) >= 2:
        return []

    def by_input(run: RunSet) -> dict[str, list[Any]] | None:
        out: dict[str, list[Any]] = {}
        for t in run.traces:
            if _blank(t.input) or t.input == t.case_id:
                return None
            out.setdefault(_case_name(t.input), []).append(t)
        return out

    b, c = by_input(base), by_input(cand)
    if not b or not c or len(set(b) & set(c)) < 2:
        return []
    for groups in (b, c):
        for name, traces in groups.items():
            for k, t in enumerate(traces):
                t.case_id, t.repeat = name, k
    return ["the ids differ between the two files, so cases are matched by their input text"]
