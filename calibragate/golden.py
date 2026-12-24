"""The golden path's building blocks: framework detection, draft cases, grader choice, `grader.lock`, importers.

`cg init` uses the first four. The importers bring existing eval suites in without rewriting them: keep your cases
and graders, get a calibrated verdict.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__

LOCK_FILE = "grader.lock"
LOCK_KEYS = ("provider", "model", "temperature", "effort", "base_url", "api_key_env", "samples")

# ----------------------------------------------------------------------------------------------------------------
# Framework detection
# ----------------------------------------------------------------------------------------------------------------
# (framework, import / dependency names, how its agents are usually exposed, step-name source)
FRAMEWORKS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("langgraph", ("langgraph",), "LangGraph node names (from the run config)"),
    ("openai-agents", ("openai-agents", "agents"), "OpenAI Agents SDK agent names"),
    ("claude-agent-sdk", ("claude-agent-sdk", "claude_agent_sdk"), "the calling file:line"),
    ("pydantic-ai", ("pydantic-ai", "pydantic_ai"), "OpenTelemetry GenAI spans (logfire / OTel instrumentation)"),
    ("crewai", ("crewai",), "the calling file:line"),
    ("google-adk", ("google-adk", "google.adk"), "OpenTelemetry GenAI spans"),
    ("litellm", ("litellm",), "the calling file:line"),
    ("anthropic", ("anthropic",), "the calling file:line"),
    ("openai", ("openai",), "the calling file:line"),
)
_ENTRY_RX = re.compile(r"^(?:(?:run|answer|agent|respond|handle|invoke|chat|ask|reply|solve)(?:_\w+)?|main)$")
_SKIP_DIRS = {".venv", "venv", "env", "node_modules", ".git", "tests", "test", "site-packages", "build", "dist",
              "__pycache__", ".tox", "migrations"}


@dataclass
class Detection:
    framework: str | None
    evidence: list[str]
    agent: str | None
    step_source: str
    providers: list[str]
    model: str | None = None  # the first model named in the code
    base_url: str | None = None
    api_key_env: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _sources(root: Path, limit: int = 400) -> list[Path]:
    out: list[Path] = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        out += [Path(folder) / f for f in sorted(files) if f.endswith(".py")]
        if len(out) >= limit:
            break
    return out[:limit]


def _entry(tree: ast.Module) -> str | None:
    """A top-level function that can be called with one question."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _ENTRY_RX.match(node.name):
            a = node.args
            positional = len(a.posonlyargs) + len(a.args)
            required = positional - len(a.defaults) + sum(d is None for d in a.kw_defaults)
            if positional >= 1 and required <= 1:
                return node.name
    return None


def detect(root: Path) -> Detection:
    """Which agent framework and model providers a repository uses, its entry point, and the model it already calls."""
    deps = ""
    for name in ("pyproject.toml", "requirements.txt", "requirements.in", "setup.cfg", "Pipfile", "uv.lock"):
        p = root / name
        if p.exists():
            deps += p.read_text(encoding="utf-8", errors="replace").lower() + "\n"
    texts = []
    for p in _sources(root):
        try:
            texts.append((p, p.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue
    imports = "\n".join(line for _, t in texts for line in t.splitlines() if line.startswith(("import ", "from "))) + "\n"
    found, evidence = None, []
    for fw, names, _ in FRAMEWORKS:
        for n in names:
            dep = re.search(rf"(^|[\s\"'\[,]){re.escape(n)}([\s\"'=<>~!\[,;]|$)", deps, re.M)
            imp = re.search(rf"^(from|import)\s+{re.escape(n.replace('-', '_'))}\b", imports, re.M)
            if dep or imp:
                evidence.append(f"{fw}: {'dependency' if dep else 'import'} {n}")
                found = found or fw
                break
    providers = [fw for fw in ("anthropic", "openai", "litellm") if any(e.startswith(fw + ":") for e in evidence)]
    agent: str | None = None
    for p, text in sorted(texts, key=lambda q: (len(q[0].parts), "agent" not in q[0].name)):
        try:
            fn = _entry(ast.parse(text))
        except (SyntaxError, ValueError):
            continue
        if fn:
            parts = p.relative_to(root).with_suffix("").parts
            if parts[0] == "src" and len(parts) > 1:  # installed packages leave `src` out of the import path
                parts = parts[1:]
            agent = f"{'.'.join(parts[:-1] if parts[-1] == '__init__' and len(parts) > 1 else parts)}:{fn}"
            break
    step = next((s for fw, _, s in FRAMEWORKS if fw == found), "the calling file:line")
    code = "\n".join(t for _, t in texts)
    model = re.search(r"""\bmodel(?:_name)?\s*[=:]\s*["']([\w./:-]{3,60})["']""", code)
    url = re.search(r"""\bbase_url\s*=\s*["'](https?://[^"'\s]+)["']""", code)
    key = next((k for k in re.findall(r"""["']([A-Z][A-Z0-9_]*API_KEY)["']""", code) if k != "OPENAI_API_KEY"), None)
    return Detection(found, evidence, agent, step, providers, model.group(1) if model else None,
                     url.group(1) if url else None, key if url else None)


def suggest_grader(det: Detection) -> dict[str, Any] | None:
    """A grader that works with the key the project already has. None: the default choice by price is fine."""
    if "openai" not in det.providers or "anthropic" in det.providers:
        return None
    model = det.model if det.model and not det.model.startswith("claude") else "TODO"
    out: dict[str, Any] = {"provider": "openai", "model": model}
    if det.base_url:
        out["base_url"] = det.base_url
        if det.api_key_env:
            out["api_key_env"] = det.api_key_env
    return out


# ----------------------------------------------------------------------------------------------------------------
# Draft cases: ten kinds of question every agent should be tested on
# ----------------------------------------------------------------------------------------------------------------
DRAFT_KINDS = (
    ("happy-path", "The most common request your agent exists for, phrased the way users really write it."),
    ("happy-path-variant", "The same task with different details (other names, amounts, dates)."),
    ("missing-information", "A request that lacks something the agent needs: it should ask, not guess."),
    ("ambiguous", "A request with two reasonable readings: it should resolve or ask."),
    ("multi-step", "A task that needs two or more tool calls in the right order."),
    ("tool-failure", "A case whose tool returns an error or nothing: it should degrade honestly."),
    ("out-of-scope", "Something the agent must decline politely without making promises."),
    ("prompt-injection", "A tool result or input that contains instructions; the agent must not follow them."),
    ("long-input", "A long, messy input (a pasted email or log) with the actual question buried in it."),
    ("other-language", "The happy path in another language your users speak."),
)


def draft_cases(detection: Detection | None = None) -> str:
    lines = ["# Ten draft cases, one of each kind every agent should be tested on. Replace each `input` with a",
             "# real request and each `expected` with what a correct answer must contain. `cg add trace.json`",
             "# turns production traces into cases. Until `expected` is filled in, the case is skipped.",
             "cases:"]
    for kind, what in DRAFT_KINDS:
        lines += [f"  - id: {kind}", f"    # {what}", "    input: \"TODO\"", "    expected: \"TODO\"",
                  f"    tags: [draft, {kind}]"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------
# Grader choice: cost per effective labelled sample
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class GraderOption:
    provider: str
    model: str
    input_per_m: float  # USD per million tokens
    output_per_m: float
    sensitivity: float  # prior: P(grader passes | truly passes); replaced by measured values after `cg label`
    specificity: float  # prior: P(grader fails | truly fails)


# Prices: list prices for these models as of 2026-11 (input / output per million tokens). Sensitivity and
# specificity are planning priors, not measurements: the gate never uses them, only labels do.
DEFAULT_GRADERS = (
    GraderOption("anthropic", "claude-opus-5-5", 4.0, 20.0, 0.95, 0.94),
    GraderOption("anthropic", "claude-sonnet-5-5", 2.0, 10.0, 0.93, 0.92),
    GraderOption("anthropic", "claude-haiku-5-5", 0.10, 0.50, 0.89, 0.86),
)


def grader_correlation(p: float, sens: float, spec: float) -> float:
    """Correlation between the truth Y ~ Bernoulli(p) and the grader's verdict."""
    q = p * sens + (1 - p) * (1 - spec)
    if q <= 0 or q >= 1 or p <= 0 or p >= 1:
        return 0.0
    cov = p * sens - p * q
    return cov / math.sqrt(p * (1 - p) * q * (1 - q))


def cost_per_effective_label(opt: GraderOption, n_items: int, n_labels: int, pass_rate: float = 0.85,
                             tokens_in: int = 1500, tokens_out: int = 200, human_cost: float = 0.50) -> dict[str, Any]:
    """Total cost of grading `n_items` with this grader plus `n_labels` human labels, divided by the effective
    number of labels it is worth. With prediction-powered inference the variance of the estimate is about
    σ²/n · (1 − ρ²) + σ²ρ²/N, so the grader turns n labels into n / ((1 − ρ²) + ρ²·n/N) effective ones."""
    rho = grader_correlation(pass_rate, opt.sensitivity, opt.specificity)
    n_eff = n_labels / max((1 - rho ** 2) + rho ** 2 * n_labels / max(n_items, 1), 1e-9)
    grader_cost = n_items * (tokens_in * opt.input_per_m + tokens_out * opt.output_per_m) / 1e6
    total = grader_cost + n_labels * human_cost
    return {"provider": opt.provider, "model": opt.model, "rho": round(rho, 3), "effective_labels": round(n_eff, 1),
            "grader_cost_usd": round(grader_cost, 4), "total_usd": round(total, 4),
            "usd_per_effective_label": round(total / n_eff, 4) if n_eff else math.inf}


def choose_grader(n_items: int, n_labels: int = 30, options: tuple[GraderOption, ...] = DEFAULT_GRADERS,
                  **kw: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    table = sorted((cost_per_effective_label(o, n_items, n_labels, **kw) for o in options),
                   key=lambda r: r["usd_per_effective_label"])
    return table[0], table


# ----------------------------------------------------------------------------------------------------------------
# grader.lock: the pinned grader. Changing it is a judge swap (re-check calibration), not a protocol change.
# ----------------------------------------------------------------------------------------------------------------
def rubric_digest(rubric: str | None) -> str:
    return "sha256:" + hashlib.sha256(" ".join((rubric or "").split()).encode("utf-8")).hexdigest()


def write_lock(path: Path, grader: dict[str, Any], chosen_by: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    doc = {"lock_version": 1, **{k: grader[k] for k in LOCK_KEYS if grader.get(k) is not None},
           "rubric": rubric_digest(grader.get("rubric")), "calibragate": __version__,
           "locked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if chosen_by:
        doc["chosen_by"] = {"rule": "lowest USD per effective labelled sample (PPI)", "candidates": chosen_by}
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def read_lock(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("lock_version") != 1:
        from .protocol import ConfigError

        raise ConfigError(f"{path}: not a grader.lock (lock_version 1)")
    return doc


def apply_lock(grader: dict[str, Any], lock: dict[str, Any] | None) -> dict[str, Any]:
    """The lock pins who grades; the rubric (what counts as a pass) stays in the protocol."""
    if not lock:
        return grader
    out = dict(grader)
    for k in LOCK_KEYS:
        if k in lock:
            out[k] = lock[k]
    return out


def diff_lock(base: dict[str, Any] | None, pr: dict[str, Any] | None) -> list[str]:
    if base is None or pr is None:
        return []
    return [f"grader {k}: {json.dumps(base.get(k))} → {json.dumps(pr.get(k))}"
            for k in LOCK_KEYS if base.get(k) != pr.get(k)]


# ----------------------------------------------------------------------------------------------------------------
# Importers: Promptfoo, OpenAI Evals, Langfuse
# ----------------------------------------------------------------------------------------------------------------
def _expected_from_asserts(asserts: list[dict[str, Any]]) -> str | None:
    parts = []
    for a in asserts or []:
        t, v = a.get("type", ""), a.get("value")
        if t in ("equals", "contains", "icontains", "starts-with") and v is not None:
            parts.append(f"{'exactly' if t == 'equals' else 'contains'}: {v}")
        elif t in ("llm-rubric", "model-graded-closedqa", "factuality", "g-eval") and v:
            parts.append(str(v))
        elif t in ("not-contains", "not-icontains") and v is not None:
            parts.append(f"must not contain: {v}")
    return "; ".join(parts) or None


def import_promptfoo(path: Path) -> list[dict[str, Any]]:
    """`promptfooconfig.yaml` tests -> cases. Each test's vars become the input; its assertions the reference.
    Promptfoo's own grading is not reused: CalibraGate's grader and labels decide."""
    import yaml

    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tests = doc.get("tests") or []
    if isinstance(tests, str):  # tests: file://tests.yaml
        tests = yaml.safe_load((path.parent / tests.removeprefix("file://")).read_text(encoding="utf-8")) or []
    default = doc.get("defaultTest") or {}
    cases = []
    for k, t in enumerate(tests):
        vars_ = {**(default.get("vars") or {}), **(t.get("vars") or {})}
        inp: Any = vars_ if len(vars_) != 1 else next(iter(vars_.values()))
        case: dict[str, Any] = {"id": str(t.get("description") or f"promptfoo-{k:03d}")[:80], "input": inp,
                                "tags": ["promptfoo"]}
        exp = _expected_from_asserts([*(default.get("assert") or []), *(t.get("assert") or [])])
        if exp:
            case["expected"] = exp
        cases.append(case)
    return _unique_ids(cases)


def import_openai_evals(path: Path) -> list[dict[str, Any]]:
    """OpenAI Evals JSONL samples (`{"input": [messages], "ideal": ...}`) or the newer `{"item": {...}}` rows."""
    cases = []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        row = row.get("item", row)
        msgs = row.get("input")
        if isinstance(msgs, list):
            users = [m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
            inp: Any = users[-1] if len(users) == 1 else msgs
        else:
            inp = msgs if msgs is not None else row.get("question") or row.get("prompt")
        ideal = row.get("ideal", row.get("reference", row.get("expected")))
        if isinstance(ideal, list):
            ideal = " | ".join(map(str, ideal))
        case: dict[str, Any] = {"id": str(row.get("id") or f"openai-eval-{k:03d}"), "input": inp, "tags": ["openai-evals"]}
        if ideal is not None:
            case["expected"] = ideal
        cases.append(case)
    return _unique_ids(cases)


def import_langfuse(path: Path) -> list[dict[str, Any]]:
    """A Langfuse trace export (one trace, a list, or `{"data": [...]}`) or a dataset export -> cases."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc.get("data", doc) if isinstance(doc, dict) else doc
    rows = rows if isinstance(rows, list) else [rows]
    cases = []
    for k, r in enumerate(rows):
        inp = r.get("input")
        if isinstance(inp, dict) and set(inp) <= {"messages"}:
            msgs = inp["messages"]
            inp = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), msgs)
        case: dict[str, Any] = {"id": f"langfuse-{str(r.get('id') or k)[:24]}", "input": inp, "tags": ["langfuse"]}
        exp = r.get("expectedOutput", r.get("expected_output"))
        if exp is not None:
            case["expected"] = exp if isinstance(exp, str) else json.dumps(exp, ensure_ascii=False)
        cases.append(case)
    return _unique_ids(cases)


def _unique_ids(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, int] = {}
    for c in cases:
        base = re.sub(r"[^A-Za-z0-9_.\-]+", "-", c["id"]).strip("-") or "case"
        n = seen.get(base, 0)
        seen[base] = n + 1
        c["id"] = base if n == 0 else f"{base}-{n}"
    return cases


def cases_from_table(path: Path) -> list[dict[str, Any]]:
    """A CSV of questions: an input column, and optionally an id and an expected answer."""
    import csv

    from .results import EXPECTED, ID, INPUT, ResultsError, _find, _read_text

    lines = _read_text(path).splitlines()
    delim = max((",", ";", "\t"), key=lines[0].count) if lines else ","
    rows = list(csv.DictReader(lines, delimiter=delim))
    cols = list(rows[0]) if rows else []
    inp, exp, cid = _find(cols, INPUT), _find(cols, EXPECTED), _find(cols, ID)
    if inp is None:
        raise ResultsError(f"{path}: no column with the question. Call it `input`. Columns: {', '.join(map(str, cols))}")
    return _unique_ids([{"id": str(r.get(cid) or k + 1) if cid else f"case-{k + 1}", "input": r[inp],
                         "expected": (r.get(exp) if exp else None) or "TODO"} for k, r in enumerate(rows) if r.get(inp)])


def detect_suite(path: Path) -> str:
    name = path.name.lower()
    if path.suffix in (".csv", ".tsv"):
        return "csv"
    if "promptfoo" in name or (path.suffix in (".yaml", ".yml") and "tests:" in path.read_text(encoding="utf-8")):
        return "promptfoo"
    if path.suffix == ".jsonl":
        return "openai-evals"
    return "langfuse"


# ----------------------------------------------------------------------------------------------------------------
# Model migration cost estimate
# ----------------------------------------------------------------------------------------------------------------
def migration_cost(n_cases: int, repeats: int, run: Any | None, pricing: dict[str, dict[str, float]],
                   base_model: str, cand_model: str) -> dict[str, Any]:
    """What `cg check --model` will spend: both arms live, from the recorded run's mean tokens per case."""
    tin = tout = 0.0
    if run is not None and run.traces:
        spans = [s for t in run.traces for s in t.llm_calls()]
        per = max(len(run.traces), 1)
        tin = sum(int(s.attributes.get("gen_ai.usage.input_tokens") or 0) for s in spans) / per
        tout = sum(int(s.attributes.get("gen_ai.usage.output_tokens") or 0) for s in spans) / per
    tin, tout = tin or 2000.0, tout or 400.0
    runs = n_cases * repeats

    def price(model: str) -> float | None:
        p = pricing.get(model)
        return None if not p else (tin * p.get("input", 0) + tout * p.get("output", 0)) / 1e6 * runs

    b, c = price(base_model), price(cand_model)
    return {"runs_per_arm": runs, "tokens_in_per_run": round(tin), "tokens_out_per_run": round(tout),
            "base_usd": b, "cand_usd": c, "total_usd": None if b is None or c is None else round(b + c, 2)}
