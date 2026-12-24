"""The grading protocol: one file the pull request cannot change, plus plumbing.

``evals/gate.toml`` holds the grading rules (preset, tolerance, error rate, estimand, grader rubric). In CI it is
read from the **merge base**, together with the cases, the label records and the contract; the PR's own copies
are only diffed against it. Any change to a rule, a removed or edited case, or an edited label is a
``PROTOCOL_CHANGE``: the verdict is computed under main's rules and a code owner must approve the change.

The older ``calibragate.yaml`` keeps working (legacy layout, population estimand) so existing setups do not
change behaviour silently.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

GATE_FILE = "evals/gate.toml"
LEGACY_FILE = "calibragate.yaml"

PRESETS: dict[str, dict[str, Any]] = {
    # tolerance in points of true pass rate, alpha one-sided. grace_days: how long an unlabelled grader may give
    # non-blocking ADVISORY verdicts after the gate was set up (None: forever, 0: never).
    "annoying": {"tolerance": 10.0, "alpha": 0.05, "inconclusive": "warn", "zero_labels": "advisory",
                 "grace_days": None},
    "costly": {"tolerance": 5.0, "alpha": 0.025, "inconclusive": "block", "zero_labels": "advisory",
               "grace_days": 14},
    "dangerous": {"tolerance": 3.0, "alpha": 0.025, "inconclusive": "block", "zero_labels": "block", "grace_days": 0},
    "regulated": {"tolerance": 3.0, "alpha": 0.025, "inconclusive": "block", "zero_labels": "block", "grace_days": 0,
                  "require_codeowners": True, "require_signed": True, "release_estimand": "population"},
}
# Largest error rate (each direction) assumed for an unlabelled grader when deciding whether a drop is so large that
# it must be real: an uncalibrated REGRESSION blocks only if it survives this much grader error on both versions.
SENSITIVITY_EPS = 0.15

GATE_KEYS = {
    "profile": str, "estimand": str, "tolerance": (int, float), "alpha": (int, float), "inconclusive": str,
    "zero_labels": str, "floor": (int, float), "method": str, "lambda": str, "min_labels": int,
    "fail_on": list, "cases": str, "contract": str, "labels": str, "judgments": str, "calibration": str,
    "title": str, "grader": dict, "judge_health": dict, "pricing": dict, "probes": (bool, dict),
    "receipt_sims": int, "agent": str, "repeats": int, "secondary": list, "budget": dict, "store": str,
    "grace_days": int, "sensitivity_eps": (int, float), "interval": str, "sequential": str, "max_looks": int,
    "holdout": dict,
}
CHOICES = {
    "profile": tuple(PRESETS), "estimand": ("suite", "population"), "inconclusive": ("block", "warn", "neutral"),
    "zero_labels": ("advisory", "block"), "method": ("auto", "ppi", "labels_only", "rg", "raw"),
    "lambda": ("per_arm", "joint"), "interval": ("t", "betting"), "sequential": ("asym", "obf", "pocock", "cs"),
}
GRADER_KEYS = {"type", "provider", "model", "base_url", "api_key_env", "temperature", "effort", "samples",
               "rubric", "function", "max_flip_rate", "probe_sample", "probes", "exact", "graded_by"}
FAIL_ON = {"regression", "contract", "judge", "inconclusive"}


class ConfigError(ValueError):
    """A configuration problem; the CLI maps it to exit code 78 (EX_CONFIG)."""


def _unknown(key: str, known: set[str] | dict[str, Any], where: str) -> ConfigError:
    near = difflib.get_close_matches(key, list(known), n=1)
    hint = f" (did you mean '{near[0]}'?)" if near else ""
    return ConfigError(f"{where}: unknown setting '{key}'{hint}")


@dataclass
class Protocol:
    """Resolved grading rules. Fractions, not points, from here on."""

    profile: str = "costly"
    estimand: str = "suite"
    margin: float = 0.05
    alpha: float = 0.025
    inconclusive: str = "block"
    zero_labels: str = "advisory"
    floor: float | None = None
    method: str = "auto"
    lambda_mode: str = "per_arm"
    min_labels: int = 8
    fail_on: list[str] = field(default_factory=lambda: ["regression", "contract", "judge", "inconclusive"])
    min_kappa: float = 0.6
    min_youden: float = 0.4
    probes: str = "on_change"  # on_change | always | off
    receipt_sims: int = 4000
    grace_days: int | None = None
    sensitivity_eps: float = SENSITIVITY_EPS
    require_codeowners: bool = False
    require_signed: bool = False
    release_estimand: str | None = None
    secondary: list[dict[str, Any]] = field(default_factory=list)
    interval: str = "t"  # t | betting
    sequential: str = "asym"  # decide-until spending: asym | obf | pocock | cs
    max_looks: int = 5
    title: str = ""
    layout: str = "gate"  # gate | legacy
    source: str = ""
    digest: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class Plumbing:
    """File locations and environment: safe for normal code owners to change."""

    root: Path = field(default_factory=Path.cwd)
    cases: str | None = None
    contract: str | None = None
    labels: str | None = None
    judgments: str | None = None
    calibration: str | None = None
    agent: str | None = None
    repeats: int = 3
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    store: str = "evals/runs"


def _load_raw(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix == ".toml":
            return tomllib.loads(text)
        return yaml.safe_load(text) or {}
    except (tomllib.TOMLDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def validate_gate(data: dict[str, Any], where: str) -> None:
    for key, value in data.items():
        if key not in GATE_KEYS:
            raise _unknown(key, GATE_KEYS, where)
        want: Any = GATE_KEYS[key]
        if isinstance(value, bool) and want in ((int, float), int):
            raise ConfigError(f"{where}: '{key}' should be a number, got {value!r}")
        if not isinstance(value, want):
            names = " or ".join(t.__name__ for t in (want if isinstance(want, tuple) else (want,)))
            raise ConfigError(f"{where}: '{key}' should be {names}, got {value!r}")
        if key in CHOICES and value not in CHOICES[key]:
            raise ConfigError(f"{where}: '{key}' must be one of {', '.join(CHOICES[key])}, got {value!r}")
    if "fail_on" in data:
        bad = set(data["fail_on"]) - FAIL_ON
        if bad:
            raise ConfigError(f"{where}: fail_on has unknown entries {sorted(bad)}; use {sorted(FAIL_ON)}")
    tol = data.get("tolerance")
    if tol is not None and not 0 < tol < 100:
        raise ConfigError(f"{where}: tolerance is in points of pass rate (e.g. 5), got {tol}")
    alpha = data.get("alpha")
    if alpha is not None and not 0 < alpha < 0.5:
        raise ConfigError(f"{where}: alpha is a one-sided error rate such as 0.025, got {alpha}")
    eps = data.get("sensitivity_eps")
    if eps is not None and not 0 <= eps < 0.5:
        raise ConfigError(f"{where}: sensitivity_eps is a grader error rate below 0.5, got {eps}")
    if data.get("grace_days") is not None and data["grace_days"] < 0:
        raise ConfigError(f"{where}: grace_days must be 0 or more")
    for key in (data.get("grader") or {}):
        if key not in GRADER_KEYS:
            raise _unknown(key, GRADER_KEYS, f"{where} [grader]")


def gate_digest(data: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def protocol_from_gate(data: dict[str, Any], where: str = GATE_FILE) -> Protocol:
    validate_gate(data, where)
    preset = PRESETS[data.get("profile", "costly")]
    health = data.get("judge_health") or {}
    probes = data.get("probes", "on_change")
    probes_mode = ("always" if probes else "off") if isinstance(probes, bool) else "on_change"
    fail_on = list(data.get("fail_on") or ["regression", "contract", "judge", "inconclusive"])
    inconclusive = data.get("inconclusive", preset["inconclusive"])
    if inconclusive != "block" and "inconclusive" in fail_on and "fail_on" not in data:
        fail_on.remove("inconclusive")
    floor = data.get("floor")
    return Protocol(
        profile=data.get("profile", "costly"), estimand=data.get("estimand", "suite"),
        margin=float(data.get("tolerance", preset["tolerance"])) / 100, alpha=float(data.get("alpha", preset["alpha"])),
        inconclusive=inconclusive, zero_labels=data.get("zero_labels", preset["zero_labels"]),
        floor=float(floor) / 100 if floor is not None and floor > 1 else floor, method=data.get("method", "auto"),
        lambda_mode=data.get("lambda", "per_arm"), min_labels=int(data.get("min_labels", 8)), fail_on=fail_on,
        min_kappa=float(health.get("min_kappa", 0.6)), min_youden=float(health.get("min_youden", 0.4)),
        probes=probes_mode, receipt_sims=int(data.get("receipt_sims", 4000)), title=data.get("title", ""),
        secondary=[dict(x) for x in (data.get("secondary") or [])], interval=str(data.get("interval", "t")),
        sequential=str(data.get("sequential", "asym")), max_looks=int(data.get("max_looks", 5)),
        grace_days=data.get("grace_days", preset.get("grace_days")),
        sensitivity_eps=float(data.get("sensitivity_eps", SENSITIVITY_EPS)),
        require_codeowners=bool(preset.get("require_codeowners", False)),
        require_signed=bool(preset.get("require_signed", False)), release_estimand=preset.get("release_estimand"),
        layout="gate", digest=gate_digest(data))


LEGACY_GATE = {"margin", "alpha", "floor", "method", "min_labels", "fail_on", "min_kappa", "min_youden", "probes",
               "judge_health", "estimand", "profile", "inconclusive", "zero_labels", "lambda"}
LEGACY_TOP = {"judge", "gate", "contract", "calibration", "labels", "judgments", "pricing", "title", "cases", "agent"}


def protocol_from_legacy(data: dict[str, Any], where: str) -> Protocol:
    """calibragate.yaml (0.2 layout). Keeps 0.2 semantics where it did not cause harm: two-sided alpha and the
    population estimand; INCONCLUSIVE now blocks unless the file says otherwise via fail_on."""
    for key in data:
        if key not in LEGACY_TOP:
            raise _unknown(key, LEGACY_TOP, where)
    gate = dict(data.get("gate") or {})
    for key in gate:
        if key not in LEGACY_GATE:
            raise _unknown(key, LEGACY_GATE, f"{where} gate")
    health = gate.pop("judge_health", {}) or {}
    for key in ("margin", "alpha", "floor", "min_kappa", "min_youden"):
        v = gate.get(key, health.get(key))
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise ConfigError(f"{where}: gate.{key} should be a number, got {v!r}")
    if "min_labels" in gate and (isinstance(gate["min_labels"], bool) or not isinstance(gate["min_labels"], int)):
        raise ConfigError(f"{where}: gate.min_labels should be int, got {gate['min_labels']!r}")
    if "method" in gate and gate["method"] not in CHOICES["method"]:
        raise ConfigError(f"{where}: gate.method must be one of {', '.join(CHOICES['method'])}")
    fail_on = list(gate.get("fail_on") or ["regression", "contract", "judge", "inconclusive"])
    bad = set(fail_on) - FAIL_ON
    if bad:
        raise ConfigError(f"{where}: gate.fail_on has unknown entries {sorted(bad)}")
    probes = gate.get("probes", True)
    return Protocol(
        profile=gate.get("profile", "legacy"), estimand=gate.get("estimand", "population"),
        margin=float(gate.get("margin", 0.03)), alpha=float(gate.get("alpha", 0.05)) / 2,
        inconclusive="block" if "inconclusive" in fail_on else gate.get("inconclusive", "warn"),
        zero_labels=gate.get("zero_labels", "advisory"), floor=gate.get("floor"),
        method=gate.get("method", "auto"), lambda_mode=gate.get("lambda", "per_arm"),
        min_labels=int(gate.get("min_labels", 8)), fail_on=fail_on,
        min_kappa=float(health.get("min_kappa", gate.get("min_kappa", 0.6))),
        min_youden=float(health.get("min_youden", gate.get("min_youden", 0.4))),
        probes="on_change" if probes else "off", title=data.get("title", ""), layout="legacy",
        digest=gate_digest({k: v for k, v in data.items() if k not in ("pricing",)}))


def find_config(explicit: str | None = None, root: Path | None = None) -> Path | None:
    root = root or Path.cwd()
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {explicit}")
        return p
    for candidate in (root / GATE_FILE, root / LEGACY_FILE):
        if candidate.exists():
            return candidate
    return None


def load_raw_config(path: Path | None) -> dict[str, Any]:
    return _load_raw(path) if path else {}


def build(path: Path | None, data: dict[str, Any] | None = None) -> tuple[Protocol, Plumbing, dict[str, Any]]:
    """Protocol, plumbing and the grader dict from a config file (or already-parsed data)."""
    data = load_raw_config(path) if data is None else data
    where = str(path) if path else "defaults"
    is_gate = path is None or path.suffix == ".toml"
    if is_gate:
        proto = protocol_from_gate(data, where)
        grader = dict(data.get("grader") or {})
        if path is not None:  # evals/grader.lock pins who grades (a judge swap when it changes, not a rule change)
            from .golden import LOCK_FILE, apply_lock, read_lock

            grader = apply_lock(grader, read_lock(path.resolve().parent / LOCK_FILE))
        root = path.resolve().parent.parent if path and path.parent.name == "evals" else \
            (path.resolve().parent if path else Path.cwd())
    else:
        proto = protocol_from_legacy(data, where)
        grader = dict(data.get("judge") or {})
        root = path.resolve().parent if path else Path.cwd()
    proto.source = where
    base = path.resolve().parent if path else Path.cwd() / "evals"
    plumb = Plumbing(root=root, pricing=dict(data.get("pricing") or {}), agent=data.get("agent"),
                     repeats=int(data.get("repeats", 3)))
    defaults = {"cases": "cases.yaml", "contract": "contract.yaml", "labels": "labels.jsonl",
                "judgments": "judgments.jsonl", "calibration": "calibration.json"} if is_gate else \
        {"contract": None, "labels": "labels.jsonl", "judgments": "evals/judgments.jsonl",
         "calibration": "evals/calibration.json", "cases": None}
    for key, default in defaults.items():
        value = data.get(key, default)
        if value and not Path(value).is_absolute():
            # gate.toml lives in evals/: its paths are relative to evals/ unless they start with evals/
            value = str((root / value) if is_gate and str(value).replace("\\", "/").startswith("evals/")
                        else base / value)
        if not is_gate and key in ("judgments", "calibration") and key not in data and value:
            old_place = base / ".calibragate" / Path(str(value)).name
            if old_place.exists() and not Path(value).exists():  # 0.2/0.3 default, git-ignored: keep reading it
                print(f"calibragate: reading {old_place} (git-ignored, so CI never sees it); move it to {value}",
                      file=sys.stderr)
                value = str(old_place)
        setattr(plumb, key, value)
    if plumb.contract is None and is_gate is False:  # legacy: auto-detect a mined contract next to the config
        for guess in (base / "contract.yaml", base / "evals" / "contract.yaml"):
            if guess.exists():
                plumb.contract = str(guess)
                break
    return proto, plumb, grader


# ------------------------------------------------------------------------------------------------------------
# base-anchored protocol: read the rules from the merge base, diff the PR's copy
# ------------------------------------------------------------------------------------------------------------
def git(*args: str, cwd: Path | None = None) -> str | None:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", cwd=cwd, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def merge_base(ref: str, cwd: Path | None = None) -> str | None:
    out = git("merge-base", "HEAD", ref, cwd=cwd)
    return out.strip() if out else None


def show(ref: str, path: str, cwd: Path | None = None) -> str | None:
    return git("show", f"{ref}:{path}", cwd=cwd)


def repo_relative(path: str | Path, cwd: Path | None = None) -> str | None:
    top = git("rev-parse", "--show-toplevel", cwd=cwd)
    if not top:
        return None
    try:
        return Path(path).resolve().relative_to(Path(top.strip()).resolve()).as_posix()
    except ValueError:
        return None


@dataclass
class ProtocolDiff:
    ref: str
    commit: str
    changed: bool = False
    reasons: list[str] = field(default_factory=list)
    base_files: dict[str, str] = field(default_factory=dict)  # kind -> temp path with the base version
    # what kind of change each reason is: grading_rule | cases | labels | contract | judgments | judge_swap
    classes: dict[str, list[str]] = field(default_factory=dict)
    judge_swap: list[str] = field(default_factory=list)  # the grader model changed: calibration must transfer

    def add(self, cls: str, reasons: list[str]) -> None:
        if reasons:
            self.classes.setdefault(cls, []).extend(reasons)
            if cls == "judge_swap":
                self.judge_swap += reasons
            else:
                self.reasons += reasons

    def as_dict(self) -> dict[str, Any]:
        return {"ref": self.ref, "commit": self.commit, "changed": self.changed, "reasons": self.reasons,
                "classes": self.classes, "judge_swap": self.judge_swap}


def _cases_from_text(text: str, name: str) -> list[dict[str, Any]]:
    if name.endswith((".yaml", ".yml")):
        data = yaml.safe_load(text) or []
        return list(data.get("cases", data) if isinstance(data, dict) else data)
    if name.endswith(".json"):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def diff_cases(base: list[dict[str, Any]], pr: list[dict[str, Any]]) -> list[str]:
    reasons = []
    b = {str(c.get("id")): c for c in base}
    p = {str(c.get("id")): c for c in pr}
    removed = sorted(set(b) - set(p))
    if removed:
        reasons.append(f"{len(removed)} case(s) removed: {', '.join(removed[:5])}{'…' if len(removed) > 5 else ''}")
    edited = [c for c in sorted(set(b) & set(p))
              if (b[c].get("input"), b[c].get("expected", b[c].get("expect")))
              != (p[c].get("input"), p[c].get("expected", p[c].get("expect")))]
    if edited:
        reasons.append(f"{len(edited)} case(s) edited: {', '.join(edited[:5])}{'…' if len(edited) > 5 else ''}")
    return reasons


def diff_labels(base_text: str, pr_text: str) -> list[str]:
    """Label records are append-only: the PR may add drawn labels, never change or delete existing ones."""
    b = [line for line in base_text.splitlines() if line.strip()]
    p = [line for line in pr_text.splitlines() if line.strip()]
    if p[: len(b)] != b:
        kept = sum(1 for x, y in zip(b, p, strict=False) if x == y)
        return [f"existing label records were edited or deleted ({len(b) - kept} of {len(b)})"]
    added = [json.loads(line) for line in p[len(b):]]
    undrawn = [d for d in added if not (d.get("run_id") and d.get("pi"))]
    if undrawn:
        return [f"{len(undrawn)} new label(s) were not drawn by the sampler (no inclusion probability)"]
    return []


PLUMBING_KEYS = {"pricing", "title", "agent", "store", "judgments", "calibration", "repeats"}


def diff_append_only(base_text: str, pr_text: str, what: str) -> list[str]:
    b = [line for line in base_text.splitlines() if line.strip()]
    p = [line for line in pr_text.splitlines() if line.strip()]
    if p[: len(b)] != b:
        kept = sum(1 for x, y in zip(b, p, strict=False) if x == y)
        return [f"existing {what} were edited or deleted ({len(b) - kept} of {len(b)})"]
    return []


def diff_gate(base: dict[str, Any], pr: dict[str, Any], prefix: str = "") -> list[str]:
    """Changed grading keys, one line each, descending into tables so a one-key edit reads as one key."""
    out = []
    for key in sorted(set(base) | set(pr)):
        if not prefix and key in PLUMBING_KEYS:
            continue
        a, b = base.get(key), pr.get(key)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            out += diff_gate(a, b, f"{prefix}{key}.")
        else:
            out.append(f"{prefix}{key}: {json.dumps(a, default=str)} → {json.dumps(b, default=str)}")
    return out


def _grader_code_changes(data: dict[str, Any], commit: str, cwd: Path) -> list[str]:
    """A Python grader lives in the repository, so the pull request could edit it: compare its file with the base's."""
    grader = data.get("grader") or data.get("judge") or {}
    top = git("rev-parse", "--show-toplevel", cwd=cwd)
    if grader.get("type") != "python" or not grader.get("function") or not top:
        return []
    mod = str(grader["function"]).split(":", 1)[0].replace(".", "/")
    for folder in dict.fromkeys((Path.cwd(), cwd.parent, Path(top.strip()))):
        for name in (f"{mod}.py", f"{mod}/__init__.py", f"src/{mod}.py"):
            rel = repo_relative(folder / name, cwd)
            old = show(commit, rel, cwd) if rel else None
            if old is None:
                continue
            path = folder / name
            new = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
            return [] if old.splitlines() == new.splitlines() else [
                f"the grader's code changed: {rel} (this run used the new version)"]
    return []


def anchor(config_path: Path, plumb: Plumbing, ref: str, workdir: Path) -> ProtocolDiff:
    """Fetch the merge-base versions of the protocol files into `workdir` and diff the PR's copies.
    Missing files on the base branch (first adoption) are not a change."""
    cwd = config_path.resolve().parent
    commit = merge_base(ref, cwd) or ref
    diff = ProtocolDiff(ref=ref, commit=commit)
    workdir.mkdir(parents=True, exist_ok=True)
    rel_cfg = repo_relative(config_path, cwd)
    if rel_cfg is None:
        diff.reasons.append("not a git checkout: protocol could not be anchored")
        return diff
    base_cfg_text = show(commit, rel_cfg, cwd)
    if base_cfg_text is None:
        diff.reasons.append(f"{rel_cfg} does not exist on {ref} yet (first adoption): the PR's rules are used")
        return diff
    tmp_cfg = workdir / Path(rel_cfg).name
    tmp_cfg.write_text(base_cfg_text, encoding="utf-8")
    diff.base_files["config"] = str(tmp_cfg)
    base_data = _load_raw(tmp_cfg)
    pr_data = _load_raw(config_path)
    gate_changes = diff_gate(base_data, pr_data)
    swap_keys = tuple(f"grader.{k}:" for k in ("provider", "model", "temperature", "effort", "base_url",
                                                 "api_key_env", "samples"))
    diff.add("judge_swap", [f"grader changed: {c}" for c in gate_changes if c.startswith(swap_keys)])
    diff.add("grading_rule", [f"grading rule changed: {c}" for c in gate_changes if not c.startswith(swap_keys)])
    from .golden import LOCK_FILE, diff_lock

    rel_lock = repo_relative(config_path.resolve().parent / LOCK_FILE, cwd)
    base_lock_text = show(commit, rel_lock, cwd) if rel_lock else None
    pr_lock = config_path.resolve().parent / LOCK_FILE
    if base_lock_text and pr_lock.exists():
        diff.add("judge_swap", diff_lock(json.loads(base_lock_text), json.loads(pr_lock.read_text(encoding="utf-8"))))
    for kind in ("cases", "labels", "contract", "judgments"):
        path = getattr(plumb, kind)
        if not path:
            continue
        rel = repo_relative(path, cwd)
        if rel is None:
            continue
        base_text = show(commit, rel, cwd)
        pr_text = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
        if base_text is None:
            continue
        tmp = workdir / f"base.{kind}{Path(rel).suffix}"
        tmp.write_text(base_text, encoding="utf-8")
        diff.base_files[kind] = str(tmp)
        if kind == "cases":
            diff.add("cases", diff_cases(_cases_from_text(base_text, rel), _cases_from_text(pr_text, rel))
                     if pr_text else ["the cases file was deleted"])
        elif kind == "labels":
            diff.add("labels", diff_labels(base_text, pr_text))
        elif kind == "judgments":
            diff.add("judgments", diff_append_only(base_text, pr_text, "cached grader verdicts"))
        elif kind == "contract" and yaml.safe_load(base_text) != yaml.safe_load(pr_text or "{}"):
            diff.add("contract", ["the behavioural contract changed"])
    diff.add("grading_rule", _grader_code_changes(base_data, commit, cwd))
    diff.changed = any(not r.startswith(("not a git", f"{rel_cfg} does not exist")) for r in diff.reasons)
    return diff
