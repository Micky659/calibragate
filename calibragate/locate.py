"""Find the two runs to compare when the command line does not name them.

The simple layout is one recording, `evals/run.jsonl`, committed on main and re-recorded on a branch: the working copy
is the change, and git holds the baseline. The 0.4 layout (`evals/runs/main.jsonl` and `pr.jsonl`) is found too.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .protocol import git, merge_base, repo_relative

RUN = "evals/run.jsonl"
SINGLE = (RUN, "evals/run.ref")
PAIR = ("evals/runs/main.jsonl", "evals/runs/pr.jsonl")


class NotFound(ValueError):
    """No pair of runs to compare (exit 66); the message is the next step. `ready`: main's baseline is there and only the
    change is missing."""

    def __init__(self, message: str, ready: bool = False):
        super().__init__(message)
        self.ready = ready


@dataclass
class Found:
    base: str
    cand: str
    note: str


def default_branches(root: Path) -> list[str]:
    """Refs that may be the main branch, most likely first."""
    refs = []
    if os.environ.get("GITHUB_BASE_REF"):
        refs.append(f"origin/{os.environ['GITHUB_BASE_REF']}")
    head = git("symbolic-ref", "--short", "refs/remotes/origin/HEAD", cwd=root)
    if head and head.strip():
        refs += [head.strip().removeprefix("origin/"), head.strip()]
    refs += ["main", "master", "origin/main", "origin/master"]
    return [r for r in dict.fromkeys(refs) if git("rev-parse", "--verify", "--quiet", f"{r}^{{commit}}", cwd=root)]


def on_default_branch(root: Path) -> bool:
    here = (git("rev-parse", "--abbrev-ref", "HEAD", cwd=root) or "").strip()
    return here in {r.removeprefix("origin/") for r in default_branches(root)[:1]}


def baseline_of(path: Path, root: Path) -> tuple[bytes, str] | None:
    """The main branch's version of `path` and where it came from. On the main branch itself, a recording that is
    already committed is compared with the one before it. None when there is no earlier version."""
    rel = repo_relative(path, root)
    if rel is None:
        return None
    now = path.read_bytes() if path.exists() else b""
    same = False
    for ref in default_branches(root):
        commit = merge_base(ref, root)
        text = _blob(commit, rel, root) if commit else None
        if text is None:
            continue
        if not _same(text, now):
            return text, f"{ref} ({(commit or '')[:7]})"
        same = True
    if same and on_default_branch(root):
        for commit in (git("log", "-n", "20", "--format=%H", "--", rel, cwd=root) or "").split():
            text = _blob(commit, rel, root)
            if text is not None and not _same(text, now):
                return text, f"the previous recording ({commit[:7]})"
    if same:
        raise NotFound(f"{rel} is the same as on main. Change your agent, run cg record, then cg check again", ready=True)
    return None


def _blob(commit: str, rel: str, root: Path) -> bytes | None:
    import subprocess

    try:
        r = subprocess.run(["git", "show", f"{commit}:{rel}"], capture_output=True, cwd=root, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _same(a: bytes, b: bytes) -> bool:
    return a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")


def _with_baseline(path: Path, root: Path) -> Found | None:
    got = baseline_of(path, root)
    if got is None:
        return None
    text, where = got
    tmp = Path(tempfile.mkdtemp(prefix="calibragate-base-")) / f"main{path.suffix}"
    tmp.write_bytes(text)
    return Found(str(tmp), str(path), f"comparing {path.as_posix()} with {where}")


def find_runs(root: Path | None = None) -> Found:
    root = root or Path.cwd()
    if all((root / p).exists() for p in PAIR):
        return Found(PAIR[0], PAIR[1], f"comparing {PAIR[1]} with {PAIR[0]}")
    for name in SINGLE:
        if (root / name).exists():
            found = _with_baseline(Path(name), root)
            if found:
                return found
            if git("rev-parse", "--git-dir", cwd=root) is None:
                raise NotFound(f"{name} is here, but this is not a git repository, so there is no main version to compare "
                               "it with. Name both files: cg check BEFORE AFTER")
            raise NotFound(f"{name} is not committed on main yet, so there is no baseline. On main: git add evals, "
                           "commit, then record again on your branch")
    raise NotFound("no recordings here yet. If you already have results: cg check before.csv after.csv. To set up this "
                   "project: cg init. To see what is missing: cg status")


def pair_for(path: str, root: Path | None = None) -> Found | None:
    """The baseline for one named file: the same path on main."""
    p = Path(path)
    if not p.exists() or p.is_dir():
        return None
    try:
        return _with_baseline(p, root or Path.cwd())
    except NotFound:
        return None
