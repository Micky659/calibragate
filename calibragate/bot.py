"""`/cg` commands in a pull-request thread, and the GitHub Checks run.

    /cg grade 1p 2f 3?        grade the items CalibraGate drew (numbers from the PR comment); ? = unsure
    /cg more                  ask CI for the cheapest extra evidence within the budget
    /cg accept "reason"       accept a blocking verdict for this exact evidence; recorded, signed if configured
    /cg approve-protocol      a code owner approves the PR's change to the grading rules

Rules: every command needs write access (OWNER / MEMBER / COLLABORATOR, confirmed with the permissions API when a
token is available). `grade`, `accept` and `approve-protocol` must come from someone other than the PR author, and
`approve-protocol` from a code owner of the grading rules. Everything is appended to an audit log in the sticky
comment's state, so artifacts mode needs no `contents: write`; the next gate run reads it (labels join the
estimate, an acceptance applies only to the evidence it was given for, an approval only to the exact rules).
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .looks import read_state, state_marker
from .report.markdown import MARKER

WRITE_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
CONCLUSION = {"PASS": "success", "ADVISORY": "neutral", "REGRESSION": "failure", "CONTRACT_VIOLATION": "failure",
              "NOT_ENOUGH_EVIDENCE": "failure", "JUDGE_UNTRUSTED": "failure", "STALE": "failure",
              "PROTOCOL_CHANGE": "action_required", "ENVIRONMENT_DRIFT": "failure"}
HELP = ("Commands: `/cg grade 1p 2f 3?` · `/cg more` · `/cg accept \"reason\"` · `/cg approve-protocol`. "
        "They need write access, and grade / accept / approve-protocol must come from someone other than the author.")


class BotError(ValueError):
    pass


@dataclass
class Command:
    name: str
    grades: list[tuple[int, str]] = field(default_factory=list)
    reason: str = ""


def parse(body: str) -> Command:
    line = next((ln.strip() for ln in body.strip().splitlines() if ln.strip().startswith("/cg")), "")
    if not line:
        raise BotError("not a /cg command")
    try:
        parts = shlex.split(line)
    except ValueError as exc:
        raise BotError(f"could not read the command ({exc}); quote the reason with \"...\"") from exc
    if len(parts) < 2:
        raise BotError(HELP)
    name, rest = parts[1].lower(), parts[2:]
    if name == "grade":
        grades = []
        for tok in rest:
            m = re.fullmatch(r"(\d+)\s*([pf?])", tok.lower())
            if not m:
                raise BotError(f"`{tok}` is not a grade: write the item number then p, f or ? (e.g. `3f`)")
            grades.append((int(m.group(1)), m.group(2)))
        if not grades:
            raise BotError("nothing to grade: e.g. `/cg grade 1p 2f 3?`")
        return Command("grade", grades=grades)
    if name == "accept":
        reason = " ".join(rest).strip()
        if len(reason) < 10:
            raise BotError('an acceptance needs a reason of at least 10 characters: `/cg accept "why this is fine"`')
        return Command("accept", reason=reason)
    if name in ("more", "approve-protocol"):
        return Command(name)
    raise BotError(f"unknown command `{name}`. {HELP}")


# ----------------------------------------------------------------------------------------------------------------
# Permissions
# ----------------------------------------------------------------------------------------------------------------
def codeowners_of(root: Path, path: str = "evals/gate.toml") -> list[str]:
    """Owners of `path` by the last matching CODEOWNERS rule (GitHub semantics: last match wins)."""
    owners: list[str] = []
    for f in (root / ".github" / "CODEOWNERS", root / "CODEOWNERS", root / "docs" / "CODEOWNERS"):
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("#", 1)[0].split()
            if len(parts) < 2:
                continue
            pat = parts[0]
            anchored = pat.startswith("/")
            pat = pat.lstrip("/")
            if pat.endswith("/"):
                hit = path.startswith(pat) if anchored else f"/{pat}" in f"/{path}"
            else:
                hit = fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(path, pat + "/*") or \
                    (not anchored and fnmatch.fnmatch(Path(path).name, pat)) or pat in ("*", "**")
            if hit:
                owners = [o.lstrip("@").lower() for o in parts[1:]]
        break
    return owners


def authorize(cmd: Command, event: dict[str, Any], owners: list[str], permission: str | None = None) -> None:
    """Raise BotError unless the commenter may run this command on this PR."""
    comment = event.get("comment") or {}
    who = ((comment.get("user") or {}).get("login") or "").lower()
    author = (((event.get("issue") or {}).get("user") or {}).get("login") or "").lower()
    association = comment.get("author_association", "NONE")
    can_write = permission in ("admin", "maintain", "write") if permission else association in WRITE_ASSOCIATIONS
    if not can_write:
        raise BotError(f"@{who} needs write access to this repository to run `/cg {cmd.name}`")
    if cmd.name in ("grade", "accept", "approve-protocol") and who == author:
        raise BotError(f"`/cg {cmd.name}` must come from someone other than the PR author: a change is not graded, "
                       "accepted or approved by the person who made it")
    if cmd.name == "approve-protocol" and who not in owners:
        raise BotError(f"only a code owner of the grading rules ({', '.join('@' + o for o in owners) or 'none listed'})"
                       " can approve a protocol change")


# ----------------------------------------------------------------------------------------------------------------
# Applying a command to the sticky-comment state
# ----------------------------------------------------------------------------------------------------------------
def apply(cmd: Command, state: dict[str, Any], who: str, now: float | None = None) -> tuple[dict[str, Any], str]:
    now = now or time.time()
    state = json.loads(json.dumps(state))
    audit = state.setdefault("audit", [])
    entry: dict[str, Any] = {"cmd": cmd.name, "by": who, "at": int(now), "evidence": state.get("evidence_key")}
    if cmd.name == "grade":
        drawn = {int(d["n"]): d for d in state.get("drawn") or []}
        if not drawn:
            raise BotError("there are no drawn items on this PR yet: grading opens when the gate asks for labels")
        bad = [n for n, _ in cmd.grades if n not in drawn]
        if bad:
            raise BotError(f"no item {', '.join(map(str, bad))}: the comment lists items 1 to {max(drawn)}")
        labels = state.setdefault("labels", [])
        for n, c in cmd.grades:
            d = drawn[n]
            labels.append({"n": n, "key": d["key"], "run_id": d["run_id"], "case_id": d["case_id"],
                           "repeat": d["repeat"], "pi": d.get("pi"), "choice": c, "by": who, "at": int(now)})
        entry["grades"] = [f"{n}{c}" for n, c in cmd.grades]
        msg = (f"Recorded {len(cmd.grades)} grade(s) from @{who}. The gate re-runs with them; unsure (?) items count "
               "at their worst case for each test.")
    elif cmd.name == "accept":
        state["accepted"] = {"by": who, "reason": cmd.reason, "evidence_key": state.get("evidence_key"),
                             "verdict": state.get("verdict"), "at": int(now)}
        entry["reason"] = cmd.reason
        msg = (f"@{who} accepted `{state.get('verdict', 'the verdict')}` for this evidence: \"{cmd.reason}\". "
               "Any new push or new labels need a new acceptance.")
    elif cmd.name == "approve-protocol":
        state["protocol_approved"] = {"by": who, "digest": state.get("pr_protocol_digest"), "at": int(now)}
        entry["digest"] = state.get("pr_protocol_digest")
        msg = (f"@{who} approved the new grading rules (digest `{str(state.get('pr_protocol_digest'))[:19]}`). "
               "This PR is now graded under them; any further edit to them needs a new approval.")
    else:
        state["more_requested"] = {"by": who, "at": int(now)}
        msg = f"@{who} asked for more evidence: the next gate run applies the cheapest option the comment names."
    audit.append(entry)
    return state, msg


def with_state(comment_body: str, state: dict[str, Any]) -> str:
    """Replace the hidden state marker in the sticky comment, keeping everything else."""
    lines = comment_body.split("\n", 1)
    rest = lines[1] if len(lines) > 1 else ""
    return MARKER + " " + state_marker(state) + "\n" + rest


# ----------------------------------------------------------------------------------------------------------------
# Checks API
# ----------------------------------------------------------------------------------------------------------------
def check_run(result: dict[str, Any], head_sha: str, details_url: str | None = None) -> dict[str, Any]:
    v = result["verdict"]
    o = result.get("outcome") or {}
    accepted = result.get("accepted")
    conclusion = "success" if accepted else ("neutral" if not o.get("blocking") and v != "PASS" else
                                             CONCLUSION.get(v, "failure"))
    if v == "PASS":
        conclusion = "success"
    annotations = []
    for site in ((result.get("blame") or {}).get("sites") or [])[:20]:
        loc = site.get("code_location") or ""
        m = re.match(r"(.+?):(\d+)$", loc)
        if m:
            annotations.append({"path": m.group(1), "start_line": int(m.group(2)), "end_line": int(m.group(2)),
                                "annotation_level": "failure" if o.get("blocking") else "warning",
                                "title": f"CalibraGate: {v}",
                                "message": f"{site.get('site')}: {site.get('plain') or 'the regression traces here'}"})
    title = f"{v}{' (accepted by @' + accepted['by'] + ')' if accepted else ''}"
    summary = o.get("plain_language") or result["decision"]["reason"]
    payload: dict[str, Any] = {"name": "CalibraGate", "head_sha": head_sha, "status": "completed",
                               "conclusion": conclusion,
                               "output": {"title": title, "summary": summary[:65000], "annotations": annotations[:50]}}
    if details_url:
        payload["details_url"] = details_url
    return payload


# ----------------------------------------------------------------------------------------------------------------
# GitHub REST (urllib; GH_TOKEN or GITHUB_TOKEN)
# ----------------------------------------------------------------------------------------------------------------
class GitHub:
    def __init__(self, repo: str, token: str | None = None, api: str | None = None):
        self.repo = repo
        self.token = token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        self.api = (api or os.environ.get("GITHUB_API_URL") or "https://api.github.com").rstrip("/")

    def call(self, method: str, path: str, body: Any = None) -> Any:
        req = urllib.request.Request(f"{self.api}{path}", method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Accept": "application/vnd.github+json",
                                              "X-GitHub-Api-Version": "2022-11-28",
                                              **({"Authorization": f"Bearer {self.token}"} if self.token else {})})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        return json.loads(raw) if raw else None

    def permission(self, user: str) -> str | None:
        try:
            return self.call("GET", f"/repos/{self.repo}/collaborators/{user}/permission").get("permission")
        except Exception:  # noqa: BLE001 - no token or no access: fall back to the event's author_association
            return None

    def sticky(self, pr: int) -> dict[str, Any] | None:
        page = 1
        while True:
            items = self.call("GET", f"/repos/{self.repo}/issues/{pr}/comments?per_page=100&page={page}") or []
            for c in items:
                if str(c.get("body", "")).startswith(MARKER):
                    return c
            if len(items) < 100:
                return None
            page += 1

    def update_comment(self, comment_id: int, body: str) -> None:
        self.call("PATCH", f"/repos/{self.repo}/issues/comments/{comment_id}", {"body": body})

    def reply(self, pr: int, body: str) -> None:
        self.call("POST", f"/repos/{self.repo}/issues/{pr}/comments", {"body": body})

    def create_check(self, payload: dict[str, Any]) -> None:
        self.call("POST", f"/repos/{self.repo}/check-runs", payload)

    def rerun_gate(self, head_sha: str, workflow: str = "calibragate.yml") -> bool:
        runs = self.call("GET", f"/repos/{self.repo}/actions/workflows/{workflow}/runs?head_sha={head_sha}&per_page=1")
        latest = (runs or {}).get("workflow_runs") or []
        if not latest:
            return False
        self.call("POST", f"/repos/{self.repo}/actions/runs/{latest[0]['id']}/rerun")
        return True


def handle_event(event: dict[str, Any], gh: Any, root: Path = Path(".")) -> dict[str, Any]:
    """Run one `/cg` comment end to end. Returns what was done (for logs and tests)."""
    body = (event.get("comment") or {}).get("body", "")
    pr = int((event.get("issue") or {}).get("number") or 0)
    who = ((event.get("comment") or {}).get("user") or {}).get("login", "")
    try:
        cmd = parse(body)
        authorize(cmd, event, codeowners_of(root), gh.permission(who))
        sticky = gh.sticky(pr)
        if sticky is None:
            raise BotError("CalibraGate has not commented on this PR yet: wait for the gate to run once")
        state = read_state(sticky["body"])
        state, msg = apply(cmd, state, who)
        gh.update_comment(sticky["id"], with_state(sticky["body"], state))
        rerun = bool(state.get("head_sha")) and gh.rerun_gate(state["head_sha"])
        gh.reply(pr, f"> {body.strip()[:200]}\n\n{msg}" + ("" if rerun else
                                                          "\n\nPush or re-run the gate to apply it."))
        return {"ok": True, "command": cmd.name, "rerun": rerun, "state": state}
    except BotError as exc:
        gh.reply(pr, f"> {body.strip()[:200]}\n\n⚠️ {exc}")
        return {"ok": False, "error": str(exc)}


# ----------------------------------------------------------------------------------------------------------------
# The gate side: what `cg check` does with the thread state
# ----------------------------------------------------------------------------------------------------------------
def thread_labels(state: dict[str, Any]):  # -> list[Label]
    """Grades given with `/cg grade`, as drawn labels (latest grade per item wins; unsure is an interval label)."""
    from .labels import Label

    latest: dict[int, dict[str, Any]] = {}
    for g in state.get("labels") or []:
        latest[int(g["n"])] = g
    out = []
    for g in latest.values():
        human = None if g["choice"] == "?" else int(g["choice"] == "p")
        out.append(Label(key=g["key"], human=human, case_id=g["case_id"], repeat=int(g["repeat"]),
                         run_id=g["run_id"], pi=g.get("pi"), by=f"github:{g['by']}", ts=float(g.get("at", 0)),
                         status="unsure" if human is None else "labelled", note="/cg grade"))
    return out


def draw_for_thread(base: Any, cand: Any, verdicts: dict[str, Any], budget: int = 8, seed: int = 0,
                    quality: Any = None) -> list[dict[str, Any]]:
    """Items for reviewers to grade in the thread. Blind: no version and no grader verdict reach the comment."""
    from .labels import sample_items

    queue = sample_items(base, cand, verdicts, budget, quality, seed=seed, which="both")
    out = []
    for n, q in enumerate(queue, 1):
        t = q["trace"]
        out.append({"n": n, "key": t.item_key, "run_id": q["run_id"], "case_id": t.case_id, "repeat": t.repeat,
                    "pi": q["pi"], "input": str(t.input)[:400], "expected": None if t.expected is None
                    else str(t.expected)[:300], "output": (t.output_text or f"(no output) {t.error or ''}")[:700]})
    return out


def head_sha() -> str | None:
    if os.environ.get("CALIBRAGATE_HEAD_SHA"):
        return os.environ["CALIBRAGATE_HEAD_SHA"]
    path = os.environ.get("GITHUB_EVENT_PATH")
    if path and Path(path).exists():
        try:
            ev = json.loads(Path(path).read_text(encoding="utf-8"))
            sha = ((ev.get("pull_request") or {}).get("head") or {}).get("sha")
            if sha:
                return str(sha)
        except ValueError:
            pass
    return os.environ.get("GITHUB_SHA")


def settle(result: dict[str, Any], state: dict[str, Any], key: str) -> None:
    """Apply an acceptance that was given for exactly this evidence; it turns a blocking verdict into exit 0 and is
    recorded as an oversight override (never as a PASS)."""
    acc = state.get("accepted") or {}
    o = result.get("outcome") or {}
    if acc and acc.get("evidence_key") == key and o.get("blocking") and result["verdict"] != "PROTOCOL_CHANGE":
        result["accepted"] = acc
        result["oversight"] = {"override": {"by": acc["by"], "reason": acc["reason"], "verdict": result["verdict"],
                                            "evidence_key": key, "at": acc.get("at")}}
        result["exit_code"] = 0
        o["plain_language"] = (f"{o.get('plain_language', '')} @{acc['by']} accepted this for the current evidence: "
                               f"\"{acc['reason']}\".").strip()
    elif acc and acc.get("evidence_key") != key:
        result.setdefault("judge", {}).setdefault("checks", []).append({
            "id": "ACCEPTANCE_EXPIRED", "status": "warn",
            "message": f"@{acc.get('by')}'s acceptance was for earlier evidence; the PR changed since, so it no longer "
                       "applies"})
