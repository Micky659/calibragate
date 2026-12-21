"""The /cg PR-thread bot: parsing, permissions, the audit trail, and how the gate uses the thread's state."""

from __future__ import annotations

import json

import pytest

from calibragate import bot
from calibragate.cli import main
from calibragate.looks import read_state
from calibragate.report.markdown import MARKER
from tests import synth


def _event(body, who="rev", author="dev", assoc="MEMBER", number=7):
    return {"comment": {"body": body, "user": {"login": who}, "author_association": assoc},
            "issue": {"number": number, "user": {"login": author}, "pull_request": {}}}


class FakeGitHub:
    def __init__(self, sticky_body, permission=None):
        self.comment = {"id": 1, "body": sticky_body}
        self.replies, self.perm, self.reruns = [], permission, []

    def permission(self, user):
        return self.perm

    def sticky(self, pr):
        return self.comment

    def update_comment(self, cid, body):
        self.comment["body"] = body

    def reply(self, pr, body):
        self.replies.append(body)

    def rerun_gate(self, sha, workflow="calibragate.yml"):
        self.reruns.append(sha)
        return True


def test_parse_commands():
    assert bot.parse("/cg grade 1p 2F 3?").grades == [(1, "p"), (2, "f"), (3, "?")]
    assert bot.parse('LGTM\n/cg accept "the drop is the flaky weather tool"').reason.startswith("the drop")
    assert bot.parse("/cg more").name == "more"
    for bad in ("/cg grade 1x", "/cg grade", "/cg accept short", "/cg frobnicate", "/cg"):
        with pytest.raises(bot.BotError):
            bot.parse(bad)


def test_permissions():
    owners = ["owner"]
    bot.authorize(bot.parse("/cg more"), _event("/cg more", who="dev"), owners)  # author may ask for evidence
    with pytest.raises(bot.BotError, match="other than the PR author"):
        bot.authorize(bot.parse("/cg grade 1p"), _event("", who="dev"), owners)
    with pytest.raises(bot.BotError, match="write access"):
        bot.authorize(bot.parse("/cg grade 1p"), _event("", assoc="CONTRIBUTOR"), owners)
    with pytest.raises(bot.BotError, match="write access"):  # the permissions API overrides the association
        bot.authorize(bot.parse("/cg grade 1p"), _event(""), owners, permission="read")
    with pytest.raises(bot.BotError, match="code owner"):
        bot.authorize(bot.parse("/cg approve-protocol"), _event(""), owners)
    bot.authorize(bot.parse("/cg approve-protocol"), _event("", who="owner"), owners)


def test_codeowners_last_match_wins(tmp_path):
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text("* @everyone\n/evals/ @Alice @bob  # rules\n")
    assert bot.codeowners_of(tmp_path) == ["alice", "bob"]


def test_check_run_payload():
    r = {"verdict": "REGRESSION", "outcome": {"blocking": True, "plain_language": "Worse."},
         "decision": {"reason": "x"}, "blame": {"sites": [{"site": "resolver", "code_location": "agent.py:42"}]}}
    p = bot.check_run(r, "abc")
    assert p["conclusion"] == "failure" and p["output"]["annotations"][0]["start_line"] == 42
    assert bot.check_run({**r, "accepted": {"by": "rev"}}, "abc")["conclusion"] == "success"
    adv = {"verdict": "ADVISORY", "outcome": {"blocking": False}, "decision": {"reason": "y"}}
    assert bot.check_run(adv, "abc")["conclusion"] == "neutral"


def _write_gate(tmp_path, labels=True):
    cfg = tmp_path / "gate.toml"
    cfg.write_text('profile = "costly"\nalpha = 0.05\ntolerance = 0.05\n'
                   + (f'labels = "{(tmp_path / "labels.jsonl").as_posix()}"\n' if labels else "")
                   + '[grader]\ntype = "python"\nfunction = "tests.synth:grade"\n', encoding="utf-8")
    return cfg


def test_thread_round_trip_grade_then_accept(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIBRAGATE_HEAD_SHA", "deadbeef")
    cases = {f"c{i}": [True, True] for i in range(30)}
    base, cand = synth.run("base", cases), synth.run("cand", cases)
    b, c = base.save(tmp_path / "base.jsonl"), cand.save(tmp_path / "cand.jsonl")
    cfg = _write_gate(tmp_path)
    args = [str(b), str(c), "--config", str(cfg), "--receipt-sims", "0", "--no-probes", "--baseline-ref", "none"]
    md = tmp_path / "c.md"
    assert main(["check", *args, "--md", str(md), "--json", str(tmp_path / "r1.json")]) == 10  # advisory
    body = md.read_text(encoding="utf-8")
    assert body.startswith(MARKER) and "/cg grade 1p" in body
    state = read_state(body)
    assert state["head_sha"] == "deadbeef" and len(state["drawn"]) >= 8 and "output" not in state["drawn"][0]

    gh = FakeGitHub(body)
    res = bot.handle_event(_event("/cg grade " + " ".join(f"{d['n']}p" for d in state["drawn"])), gh)
    assert res["ok"] and gh.reruns == ["deadbeef"] and f"Recorded {len(state['drawn'])} grade(s)" in gh.replies[-1]
    assert bot.handle_event(_event("/cg grade 1p", who="dev"), gh)["ok"] is False  # the author can't grade
    (tmp_path / "prior.md").write_text(gh.comment["body"], encoding="utf-8")
    out = tmp_path / "r2.json"
    main(["check", *args, "--prior-state", str(tmp_path / "prior.md"), "--json", str(out)])
    r2 = json.loads(out.read_text(encoding="utf-8"))
    assert r2["judge"]["labels"]["base"] + r2["judge"]["labels"]["cand"] == len(state["drawn"])  # thread grades joined
    assert r2["looks_state"]["audit"][0]["by"] == "rev"


def test_acceptance_applies_only_to_its_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIBRAGATE_HEAD_SHA", "cafe")
    base = synth.run("base", {f"c{i}": [True, True] for i in range(30)})
    cand = synth.run("cand", {f"c{i}": [i >= 20, i >= 20] for i in range(30)})  # a clear regression
    b, c = base.save(tmp_path / "base.jsonl"), cand.save(tmp_path / "cand.jsonl")
    cfg = _write_gate(tmp_path, labels=False)
    args = [str(b), str(c), "--config", str(cfg), "--receipt-sims", "0", "--no-probes", "--baseline-ref", "none"]
    md = tmp_path / "c.md"
    code = main(["check", *args, "--md", str(md)])
    assert code != 0
    gh = FakeGitHub(md.read_text(encoding="utf-8"))
    assert bot.handle_event(_event('/cg accept "known drop, the old answers were wrong"'), gh)["ok"]
    (tmp_path / "prior.md").write_text(gh.comment["body"], encoding="utf-8")
    out = tmp_path / "r.json"
    assert main(["check", *args, "--prior-state", str(tmp_path / "prior.md"), "--json", str(out)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["oversight"]["override"]["by"] == "rev" and r["verdict"] != "PASS"  # recorded as an override
    # new evidence: the acceptance no longer applies
    cand2 = synth.run("cand", {f"c{i}": [i >= 21, i >= 21] for i in range(30)})
    c2 = cand2.save(tmp_path / "cand2.jsonl")
    args2 = [str(b), str(c2), *args[2:]]
    assert main(["check", *args2, "--prior-state", str(tmp_path / "prior.md")]) == code
