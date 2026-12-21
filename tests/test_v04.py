"""0.4 behaviour: evidence-keyed looks, interval labels (unsure and skipped), and the other trust fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np  # noqa: F401

from calibragate.looks import evidence_key, look_for, read_state, state_marker


def test_same_evidence_is_the_same_look(tmp_path: Path):
    b, c = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    b.write_text("a\n"), c.write_text("b\n")
    k1 = evidence_key(b, c, protocol_digest="p")
    assert evidence_key(b, c, protocol_digest="p") == k1  # a re-run
    look, seen = look_for(k1, [])
    assert look == 1
    look2, seen = look_for(k1, seen)
    assert look2 == 1 and seen == [k1]  # same evidence: same look, same alpha
    lab = tmp_path / "labels.jsonl"
    lab.write_text('{"x":1}\n')
    k2 = evidence_key(b, c, labels=lab, protocol_digest="p")
    assert k2 != k1
    look3, seen = look_for(k2, seen)
    assert look3 == 2
    assert look_for(k1, seen)[0] == 1  # going back to old evidence reproduces its verdict


def test_state_round_trips_through_a_comment():
    marker = state_marker({"looks": ["ev_a", "ev_b"]})
    body = f"<!-- calibragate:report --> {marker}\n## verdict"
    assert body.startswith("<!-- calibragate:report -->")
    assert read_state(body) == {"looks": ["ev_a", "ev_b"]}
    assert read_state("no state here") == {}
    assert read_state("<!-- calibragate:state {broken -->") == {}


# --------------------------------------------------------------------------------------------------------------
# bug 10: interval labels. Unsure and skipped items can never manufacture a verdict
# --------------------------------------------------------------------------------------------------------------
def _cfg(tmp_path: Path, **gate: Any):
    from calibragate.evaluate import Config
    from calibragate.judge import JudgeConfig
    from calibragate.protocol import Protocol

    proto = Protocol(**{"margin": 0.05, "alpha": 0.025, "estimand": "suite", "min_labels": 4, "receipt_sims": 0,
                        "probes": "off", **gate})
    return Config(judge=JudgeConfig(type="python", function="tests.synth:grade"), protocol=proto,
                  judgments=str(tmp_path / "j.jsonl"), labels=str(tmp_path / "labels.jsonl"))


def _label_all(run, status_for=lambda t: "labelled"):
    from calibragate.labels import Label

    out = []
    for t in run.traces:
        st = status_for(t)
        human = None if st in ("unsure", "skipped") else int(t.output_text.endswith("ok"))
        out.append(Label(key=t.item_key, human=human, case_id=t.case_id, repeat=t.repeat, run_id=run.run_id, pi=1.0,
                         status=st))
    return out


def test_interval_labels_bound_both_tests(tmp_path: Path):
    from calibragate.evaluate import evaluate
    from tests import synth

    cases = {f"c{i}": [True, True, True] for i in range(40)}
    base, cand = synth.run("base", cases), synth.run("cand", cases)
    cfg = _cfg(tmp_path)
    clean = evaluate(base, cand, cfg, labels=_label_all(base) + _label_all(cand), receipt=False)
    assert clean["verdict"] == "PASS"
    # the same evidence with a third of the PR's items left unlabelled: they count as fails for the PASS test
    skip = evaluate(base, cand, cfg, receipt=False,
                    labels=_label_all(base) + _label_all(cand, lambda t: "skipped" if int(t.case_id[1:]) % 3 == 0
                                                         else "labelled"))
    assert skip["estimate"]["delta"]["lo"] < clean["estimate"]["delta"]["lo"] - 0.05
    assert skip["verdict"] != "PASS"
    assert skip["verdict"] != "REGRESSION"  # ... and as passes for the REGRESSION test
    ids = {c["id"] for c in skip["judge"]["checks"]}
    assert "LABELS_SKIPPED" in ids
    eff = skip["judge"]["labels"]["interval_effect"]
    assert eff["skipped"]["cand"] > 0 and eff["widening_from_skips"] > 0


def test_unsure_is_reported_apart_from_skipped(tmp_path: Path):
    from calibragate.evaluate import evaluate
    from tests import synth

    cases = {f"c{i}": [True, True] for i in range(30)}
    base, cand = synth.run("base", cases), synth.run("cand", cases)
    labs = _label_all(base, lambda t: "unsure" if t.case_id == "c1" else "labelled") + \
        _label_all(cand, lambda t: "skipped" if t.case_id == "c2" else "labelled")
    r = evaluate(base, cand, _cfg(tmp_path), labels=labs, receipt=False)
    lab = r["judge"]["labels"]
    assert lab["unsure"] == {"base": 2, "cand": 0} and lab["skipped"] == {"base": 0, "cand": 2}


def test_draws_are_recorded_and_resume_skips_answered_items(tmp_path: Path):
    from calibragate.labels import Label, append_labels, load_labels, pending, record_draws
    from tests import synth

    run = synth.run("r", {"a": [True], "b": [False]})
    q = [{"run_id": run.run_id, "trace": t, "pi": 0.5} for t in run.traces]
    path = tmp_path / "labels.jsonl"
    assert record_draws(q, path, seed=3) == 2
    assert record_draws(q, path, seed=3) == 0  # idempotent
    assert {lab.status for lab in load_labels(path)} == {"skipped"}
    t = run.traces[0]
    append_labels(path, [Label(key=t.item_key, human=1, case_id=t.case_id, repeat=0, run_id=run.run_id, pi=0.5)])
    labs = load_labels(path)
    assert sorted(lab.status for lab in labs) == ["labelled", "skipped"]
    assert len(pending(q, labs)) == 1


# --------------------------------------------------------------------------------------------------------------
# bug 11: profiles. Grace period, sensitivity-bound regressions, regulated governance
# --------------------------------------------------------------------------------------------------------------
def _profile_cfg(tmp_path: Path, profile: str):
    from calibragate.evaluate import Config
    from calibragate.judge import JudgeConfig
    from calibragate.protocol import protocol_from_gate

    proto = protocol_from_gate({"profile": profile, "receipt_sims": 0, "probes": False})
    return Config(judge=JudgeConfig(type="python", function="tests.synth:grade"), protocol=proto,
                  judgments=str(tmp_path / "j.jsonl"), labels=str(tmp_path / "none.jsonl"))


def test_costly_grace_period_then_blocks(tmp_path: Path):
    from calibragate.evaluate import evaluate
    from tests import synth

    cases = {f"c{i}": [True, True, True] for i in range(30)}
    base, cand = synth.run("base", cases), synth.run("cand", cases)
    cfg = _profile_cfg(tmp_path, "costly")
    t0 = 1_800_000_000
    early = evaluate(base, cand, cfg, receipt=False, context={"grace_started": t0, "now": t0 + 3 * 86400})
    assert early["verdict"] == "ADVISORY" and early["exit_code"] == 10 and not early["grace"]["expired"]
    late = evaluate(base, cand, cfg, receipt=False, context={"grace_started": t0, "now": t0 + 15 * 86400})
    assert late["verdict"] == "JUDGE_UNTRUSTED" and late["exit_code"] == 3
    assert any("grace period" in r for r in late["outcome"]["reasons"])
    forever = evaluate(base, cand, _profile_cfg(tmp_path, "annoying"), receipt=False,
                       context={"grace_started": t0, "now": t0 + 400 * 86400})
    assert forever["verdict"] == "ADVISORY"


def test_uncalibrated_regression_must_survive_grader_error(tmp_path: Path):
    from calibragate.evaluate import evaluate
    from tests import synth

    base = synth.run("base", {f"c{i}": [True, True, True] for i in range(40)})
    small = synth.run("cand", {f"c{i}": [i >= 4, i >= 4, i >= 4] for i in range(40)})  # −10 pts
    big = synth.run("cand", {f"c{i}": [i >= 30, i >= 30, i >= 30] for i in range(40)})  # −75 pts
    cfg = _profile_cfg(tmp_path, "annoying")
    r_small = evaluate(base, small, cfg, receipt=False)
    assert r_small["verdict"] == "ADVISORY"  # a 15%-wrong grader could explain −10 pts
    assert r_small["sensitivity_bound"]["hi"] >= 0
    r_big = evaluate(base, big, cfg, receipt=False)
    assert r_big["verdict"] == "REGRESSION" and r_big["exit_code"] == 1  # blocks in every profile


def test_regulated_needs_codeowners_and_signing(tmp_path: Path):
    from calibragate.evaluate import evaluate
    from tests import synth

    cases = {f"c{i}": [True, True, True] for i in range(30)}
    base, cand = synth.run("base", cases), synth.run("cand", cases)
    cfg = _profile_cfg(tmp_path, "regulated")
    r = evaluate(base, cand, cfg, receipt=False, context={"codeowners": False, "signed": False})
    assert r["verdict"] == "PROTOCOL_CHANGE" and len(r["governance"]) == 2
    rel = evaluate(base, cand, cfg, receipt=False, context={"codeowners": True, "signed": True, "kind": "release"})
    assert rel["estimand"] == "population" and not rel["governance"]


def test_codeowners_detection(tmp_path: Path):
    from calibragate.cli import _codeowners_cover

    (tmp_path / ".git").mkdir()
    (tmp_path / "evals").mkdir()
    cfg = tmp_path / "evals" / "gate.toml"
    cfg.write_text("")
    assert not _codeowners_cover(tmp_path / "evals", str(cfg))
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text("/src/ @a\n/evals/ @owner  # rules\n")
    assert _codeowners_cover(tmp_path / "evals", str(cfg))


def test_rich_markup_in_messages_is_printed_literally(capsys):
    from calibragate.cli import main

    # the grader error names `calibragate[anthropic]`; Rich must not eat "[anthropic]" as a style tag
    from calibragate.judge import JudgeError

    msg = str(JudgeError("pip install 'calibragate[anthropic]' to use an Anthropic judge"))
    from rich.markup import escape

    from calibragate.cli import console

    with console.capture() as cap:
        console.print(f"[red]grader unavailable:[/] {escape(msg)}")
    assert "calibragate[anthropic]" in cap.get()
    assert main(["check", "nope[x].jsonl", "b.jsonl"]) == 66
    assert "nope[x].jsonl" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------------------
# bug 19: `pytest --calibragate` exits with CalibraGate's code
# --------------------------------------------------------------------------------------------------------------
def test_pytest_calibragate_flag_exits_with_the_gate_code(tmp_path: Path):
    import os
    import subprocess
    import sys

    from calibragate.demo.run import build_demo

    out = tmp_path / "demo"
    build_demo(out, log=lambda m: None)
    (tmp_path / "test_nothing.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "COLUMNS": "150"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--calibragate",
                        "--cg-baseline", str(out / "baseline.jsonl"), "--cg-candidate", str(out / "candidate.jsonl"),
                        "--cg-config", str(out / "evals" / "gate.toml"), str(tmp_path / "test_nothing.py")],
                       cwd=out, capture_output=True, text=True, encoding="utf-8", env=env, timeout=300)
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-2000:]  # REGRESSION
    assert "calibragate::gate" in r.stdout and "1 passed" in r.stdout


def test_probe_descriptions_never_say_zero_of_zero():
    from calibragate.judge import describe_probes

    assert describe_probes({"deterministic": True, "verbosity_n": 12, "verbosity_flips": 0}) == \
        "verbosity 0/12 flips, consistency n/a (deterministic grader)"
    assert describe_probes({"verbosity_n": 0, "consistency_n": 12, "consistency_flips": 1}) == \
        "verbosity n/a (nothing to probe), consistency 1/12 flips"


def test_every_cli_argument_has_help():
    import argparse

    from calibragate.cli import build_parser

    missing = []
    for a in build_parser()._actions:
        if isinstance(a, argparse._SubParsersAction):
            for name, sp in a.choices.items():
                missing += [(name, b.dest) for b in sp._actions
                            if not b.help and not isinstance(b, argparse._HelpAction)]
    assert missing == []


def test_bad_specs_exit_64_and_json_errors_name_the_file(tmp_path: Path, capsys):
    from calibragate.cli import main

    cases = tmp_path / "cases.jsonl"
    cases.write_text('{"id": "a", "input": "x"}\n', encoding="utf-8")
    for spec in ("nomodulehere_xyz:run", "json:no_such_fn", "nocolon"):
        assert main(["record", spec, "--cases", str(cases), "--out", str(tmp_path / "o.jsonl")]) == 64
    err = capsys.readouterr().err
    assert "Traceback" not in err and "no attribute 'no_such_fn'" in err
    bad = tmp_path / "result.json"
    bad.write_text("{not json", encoding="utf-8")
    assert main(["verify", str(bad)]) == 65
    assert "result.json" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------------------
# PR comment templates: the four rules
# --------------------------------------------------------------------------------------------------------------
def _result(tmp_path: Path, cand_ok=lambda i: True, labelled=True, profile="costly"):
    from calibragate.evaluate import evaluate
    from tests import synth

    base = synth.run("base", {f"c{i}": [True, True, True] for i in range(40)})
    cand = synth.run("cand", {f"c{i}": [cand_ok(i)] * 3 for i in range(40)})
    cfg = _profile_cfg(tmp_path, profile)
    cfg.protocol.min_labels = 4
    labs = _label_all(base) + _label_all(cand) if labelled else []
    return evaluate(base, cand, cfg, labels=labs, receipt=False)


def _check_rules(md: str, n_cases: int, calibrated: bool):
    assert md.startswith("<!-- calibragate:report -->")
    assert "out of 100" in md  # rule 2
    assert "**Next step:**" in md and md.count("**Next step:**") == 1  # rule 3: exactly one
    assert f"for these {n_cases} cases" in md or f"for cases like these {n_cases}" in md  # rule 4a
    assert ("not been checked by a human" in md) != calibrated  # rule 4b, only when uncalibrated
    assert "<details><summary>Can I trust this?" in md


def test_comment_templates_follow_the_four_rules(tmp_path: Path):
    from calibragate.report.markdown import render_markdown

    reg = _result(tmp_path, lambda i: i >= 12)
    md = render_markdown(reg)
    assert reg["verdict"] == "REGRESSION" and "Worse than main" in md
    _check_rules(md, 40, True)
    assert '/cg accept "reason"' in md
    same = _result(tmp_path)
    md = render_markdown(same)
    _check_rules(md, 40, True)
    assert "⚪ no real change" in md  # identical pass rates
    adv = _result(tmp_path, labelled=False)
    md = render_markdown(adv)
    assert adv["verdict"] == "ADVISORY"
    _check_rules(md, 40, False)
    assert "κ ≈ 0.95" in md  # high agreement elsewhere is not a reason to skip labels
    for outcome in ("NOT_ENOUGH_EVIDENCE", "PROTOCOL_CHANGE", "ENVIRONMENT_DRIFT"):
        r = dict(same, verdict=outcome, outcome={**same["outcome"], "outcome": outcome, "blocking": True})
        md = render_markdown(r)
        _check_rules(md, 40, True)
    assert "/cg approve-protocol" in render_markdown(
        dict(same, verdict="PROTOCOL_CHANGE", outcome={**same["outcome"], "outcome": "PROTOCOL_CHANGE", "blocking": True}))


def test_error_and_stale_comments_are_never_verdicts():
    from calibragate.report.markdown import render_error, render_stale

    err = render_error("boom", exit_code=66)
    assert "No verdict" in err and "**Next step:**" in err and "blocks merge" in err
    st = render_stale({"traces": 99, "stale": [{"case_id": "a", "repeat": 0, "error": "StaleCassette: intake"}]},
                      "evidence/run.jsonl", "re-record")
    assert "No verdict" in st and "for these 99 recorded runs" in st and st.count("**Next step:**") == 1
