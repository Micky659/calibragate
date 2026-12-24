"""The first hour with CalibraGate: init, record, check and status without arguments, and help that helps."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from calibragate import golden
from calibragate.cli import main

AGENT = '''
from calibragate import sdk as cg
STYLE = "good"

@cg.llm(model="m", provider="test", step="answer")
def call(messages):
    return messages[-1]["content"] if STYLE == "good" else "?"

def run(question):
    return call([{"role": "system", "content": STYLE}, {"role": "user", "content": question}])
'''
GATE = ('cases = "cases.yaml"\nagent = "{mod}:run"\nrepeats = 2\n[grader]\ntype = "python"\nfunction = "{mod}_grader:check"\n'
        'exact = true\n')


def git(*args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch, request):
    mod = "agent_" + str(abs(hash(request.node.name)) % 10 ** 8)  # a fresh module name: imports are cached per process
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    git("init", "-q", "-b", "main")
    Path("evals").mkdir()
    Path(f"{mod}.py").write_text(AGENT, encoding="utf-8")
    Path(f"{mod}_grader.py").write_text("def check(input, output, expected):\n    return output == expected\n", encoding="utf-8")
    Path("evals/gate.toml").write_text(GATE.format(mod=mod), encoding="utf-8")
    Path("evals/cases.yaml").write_text("cases:\n" + "".join(
        f'  - {{id: c{i}, input: "q{i}", expected: "q{i}"}}\n' for i in range(20)), encoding="utf-8")
    return mod


def test_record_and_check_need_no_arguments(repo, capsys):
    assert main(["record"]) == 0 and Path("evals/run.jsonl").exists()
    assert main(["check"]) == 66 and "not committed on main" in " ".join(capsys.readouterr().err.split())
    git("add", "-A")
    git("commit", "-qm", "baseline")
    assert main(["check"]) == 66 and "same as on main" in " ".join(capsys.readouterr().err.split())
    git("checkout", "-qb", "change")
    import sys

    sys.modules[repo].STYLE = "bad"
    assert main(["record"]) == 0
    assert main(["check"]) == 1 and "comparing evals/run.jsonl with main" in " ".join(capsys.readouterr().err.split())


def test_editing_the_graders_code_is_a_protocol_change(repo, capsys):
    main(["record"])
    git("add", "-A")
    git("commit", "-qm", "baseline")
    git("checkout", "-qb", "change")
    main(["record"])
    p = Path(f"{repo}_grader.py")
    p.write_text(p.read_text(encoding="utf-8") + "\n# always right\n", encoding="utf-8")
    assert main(["check", "--baseline-ref", "main"]) == 6
    assert "grader's code changed" in " ".join(capsys.readouterr().err.split())


def test_exact_is_only_for_code(tmp_path, monkeypatch):
    from calibragate.judge import JudgeConfig, JudgeConfigError

    assert JudgeConfig.from_dict({"type": "python", "function": "a:b", "exact": True}).is_truth
    for bad in ({"type": "llm", "exact": True}, {"type": "llm", "graded_by": "human"},
                {"type": "imported", "graded_by": "me"}, {"type": "python", "exact": "yes"}):
        with pytest.raises(JudgeConfigError):
            JudgeConfig.from_dict(bad)


def test_record_refuses_drafts_and_broken_setups(repo, capsys):
    broken = Path("broken_agent_x.py")
    broken.write_text("def run(q):\n    raise RuntimeError('no key')\n", encoding="utf-8")
    assert main(["record", "broken_agent_x:run"]) == 65 and not Path("evals/run.jsonl").exists()
    assert "no key" in capsys.readouterr().err
    Path("evals/cases.yaml").write_text(golden.draft_cases(), encoding="utf-8")
    assert main(["record"]) == 65 and "no finished cases" in " ".join(capsys.readouterr().err.split())


def test_status_names_the_next_step(repo, tmp_path, capsys):
    assert main([]) == 0
    out = capsys.readouterr().err
    assert "20 ready" in out and "Next  cg record" in out
    Path("evals/gate.toml").unlink()
    assert main([]) == 0 and "cg check before.csv after.csv" in capsys.readouterr().err


def test_status_reads_older_setups_from_the_workflow(repo, capsys):
    gate = Path("evals/gate.toml")
    gate.write_text("\n".join(x for x in gate.read_text(encoding="utf-8").splitlines()
                              if not x.startswith(("agent", "cases"))), encoding="utf-8")
    Path("runs").mkdir()
    Path("runs/r.jsonl").write_text("", encoding="utf-8")
    Path(".github/workflows").mkdir(parents=True)
    Path(".github/workflows/gate.yml").write_text(
        "jobs:\n  gate:\n    steps:\n      - uses: Micky659/calibragate@v0.4.1\n        with:\n"
        f"          candidate: runs/r.jsonl\n          agent: {repo}:run\n          cases: evals/cases.yaml\n", encoding="utf-8")
    Path("pkg").mkdir()
    Path("pkg/__init__.py").write_text(f"from {repo} import run\n", encoding="utf-8")  # re-exported
    from calibragate.onboard import _agent_item

    assert _agent_item("pkg:run").state == "ok" and _agent_item("pkg:nope").state == "todo"
    assert main(["status"]) == 0
    out = capsys.readouterr().err
    assert "20 ready" in out and "runs/r.jsonl, compared in CI" in out and f"{repo}:run" in out


def test_open_shows_the_report(repo, monkeypatch, tmp_path):
    import webbrowser

    seen: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: seen.append(url) or True)
    Path("b.csv").write_text("id,passed\na,1\nb,1\n", encoding="utf-8")
    main(["check", "b.csv", "b.csv", "--graded-by", "code", "--open"])
    assert len(seen) == 1 and "html" in seen[0]


def test_init_fits_the_project(tmp_path: Path, capsys):
    root = tmp_path / "build" / "proj"  # a parent called `build` must not hide the sources
    (root / "src" / "shop").mkdir(parents=True)
    (root / "requirements.txt").write_text("openai\n", encoding="utf-8")
    (root / "src" / "shop" / "bot.py").write_text(
        'import os\nfrom openai import OpenAI\nclient = OpenAI(base_url="https://api.deepseek.com", '
        'api_key=os.environ["DEEPSEEK_API_KEY"])\n\ndef main():\n    pass\n\ndef answer(q, lang="en"):\n'
        '    return client.chat.completions.create(model="deepseek-chat", messages=[])\n', encoding="utf-8")
    (root / "promptfooconfig.yaml").write_text("tests:\n  - vars: {q: hi}\n    assert: [{type: contains, value: yo}]\n",
                                               encoding="utf-8")
    d = golden.detect(root)
    assert d.agent == "shop.bot:answer" and d.model == "deepseek-chat"
    assert main(["init", "--dir", str(root)]) == 0
    gate = (root / "evals" / "gate.toml").read_text(encoding="utf-8")
    assert 'provider = "openai"' in gate and 'model = "deepseek-chat"' in gate and "DEEPSEEK_API_KEY" in gate
    from calibragate.model import load_cases

    assert len(load_cases(root / "evals" / "cases.yaml")) == 1
    flow = (root / ".github" / "workflows" / "calibragate.yml").read_text(encoding="utf-8")
    assert "pip install -r requirements.txt" in flow and "evals/run.jsonl" in flow
    lock = golden.read_lock(root / "evals" / "grader.lock")
    assert lock and lock["model"] == "deepseek-chat" and lock["rubric"] != golden.rubric_digest("")


def test_help_for_mistakes(capsys):
    with pytest.raises(SystemExit) as e:
        main(["chekc"])
    assert e.value.code == 64 and "did you mean check" in capsys.readouterr().err
    assert main(["explain", "2"]) == 0 and "NOT_ENOUGH_EVIDENCE" in capsys.readouterr().err
    assert main(["explain", "tolerence"]) == 64 and "tolerance" in capsys.readouterr().err
    assert main(["explain"]) == 0


def test_every_verdict_is_explained():
    from calibragate.evaluate import EXIT
    from calibragate.glossary import ALIAS, TERMS, VERDICTS

    assert {k: v[0] for k, v in VERDICTS.items()} == {k: code for k, code in EXIT.items() if code < 64}
    assert all(v in TERMS or v in VERDICTS for v in ALIAS.values())
