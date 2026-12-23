"""Files GitHub parses at runtime must be valid YAML with the expected shape (a broken action.yml only shows up
when someone else's workflow tries to use it)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_action_manifest_is_valid():
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite"
    assert {"baseline", "candidate", "offline", "blame-file", "version", "agent", "cases", "freshness",
            "baseline-ref", "fail-on-advisory"} <= set(action["inputs"])
    for step in action["runs"]["steps"]:
        assert "uses" in step or ("run" in step and step.get("shell") == "bash")


def test_workflows_and_examples_are_valid_yaml():
    files = [*ROOT.glob(".github/workflows/*.yml"), *ROOT.glob("examples/*.yml")]
    assert files
    for f in files:
        assert isinstance(yaml.safe_load(f.read_text(encoding="utf-8")), dict), f


def test_action_scripts_parse_as_bash():
    import shutil
    import subprocess

    import pytest

    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash not available")
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    for step in action["runs"]["steps"]:
        if "run" in step:
            r = subprocess.run([bash, "-n"], input=step["run"].encode("utf-8"), capture_output=True)
            assert r.returncode == 0, (step.get("name"), r.stderr.decode("utf-8", "replace"))


def test_gvr_schema_is_valid_json():
    import json

    schema = json.loads((ROOT / "schemas" / "gvr-v0.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["gvr_version"]["const"] == "0"


def test_action_errors_default_to_70_and_inputs_are_wired():
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    inputs = action["inputs"]
    for name in ("agent", "cases", "freshness", "baseline-ref", "fail-on-advisory", "candidate", "baseline"):
        assert name in inputs, name
    steps = {s.get("id") or s.get("name"): s for s in action["runs"]["steps"]}
    text = yaml.safe_dump(action)
    for name in ("agent", "cases", "freshness", "baseline-ref", "fail-on-advisory"):
        assert f"inputs.{name}" in text, f"input {name} is declared but never used"
    for name, default in {"ledger": "", "ledger-store": "artifact", "sign": "false", "agent-queries": ""}.items():
        assert inputs[name]["default"] == default and f"inputs.{name}" in text  # off unless asked for
    assert 'code="${CODE:-70}"' in steps["result"]["run"]  # a crashed grade step is an error, never a pass
    assert 'code="${CODE:-70}"' in steps["Gate"]["run"]


def _commands(script: str) -> list[list[str]]:
    """The `cg ...` / `calibragate ...` calls of a workflow step, with shell and GitHub expressions filled in."""
    import re
    import shlex

    text = re.sub(r"\$\{\{.*?\}\}", "X", script.replace("\\\n", " "))
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*(?:cg|calibragate)\s+(.*)", line)
        if m:
            words = shlex.split(re.split(r"\s(?:\|\||&&|\|)\s", m.group(1))[0], comments=True)
            out.append([w for w in words if w != "x"])
    return out


def test_workflow_templates_use_flags_that_exist():
    """The nightly template called `cg record` without its required --cases: it could never have run."""
    import shutil
    import subprocess

    from calibragate.cli import build_parser

    bash = shutil.which("bash")
    seen = 0
    for f in sorted((ROOT / "examples" / "workflows").glob("*.yml")):
        wf = yaml.safe_load(f.read_text(encoding="utf-8"))
        assert set(wf[True]) == {"schedule", "workflow_dispatch"} and wf["permissions"]  # YAML reads `on` as True
        for job in wf["jobs"].values():
            for step in job["steps"]:
                if "run" not in step:
                    continue
                assert "steps." not in step["run"], f"{f.name}: step outputs go through env, not into the script"
                for cmd in _commands(step["run"]):
                    build_parser().parse_args(cmd)  # exits on an unknown flag or a missing argument
                    seen += 1
                if bash:
                    r = subprocess.run([bash, "-n"], input=step["run"].encode("utf-8"), capture_output=True)
                    assert r.returncode == 0, (f.name, r.stderr)
    assert seen == 6


def test_modelbot_plans_from_the_shipped_feed(tmp_path):
    import json

    from calibragate.cli import main

    models = yaml.safe_load((ROOT / "examples" / "models.yaml").read_text(encoding="utf-8"))["models"]
    current = str(models[0]["id"] if isinstance(models, list) else next(iter(models)))
    out, body = tmp_path / "plan.json", tmp_path / "body.md"
    assert main(["modelbot", "--feed", str(ROOT / "examples" / "models.yaml"), "--current-model", current, "--json",
                 str(out), "--pr-body", str(body)]) == 0
    assert "propose" in json.loads(out.read_text(encoding="utf-8")) and body.read_text(encoding="utf-8")
