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
            r = subprocess.run([bash, "-n"], input=step["run"], capture_output=True, text=True)
            assert r.returncode == 0, (step.get("name"), r.stderr)


def test_gvr_schema_is_valid_json():
    import json

    schema = json.loads((ROOT / "schemas" / "gvr-v0.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["gvr_version"]["const"] == "0"
