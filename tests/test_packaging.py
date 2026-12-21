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
    assert 'code="${CODE:-70}"' in steps["result"]["run"]  # a crashed grade step is an error, never a pass
    assert 'code="${CODE:-70}"' in steps["Gate"]["run"]
