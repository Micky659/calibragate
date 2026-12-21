"""Phase 2.5 assets: modelbot, badge, conformance kit, framework scaffolds, server.json."""

from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

from calibragate import modelbot
from calibragate.cli import badge, main

ROOT = Path(__file__).resolve().parents[1]


def test_modelbot_proposes_on_retirement_and_price(tmp_path):
    feed = tmp_path / "models.yaml"
    feed.write_text("models:\n  - id: a\n    retire_on: 2027-02-01\n    replacement: b\n    price_in: 3\n    price_out: 15\n"
                    "  - id: b\n    price_in: 1\n    price_out: 5\n  - id: c\n", encoding="utf-8")
    f = modelbot.load_feed(feed)
    p = modelbot.plan(f, "a", today=dt.date(2027, 1, 1))
    assert p["propose"] and p["target"] == "b" and "retires" in p["why"] and "less per token" in p["why"]
    assert not modelbot.plan(f, "c")["propose"]
    assert not modelbot.plan(f, "unknown")["propose"]
    assert "Modelbot never merges" in modelbot.pr_body(p, "certificate")
    out = tmp_path / "plan.json"
    assert main(["modelbot", "--feed", str(feed), "--current-model", "a", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["target"] == "b"


def test_badge_shows_verdict_and_worst_case(tmp_path):
    b = badge({"verdict": "PASS", "estimate": {"delta": {"estimate": 0.01, "lo": -0.021, "hi": 0.04}}})
    assert b["schemaVersion"] == 1 and b["message"] == "pass (worst case -2.1 pts)" and b["color"] == "2e7d32"
    assert badge({"verdict": "REGRESSION"})["color"] == "c62828"
    r = tmp_path / "r.json"
    r.write_text(json.dumps({"verdict": "NOT_ENOUGH_EVIDENCE"}), encoding="utf-8")
    assert main(["badge", str(r), "--out", str(tmp_path / "b.json")]) == 0


def test_conformance_kit_fixtures_give_the_expected_verdicts():
    kit = ROOT / "conformance-kit"
    expected = json.loads((kit / "expected.json").read_text(encoding="utf-8"))
    for rel, want in expected.items():
        path = kit / rel
        code = main(["clr", "validate", str(path)]) if rel.startswith("clr/") else main(["verify", str(path)])
        assert (code == 0) == want["valid"], (rel, code)


def test_framework_scaffolds_parse_and_expose_run():
    folders = sorted(p for p in (ROOT / "examples" / "frameworks").iterdir() if p.is_dir())
    assert len(folders) == 6
    for d in folders:
        tree = ast.parse((d / "agent.py").read_text(encoding="utf-8"))
        assert any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body), d.name
        assert (d / "evals" / "gate.toml").exists() and (d / "evals" / "cases.yaml").exists()


def test_mcp_registry_metadata_matches_the_readme_marker_and_version():
    import calibragate

    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"<!-- mcp-name: {server['name']} -->" in readme
    assert server["version"] == server["packages"][0]["version"] == calibragate.__version__
