"""Regenerate the documentation that quotes the offline demo, or check that it is current.

    python scripts/sync_docs.py          # rewrite docs/pr-comment.md, the README's demo block and its sizing table
    python scripts/sync_docs.py --check  # exit 1 if either is stale (CI)

The demo is deterministic (fixed seeds, simulated model, grader and annotator), so its numbers are a fixture: a
change to the engine that moves them must update the docs in the same commit.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZING = re.compile(r"(<!-- sizing -->\n)(.*?)(\n<!-- /sizing -->)", re.S)
BLOCK = re.compile(r"(<!-- demo:numbers -->\n)(.*?)(\n<!-- /demo:numbers -->)", re.S)


def demo_numbers(result: dict) -> str:
    e = result["estimate"]["delta"]
    raw = result["estimates"]["raw_delta"]
    gt = result.get("ground_truth") or {}
    rc = result.get("receipt") or {}
    level = round(100 * (1 - 2 * result["alpha"]))
    out = (f"Demo verdict: **{result['verdict']}**, true pass rate change {100 * e['estimate']:+.1f} pts "
           f"({level}% CI {100 * e['lo']:+.1f} to {100 * e['hi']:+.1f})")
    if gt:
        out += f"; the simulated ground truth is {100 * gt['delta']:+.1f} pts"
    out += f". The uncorrected AI grader alone says {100 * raw['estimate']:+.1f} pts."
    if "false_pass_at_boundary" in rc:
        out += (f" Coverage receipt: this design wrongly approves a {100 * result['margin']:.0f}-point regression "
                f"{100 * rc['false_pass_at_boundary']:.1f}% of the time.")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="fail instead of writing when the docs are stale")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from calibragate.demo.run import build_demo
    from calibragate.gatebench import readme_sizing, sizing

    with tempfile.TemporaryDirectory() as tmp:
        result = build_demo(Path(tmp) / "demo", log=lambda m: None)
        comment = (Path(tmp) / "demo" / "summary.md").read_text(encoding="utf-8")
    comment = re.sub(r"record `[0-9A-HJKMNP-TV-Z]{26}`", "record `01KDEMORECORD0000000000000`", comment)  # ULIDs vary
    want = {ROOT / "docs" / "pr-comment.md": comment}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme_sizing(sizing())
    readme2 = BLOCK.sub(lambda m: m.group(1) + demo_numbers(result) + m.group(3), readme)
    want[ROOT / "README.md"] = SIZING.sub(lambda m: m.group(1) + table + m.group(3), readme2)
    for schema in sorted((ROOT / "schemas").glob("*.json")):  # the package ships a copy of schemas/
        want[ROOT / "calibragate" / "schemas" / schema.name] = schema.read_text(encoding="utf-8")
    stale = [p for p, text in want.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)} (run `python scripts/sync_docs.py`)")
        return 1 if stale else 0
    for p in stale:
        p.write_text(want[p], encoding="utf-8", newline="\n")
        print(f"updated {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
