"""Regenerate conformance-kit/: GVR, ledger and CLR fixtures with the result each reader must report.

    python scripts/make_conformance_kit.py

A second implementation of the formats passes when it accepts every `valid*` fixture and rejects every other one
for the reason in conformance-kit/expected.json.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "conformance-kit"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from calibragate import clr, gvr, ledger
    from calibragate.demo.run import build_demo
    from calibragate.labels import Label, append_labels

    if KIT.exists():
        shutil.rmtree(KIT)
    (KIT / "gvr").mkdir(parents=True)
    (KIT / "clr").mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        r = build_demo(Path(tmp) / "demo", log=lambda m: None)
    r["created"] = 1_767_225_600.0  # fixed time, so the fixtures are reproducible apart from ULID randomness
    rec = gvr.build_record(r, kind="demo", system="conformance-kit/example")
    (KIT / "gvr" / "valid.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    bad = json.loads(json.dumps(rec))
    bad["verdict"]["outcome"] = "PASS"
    (KIT / "gvr" / "tampered-outcome.json").write_text(json.dumps(bad, indent=1, ensure_ascii=False), encoding="utf-8")
    led = KIT / "gvr" / "ledger-valid"
    for _ in range(3):
        gvr.append(led, gvr.build_record(r, kind="demo", system="kit", previous=ledger.head(led, "kit")))
    broken = KIT / "gvr" / "ledger-pruned"
    shutil.copytree(led, broken)
    sorted(broken.glob("*.json"))[1].unlink()
    labels = Path(tempfile.mkdtemp()) / "labels.jsonl"
    append_labels(labels, [Label(key=f"item-{i}", human=i % 2, case_id=f"c{i}", run_id="r", by="annotator-1",
                                 pi=0.5, seed=7, ts=1_767_225_600.0 + i) for i in range(4)])
    clr.export(labels, KIT / "clr" / "valid.jsonl", {f"item-{i}": True for i in range(4)}, rubric_version="v1")
    lines = (KIT / "clr" / "valid.jsonl").read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[2])
    edited["human_label"] = "pass" if edited["human_label"] == "fail" else "fail"
    (KIT / "clr" / "edited-label.jsonl").write_text("\n".join([*lines[:2], json.dumps(edited), *lines[3:]]) + "\n",
                                                   encoding="utf-8")
    (KIT / "clr" / "reordered.jsonl").write_text("\n".join([lines[1], lines[0], *lines[2:]]) + "\n", encoding="utf-8")
    expected = {
        "gvr/valid.json": {"valid": True},
        "gvr/tampered-outcome.json": {"valid": False, "reason": "integrity.digest does not match the JCS digest"},
        "gvr/ledger-valid": {"valid": True},
        "gvr/ledger-pruned": {"valid": False, "reason": "previous_record_digest does not name the record before it"},
        "clr/valid.jsonl": {"valid": True},
        "clr/edited-label.jsonl": {"valid": False, "reason": "digest does not match the record"},
        "clr/reordered.jsonl": {"valid": False, "reason": "prev_label_digest does not name the record before it"},
    }
    (KIT / "expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")
    (KIT / "README.md").write_text(
        "# Conformance kit for GVR v0, the ledger and CLR v0\n\n"
        "Fixtures and the verdict a reader must give for each (`expected.json`). CalibraGate's own readers:\n\n"
        "```bash\ncg verify conformance-kit/gvr/valid.json            # exit 0\n"
        "cg verify conformance-kit/gvr/tampered-outcome.json # exit 65\n"
        "cg verify conformance-kit/gvr/ledger-pruned         # exit 65\n"
        "cg clr validate conformance-kit/clr/edited-label.jsonl  # exit 65\n```\n\n"
        "A digest is sha256 over the RFC 8785 (JCS) form of the record without `integrity.digest` and "
        "`integrity.signatures`. Regenerate with `python scripts/make_conformance_kit.py`.\n", encoding="utf-8")
    print(f"wrote {KIT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
