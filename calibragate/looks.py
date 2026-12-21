"""Counting looks at a change by the evidence they saw, not by how often CI ran.

Look-spending (α_k = α·2/(k(k+1))) exists so that re-trying until green cannot turn a fixed error rate into a
lottery. But a re-run of the same job replays the same recording, reads the same labels and the same cached grader
verdicts: it is the same look, and it must get the same α and therefore the same verdict. Only new evidence (a new
recording, new labels, new grader verdicts, or different rules) opens a new look.

The evidence key is a digest of exactly those inputs. The state (the ordered list of keys already seen for one
change) lives wherever the caller can keep it between runs: the hidden marker in the sticky PR comment (no extra
permissions), the verdict ledger, or a plain JSON file.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

STATE_RE = re.compile(r"<!--\s*calibragate:state\s+(\{.*?\})\s*-->", re.S)


def _file_digest(path: str | Path | None) -> str:
    if not path:
        return "-"
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evidence_key(baseline: str | Path, candidate: str | Path, *, labels: str | Path | None = None,
                 judgments: str | Path | None = None, protocol_digest: str | None = None) -> str:
    """Digest of everything a verdict depends on. Same key, same look.

    The grader's verdict cache is deliberately left out: it is a memo of the grader the protocol digest already pins,
    and the first run fills it, so including it would give an identical re-run a new key (a new look, and an expired
    acceptance). Edits to cached verdicts are caught by protocol anchoring instead. `judgments` is accepted for
    backwards compatibility and ignored."""
    del judgments
    parts = {"baseline": _file_digest(baseline), "candidate": _file_digest(candidate), "labels": _file_digest(labels),
             "protocol": protocol_digest or "-"}
    return "ev_" + hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:20]


def look_for(key: str, seen: Iterable[str]) -> tuple[int, list[str]]:
    """The look number for `key` given the keys seen before (in order), and the updated list. A key seen before
    keeps its original look number, so a re-run reproduces its verdict exactly."""
    order: list[str] = []
    for k in seen:
        if k and k not in order:
            order.append(k)
    if key in order:
        return order.index(key) + 1, order
    order.append(key)
    return len(order), order


def read_state(text: str | None) -> dict[str, Any]:
    """State embedded in a previous comment (or any text); empty when there is none or it is unreadable."""
    if not text:
        return {}
    m = STATE_RE.search(text)
    if not m:
        return {}
    try:
        state = json.loads(m.group(1))
    except ValueError:
        return {}
    return state if isinstance(state, dict) else {}


def state_marker(state: dict[str, Any]) -> str:
    return f"<!-- calibragate:state {json.dumps(state, sort_keys=True, separators=(',', ':'))} -->"


def read_state_file(path: str | Path | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if text.lstrip().startswith("{"):
        try:
            data = json.loads(text)
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}
    return read_state(text)
