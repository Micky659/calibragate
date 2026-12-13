"""Align the spans of two runs of the same case, so they can be diffed, patched into each other and blamed.

Spans are first matched by address (the `label#k` path, stable across re-executions). What remains is matched
by a longest-common-subsequence over the depth-first label sequence, which absorbs inserted or dropped
steps (an extra retry, a skipped tool) without shifting every later span.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model import Span, Trace, canonical_json, text_of


@dataclass
class Pair:
    base: Span | None
    cand: Span | None
    base_addr: str | None
    cand_addr: str | None
    status: str  # same | changed | added | removed
    depth: int = 0

    @property
    def label(self) -> str:
        span = self.cand or self.base
        return span.label if span else ""

    @property
    def site(self) -> str:
        """Address without occurrence counters: groups the same step across cases."""
        addr = self.cand_addr or self.base_addr or ""
        return "/".join(seg.split("#")[0] for seg in addr.split("/"))


def _norm(value: Any) -> str:
    return " ".join(text_of(value).split()) if not isinstance(value, (dict, list)) or value is None \
        else canonical_json(value)


def same_output(a: Span, b: Span) -> bool:
    return _norm(a.output) == _norm(b.output) and a.status == b.status


def same_io(a: Span, b: Span) -> bool:
    """A step 'changed' if what went in (e.g. an edited prompt) or what came out differs."""
    return same_output(a, b) and _norm(a.input) == _norm(b.input)


def align(base: Trace, cand: Trace) -> list[Pair]:
    b_addr, c_addr = base.addresses(), cand.addresses()
    b_rev = {id(s): a for a, s in b_addr.items()}
    c_rev = {id(s): a for a, s in c_addr.items()}
    b_seq = [(s, d) for s, d in base.walk()]
    c_seq = [(s, d) for s, d in cand.walk()]
    matched_b: dict[int, Span] = {}
    for addr, cs in c_addr.items():
        bs = b_addr.get(addr)
        if bs is not None:
            matched_b[id(cs)] = bs
    used_b = {id(s) for s in matched_b.values()}
    # LCS over the unmatched remainder, by label
    rb = [(s, d) for s, d in b_seq if id(s) not in used_b]
    rc = [(s, d) for s, d in c_seq if id(s) not in matched_b]
    n, m = len(rb), len(rc)
    if n and m and n * m <= 4_000_000:
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            for j in range(m - 1, -1, -1):
                dp[i][j] = dp[i + 1][j + 1] + 1 if rb[i][0].label == rc[j][0].label else max(dp[i + 1][j], dp[i][j + 1])
        i = j = 0
        while i < n and j < m:
            if rb[i][0].label == rc[j][0].label:
                matched_b[id(rc[j][0])] = rb[i][0]
                used_b.add(id(rb[i][0]))
                i += 1
                j += 1
            elif dp[i + 1][j] >= dp[i][j + 1]:
                i += 1
            else:
                j += 1
    pairs: list[Pair] = []
    # walk candidate order; splice removed baseline spans in before the next matched span
    b_pos = {id(s): k for k, (s, _) in enumerate(b_seq)}
    emitted_b: set[int] = set()
    next_b = 0

    def flush_until(limit: int) -> None:
        nonlocal next_b
        while next_b < limit:
            s, d = b_seq[next_b]
            if id(s) not in used_b and id(s) not in emitted_b:
                pairs.append(Pair(s, None, b_rev[id(s)], None, "removed", d))
                emitted_b.add(id(s))
            next_b += 1

    for cs, d in c_seq:
        bs = matched_b.get(id(cs))
        if bs is not None:
            flush_until(b_pos[id(bs)])
            status = "same" if same_io(bs, cs) else "changed"
            pairs.append(Pair(bs, cs, b_rev[id(bs)], c_rev[id(cs)], status, d))
            emitted_b.add(id(bs))
        else:
            pairs.append(Pair(None, cs, None, c_rev[id(cs)], "added", d))
    flush_until(len(b_seq))
    return pairs


def first_divergence(pairs: list[Pair]) -> Pair | None:
    """Earliest *leaf* difference: a changed, added or removed span with no differing span inside it.
    (Every ancestor of a change differs too, so the root-most difference says nothing.)"""
    diff = [p for p in pairs if p.status != "same" and p.depth > 0]
    addrs = [p.cand_addr or p.base_addr or "" for p in diff]
    leaves = [p for p in diff if not any(a.startswith((p.cand_addr or p.base_addr or "") + "/") for a in addrs)]
    if not leaves:
        return None

    def start(p: Pair) -> int:
        span = p.cand or p.base
        return span.start_ns if span else 0

    return min(leaves, key=start)


def depends_on(later: Span, earlier: Span, min_overlap: int = 6) -> bool:
    """Heuristic data dependency: does a distinctive chunk of `earlier`'s output appear in `later`'s input?"""
    out = text_of(earlier.output)
    inp = text_of(later.input)
    if not out or not inp:
        return False
    words = out.split()
    if len(words) < min_overlap:
        return " ".join(words) in inp
    for k in range(0, len(words) - min_overlap + 1, max(1, min_overlap // 2)):
        if " ".join(words[k:k + min_overlap]) in inp:
            return True
    return False
