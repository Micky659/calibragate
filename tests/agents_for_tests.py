"""Tiny deterministic agents for tests that record live runs."""

from __future__ import annotations

import itertools

_calls = itertools.count()


def always_ok(inp):
    return f"answer to {inp} ok"


def mostly_ok(inp):
    """Fails every 7th call: noisy enough that one look is rarely decisive."""
    return f"answer to {inp} {'bad' if next(_calls) % 7 == 0 else 'ok'}"


def always_bad(inp):
    return f"answer to {inp} bad"
