"""Scrub secrets and personal data from cassettes before they are committed.

Replacement is deterministic (`<EMAIL:3f2a9c>`): the same value always maps to the same token, so
replay keys, tool-argument hashes and diffs stay stable after redaction.

JSON (a response body, tool arguments, a server-sent event) is redacted value by value, never as raw text: a Unix
timestamp looks like a phone number, and replacing it inside the raw text would leave JSON that no client can parse.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .model import RunSet

BUILTIN: dict[str, str] = {
    "ANTHROPIC_KEY": r"sk-ant-[A-Za-z0-9_\-]{20,}",
    "OPENAI_KEY": r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}",
    "AWS_ACCESS_KEY": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "GITHUB_TOKEN": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "HF_TOKEN": r"\bhf_[A-Za-z0-9]{30,}\b",
    "SLACK_TOKEN": r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b",
    "GOOGLE_KEY": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "JWT": r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b",
    "BEARER": r"(?i)\bbearer\s+[A-Za-z0-9._\-~+/]{16,}=*",
    "PRIVATE_KEY": r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----",
    "EMAIL": r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    "IBAN": r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b",
    "CARD": r"\b\d(?:[ \-]?\d){12,18}\b",
    "PHONE": r"(?<![\w+])(?<!\d[\s.\-])(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{2,5}\)|\d{2,5})[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}(?![\w])(?![\s.\-]?\d)",
    "IPV4": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
}
TOKEN = re.compile(r"<[A-Z0-9_]+:[0-9a-f]{6}>")
SSE_DATA = re.compile(r"^(data:\s*)([\[{].*?)(\r?)$", re.M)
SECRET_KEYS = re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd|authorization|cookie)")


def _luhn(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if len(nums) < 13:
        return False
    total = 0
    for i, n in enumerate(reversed(nums)):
        if i % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class Redactor:
    patterns: dict[str, str] = field(default_factory=lambda: dict(BUILTIN))
    salt: str = ""
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._compiled = [(name, re.compile(rx)) for name, rx in self.patterns.items()]

    def _token(self, kind: str, value: str) -> str:
        self.counts[kind] = self.counts.get(kind, 0) + 1
        digest = hashlib.sha256((self.salt + value).encode()).hexdigest()[:6]
        return f"<{kind}:{digest}>"

    def _json(self, s: str) -> str | None:
        """`s` with its JSON string values redacted, or None if `s` is not a JSON object or array."""
        if s.lstrip()[:1] not in ("{", "["):
            return None
        try:
            doc = json.loads(s)
        except (ValueError, RecursionError):
            return None
        clean = self.value(doc)
        return s if clean == doc else json.dumps(clean, ensure_ascii=False, separators=(",", ":"))

    def text(self, s: str) -> str:
        as_json = self._json(s)
        if as_json is not None:
            return as_json
        if "data:" in s and SSE_DATA.search(s):
            return "\n".join(self._sse_line(line) for line in s.split("\n"))
        return self._plain(s)

    def _sse_line(self, line: str) -> str:
        m = SSE_DATA.match(line)
        body = self._json(m.group(2)) if m else None
        return self._plain(line) if m is None or body is None else m.group(1) + body + m.group(3)

    def _plain(self, s: str) -> str:
        for kind, rx in self._compiled:
            def repl(m: re.Match[str], kind: str = kind) -> str:
                value = m.group(0)
                if kind == "CARD" and not _luhn(value):
                    return value
                if kind == "PHONE" and sum(c.isdigit() for c in value) < 9:
                    return value
                return self._token(kind, value)

            s = rx.sub(repl, s)
        return s

    def value(self, v: Any, key: str = "") -> Any:
        if isinstance(v, str):
            if key and SECRET_KEYS.search(key) and v and not TOKEN.fullmatch(v):
                return self._token("SECRET", v)
            return self.text(v)
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if isinstance(v, dict):
            return {k: self.value(x, k) for k, x in v.items()}
        return v

    def run(self, run: RunSet) -> RunSet:
        for t in run.traces:
            t.input = self.value(t.input)
            t.expected = self.value(t.expected)
            if t.error:
                t.error = self.text(t.error)
            for s in t.spans:
                s.attributes = {k: (v if k in ("calibragate.request.hash", "calibragate.args.hash") else self.value(v, k.split(".")[-1]))
                                for k, v in s.attributes.items()}
                for e in s.events:
                    e["attributes"] = self.value(e.get("attributes") or {})
        return run


def load_patterns(path: str | None, disable: list[str] | None = None) -> dict[str, str]:
    patterns = dict(BUILTIN)
    for name in disable or []:
        patterns.pop(name.upper(), None)
    if path:
        import yaml

        with open(path, encoding="utf-8") as f:
            extra = yaml.safe_load(f) or {}
        for name, rx in (extra.get("patterns", extra) or {}).items():
            re.compile(rx)
            patterns[str(name).upper()] = rx
    return patterns
