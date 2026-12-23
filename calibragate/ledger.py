"""The ledger: one JSON file per record (`ledger/<ULID>.json`), hash-chained per system.

Every record (a verdict, a batch of human labels, a change to the grading rules, a human override, a control-arm
run) carries `integrity.previous_record_digest`, the digest of the record before it *for the same system*, so a
history of verdicts cannot be edited, reordered or pruned without the chain showing it. Records are written once
and never rewritten; a correction is a new record.

Label batches are chained too, and a verdict that used labels names the label batch it used: the labels that a
verdict rests on were fixed before the verdict was computed (`verify` checks the order).

Signatures are optional and keyless: with `sign="sigstore"` a record is signed with Sigstore through the CI's
OIDC identity (GitHub Actions: `permissions: id-token: write`). The `regulated` profile requires them.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .model import read_json

LEDGER_VERSION = "0"
KINDS = ("verdict", "label_batch", "protocol_change", "oversight.override", "control_arm")
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


# ------------------------------------------------------------------------------------------------------------
# ULID: 48-bit millisecond time + 80 random bits, Crockford base32; lexicographic order = creation order
# ------------------------------------------------------------------------------------------------------------
_last: list[int] = [0, 0]


def new_ulid(ms: int | None = None) -> str:
    """A ULID. Monotonic within one process: two ULIDs in the same millisecond still sort in creation order."""
    t = int(time.time() * 1000) if ms is None else ms
    if t == _last[0]:
        r = _last[1] + 1
    else:
        r = int.from_bytes(secrets.token_bytes(10), "big")
    _last[0], _last[1] = t, r
    n = (t << 80) | (r & ((1 << 80) - 1))
    return "".join(_CROCKFORD[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


def ulid_time(ulid: str) -> float:
    n = 0
    for ch in ulid[:10]:
        n = n * 32 + _CROCKFORD.index(ch)
    return n / 1000


def is_ulid(s: str) -> bool:
    return len(s) == 26 and all(c in _CROCKFORD for c in s)


# ------------------------------------------------------------------------------------------------------------
# reading and chaining
# ------------------------------------------------------------------------------------------------------------
def system_of(record: dict[str, Any]) -> str:
    return str(record.get("system") or (record.get("subject") or {}).get("repository") or "local")


def _digest(record: dict[str, Any]) -> str:
    from .gvr import digest

    return digest(record)


def records(directory: str | Path, system: str | None = None) -> list[dict[str, Any]]:
    """Records in chain order per system (each one's previous_record_digest names the one before it). Records that
    do not link (a fork or a break) follow in ULID order, so `verify` reports them."""
    d = Path(directory)
    if not d.exists():
        return []
    recs: list[dict[str, Any]] = []
    for p in sorted(d.glob("*.json")):
        if p.name.endswith(".sigstore.json"):  # a signature, not a record
            continue
        try:
            r = read_json(p)
        except ValueError:
            continue
        if isinstance(r, dict) and (system is None or system_of(r) == system):
            r.setdefault("_path", str(p))
            recs.append(r)
    recs.sort(key=lambda r: (str(r.get("id", "")) if is_ulid(str(r.get("id", ""))) else
                             str(r.get("created_at") or r.get("created") or ""), str(r.get("id", ""))))
    out: list[dict[str, Any]] = []
    for sysname in dict.fromkeys(system_of(r) for r in recs):
        mine = [r for r in recs if system_of(r) == sysname]
        by_prev: dict[Any, list[dict[str, Any]]] = {}
        for r in mine:
            by_prev.setdefault((r.get("integrity") or {}).get("previous_record_digest"), []).append(r)
        seen: set[int] = set()
        prev: Any = None
        while by_prev.get(prev):
            nxt = by_prev[prev].pop(0)
            if id(nxt) in seen:
                break
            out.append(nxt)
            seen.add(id(nxt))
            prev = (nxt.get("integrity") or {}).get("digest")
        out += [r for r in mine if id(r) not in seen]
    return out


def head(directory: str | Path, system: str = "local") -> str | None:
    recs = records(directory, system)
    return recs[-1]["integrity"]["digest"] if recs else None


def _strip(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k != "_path"}


def write(directory: str | Path, record: dict[str, Any]) -> Path:
    """Write a finished record as `<ULID>.json`; refuses to overwrite (records are append-only)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rid = str(record["id"])
    path = d / f"{rid}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists: ledger records are never rewritten")
    path.write_text(json.dumps(_strip(record), indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def event(directory: str | Path, kind: str, system: str, body: dict[str, Any], actor: str | None = None,
          sign: str | None = None) -> tuple[dict[str, Any], Path]:
    """Append a non-verdict event to the system's chain."""
    if kind not in KINDS or kind == "verdict":
        raise ValueError(f"unknown event kind {kind!r}; one of {', '.join(k for k in KINDS if k != 'verdict')}")
    from .gvr import _clean

    rid = new_ulid()
    rec: dict[str, Any] = {
        "ledger_version": LEDGER_VERSION, "id": rid, "kind": kind, "system": system,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ulid_time(rid))),
        "actor": actor or os.environ.get("GITHUB_ACTOR") or "local",
        "body": body,
        "integrity": {"canonicalization": "RFC 8785 (JCS)", "algorithm": "sha256",
                      "previous_record_digest": head(directory, system), "digest": "", "signatures": []},
    }
    rec = _clean(rec)
    rec["integrity"]["digest"] = _digest(rec)
    path = write(directory, rec)
    if sign:
        sig = sign_file(path, sign)
        if sig:  # the signature covers the file; it is kept next to it, never inside the digest
            rec["integrity"]["signatures"].append(sig)
    return rec, path


def verify(directory: str | Path, identity: str | None = None) -> list[str]:
    """Problems: an edited record, a broken or forked chain, a verdict that names labels recorded after it, or a
    signature that does not verify: by `identity` (a workflow, as it appears in the certificate), or by any workflow of
    the repository the record names. Signatures are skipped when the sigstore client is missing (`unchecked`)."""
    from .gvr import verify as verify_record

    problems: list[str] = []
    prev: dict[str, Any] = {}
    label_batches: dict[str, int] = {}
    for i, r in enumerate(records(directory)):
        s = system_of(r)
        rid = r.get("id")
        if not verify_record(_strip(r)):
            problems.append(f"{rid}: digest does not match its contents (edited?)")
        if (r.get("integrity") or {}).get("previous_record_digest") != prev.get(s):
            problems.append(f"{rid}: previous_record_digest does not match the record before it in system {s!r}")
        prev[s] = (r.get("integrity") or {}).get("digest")
        if r.get("kind") == "label_batch":
            label_batches[str((r.get("body") or {}).get("batch_digest"))] = i
        used = ((r.get("evidence") or {}).get("labels") or {}).get("batch_digest")
        if r.get("kind") != "label_batch" and used and used not in label_batches:
            problems.append(f"{rid}: uses label batch {used[:19]}… that is not recorded before it")
        path = Path(str(r.get("_path", "")))
        bundle = path.with_suffix(".sigstore.json")
        if bundle.exists() and verify_signature(path, bundle, identity, repository=s) is False:
            problems.append(f"{rid}: the signature does not verify for {identity or 'a workflow of ' + s}")
    return problems


def signatures(directory: str | Path) -> tuple[int, str | None]:
    """How many signature bundles there are, and why they cannot be checked here (None if they can)."""
    n = len(list(Path(directory).glob("*.sigstore.json")))
    has = shutil.which("sigstore") or _has_module("sigstore")
    return n, None if has or not n else "the sigstore client is not installed: pip install 'calibragate[sign]'"


# ------------------------------------------------------------------------------------------------------------
# label batches: the labels a verdict rests on are fixed (hash-chained) before the verdict
# ------------------------------------------------------------------------------------------------------------
def label_batch_digest(labels_path: str | Path, previous: str | None) -> tuple[str, int]:
    """sha256 over (previous batch digest, then each label line in canonical JSON, sorted)."""
    import hashlib

    from .gvr import canonicalize

    lines = []
    for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            lines.append(canonicalize(json.loads(line)))
    h = hashlib.sha256((previous or "").encode())
    for line in sorted(lines):
        h.update(b"\n" + line.encode("utf-8"))
    return "sha256:" + h.hexdigest(), len(lines)


def record_labels(directory: str | Path, system: str, labels_path: str | Path, rubric_version: str | None = None,
                  sign: str | None = None) -> dict[str, Any]:
    """Chain the current labels file as a batch, unless the newest batch already has exactly these labels."""
    prior = [r for r in records(directory, system) if r.get("kind") == "label_batch"]
    prev = (prior[-1]["body"]["batch_digest"]) if prior else None
    d, n = label_batch_digest(labels_path, prev)
    if prior:
        same, _ = label_batch_digest(labels_path, prior[-1]["body"].get("previous_batch"))
        if same == prev:
            return prior[-1]
    rec, _ = event(directory, "label_batch", system, {"labels_file": str(labels_path), "count": n,
                                                      "batch_digest": d, "previous_batch": prev,
                                                      "rubric_version": rubric_version}, sign=sign)
    return rec


# ------------------------------------------------------------------------------------------------------------
# protocol changes and overrides (ISO/IEC 42001 A.6.2.5-style change records; pointers, not claims)
# ------------------------------------------------------------------------------------------------------------
def protocol_change(directory: str | Path, system: str, before: str | None, after: str, reasons: list[str],
                    approved_by: str, rationale: str, sign: str | None = None) -> dict[str, Any]:
    rec, _ = event(directory, "protocol_change", system,
                   {"protocol_digest_before": before, "protocol_digest_after": after, "reasons": reasons,
                    "approved_by": approved_by, "rationale": rationale}, actor=approved_by, sign=sign)
    return rec


def override(directory: str | Path, system: str, verdict_id: str, outcome: str, evidence_key: str, by: str,
             reason: str, sign: str | None = None) -> dict[str, Any]:
    rec, _ = event(directory, "oversight.override", system,
                   {"verdict_id": verdict_id, "overridden_outcome": outcome, "evidence_key": evidence_key,
                    "reason": reason, "by": by}, actor=by, sign=sign)
    return rec


# ------------------------------------------------------------------------------------------------------------
# signing: Sigstore keyless (OIDC). Never a homemade signature.
# ------------------------------------------------------------------------------------------------------------
def signing_available() -> str | None:
    """Why signing cannot run here, or None if it can."""
    if not (shutil.which("sigstore") or _has_module("sigstore")):
        return "the sigstore client is not installed (pip install sigstore)"
    if not (os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL") or os.environ.get("SIGSTORE_ID_TOKEN")):
        return ("no OIDC identity: in GitHub Actions grant `permissions: id-token: write`; elsewhere set "
                "SIGSTORE_ID_TOKEN")
    return None


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _sigstore_cmd() -> list[str]:
    exe = shutil.which("sigstore")
    return [exe] if exe else [sys.executable, "-m", "sigstore"]


def sign_file(path: str | Path, mode: str = "sigstore") -> dict[str, Any] | None:
    """Sign a ledger file with Sigstore; writes `<file>.sigstore.json` next to it. Returns None when signing is not
    possible (the caller decides whether that blocks; the `regulated` profile does)."""
    if mode != "sigstore":
        raise ValueError("the only signing mode is 'sigstore' (keyless, OIDC)")
    why = signing_available()
    if why:
        print(f"calibragate: {Path(path).name} is not signed: {why}", file=sys.stderr)
        return None
    p = Path(path)
    bundle = p.with_suffix(".sigstore.json")
    out = subprocess.run([*_sigstore_cmd(), "sign", "--bundle", str(bundle), str(p)], capture_output=True, text=True)
    if out.returncode != 0:
        tail = (out.stderr or out.stdout).strip().splitlines()[-1:] or ["no output"]
        print(f"calibragate: {p.name} is not signed: sigstore failed ({tail[0][:300]})", file=sys.stderr)
        return None
    return {"type": "sigstore-bundle", "bundle": bundle.name}


GITHUB_ISSUER = "https://token.actions.githubusercontent.com"


def verify_signature(path: str | Path, bundle: str | Path, identity: str | None = None, issuer: str = GITHUB_ISSUER,
                     repository: str | None = None) -> bool | None:
    """True or False, or None when it cannot be checked (no client, or no signer to check against).

    With `identity` the certificate must name exactly that workflow and `issuer`; without it, any GitHub Actions
    workflow of `repository` ("owner/name") counts. A signature that proves nothing about *who* signed is worthless,
    so there is no third way."""
    if not (shutil.which("sigstore") or _has_module("sigstore")):
        return None
    if identity:
        who = ["identity", "--cert-identity", identity, "--cert-oidc-issuer", issuer]
    elif repository and repository.count("/") == 1:
        who = ["github", "--repository", repository]
    else:
        return None
    cmd = [*_sigstore_cmd(), "verify", *who, "--bundle", str(bundle), str(path)]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0
