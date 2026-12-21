"""Content-addressed recording store: recordings live outside the pull request, keyed by what produced them.

Layout (the `cassette/2` profile: one OTLP-JSON document per case and repeat)::

    objects/sha256/<digest>                         response bodies and other large values, redacted on write
    runs/<agent_fingerprint>/<case_id>/<repeat>.otlp.json
    index/<agent_fingerprint>.json                  which cases and repeats exist, label, metadata

`agent_fingerprint` hashes the git tree of the agent's tracked files, the model IDs, the non-protocol config and the
CalibraGate version, so a baseline is found by *what the agent was*, not by a file someone committed. Backends:

* `branch` (default): an orphan branch `calibragate/data` in the same repository, written with git plumbing (no
  checkout, no working-tree changes). Push it with `git push origin calibragate/data`.
* `dir:<path>`: a plain directory (tests, local work).
* `artifacts`: a directory the GitHub Action uploads and downloads as a workflow artifact (no `contents: write`).
* `s3://bucket/prefix` (needs `boto3`) and `oci://registry/repo` (needs the `oras` CLI): shared team stores.

Load a stored run anywhere a run file is accepted: `store://<agent_fingerprint>` (backend from `CALIBRAGATE_STORE`,
default `branch`) or `store://<agent_fingerprint>?backend=dir:evals/store`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from . import __version__
from .model import RunSet, Trace

PROFILE = "calibragate.cassette/2"
CHUNKS = "calibragate.response.chunks"
OBJECT = "calibragate.response.object"
DEFAULT_BRANCH = "calibragate/data"


class StoreError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------------------------------------
class Backend(Protocol):
    name: str

    def read(self, path: str) -> bytes | None: ...

    def write_many(self, files: dict[str, bytes], message: str) -> None: ...

    def list(self, prefix: str) -> list[str]: ...


class DirBackend:
    name = "dir"

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def read(self, path: str) -> bytes | None:
        p = self.root / path
        return p.read_bytes() if p.is_file() else None

    def write_many(self, files: dict[str, bytes], message: str = "") -> None:
        for path, data in files.items():
            p = self.root / path
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():  # content-addressed objects never change; runs are written once per fingerprint
                p.write_bytes(data)
            elif not path.startswith("objects/"):
                p.write_bytes(data)

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)).replace("\\", "/") for p in base.rglob("*") if p.is_file())


class ArtifactsBackend(DirBackend):
    """A directory the GitHub Action moves as a workflow artifact (`actions/upload-artifact`)."""

    name = "artifacts"

    def __init__(self, root: str | Path | None = None):
        super().__init__(root or os.environ.get("CALIBRAGATE_ARTIFACT_DIR") or
                         Path(os.environ.get("RUNNER_TEMP", ".calibragate")) / "calibragate-store")


class BranchBackend:
    """An orphan branch, written with plumbing so the working tree and current branch are never touched."""

    name = "branch"

    def __init__(self, repo: str | Path = ".", branch: str = DEFAULT_BRANCH):
        self.repo = Path(repo)
        self.branch = branch
        self.ref = f"refs/heads/{branch}"

    def _git(self, *args: str, data: bytes | None = None, env: dict[str, str] | None = None,
             check: bool = True) -> bytes:
        r = subprocess.run(["git", *args], cwd=self.repo, input=data, capture_output=True,
                           env={**os.environ, **(env or {})}, timeout=120)
        if check and r.returncode != 0:
            raise StoreError(f"git {' '.join(args[:2])} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
        return r.stdout

    def _head(self) -> str | None:
        out = self._git("rev-parse", "--verify", "-q", self.ref, check=False).decode().strip()
        return out or None

    def read(self, path: str) -> bytes | None:
        if not self._head():
            return None
        r = subprocess.run(["git", "cat-file", "blob", f"{self.ref}:{path}"], cwd=self.repo, capture_output=True,
                           timeout=60)
        return r.stdout if r.returncode == 0 else None

    def list(self, prefix: str) -> list[str]:
        if not self._head():
            return []
        out = self._git("ls-tree", "-r", "--name-only", self.ref, "--", prefix).decode()
        return [line for line in out.splitlines() if line]

    def write_many(self, files: dict[str, bytes], message: str = "calibragate: store recordings") -> None:
        parent = self._head()
        with tempfile.TemporaryDirectory() as tmp:
            env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            if not self._git("config", "user.name", check=False).strip():
                env.update(GIT_AUTHOR_NAME="calibragate", GIT_AUTHOR_EMAIL="calibragate@users.noreply.github.com",
                           GIT_COMMITTER_NAME="calibragate",
                           GIT_COMMITTER_EMAIL="calibragate@users.noreply.github.com")
            if parent:
                self._git("read-tree", parent, env=env)
            for path, data in sorted(files.items()):
                sha = self._git("hash-object", "-w", "--stdin", data=data).decode().strip()
                self._git("update-index", "--add", "--cacheinfo", f"100644,{sha},{path}", env=env)
            tree = self._git("write-tree", env=env).decode().strip()
            args = ["commit-tree", tree, "-m", message] + (["-p", parent] if parent else [])
            commit = self._git(*args, env=env).decode().strip()
            self._git("update-ref", self.ref, commit, *([parent] if parent else []))

    def pull(self, remote: str = "origin") -> bool:
        r = subprocess.run(["git", "fetch", remote, f"+{self.ref}:{self.ref}"], cwd=self.repo, capture_output=True,
                           timeout=300)
        return r.returncode == 0

    def push(self, remote: str = "origin") -> None:
        self._git("push", remote, f"{self.ref}:{self.ref}")


class S3Backend:
    name = "s3"

    def __init__(self, uri: str):
        try:
            import boto3
        except ImportError as exc:
            raise StoreError("the s3:// store needs boto3: pip install 'calibragate[s3]'") from exc
        u = urlparse(uri)
        self.bucket, self.prefix = u.netloc, u.path.strip("/")
        self.s3 = boto3.client("s3")

    def _key(self, path: str) -> str:
        return f"{self.prefix}/{path}" if self.prefix else path

    def read(self, path: str) -> bytes | None:
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=self._key(path))["Body"].read()
        except Exception:  # NoSuchKey and friends
            return None

    def write_many(self, files: dict[str, bytes], message: str = "") -> None:
        for path, data in files.items():
            self.s3.put_object(Bucket=self.bucket, Key=self._key(path), Body=data)

    def list(self, prefix: str) -> list[str]:
        out, token = [], None
        while True:
            kw: dict[str, Any] = {"Bucket": self.bucket, "Prefix": self._key(prefix)}
            if token:
                kw["ContinuationToken"] = token
            page = self.s3.list_objects_v2(**kw)
            out += [o["Key"][len(self.prefix) + 1 if self.prefix else 0:] for o in page.get("Contents", [])]
            token = page.get("NextContinuationToken")
            if not token:
                return sorted(out)


class OCIBackend(DirBackend):
    """A local mirror synced with an OCI registry by the `oras` CLI (experimental): `pull()` then read, write then
    `push()`. One artifact tag per store snapshot."""

    name = "oci"

    def __init__(self, uri: str, cache: str | Path | None = None):
        if not shutil.which("oras"):
            raise StoreError("the oci:// store needs the oras CLI (https://oras.land) on PATH")
        self.ref = uri[len("oci://"):]
        super().__init__(cache or Path(tempfile.gettempdir()) / "calibragate-oci" /
                         hashlib.sha256(self.ref.encode()).hexdigest()[:12])

    def pull(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["oras", "pull", self.ref, "-o", str(self.root)], check=False, capture_output=True)

    def push(self) -> None:
        files = [p for p in self.list("")]
        subprocess.run(["oras", "push", self.ref, *files], cwd=self.root, check=True, capture_output=True)


def open_backend(spec: str | None = None, repo: str | Path = ".") -> Backend:
    spec = spec or os.environ.get("CALIBRAGATE_STORE") or "branch"
    if spec == "branch" or spec.startswith("branch:"):
        return BranchBackend(repo, spec.split(":", 1)[1] if ":" in spec else DEFAULT_BRANCH)
    if spec == "artifacts" or spec.startswith("artifacts:"):
        return ArtifactsBackend(spec.split(":", 1)[1] if ":" in spec else None)
    if spec.startswith("s3://"):
        return S3Backend(spec)
    if spec.startswith("oci://"):
        return OCIBackend(spec)
    return DirBackend(spec[4:] if spec.startswith("dir:") else spec)


# ----------------------------------------------------------------------------------------------------------------
# Fingerprints
# ----------------------------------------------------------------------------------------------------------------
def agent_fingerprint(paths: Iterable[str] = (".",), models: Iterable[str] = (), config: Any = None,
                      repo: str | Path = ".") -> str:
    """`af_` + 16 hex: the git tree of the agent's tracked files (blob IDs, so uncommitted edits count once staged
    or committed), model IDs, the non-protocol config and the CalibraGate version."""
    h = hashlib.sha256()
    paths = list(paths)
    r = subprocess.run(["git", "ls-files", "-s", "--", *paths], cwd=repo, capture_output=True, timeout=60)
    if r.returncode == 0 and r.stdout.strip():
        h.update(r.stdout)
        dirty = subprocess.run(["git", "diff", "--no-ext-diff", "--", *paths], cwd=repo, capture_output=True,
                               timeout=60)
        h.update(dirty.stdout)  # unstaged edits change the fingerprint too
    else:  # not a git checkout: hash the files themselves
        for root in paths:
            for p in sorted(Path(repo, root).rglob("*.py")) if Path(repo, root).is_dir() else [Path(repo, root)]:
                if p.is_file():
                    h.update(str(p.relative_to(repo)).encode())
                    h.update(p.read_bytes())
    h.update(json.dumps(sorted(models)).encode())
    h.update(json.dumps(config, sort_keys=True, default=str).encode())
    h.update(__version__.split(".")[0].encode())  # recordings are valid across patch releases, not majors
    return "af_" + h.hexdigest()[:16]


# ----------------------------------------------------------------------------------------------------------------
# The store
# ----------------------------------------------------------------------------------------------------------------
class Store:
    def __init__(self, backend: Backend | str | None = None, redact: bool = True):
        self.backend = backend if backend is not None and not isinstance(backend, str) else open_backend(backend)
        self.redact = redact

    # objects ------------------------------------------------------------------------------------------------
    def _object(self, data: bytes, pending: dict[str, bytes]) -> str:
        if self.redact:
            from .redact import Redactor

            try:
                data = Redactor().text(data.decode("utf-8")).encode("utf-8")
            except UnicodeDecodeError:
                pass
        digest = hashlib.sha256(data).hexdigest()
        pending[f"objects/sha256/{digest}"] = data
        return f"sha256:{digest}"

    def get_object(self, digest: str) -> bytes:
        data = self.backend.read(f"objects/sha256/{digest.split(':', 1)[-1]}")
        if data is None:
            raise StoreError(f"object {digest} is missing from the {self.backend.name} store")
        if hashlib.sha256(data).hexdigest() != digest.split(":", 1)[-1]:
            raise StoreError(f"object {digest} is corrupt (content does not match its address)")
        return data

    # runs -----------------------------------------------------------------------------------------------------
    def put_run(self, run: RunSet, fingerprint: str, message: str | None = None) -> dict[str, Any]:
        from .otel import export_otlp

        pending: dict[str, bytes] = {}
        cases: dict[str, list[int]] = {}
        for t in run.traces:
            t2 = Trace.from_dict(json.loads(json.dumps(t.to_dict(), default=str)))
            for s in t2.spans:
                chunks = s.attributes.pop(CHUNKS, None)
                if chunks is not None:
                    s.attributes[OBJECT] = self._object(json.dumps(chunks).encode("utf-8"), pending)
                s.attributes["calibragate.case.id"] = t.case_id
                s.attributes["calibragate.case.repeat"] = t.repeat
            doc = export_otlp(RunSet(label=run.label, traces=[t2]))
            doc["calibragate"] = {"profile": PROFILE, "case_id": t.case_id, "repeat": t.repeat,
                                  "input": t.input, "expected": t.expected, "tags": t.tags, "error": t.error}
            pending[f"runs/{fingerprint}/{_safe(t.case_id)}/{t.repeat}.otlp.json"] = \
                json.dumps(doc, sort_keys=True).encode("utf-8")
            cases.setdefault(t.case_id, []).append(t.repeat)
        index = {"profile": PROFILE, "agent_fingerprint": fingerprint, "label": run.label,
                 "meta": json.loads(json.dumps(run.meta, default=str)), "calibragate_version": __version__,
                 "cases": {k: sorted(v) for k, v in sorted(cases.items())}}
        pending[f"index/{fingerprint}.json"] = json.dumps(index, sort_keys=True, indent=1).encode("utf-8")
        self.backend.write_many(pending, message or f"calibragate: {len(run.traces)} runs for {fingerprint}")
        return index

    def index(self, fingerprint: str) -> dict[str, Any] | None:
        raw = self.backend.read(f"index/{fingerprint}.json")
        return json.loads(raw) if raw else None

    def fingerprints(self) -> list[str]:
        return [p[len("index/"):-len(".json")] for p in self.backend.list("index") if p.endswith(".json")]

    def get_run(self, fingerprint: str, label: str | None = None) -> RunSet:
        from .otel import import_otlp

        idx = self.index(fingerprint)
        if idx is None:
            have = ", ".join(self.fingerprints()[:8]) or "none"
            raise StoreError(f"no recording for {fingerprint} in the {self.backend.name} store (have: {have})")
        run = RunSet(label=label or idx.get("label") or fingerprint, meta={**idx.get("meta", {}),
                                                                           "agent_fingerprint": fingerprint})
        for case_id, repeats in idx["cases"].items():
            for r in repeats:
                raw = self.backend.read(f"runs/{fingerprint}/{_safe(case_id)}/{r}.otlp.json")
                if raw is None:
                    raise StoreError(f"{fingerprint}: run {case_id}#{r} is listed but missing")
                doc = json.loads(raw)
                extra = doc.get("calibragate", {})
                traces = import_otlp(doc, run.label).traces
                for t in traces:
                    t.case_id, t.repeat = extra.get("case_id", t.case_id), int(extra.get("repeat", t.repeat))
                    t.input, t.expected = extra.get("input", t.input), extra.get("expected", t.expected)
                    t.tags, t.error = list(extra.get("tags") or t.tags), extra.get("error")
                    for s in t.spans:
                        digest = s.attributes.pop(OBJECT, None)
                        if digest:
                            s.attributes[CHUNKS] = json.loads(self.get_object(str(digest)))
                    run.traces.append(t)
        return run


def _safe(case_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(case_id))[:120] or "_"


def load_uri(uri: str, label: str | None = None) -> RunSet:
    """`store://<fingerprint>[?backend=...]` -> the stored run."""
    u = urlparse(uri)
    fp = u.netloc or u.path.strip("/")
    backend: str | None = (parse_qs(u.query).get("backend") or [""])[0] or None
    return Store(backend).get_run(fp, label)
