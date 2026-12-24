"""Content-addressed recording store: recordings live outside the pull request, keyed by what produced them.

Layout (the `cassette/2` profile: one OTLP-JSON document per case and repeat)::

    objects/sha256/<digest>                         response bodies and other large values, redacted on write
    runs/<agent_fingerprint>/<case_id>/<repeat>.otlp.json
    index/<agent_fingerprint>.json                  which cases and repeats exist, label, metadata

`agent_fingerprint` hashes the content of the agent's files, the model IDs, the non-protocol config and the CalibraGate
version, so a recording is found by *what the agent was*.

A **pointer file** (`cg x store put RUN --ref evidence/run.ref`) is what a pull request commits instead of the recording:
one line, `store://<fingerprint>?digest=sha256:...`. The digest covers the index, and the index covers every run, so
whoever can write to the store still cannot change the recording a protected branch points to. Re-recording the same
agent keeps the older recording readable, because runs are also stored as objects. The verdict ledger can live in the
same place, under `ledger/`. Backends:

* `branch` (default): an orphan branch `calibragate/data` in the same repository, written with git plumbing (no
  checkout, no working-tree changes). Push it with `git push origin calibragate/data`.
* `dir:<path>`: a plain directory (tests, local work).
* `artifacts`: a directory the GitHub Action uploads and downloads as a workflow artifact (no `contents: write`).
* `s3://bucket/prefix` (needs `boto3`) and `oci://registry/repo` (needs the `oras` CLI): shared team stores.

Load a stored run anywhere a run file is accepted: `store://<agent_fingerprint>` (backend from `CALIBRAGATE_STORE`,
default `branch`), `store://<agent_fingerprint>?backend=dir:evals/store`, or the path of a pointer file.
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


class StoreConflict(RuntimeError):
    """Someone else pushed to the store first: pull and try again."""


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
        """The local branch, or origin's copy of it (a CI checkout only has the remote-tracking one)."""
        for ref in (self.ref, f"refs/remotes/origin/{self.branch}"):
            out = self._git("rev-parse", "--verify", "-q", ref, check=False).decode().strip()
            if out:
                return out
        return None

    def read(self, path: str) -> bytes | None:
        return self.read_many([path]).get(path)

    def read_many(self, paths: Iterable[str]) -> dict[str, bytes]:
        """Many files with one git process (a recording has hundreds)."""
        paths, head = list(paths), self._head()
        if not paths or not head:
            return {}
        raw = self._git("cat-file", "--batch", data="".join(f"{head}:{p}\n" for p in paths).encode("utf-8"))
        out: dict[str, bytes] = {}
        pos = 0
        for p in paths:
            end = raw.index(b"\n", pos)
            header = raw[pos:end].split(b" ")
            pos = end + 1
            if len(header) == 3 and header[1] == b"blob":
                size = int(header[2])
                out[p] = raw[pos:pos + size]
                pos += size + 1
        return out

    def list(self, prefix: str) -> list[str]:
        head = self._head()
        if not head:
            return []
        out = self._git("ls-tree", "-r", "-z", "--full-tree", "--name-only", head, "--", prefix).decode()
        return [line for line in out.split("\0") if line]

    def write_many(self, files: dict[str, bytes], message: str = "calibragate: store recordings") -> None:
        parent = self._head()
        local = self._git("rev-parse", "--verify", "-q", self.ref, check=False).decode().strip()
        with tempfile.TemporaryDirectory() as tmp:
            env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            if not self._git("config", "user.name", check=False).strip():
                env.update(GIT_AUTHOR_NAME="calibragate", GIT_AUTHOR_EMAIL="calibragate@users.noreply.github.com",
                           GIT_COMMITTER_NAME="calibragate",
                           GIT_COMMITTER_EMAIL="calibragate@users.noreply.github.com")
            if parent:
                self._git("read-tree", parent, env=env)
            items = sorted(files.items())
            blobs = Path(tmp) / "blobs"
            blobs.mkdir()
            for i, (_, data) in enumerate(items):
                (blobs / str(i)).write_bytes(data)
            names = "".join(f"{(blobs / str(i)).as_posix()}\n" for i in range(len(items)))
            shas = self._git("hash-object", "-w", "--no-filters", "--stdin-paths", data=names.encode("utf-8")).split()
            info = "".join(f"100644 {sha.decode()}\t{path}\0" for (path, _), sha in zip(items, shas, strict=True))
            self._git("update-index", "--add", "-z", "--index-info", data=info.encode("utf-8"), env=env)
            tree = self._git("write-tree", env=env).decode().strip()
            if parent and tree == self._git("rev-parse", f"{parent}^{{tree}}").decode().strip():
                if not local:
                    self._git("update-ref", self.ref, parent)
                return  # nothing new: no empty commit
            args = ["commit-tree", tree, "-m", message] + (["-p", parent] if parent else [])
            commit = self._git(*args, env=env).decode().strip()
            self._git("update-ref", self.ref, commit, local or "0" * 40)

    def pull(self, remote: str = "origin", reset: bool = False) -> bool:
        """Bring the local branch up to date; False if the remote has none. Unpushed local recordings are never
        dropped unless `reset` (CI, before it records a verdict again on top of someone else's)."""
        if not self._git("ls-remote", "--heads", remote, self.ref).strip():
            return False
        tracking = f"refs/remotes/{remote}/{self.branch}"
        self._git("fetch", "-q", remote, f"+{self.ref}:{tracking}")
        local = self._git("rev-parse", "--verify", "-q", self.ref, check=False).decode().strip()
        theirs = self._git("rev-parse", tracking).decode().strip()

        def ancestor(a: str, b: str) -> bool:
            return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=self.repo, capture_output=True,
                                  timeout=60).returncode == 0

        if reset or not local or ancestor(local, theirs):
            self._git("update-ref", self.ref, theirs)
        elif not ancestor(theirs, local):
            raise StoreError(f"{self.branch} here and on {remote} have both moved on; rebase one onto the other, or "
                             f"drop the local copy with `git branch -D {self.branch}` and store the run again")
        return True

    def push(self, remote: str = "origin") -> None:
        r = subprocess.run(["git", "push", "-q", remote, f"{self.ref}:{self.ref}"], cwd=self.repo,
                           capture_output=True, timeout=300)
        if r.returncode != 0:
            why = r.stderr.decode("utf-8", "replace").strip()
            if "fetch first" in why or "non-fast-forward" in why or "cannot lock ref" in why:
                raise StoreConflict(f"{remote}/{self.branch} has moved on since the last pull")
            raise StoreError(f"could not push {self.branch}: {why[-400:]}")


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
    """`af_` + 16 hex: the content of the agent's files, model IDs, the non-protocol config and the CalibraGate version.
    Files count as they are on disk, tracked or new (ignored ones do not), so recording first and committing afterwards
    gives the same fingerprint."""
    h = hashlib.sha256()
    paths = list(paths)
    listing = _tree_of(paths, repo)
    if listing:
        h.update(listing)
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


def _tree_of(paths: list[str], repo: str | Path) -> bytes:
    """`mode blob path` of the working-tree files, via a throwaway index (the real one is not touched)."""
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"

        def git(*args: str) -> subprocess.CompletedProcess[bytes]:
            return subprocess.run(["git", "-c", "core.safecrlf=false", *args], cwd=repo, capture_output=True,
                                  env={**os.environ, "GIT_INDEX_FILE": str(index)}, timeout=60)

        where = subprocess.run(["git", "rev-parse", "--git-path", "index"], cwd=repo, capture_output=True, timeout=60)
        if where.returncode != 0:
            return b""
        real = Path(repo, where.stdout.decode().strip())
        if real.exists():
            shutil.copy2(real, index)  # with its mtime: git needs it to notice edits made right after a commit
        git("add", "-A", "--", *paths)
        rows = [r.split(b"\t", 1) for r in git("ls-files", "-s", "-z", "--", *paths).stdout.split(b"\0") if r]
        return b"\n".join(b" ".join(meta.split()[:2]) + b" " + path for meta, path in rows)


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
        files: list[list[Any]] = []  # in the order of the run: its id, which labels carry, depends on it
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
            raw = json.dumps(doc, sort_keys=True).encode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
            pending[f"runs/{fingerprint}/{_safe(t.case_id)}/{t.repeat}.otlp.json"] = raw
            pending[f"objects/sha256/{digest}"] = raw  # keeps this recording readable after the agent is re-recorded
            files.append([t.case_id, t.repeat, f"sha256:{digest}"])
            cases.setdefault(t.case_id, []).append(t.repeat)
        index = {"profile": PROFILE, "agent_fingerprint": fingerprint, "label": run.label,
                 "meta": json.loads(json.dumps(run.meta, default=str)), "calibragate_version": __version__,
                 "cases": {k: sorted(v) for k, v in sorted(cases.items())}, "files": files, "run_id": run.run_id}
        raw = json.dumps(index, sort_keys=True, indent=1).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        pending[f"index/{fingerprint}.json"] = pending[f"objects/sha256/{digest}"] = raw
        self.backend.write_many(pending, message or f"calibragate: {len(run.traces)} runs for {fingerprint}")
        return {**index, "digest": f"sha256:{digest}"}

    def index(self, fingerprint: str) -> dict[str, Any] | None:
        raw = self.backend.read(f"index/{fingerprint}.json")
        return json.loads(raw) if raw else None

    def _read_many(self, paths: list[str]) -> dict[str, bytes]:
        many = getattr(self.backend, "read_many", None)
        if many:
            return dict(many(paths))
        return {p: raw for p in paths if (raw := self.backend.read(p)) is not None}

    def fingerprints(self) -> list[str]:
        return [p[len("index/"):-len(".json")] for p in self.backend.list("index") if p.endswith(".json")]

    def get_run(self, fingerprint: str, label: str | None = None, digest: str | None = None) -> RunSet:
        """The recording of `fingerprint`: the newest one, or exactly the one whose index has `digest`."""
        from .otel import import_otlp

        if digest:
            try:
                idx = json.loads(self.get_object(digest))
            except StoreError as exc:
                raise StoreError(f"{exc}. The recording this pointer names was not pushed to the store: run "
                                 "`calibragate x store push`") from exc
            if idx.get("agent_fingerprint") != fingerprint:
                raise StoreError(f"{digest} is a recording of {idx.get('agent_fingerprint')}, not of {fingerprint}")
        else:
            found = self.index(fingerprint)
            if found is None:
                have = ", ".join(self.fingerprints()[:8]) or "none"
                raise StoreError(f"no recording for {fingerprint} in the {self.backend.name} store (have: {have})")
            idx = found
        run = RunSet(label=label or idx.get("label") or fingerprint, meta={**idx.get("meta", {}),
                                                                           "agent_fingerprint": fingerprint})
        where = {(c, r): f"objects/sha256/{d.split(':', 1)[-1]}" for c, r, d in idx.get("files") or []} or \
            {(c, r): f"runs/{fingerprint}/{_safe(c)}/{r}.otlp.json" for c, rs in idx["cases"].items() for r in rs}
        docs = self._read_many(list(where.values()))
        parsed = []
        for (case_id, r), path in where.items():
            raw = docs.get(path)
            if raw is None:
                raise StoreError(f"{fingerprint}: run {case_id}#{r} is listed but missing")
            if path.startswith("objects/"):
                _check_address(path, raw)
            parsed.append((json.loads(raw), run.label))
        traces = []
        for doc, name in parsed:
            extra = doc.get("calibragate", {})
            for t in import_otlp(doc, name).traces:
                t.case_id, t.repeat = extra.get("case_id", t.case_id), int(extra.get("repeat", t.repeat))
                t.input, t.expected = extra.get("input", t.input), extra.get("expected", t.expected)
                t.tags, t.error = list(extra.get("tags") or t.tags), extra.get("error")
                traces.append(t)
        wanted = {str(s.attributes[OBJECT]) for t in traces for s in t.spans if s.attributes.get(OBJECT)}
        paths = {d: f"objects/sha256/{d.split(':', 1)[-1]}" for d in sorted(wanted)}
        blobs = self._read_many(list(paths.values()))
        for t in traces:
            for s in t.spans:
                d = s.attributes.pop(OBJECT, None)
                if d:
                    raw = blobs.get(paths[str(d)])
                    if raw is None:
                        raise StoreError(f"object {d} is missing from the {self.backend.name} store")
                    _check_address(paths[str(d)], raw)
                    s.attributes[CHUNKS] = json.loads(raw)
            run.traces.append(t)
        if idx.get("run_id") and run.run_id != idx["run_id"]:  # its human labels would silently not count
            raise StoreError(f"{fingerprint}: the stored recording reads back as run {run.run_id}, not {idx['run_id']}")
        return run

    # the ledger ------------------------------------------------------------------------------------------------
    def ledger_out(self, directory: str | Path) -> int:
        """Copy the stored verdict records into `directory` (records already there are left alone)."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        docs = self._read_many(self.backend.list("ledger"))
        for path, raw in docs.items():
            target = d / Path(path).name
            if not target.exists():
                target.write_bytes(raw)
        return len(docs)

    def ledger_in(self, directory: str | Path) -> int:
        """Store the records in `directory` that the store does not have. A stored record is never replaced."""
        have = {Path(p).name for p in self.backend.list("ledger")}
        new = {f"ledger/{p.name}": p.read_bytes() for p in sorted(Path(directory).glob("*.json")) if p.name not in have}
        if new:
            self.backend.write_many(new, f"calibragate: {len(new)} ledger file(s)")
        return len(new)


def _check_address(path: str, raw: bytes) -> None:
    if hashlib.sha256(raw).hexdigest() != path.rsplit("/", 1)[-1]:
        raise StoreError(f"object {path} is corrupt (content does not match its address)")


def _safe(case_id: str) -> str:
    clean = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(case_id))[:120] or "_"
    if clean == str(case_id):
        return clean
    return f"{clean[:110]}-{hashlib.sha256(str(case_id).encode('utf-8')).hexdigest()[:8]}"  # "a/b" is not "a_b"


def load_uri(uri: str, label: str | None = None) -> RunSet:
    """`store://<fingerprint>[?digest=sha256:...][&backend=...]` -> the stored run."""
    u = urlparse(uri.strip())
    q = parse_qs(u.query)
    backend: str | None = (q.get("backend") or [""])[0] or None
    return Store(backend).get_run(u.netloc or u.path.strip("/"), label, (q.get("digest") or [""])[0] or None)
