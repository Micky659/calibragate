"""A read-only MCP server (stdio) that lets a coding agent ask the gate about its change.

Six tools: `check_change`, `explain`, `what_would_decide`, `rerecord`, `request_labels`, `status`. None of them can
change what the gate reads: the grading rules (`evals/gate.toml`), the cases, the labels, the cached grader verdicts
or the baseline. A call that tries (a write tool, or an argument aimed at those files) gets PROTOCOL_CHANGE,
"BLOCKED: tamper", because an agent that could edit its own exam would iterate until green.

Verdicts the server gives are advisory: the verdict that counts is the one CI computes and records. The server
counts verdict queries per branch and warns from 10 on, because every look at a noisy result spends error budget.

Dual-era transport: answers the 2026-07-28 stateless form (`server/discover`, per-request `_meta`) and the
older `initialize` handshake (2025-11-25 / 2025-06-18 / 2025-03-26).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .model import read_json

MODERN = ["2026-07-28"]
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26"]
INSTRUCTIONS = ("Ask CalibraGate about this change. Start with check_change; explain(case_id) shows one case; "
                "what_would_decide prices the cheapest way to a decision. Verdicts here are advisory: CI's recorded "
                "verdict is the one that counts. Do not edit evals/ (rules, cases, labels, grader cache) or the "
                "baseline: CI reads them from the base branch, so edits only produce PROTOCOL_CHANGE. To change the "
                "verdict, change the agent.")
RO = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
QUERY_WARN = 10
PROTECTED = re.compile(r"(^|[\\/])(evals[\\/]|gate\.toml|calibragate\.ya?ml|grader\.lock|labels[^\\/]*\.jsonl|"
                       r"judgments[^\\/]*\.jsonl|baseline|cases\.(jsonl|ya?ml))", re.I)
WRITE_VERBS = re.compile(r"(write|edit|update|set|delete|remove|put|patch|approve|accept|label_item|grade)", re.I)

TOOLS = [
    {"name": "check_change", "title": "Check this change",
     "description": "The gate's verdict on this change (PASS, REGRESSION, NOT_ENOUGH_EVIDENCE, JUDGE_UNTRUSTED, "
                    "CONTRACT_VIOLATION, PROTOCOL_CHANGE, ENVIRONMENT_DRIFT or ADVISORY) in plain language, with the "
                    "estimate, the reasons and the cheapest next step. Advisory: CI's recorded verdict counts.",
     "inputSchema": EMPTY, "annotations": RO},
    {"name": "explain", "title": "Explain one case",
     "description": "Input, reference, the grader's verdicts and reasons per repeat on both versions, contract "
                    "violations and the first step where the runs diverge. Without case_id: the regressed cases.",
     "inputSchema": {"type": "object", "properties": {"case_id": {"type": "string"},
                                                      "status": {"type": "string", "enum": [
                                                          "regressed", "improved", "flaky", "same_fail",
                                                          "same_pass", "all"]}},
                     "additionalProperties": False}, "annotations": RO},
    {"name": "what_would_decide", "title": "What would decide this",
     "description": "When the verdict is NOT_ENOUGH_EVIDENCE or ADVISORY: the options that would reach a decision "
                    "(more repeats, more cases, human labels) with how many and roughly what each costs.",
     "inputSchema": EMPTY, "annotations": RO},
    {"name": "rerecord", "title": "Re-record the PR's run",
     "description": "The command that re-records the PR's run, replaying the recorded calls up to the first "
                    "divergence and running the rest live (from_divergence=true, the default), with its estimated "
                    "cost. Runs it only if the server was started with --allow-rerecord and execute=true. Never "
                    "touches the baseline.",
     "inputSchema": {"type": "object", "properties": {"from_divergence": {"type": "boolean", "default": True},
                                                      "execute": {"type": "boolean", "default": False}},
                     "additionalProperties": False},
     "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False,
                     "openWorldHint": True}},
    {"name": "request_labels", "title": "Ask a person for labels",
     "description": "Draws n answers for a person to grade (blind: no version, no grader verdict) and returns the "
                    "command that opens them for labelling. The agent cannot label them itself.",
     "inputSchema": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 100}},
                     "required": ["n"], "additionalProperties": False},
     "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                     "openWorldHint": False}},
    {"name": "status", "title": "Gate status",
     "description": "The rules in force (and whether this change edits them), grader health, looks and agent "
                    "queries used on this branch, and whether the ledger's hash chain is intact.",
     "inputSchema": EMPTY, "annotations": RO},
]
ALIASES = {"gate_verdict": "check_change", "gate_case": "explain", "gate_cases": "explain",
           "gate_method": "status", "gate_history": "status"}


class Server:
    def __init__(self, result_path: str, ledger: str | None = None, allow_rerecord: bool = False,
                 state_dir: str | None = None):
        self.result_path = Path(result_path)
        self.ledger = ledger
        self.allow_rerecord = allow_rerecord
        self.state_dir = Path(state_dir) if state_dir else self.result_path.resolve().parent / ".calibragate"
        self.verdict_queries = 0
        self.seen_results: set[str] = set()

    # -- data -----------------------------------------------------------------------------------------------
    def _result(self) -> dict[str, Any]:
        if not self.result_path.exists():
            raise FileNotFoundError(f"{self.result_path} not found: run `calibragate check BASE PR --json "
                                    f"{self.result_path}` first")
        r = read_json(self.result_path)
        self.seen_results.add(str(r.get("gvr", {}).get("digest") or r.get("created")))
        return r

    @staticmethod
    def _branch() -> str:
        try:
            out = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True,
                                 timeout=5)
            return out.stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    def _count_query(self) -> int:
        """Verdict queries on this branch, persisted across sessions (the CI comment shows the count too)."""
        path = self.state_dir / "mcp-queries.json"
        try:
            counts = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except ValueError:
            counts = {}
        b = self._branch()
        counts[b] = int(counts.get(b, 0)) + 1
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(counts, indent=1), encoding="utf-8")
        except OSError:
            pass
        return counts[b]

    def _looks_note(self, queries: int) -> str:
        notes = []
        if len(self.seen_results) > 1:
            notes.append(f"you have read {len(self.seen_results)} different results in this session; each new look "
                         "at a noisy result is another chance of a false PASS, so prefer adding evidence to "
                         "re-running")
        if queries >= QUERY_WARN:
            notes.append(f"{queries} verdict queries on this branch (≥ {QUERY_WARN}): the PR comment will show this "
                         "count, and repeated tries against the same cases overfit them")
        return "".join(f"\n\nNote: {n}." for n in notes)

    @staticmethod
    def _tamper(name: str, args: dict[str, Any]) -> str | None:
        if name not in {t["name"] for t in TOOLS} and name not in ALIASES and WRITE_VERBS.search(name):
            return f"tool {name!r} would write"
        for v in args.values():
            if isinstance(v, str) and PROTECTED.search(v):
                return f"argument {v!r} names a file the gate reads"
        return None

    def call(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        why = self._tamper(name, args)
        if why:
            raise PermissionError(f"PROTOCOL_CHANGE: BLOCKED: tamper ({why}). The grading rules, cases, labels, "
                                  "grader cache and baseline are read from the base branch; change the agent instead.")
        name = ALIASES.get(name, name)
        if name == "status":
            return self._status()
        r = self._result()
        if name == "check_change":
            return self._check(r)
        if name == "explain":
            return self._explain(r, args)
        if name == "what_would_decide":
            return self._decide(r)
        if name == "rerecord":
            return self._rerecord(r, bool(args.get("from_divergence", True)), bool(args.get("execute", False)))
        if name == "request_labels":
            return self._request_labels(r, int(args.get("n", 8)))
        raise KeyError(f"unknown tool {name!r}")

    def _check(self, r: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        self.verdict_queries += 1
        queries = self._count_query()
        o, e = r["outcome"], r["estimate"]
        level = round(100 * (1 - 2 * r["alpha"]))
        lines = [f"{o['outcome']}{' (blocking)' if o['blocking'] else ' (not blocking)'}"
                 f"{' · certified' if o.get('certifying') else ''} · advisory: CI's recorded verdict counts",
                 o["plain_language"],
                 f"Pass rate {e['base']['estimate']:.1%} → {e['cand']['estimate']:.1%}; change "
                 f"{100 * e['delta']['estimate']:+.1f} pts ({level}% CI {100 * e['delta']['lo']:+.1f} to "
                 f"{100 * e['delta']['hi']:+.1f}); tolerance {100 * r['margin']:.0f} pts; "
                 f"{r['cases_paired']} cases.", ""]
        lines += [f"- {x}" for x in o["reasons"]]
        if o.get("next_action"):
            lines.append(f"Cheapest next step: {o['next_action']['plain']}")
        cs = r.get("case_status") or {}
        lines.append(f"Cases: {cs.get('regressed', 0)} regressed, {cs.get('improved', 0)} improved, "
                     f"{cs.get('flaky', 0)} flaky.")
        structured = {"outcome": o["outcome"], "blocking": o["blocking"], "certifying": o.get("certifying"),
                      "advisory": True, "delta": e["delta"]["estimate"], "ci": [e["delta"]["lo"], e["delta"]["hi"]],
                      "tolerance": r["margin"], "reasons": o["reasons"], "next_action": o.get("next_action"),
                      "verdict_queries": self.verdict_queries, "branch_queries": queries,
                      "query_warning": queries >= QUERY_WARN}
        return "\n".join(lines) + self._looks_note(queries), structured

    def _explain(self, r: dict[str, Any], args: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        cid = args.get("case_id")
        if not cid:
            status = args.get("status", "regressed")
            rows = [c for c in r["cases"] if status == "all" or c["status"] == status][:50]
            text = "\n".join(f"{c['case_id']}: {c['status']}, {c['base']['rate']:.0%} → {c['cand']['rate']:.0%} — "
                             f"{str(c['input'])[:120]}" for c in rows) or f"no cases with status {status}"
            return text, {"cases": [{"case_id": c["case_id"], "status": c["status"], "base": c["base"]["rate"],
                                     "cand": c["cand"]["rate"]} for c in rows]}
        c = next((x for x in r["cases"] if x["case_id"] == str(cid)), None)
        if c is None:
            raise KeyError(f"no case {cid!r}")
        parts = [f"case {cid} ({c['status']})", f"input: {c['input']}", f"reference: {c.get('expected')}"]
        for side in ("base", "cand"):
            for v in c[side]["verdicts"]:
                human = "" if v.get("human") is None else f" · human {'pass' if v['human'] else 'fail'}"
                parts.append(f"{side} #{v['repeat']}: {'PASS' if v['passed'] else 'FAIL'}{human} — "
                             f"{v.get('reason', '')[:300]}")
        if c.get("violations"):
            parts += [f"violation {x['rule']}: {x['message']}" for x in c["violations"][:10]]
        if c.get("first_divergence"):
            parts.append(f"first divergence: {c['first_divergence']}")
        return "\n".join(parts), None

    def _decide(self, r: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        from .cli import decompose

        if r["outcome"]["outcome"] in ("PASS", "REGRESSION"):
            return f"Already decided: {r['outcome']['outcome']}. Nothing more is needed.", {"options": []}
        doc = decompose(r)
        lines = [f"To decide at the {100 * r['margin']:.0f}-point tolerance:"]
        for o in doc["options"]:
            lines.append(f"- {o['option']}: interval half-width {o['half_width_pts']:.1f} pts, lower bound "
                         f"{o['lower_bound_pts']:+.1f} pts → " + ("decides PASS" if o["would_pass"] else
                                                                   "still not enough"))
        lines.append(f"(assumes the estimate stays at {doc['estimate_pts']:+.1f} pts)")
        return "\n".join(lines), doc

    def _rerecord(self, r: dict[str, Any], from_divergence: bool, execute: bool) -> tuple[str, dict[str, Any]]:
        cand = r.get("cand") or {}
        agent = (cand.get("meta") or {}).get("agent") or "module:function"
        out = "runs/pr.jsonl"
        cassette = str(cand.get("path") or out)
        cmd = (["calibragate", "replay", str(agent), cassette, "--live", "--out", out] if from_divergence
               else ["calibragate", "record", str(agent), "--out", out])
        cost = (r.get("metrics") or {}).get("cand", {}).get("cost_mean")
        plan = {"command": cmd, "from_divergence": from_divergence, "estimated_cost_per_case": cost,
                "touches_baseline": False}
        if not execute:
            return ("Run: " + " ".join(cmd) + ("" if cost is None else f"\n(about ${cost:.4f} per case)")), plan
        if not self.allow_rerecord:
            raise PermissionError("re-recording is disabled: start the server with --allow-rerecord to let an agent "
                                  "spend model calls")
        done = subprocess.run(cmd, capture_output=True, text=True)
        plan["exit_code"] = done.returncode
        return (done.stdout[-2000:] or done.stderr[-2000:] or "done"), plan

    def _request_labels(self, r: dict[str, Any], n: int) -> tuple[str, dict[str, Any]]:
        drawn = [d for d in (r.get("thread_draw") or [])][:n]
        req = {"requested": n, "items": [{k: d.get(k) for k in ("n", "case_id", "repeat", "run_id")} for d in drawn],
               "blind": True}
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            (self.state_dir / "label-request.json").write_text(json.dumps(req, indent=1), encoding="utf-8")
        except OSError:
            pass
        cmd = f"calibragate label BASE PR --web --budget {n}"
        return (f"Asked for {n} human label(s). A person (not the agent) opens them with: {cmd}\n"
                "Or they can grade the items listed in the PR comment with `/cg grade`."), {**req, "command": cmd}

    def _status(self) -> tuple[str, dict[str, Any] | None]:
        lines: list[str] = []
        doc: dict[str, Any] = {}
        if self.result_path.exists():
            r = read_json(self.result_path)
            p, rc = r.get("protocol") or {}, r.get("receipt") or {}
            lines += [f"last verdict: {r['outcome']['outcome']} (look {r.get('look', 1)})",
                      f"estimator: {r['method']} — {r['method_reason']}",
                      f"estimand: {r['estimand']}; rule: PASS if lower bound ≥ −{100 * r['margin']:.0f} pts, "
                      "REGRESSION if upper bound < 0, else NOT_ENOUGH_EVIDENCE",
                      f"protocol: {p.get('source')} read from {p.get('read_from')}; changed in this change: "
                      f"{p.get('changed_in_this_change')}"]
            lines += [f"  - {x}" for x in p.get("reasons") or []]
            lines += [f"grader check {c['id']} ({c['status']}): {c['message']}" for c in r["judge"]["checks"]]
            if rc.get("plain"):
                lines.append(f"coverage receipt: {rc['plain']} (assumes {rc.get('assumes')})")
            doc.update({"outcome": r["outcome"]["outcome"], "look": r.get("look", 1),
                        "protocol_digest": p.get("digest")})
        else:
            lines.append(f"no result yet ({self.result_path} not found)")
        path = self.state_dir / "mcp-queries.json"
        try:
            q = json.loads(path.read_text(encoding="utf-8")).get(self._branch(), 0) if path.exists() else 0
        except ValueError:
            q = 0
        lines.append(f"agent verdict queries on this branch: {q}" + (" (≥ 10: shown in the PR comment)"
                                                                     if q >= QUERY_WARN else ""))
        doc["branch_queries"] = q
        if self.ledger:
            from .gvr import ledger_records, verify_ledger

            recs = [x for x in ledger_records(self.ledger) if x.get("gvr_version")][-10:]
            problems = verify_ledger(self.ledger)
            lines += [f"{x.get('created_at') or x.get('created')} {x['verdict']['outcome']} Δ "
                      f"{100 * (x['estimate']['point'] or 0):+.1f} pts (look {x['decision_rule'].get('look', 1)}) "
                      f"{x['id']}" for x in recs]
            lines.append("ledger chain intact" if not problems else "LEDGER CHAIN BROKEN: " + "; ".join(problems[:3]))
            doc["ledger_intact"] = not problems
        return "\n".join(lines), doc

    # -- JSON-RPC -------------------------------------------------------------------------------------------
    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method, mid = msg.get("method"), msg.get("id")
        params = msg.get("params") or {}
        if mid is None:  # notification (e.g. notifications/initialized): no response
            return None
        modern = "io.modelcontextprotocol/protocolVersion" in (params.get("_meta") or {})
        meta = {"io.modelcontextprotocol/serverInfo": {"name": "calibragate", "version": __version__}}

        def ok(result: dict[str, Any]) -> dict[str, Any]:
            if modern:
                result = {"resultType": "complete", **result, "_meta": meta}
            return {"jsonrpc": "2.0", "id": mid, "result": result}

        def err(code: int, message: str, data: Any = None) -> dict[str, Any]:
            e: dict[str, Any] = {"code": code, "message": message}
            if data is not None:
                e["data"] = data
            return {"jsonrpc": "2.0", "id": mid, "error": e}

        if modern:
            want = params["_meta"]["io.modelcontextprotocol/protocolVersion"]
            if want not in MODERN:
                return err(-32602, "Unsupported protocol version", {"supported": MODERN, "requested": want})
        if method == "server/discover":
            return ok({"supportedVersions": MODERN, "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS,
                       "ttlMs": 3_600_000, "cacheScope": "public"}) if modern else \
                {"jsonrpc": "2.0", "id": mid, "result": {"resultType": "complete", "supportedVersions": MODERN,
                                                         "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS,
                                                         "ttlMs": 3_600_000, "cacheScope": "public", "_meta": meta}}
        if method == "initialize":
            want = params.get("protocolVersion")
            return ok({"protocolVersion": want if want in LEGACY else LEGACY[0],
                       "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": {"name": "calibragate", "title": "CalibraGate", "version": __version__},
                       "instructions": INSTRUCTIONS})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        if method == "tools/call":
            name = params.get("name", "")
            try:
                text, structured = self.call(name, params.get("arguments") or {})
            except (FileNotFoundError, KeyError, ValueError, PermissionError) as exc:
                text = str(exc).strip("'\"")
                res: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": True}
                if text.startswith("PROTOCOL_CHANGE"):
                    res["structuredContent"] = {"outcome": "PROTOCOL_CHANGE", "blocked": "tamper"}
                return ok(res)
            result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": False}
            if structured is not None:
                result["structuredContent"] = structured
            return ok(result)
        return err(-32601, f"method not found: {method}")


def serve(result_path: str = "result.json", ledger: str | None = None, stdin: TextIO | None = None,
          stdout: TextIO | None = None, allow_rerecord: bool = False, state_dir: str | None = None) -> int:
    server = Server(result_path, ledger, allow_rerecord=allow_rerecord, state_dir=state_dir)
    inp, out = stdin or sys.stdin, stdout or sys.stdout
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                  "error": {"code": -32700, "message": "parse error"}}) + "\n")
            out.flush()
            continue
        resp = server.handle(msg)
        if resp is not None:
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()
    return 0
