"""A read-only MCP server (stdio) that lets a coding agent read CalibraGate verdicts.

It serves the artifacts of the last `calibragate check` (result.json, and optionally a ledger of verdict
records). It cannot run the gate, change the rules, add labels or re-grade anything: an agent that could, would
iterate until green. It does count how often it is asked for a verdict and says so, because every look at a
noisy result spends error budget (pass `--look`/`--ledger` to `check` so the gate accounts for it).

Dual-era transport: answers the 2026-07-28 stateless form (`server/discover`, per-request `_meta`) and the
older `initialize` handshake (2025-11-25 / 2025-06-18 / 2025-03-26).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from . import __version__

MODERN = ["2026-07-28"]
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26"]
INSTRUCTIONS = ("Read-only access to CalibraGate verdicts for this repository. Start with gate_verdict. "
                "Do not edit evals/ (the grading rules, cases, labels or cached grader verdicts): CI reads them from "
                "the base branch, so edits only produce PROTOCOL_CHANGE. To change the verdict, change the agent.")
RO = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

TOOLS = [
    {"name": "gate_verdict", "title": "Gate verdict",
     "description": "The outcome of the last `calibragate check`: PASS, REGRESSION, NOT_ENOUGH_EVIDENCE, "
                    "JUDGE_UNTRUSTED, CONTRACT_VIOLATION, PROTOCOL_CHANGE or ADVISORY, in plain language, with "
                    "the estimate, the reasons and the cheapest next step.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}, "annotations": RO},
    {"name": "gate_cases", "title": "Cases by status",
     "description": "Test cases with their pass rate before and after, filtered by status "
                    "(regressed, improved, flaky, same_fail, same_pass).",
     "inputSchema": {"type": "object", "properties": {
         "status": {"type": "string", "enum": ["regressed", "improved", "flaky", "same_fail", "same_pass", "all"]},
         "limit": {"type": "integer", "minimum": 1, "maximum": 200}}, "additionalProperties": False},
     "annotations": RO},
    {"name": "gate_case", "title": "One case in detail",
     "description": "Input, reference, the grader's verdicts and reasons per repeat on both versions, contract "
                    "violations and the first step where the runs diverge.",
     "inputSchema": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"],
                     "additionalProperties": False}, "annotations": RO},
    {"name": "gate_method", "title": "How the verdict was reached",
     "description": "Estimator, estimand, decision rule, the protocol (and whether this change edits it), grader "
                    "health checks and the coverage receipt.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}, "annotations": RO},
    {"name": "gate_history", "title": "Earlier verdicts",
     "description": "Earlier verdict records in the ledger (if one is configured), newest last, and whether the "
                    "hash chain is intact.",
     "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 50}},
                     "additionalProperties": False}, "annotations": RO},
]


class Server:
    def __init__(self, result_path: str, ledger: str | None = None):
        self.result_path = Path(result_path)
        self.ledger = ledger
        self.verdict_queries = 0
        self.seen_results: set[str] = set()

    # -- data -----------------------------------------------------------------------------------------------
    def _result(self) -> dict[str, Any]:
        if not self.result_path.exists():
            raise FileNotFoundError(f"{self.result_path} not found: run `calibragate check BASE PR --json "
                                    f"{self.result_path}` first")
        r = json.loads(self.result_path.read_text(encoding="utf-8"))
        self.seen_results.add(str(r.get("gvr", {}).get("digest") or r.get("created")))
        return r

    def _looks_note(self) -> str:
        n = len(self.seen_results)
        if n <= 1:
            return ""
        return (f"\n\nNote: you have read {n} different results in this session. Each new look at a noisy result "
                "is another chance of a false PASS; run `check` with --ledger (or --look) so the gate spends its "
                "error budget accordingly, and prefer adding evidence to re-running.")

    def call(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        if name == "gate_history":
            return self._history(int(args.get("limit", 10)))
        r = self._result()
        if name == "gate_verdict":
            self.verdict_queries += 1
            o, e = r["outcome"], r["estimate"]
            level = round(100 * (1 - 2 * r["alpha"]))
            lines = [f"{o['outcome']}{' (blocking)' if o['blocking'] else ' (not blocking)'}"
                     f"{' · certified' if o.get('certifying') else ''}",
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
                          "delta": e["delta"]["estimate"], "ci": [e["delta"]["lo"], e["delta"]["hi"]],
                          "tolerance": r["margin"], "reasons": o["reasons"], "next_action": o.get("next_action"),
                          "verdict_queries": self.verdict_queries}
            return "\n".join(lines) + self._looks_note(), structured
        if name == "gate_cases":
            status = args.get("status", "regressed")
            limit = int(args.get("limit", 50))
            rows = [c for c in r["cases"] if status == "all" or c["status"] == status][:limit]
            text = "\n".join(f"{c['case_id']}: {c['status']}, {c['base']['rate']:.0%} → {c['cand']['rate']:.0%} — "
                             f"{c['input'][:120]}" for c in rows) or f"no cases with status {status}"
            return text, {"cases": [{"case_id": c["case_id"], "status": c["status"], "base": c["base"]["rate"],
                                     "cand": c["cand"]["rate"]} for c in rows]}
        if name == "gate_case":
            cid = str(args.get("case_id", ""))
            c = next((x for x in r["cases"] if x["case_id"] == cid), None)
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
        if name == "gate_method":
            p, rc = r.get("protocol") or {}, r.get("receipt") or {}
            lines = [f"estimator: {r['method']} — {r['method_reason']}",
                     f"estimand: {r['estimand']}; rule: PASS if lower bound ≥ −{100 * r['margin']:.0f} pts, "
                     "REGRESSION if upper bound < 0, else NOT_ENOUGH_EVIDENCE",
                     f"protocol: {p.get('source')} read from {p.get('read_from')}; changed in this change: "
                     f"{p.get('changed_in_this_change')}"]
            lines += [f"  - {x}" for x in p.get("reasons") or []]
            lines += [f"grader check {c['id']} ({c['status']}): {c['message']}" for c in r["judge"]["checks"]]
            if rc.get("plain"):
                lines.append(f"coverage receipt: {rc['plain']} (assumes {rc.get('assumes')})")
            return "\n".join(lines), None
        raise KeyError(f"unknown tool {name!r}")

    def _history(self, limit: int) -> tuple[str, dict[str, Any] | None]:
        if not self.ledger:
            return "no ledger configured (start the server with --ledger DIR)", None
        from .gvr import ledger_records, verify_ledger

        recs = ledger_records(self.ledger)[-limit:]
        problems = verify_ledger(self.ledger)
        lines = [f"{x['created']} {x['verdict']['outcome']} Δ {100 * (x['estimate']['point'] or 0):+.1f} pts "
                 f"(look {x['decision_rule'].get('look', 1)}) {x['id']}" for x in recs]
        lines.append("chain intact" if not problems else "CHAIN BROKEN: " + "; ".join(problems[:3]))
        return "\n".join(lines), None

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
            except (FileNotFoundError, KeyError, ValueError) as exc:
                return ok({"content": [{"type": "text", "text": str(exc).strip("'\"")}], "isError": True})
            result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": False}
            if structured is not None:
                result["structuredContent"] = structured
            return ok(result)
        return err(-32601, f"method not found: {method}")


def serve(result_path: str = "result.json", ledger: str | None = None, stdin: TextIO | None = None,
          stdout: TextIO | None = None) -> int:
    server = Server(result_path, ledger)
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
