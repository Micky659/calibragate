"""Gate Verdict Record (GVR v0): one self-describing, hash-chained JSON record per verdict, plus sinks for the
places CI already looks (SARIF for code scanning, JUnit for test dashboards, OTel `gen_ai.evaluation.result`).

A GVR says what was decided, under which rules (read from where), with what estimator and how often that
design is wrong, and it carries a digest of itself and of the previous record so a ledger of verdicts cannot be
edited silently.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

GVR_VERSION = "0"
SCHEMA_URL = "https://github.com/Micky659/calibragate/blob/master/schemas/gvr-v0.schema.json"


# ------------------------------------------------------------------------------------------------------------
# RFC 8785 (JSON Canonicalization Scheme) for the values a GVR holds
# ------------------------------------------------------------------------------------------------------------
def _js_number(x: float | int) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if math.isnan(x) or math.isinf(x):
        raise ValueError("JCS cannot encode NaN or Infinity")
    if x == 0:
        return "0"
    r = repr(x)  # shortest round-trip digits, like ECMAScript
    if "e" not in r:
        return r[:-2] if r.endswith(".0") else r
    mant, exp_s = r.split("e")
    exp = int(exp_s)
    if -7 < exp < 21:  # ECMAScript writes these without an exponent
        text = format(Decimal(r), "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    return f"{mant}e{'+' if exp > 0 else '-'}{abs(exp)}"


def canonicalize(value: Any) -> str:
    """RFC 8785 canonical JSON (keys sorted by UTF-16 code units, ECMAScript number form, no whitespace)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _js_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonicalize(v) for v in value) + "]"
    if isinstance(value, dict):
        items = sorted(((str(k), v) for k, v in value.items()), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + canonicalize(v) for k, v in items) + "}"
    return canonicalize(str(value))


def _clean(value: Any) -> Any:
    """JSON-safe copy: NaN/inf become null, tuples become lists."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def digest(record: dict[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "integrity"}
    body["integrity"] = {k: v for k, v in (record.get("integrity") or {}).items() if k != "digest"}
    return "sha256:" + hashlib.sha256(canonicalize(_clean(body)).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------
# building a record
# ------------------------------------------------------------------------------------------------------------
def subject_from_env(result: dict[str, Any]) -> dict[str, Any]:
    env = os.environ
    pr = None
    ref = env.get("GITHUB_REF", "")
    if ref.startswith("refs/pull/"):
        pr = ref.split("/")[2]
    return {"repository": env.get("GITHUB_REPOSITORY"), "pull_request": pr,
            "head_ref": env.get("GITHUB_HEAD_REF") or result["cand"]["meta"].get("git_branch"),
            "base_ref": env.get("GITHUB_BASE_REF") or result["base"]["meta"].get("git_branch"),
            "head_sha": env.get("GITHUB_SHA") or result["cand"]["meta"].get("git_sha"),
            "base_label": result["base"]["label"], "cand_label": result["cand"]["label"],
            "base_run": result["base"]["run_id"], "cand_run": result["cand"]["run_id"]}


def build_record(result: dict[str, Any], kind: str = "pull_request", previous: str | None = None,
                 command: list[str] | None = None) -> dict[str, Any]:
    out, est, proto = result["outcome"], result["estimate"], result["protocol"]
    judge = result["judge"]
    q = (judge.get("calibration") or {}).get("quality") or {}
    alpha = result["alpha"]
    record: dict[str, Any] = {
        "gvr_version": GVR_VERSION,
        "$schema": SCHEMA_URL,
        "id": "",
        "kind": kind,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(result.get("created") or time.time())),
        "subject": subject_from_env(result),
        "protocol": {"digest": proto["digest"], "source": proto["source"], "read_from": proto["read_from"],
                     "changed_in_this_change": proto["changed_in_this_change"], "reasons": proto["reasons"],
                     "profile": result.get("profile")},
        "estimand": {"name": result["estimand"],
                     "quantity": "change in true pass rate, PR minus baseline, paired by case",
                     "scope": "these test cases" if result["estimand"] == "suite" else "the population of cases",
                     "cases": result["cases_paired"], "repeats": result["cand"]["repeats"]},
        "decision_rule": {"rule": "PASS if lower bound >= -tolerance; REGRESSION if upper bound < 0; "
                                  "otherwise NOT_ENOUGH_EVIDENCE",
                          "tolerance": result["margin"], "alpha_one_sided": alpha,
                          "alpha_nominal": result.get("alpha_nominal", alpha), "look": result.get("look", 1),
                          "ci_level": 1 - 2 * alpha, "floor": result.get("floor")},
        "estimate": {"estimator": result["method"], "estimator_selection_reason": result["method_reason"],
                     "point": est["delta"]["estimate"], "ci": [est["delta"]["lo"], est["delta"]["hi"]],
                     "base": est["base"]["estimate"], "cand": est["cand"]["estimate"],
                     "coverage_receipt": result.get("receipt")},
        "verdict": {"outcome": out["outcome"], "certifying": out["certifying"], "blocking": out["blocking"],
                    "reasons": out["reasons"], "next_action": out["next_action"],
                    "plain_language": out["plain_language"], "exit_code": result["exit_code"]},
        "evidence": {
            "completeness": {"cases_paired": result["cases_paired"],
                             "cases_only_base": len(result.get("cases_only_base") or []),
                             "cases_only_cand": len(result.get("cases_only_cand") or []),
                             "labels": judge["labels"], "calibrated": result.get("calibrated", False)},
            "grader": {"fingerprint": judge["fingerprint"], "type": judge["type"], "model": judge["model"],
                       "calibration": (judge.get("calibration") or {}).get("status"), "kappa": q.get("kappa"),
                       "sensitivity": q.get("q1"), "specificity": q.get("q0"), "probes": judge.get("probes_run")},
            "contract": {"present": (result.get("contract") or {}).get("present", False),
                         "new_error_cases": (result.get("contract") or {}).get("new_error_cases", 0)},
            "case_status": result.get("case_status"),
        },
        "reproducibility": {"tool": f"calibragate {result['tool']['version']}",
                            "python": platform.python_version(), "platform": sys.platform,
                            "base_run_id": result["base"]["run_id"], "cand_run_id": result["cand"]["run_id"],
                            "grader_fingerprint": judge["fingerprint"], "protocol_digest": proto["digest"],
                            "command": command},
        "integrity": {"canonicalization": "RFC 8785 (JCS)", "algorithm": "sha256",
                      "previous_record_digest": previous, "digest": ""},
    }
    record = _clean(record)
    d = digest(record)
    record["id"] = "gvr_" + d.split(":", 1)[1][:20]
    record["integrity"]["digest"] = digest(record)
    return record


def verify(record: dict[str, Any]) -> bool:
    return record.get("integrity", {}).get("digest") == digest(record)


# ------------------------------------------------------------------------------------------------------------
# ledger: one file per record, chained by digest
# ------------------------------------------------------------------------------------------------------------
def ledger_records(directory: str | Path) -> list[dict[str, Any]]:
    """Records in chain order: each one's previous_record_digest names the one before it. Records that do not
    link (a fork, or a broken chain) follow in creation order, so verify_ledger reports them."""
    d = Path(directory)
    if not d.exists():
        return []
    recs = []
    for p in sorted(d.glob("*.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except ValueError:
            continue
    recs.sort(key=lambda r: (r.get("created", ""), r.get("id", "")))
    by_prev: dict[Any, list[dict[str, Any]]] = {}
    for r in recs:
        by_prev.setdefault((r.get("integrity") or {}).get("previous_record_digest"), []).append(r)
    ordered, seen, prev = [], set(), None
    while by_prev.get(prev):
        nxt = by_prev[prev].pop(0)
        if id(nxt) in seen:
            break
        ordered.append(nxt)
        seen.add(id(nxt))
        prev = (nxt.get("integrity") or {}).get("digest")
    return ordered + [r for r in recs if id(r) not in seen]


def ledger_head(directory: str | Path) -> str | None:
    recs = ledger_records(directory)
    return recs[-1]["integrity"]["digest"] if recs else None


def prior_looks(directory: str | Path, subject: dict[str, Any]) -> int:
    """Earlier verdicts for the same change (same PR, or same head branch when there is no PR number)."""
    key = subject.get("pull_request") or subject.get("head_ref")
    if not key:
        return 0
    return sum(1 for r in ledger_records(directory)
               if (r.get("subject") or {}).get("pull_request") == key or (r.get("subject") or {}).get("head_ref") == key)


def append(directory: str | Path, record: dict[str, Any]) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    stamp = record["created"].replace(":", "").replace("-", "")
    path = d / f"{stamp}-{record['id']}.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def verify_ledger(directory: str | Path) -> list[str]:
    """Problems found: a record whose digest does not match, or a broken chain."""
    problems, prev = [], None
    for r in ledger_records(directory):
        if not verify(r):
            problems.append(f"{r.get('id')}: digest does not match its contents (edited?)")
        if r["integrity"].get("previous_record_digest") != prev:
            problems.append(f"{r.get('id')}: previous_record_digest does not match the record before it")
        prev = r["integrity"]["digest"]
    return problems


# ------------------------------------------------------------------------------------------------------------
# sinks
# ------------------------------------------------------------------------------------------------------------
LEVEL = {"PASS": "note", "ADVISORY": "warning", "NOT_ENOUGH_EVIDENCE": "warning"}


def to_sarif(result: dict[str, Any], config_path: str | None = None) -> dict[str, Any]:
    out = result["outcome"]
    loc = [{"physicalLocation": {"artifactLocation": {"uri": (config_path or "evals/gate.toml").replace("\\", "/")},
                                 "region": {"startLine": 1}}}]
    rules = [{"id": o, "shortDescription": {"text": o.replace("_", " ").lower()}} for o in
             ("PASS", "REGRESSION", "NOT_ENOUGH_EVIDENCE", "JUDGE_UNTRUSTED", "CONTRACT_VIOLATION",
              "PROTOCOL_CHANGE", "ADVISORY", "CONTRACT_RULE")]
    results = [{"ruleId": out["outcome"], "level": "error" if out["blocking"] else LEVEL.get(out["outcome"], "warning"),
                "message": {"text": out["plain_language"] + (" " + "; ".join(out["reasons"]) if out["reasons"] else "")},
                "locations": loc}]
    for e in ((result.get("contract") or {}).get("new_errors") or [])[:50]:
        results.append({"ruleId": "CONTRACT_RULE", "level": "error",
                        "message": {"text": f"{e['case_id']} {e['rule']}: {e['message']}"}, "locations": loc})
    return {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "CalibraGate", "version": result["tool"]["version"],
                                          "informationUri": "https://github.com/Micky659/calibragate", "rules": rules}},
                      "results": results}]}


def _xml(text: Any) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def to_junit(result: dict[str, Any]) -> str:
    out = result["outcome"]
    cases = result.get("cases") or []
    failures = int(out["blocking"]) + sum(1 for c in cases if c["status"] == "regressed")
    rows = [f'<testsuite name="calibragate" tests="{1 + len(cases)}" failures="{failures}">']
    body = _xml(out["plain_language"] + "\n" + "\n".join(out["reasons"]))
    rows.append(f'  <testcase classname="calibragate.gate" name="{_xml(out["outcome"])}">' +
                (f'<failure message="{_xml(out["outcome"])}">{body}</failure>' if out["blocking"] else "") +
                "</testcase>")
    for c in cases:
        fail = c["status"] == "regressed"
        rows.append(f'  <testcase classname="calibragate.case" name="{_xml(c["case_id"])}">' +
                    (f'<failure message="regressed">base {c["base"]["rate"]:.0%} → PR {c["cand"]["rate"]:.0%}: '
                     f'{_xml(c["input"][:200])}</failure>' if fail else "") + "</testcase>")
    rows.append("</testsuite>")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites>\n' + "\n".join(rows) + "\n</testsuites>\n"


def to_otel_events(result: dict[str, Any]) -> dict[str, Any]:
    """OTLP/JSON logs carrying `gen_ai.evaluation.result` events (OpenTelemetry GenAI conventions, Development
    status): one for the gate and one per paired case."""
    def rec(name: str, score: float, label: str, explanation: str) -> dict[str, Any]:
        attrs = {"gen_ai.evaluation.name": name, "gen_ai.evaluation.score.value": score,
                 "gen_ai.evaluation.score.label": label, "gen_ai.evaluation.explanation": explanation}
        return {"timeUnixNano": str(int(result["created"] * 1e9)), "eventName": "gen_ai.evaluation.result",
                "attributes": [{"key": k, "value": {"doubleValue": v} if isinstance(v, float) else {"stringValue": str(v)}}
                               for k, v in attrs.items()]}
    out = result["outcome"]
    logs = [rec("calibragate.gate", float(result["estimate"]["delta"]["estimate"]), out["outcome"],
                out["plain_language"])]
    logs += [rec("calibragate.case_pass_rate", float(c["cand"]["rate"]), c["status"], c["case_id"])
             for c in result.get("cases") or []]
    return {"resourceLogs": [{"resource": {"attributes": [{"key": "service.name",
                                                           "value": {"stringValue": "calibragate"}}]},
                              "scopeLogs": [{"scope": {"name": "calibragate", "version": result["tool"]["version"]},
                                             "logRecords": logs}]}]}
