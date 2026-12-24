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
from pathlib import Path, PurePosixPath, PureWindowsPath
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
    """sha256 over the JCS form of the record without its own digest and signatures (a signature covers the record,
    so it cannot be inside what it covers) and without reader-side keys (`_path`)."""
    body = {k: v for k, v in record.items() if k not in ("integrity", "_path")}
    body["integrity"] = {k: v for k, v in (record.get("integrity") or {}).items() if k not in ("digest", "signatures")}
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


def _portable(arg: Any) -> Any:
    """An absolute path as seen from the working directory, or just its name: records are permanent and often public,
    and a home directory names a person."""
    text = str(arg)
    if not isinstance(arg, str) or not (PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()):
        return arg
    try:
        if not Path(text).is_absolute():  # the other system's path: resolving it here would only glue it to the cwd
            raise ValueError(text)
        return Path(text).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (OSError, ValueError):
        return PureWindowsPath(text).name if PureWindowsPath(text).is_absolute() else PurePosixPath(text).name


def build_record(result: dict[str, Any], kind: str = "pull_request", previous: str | None = None,
                 command: list[str] | None = None, system: str | None = None,
                 labels_batch: str | None = None) -> dict[str, Any]:
    """A GVR v0 record for one verdict (see schemas/gvr-v0.schema.json for every field)."""
    from . import assurance
    from .ledger import new_ulid, ulid_time

    out, est, proto = result["outcome"], result["estimate"], result["protocol"]
    judge = result["judge"]
    q = (judge.get("calibration") or {}).get("quality") or {}
    alpha = result["alpha"]
    subject = subject_from_env(result)
    rid = new_ulid(int(1000 * result["created"]) if result.get("created") else None)
    changed = bool(proto.get("changed_in_this_change"))
    stat = (result.get("decision") or {}).get("verdict")
    under_base = {"PASS": "PASS", "REGRESSION": "REGRESSION", "INCONCLUSIVE": "NOT_ENOUGH_EVIDENCE"}.get(str(stat))
    blame = result.get("blame") or {}
    top = (blame.get("sites") or [None])[0] if isinstance(blame, dict) else None
    record: dict[str, Any] = {
        "gvr_version": GVR_VERSION,
        "$schema": SCHEMA_URL,
        "id": rid,
        "kind": kind,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ulid_time(rid))),
        "system": system or subject.get("repository") or "local",
        "producer": {"name": "calibragate", "version": result["tool"]["version"],
                     "uri": "https://github.com/Micky659/calibragate"},
        "assurance_level": "",
        "subject": subject,
        "protocol": {"digest": proto["digest"], "source": _portable(proto["source"]), "read_from": proto["read_from"],
                     "changed_in_this_change": changed, "reasons": proto["reasons"],
                     "profile": result.get("profile"),
                     "codeowners": (result.get("context") or {}).get("codeowners")},
        "estimand": {"name": result["estimand"],
                     "quantity": "change in true pass rate, PR minus baseline, paired by case",
                     "scope": "these test cases" if result["estimand"] == "suite" else "the population of cases",
                     "cases": result["cases_paired"], "repeats": result["cand"]["repeats"]},
        "decision_rule": {"rule": "PASS if lower bound >= -tolerance; REGRESSION if upper bound < 0; "
                                  "otherwise NOT_ENOUGH_EVIDENCE",
                          "tolerance": result["margin"], "alpha_one_sided": alpha,
                          "alpha_nominal": result.get("alpha_nominal", alpha), "look": result.get("look", 1),
                          "ci_level": 1 - 2 * alpha, "floor": result.get("floor"),
                          "sequential": result.get("sequential")},
        "estimate": {"estimator": result["method"], "estimator_selection_reason": result["method_reason"],
                     "point": est["delta"]["estimate"], "ci": [est["delta"]["lo"], est["delta"]["hi"]],
                     "base": est["base"]["estimate"], "cand": est["cand"]["estimate"],
                     "arms": {arm: {"estimate": est[arm]["estimate"], "ci": [est[arm]["lo"], est[arm]["hi"]],
                                    "repeats": result[arm]["repeats"], "run_id": result[arm]["run_id"]}
                              for arm in ("base", "cand")},
                     "coverage_receipt": result.get("receipt")},
        "secondary_endpoints": result.get("secondary_endpoints"),
        "verdict": {"outcome": out["outcome"], "certifying": out["certifying"], "blocking": out["blocking"],
                    "verdict_under_base_protocol": under_base if changed else None,
                    "reasons": out["reasons"], "next_action": out["next_action"],
                    "plain_language": out["plain_language"], "exit_code": result["exit_code"]},
        "evidence": {
            "key": result.get("evidence_key"),
            "completeness": {"cases_paired": result["cases_paired"],
                             "cases_only_base": len(result.get("cases_only_base") or []),
                             "cases_only_cand": len(result.get("cases_only_cand") or []),
                             # human labels corrected the grader; code-graded results have none to correct
                             "calibrated": bool(result.get("calibrated")) and result["method"] != "raw",
                             **(result.get("replay_integrity") or {"nearest_substitutions": 0, "stale_spans": 0})},
            "traces": {"base_run": result["base"]["run_id"], "cand_run": result["cand"]["run_id"],
                       "base_traces": result["base"].get("traces"), "cand_traces": result["cand"].get("traces"),
                       "store": result.get("store")},
            "judge": {"fingerprint": judge["fingerprint"], "type": judge["type"], "model": judge["model"],
                      "calibration": (judge.get("calibration") or {}).get("status"), "kappa": q.get("kappa"),
                      "sensitivity": q.get("q1"), "specificity": q.get("q0"), "probes": judge.get("probes_run"),
                      "transfer_audited": (result.get("judge_swap") or {}).get("transfers")},
            "labels": {**{k: v for k, v in (judge.get("labels") or {}).items() if k != "interval_effect"},
                       "batch_digest": labels_batch},
            "contract": {"present": (result.get("contract") or {}).get("present", False),
                         "new_error_cases": (result.get("contract") or {}).get("new_error_cases", 0)},
            "attribution": {"site": top.get("site") if isinstance(top, dict) else None,
                            "share": top.get("share") if isinstance(top, dict) else None} if top else None,
            "controls": result.get("control_arm"),
            "agent_queries": result.get("agent_queries"),
            "adequacy": {"next_action": (out.get("next_action") or {}).get("type"),
                         "needed_cases": (result.get("decision") or {}).get("needed_cases")},
            "case_status": result.get("case_status"),
        },
        "reproducibility": {"tool": f"calibragate {result['tool']['version']}",
                            "python": platform.python_version(), "platform": sys.platform,
                            "base_run_id": result["base"]["run_id"], "cand_run_id": result["cand"]["run_id"],
                            "grader_fingerprint": judge["fingerprint"], "protocol_digest": proto["digest"],
                            "command": [_portable(c) for c in command] if command else command},
        "oversight": result.get("oversight") or {},
        "compliance_refs": assurance.compliance_refs(),
        "integrity": {"canonicalization": "RFC 8785 (JCS)", "algorithm": "sha256",
                      "previous_record_digest": previous, "digest": "", "signatures": []},
    }
    record = _clean(record)
    record["assurance_level"] = assurance.level(record)
    record["integrity"]["digest"] = digest(record)
    return record


def verify(record: dict[str, Any]) -> bool:
    return record.get("integrity", {}).get("digest") == digest(record)


# ------------------------------------------------------------------------------------------------------------
# ledger: one file per record, chained by digest
# ------------------------------------------------------------------------------------------------------------
def ledger_records(directory: str | Path, system: str | None = None) -> list[dict[str, Any]]:
    """Verdict records and events, in chain order per system (see calibragate.ledger)."""
    from . import ledger

    return [{k: v for k, v in r.items() if k != "_path"} for r in ledger.records(directory, system)]


def ledger_head(directory: str | Path, system: str | None = None) -> str | None:
    """The newest record's digest in `system`'s chain (default: the only system, or "local")."""
    from . import ledger

    if system is None:
        systems = {ledger.system_of(r) for r in ledger.records(directory)}
        system = systems.pop() if len(systems) == 1 else "local"
    return ledger.head(directory, system)


def prior_evidence_keys(directory: str | Path, subject: dict[str, Any]) -> list[str]:
    """Evidence keys of earlier verdicts on the same change, in chain order (records without a key count as distinct
    evidence each, the conservative choice)."""
    key = subject.get("pull_request") or subject.get("head_ref")
    if not key:
        return []
    out = []
    for r in ledger_records(directory):
        s = r.get("subject") or {}
        if r.get("gvr_version") and (s.get("pull_request") == key or s.get("head_ref") == key):
            out.append((r.get("evidence") or {}).get("key") or r.get("id", ""))
    return out


def prior_looks(directory: str | Path, subject: dict[str, Any]) -> int:
    """Earlier verdicts for the same change (same PR, or same head branch when there is no PR number)."""
    return len(prior_evidence_keys(directory, subject))


def append(directory: str | Path, record: dict[str, Any], sign: str | None = None) -> Path:
    """Write the record as `ledger/<ULID>.json` (never overwrites); optionally sign it (Sigstore, keyless)."""
    from . import ledger

    path = ledger.write(directory, record)
    if sign:
        ledger.sign_file(path, sign)
    return path


def verify_ledger(directory: str | Path, identity: str | None = None) -> list[str]:
    """Problems found: an edited record, a broken chain, labels recorded after the verdict that used them."""
    from . import ledger

    return ledger.verify(directory, identity)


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
        return {"timeUnixNano": str(int(result.get("created", time.time()) * 1e9)),
                "eventName": "gen_ai.evaluation.result",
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


# ------------------------------------------------------------------------------------------------------------
# in-toto attestation and an OTel span for the gate
# ------------------------------------------------------------------------------------------------------------
PREDICATE_TYPE = "https://github.com/Micky659/calibragate/predicate/gvr/v0"


def to_intoto(record: dict[str, Any], artifacts: dict[str, str] | None = None) -> dict[str, Any]:
    """An in-toto v1 Statement whose predicate is the GVR. Subjects are the evaluated runs (by their digest) and any
    extra artifacts (name -> 'sha256:<hex>'), so the verdict can be attached to a build with standard tooling
    (e.g. `cosign attest --type <PREDICATE_TYPE>` or GitHub artifact attestations)."""
    subjects = []
    for name, dig in (artifacts or {}).items():
        algo, _, hexd = dig.partition(":")
        subjects.append({"name": name, "digest": {algo or "sha256": hexd}})
    for arm in ("base_run", "cand_run"):
        rid = (record.get("subject") or {}).get(arm)
        if rid:
            subjects.append({"name": f"calibragate-run:{arm}", "digest": {"sha256": hashlib.sha256(
                str(rid).encode()).hexdigest()}})
    return {"_type": "https://in-toto.io/Statement/v1", "subject": subjects, "predicateType": PREDICATE_TYPE,
            "predicate": record}


def to_otel_span(result: dict[str, Any], record: dict[str, Any] | None = None) -> dict[str, Any]:
    """OTLP/JSON with one `calibragate.gate` span. Attributes under `gen_ai.evaluation.ci.*` are a proposal for the
    OpenTelemetry GenAI conventions; nothing in them is standard yet."""
    import secrets

    out, d = result["outcome"], result["estimate"]["delta"]
    t1 = int(result.get("created", time.time()) * 1e9)
    attrs: dict[str, Any] = {
        "gen_ai.evaluation.name": "calibragate.gate",
        "gen_ai.evaluation.ci.verdict": out["outcome"],
        "gen_ai.evaluation.ci.blocking": bool(out["blocking"]),
        "gen_ai.evaluation.ci.estimand": result["estimand"],
        "gen_ai.evaluation.ci.estimate": float(d["estimate"]),
        "gen_ai.evaluation.ci.lower": float(d["lo"]),
        "gen_ai.evaluation.ci.upper": float(d["hi"]),
        "gen_ai.evaluation.ci.level": float(1 - 2 * result["alpha"]),
        "gen_ai.evaluation.ci.margin": float(result["margin"]),
        "gen_ai.evaluation.ci.cases": int(result["cases_paired"]),
        "gen_ai.evaluation.ci.estimator": result["method"],
        "gen_ai.evaluation.ci.calibrated": bool(result.get("calibrated")),
        "gen_ai.evaluation.ci.protocol_digest": result["protocol"]["digest"],
        "gen_ai.evaluation.ci.grader_fingerprint": result["judge"]["fingerprint"],
    }
    if record:
        attrs["gen_ai.evaluation.ci.record_id"] = record["id"]
        attrs["gen_ai.evaluation.ci.record_digest"] = record["integrity"]["digest"]

    def val(v: Any) -> dict[str, Any]:
        if isinstance(v, bool):
            return {"boolValue": v}
        if isinstance(v, int):
            return {"intValue": str(v)}
        if isinstance(v, float):
            return {"doubleValue": v if math.isfinite(v) else 0.0}
        return {"stringValue": str(v)}

    span = {"traceId": secrets.token_hex(16), "spanId": secrets.token_hex(8), "name": "calibragate.gate",
            "kind": 1, "startTimeUnixNano": str(t1), "endTimeUnixNano": str(t1),
            "attributes": [{"key": k, "value": val(v)} for k, v in attrs.items()],
            "status": {"code": 2 if out["blocking"] else 1, "message": out["outcome"]}}
    return {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name",
                                                            "value": {"stringValue": "calibragate"}}]},
                               "scopeSpans": [{"scope": {"name": "calibragate", "version": result["tool"]["version"]},
                                               "spans": [span]}]}]}
