"""Assurance levels for a verdict, and an evidence pack that points from a ledger to the clauses an auditor asks about.

The levels say how much a verdict can bear, from what the record itself shows (not from what anyone claims):

    AAL-0  advisory: the grader is not checked against people, or the record is incomplete
    AAL-1  calibrated: human labels correct the grader; rules read from the base branch; verdict hash-chained
    AAL-2  governed: AAL-1, and the rules are code-owned, the record is signed (Sigstore, keyless) and
           every override or rule change is itself a signed ledger event
    AAL-3  release-grade: AAL-2, and the estimand is the case population (not just these cases), the grader's
           transfer was audited after any change, and the evidence used sealed or pre-registered cases

The evidence pack maps record fields to clauses in the EU AI Act, ISO/IEC 42001, the NIST AI RMF and SOC 2. These
are POINTERS to where the evidence for a clause lives. They are not a claim of compliance, which only an
auditor can assess for a whole system and organisation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

LEVELS = {
    "AAL-0": "advisory: the grader is not checked against people, or the record is incomplete",
    "AAL-1": "calibrated: human labels correct the grader; rules from the base branch; verdict hash-chained",
    "AAL-2": "governed: AAL-1 plus code-owned rules, a signed record, and signed overrides and rule changes",
    "AAL-3": "release-grade: AAL-2 plus the population estimand, an audited grader transfer, and sealed cases",
}

DISCLAIMER = ("These are pointers to where evidence for each clause can be found in the ledger. They are not a "
              "statement that the system complies with any regulation or standard; only an auditor can assess that.")

# clause -> (what the record shows, the record fields that hold it)
POINTERS: dict[str, list[tuple[str, str, list[str]]]] = {
    "EU AI Act": [
        ("Art. 9(8)", "testing against prior defined metrics and probabilistic thresholds, before release",
         ["protocol", "decision_rule", "estimate", "verdict"]),
        ("Art. 12", "automatic recording of events over the system's lifetime (logs)",
         ["integrity.previous_record_digest", "id", "created_at"]),
        ("Art. 14", "human oversight: people can override and their decisions are recorded",
         ["oversight", "evidence.labels"]),
        ("Art. 15(1)", "declared levels of accuracy, with their uncertainty",
         ["estimate.ci", "estimate.coverage_receipt"]),
    ],
    "ISO/IEC 42001": [
        ("A.6.2.4", "AI system verification and validation", ["estimate", "verdict", "evidence.judge"]),
        ("A.6.2.5", "AI system deployment: changes approved and recorded", ["protocol", "oversight"]),
        ("A.6.2.6", "operation and monitoring", ["evidence.controls", "evidence.judge.drift"]),
        ("A.6.2.8", "event logs of the AI system", ["integrity", "id"]),
        ("A.9.3", "objectives for responsible use: measured against declared tolerances",
         ["decision_rule.tolerance", "secondary_endpoints"]),
    ],
    "NIST AI RMF 1.0": [
        ("MEASURE 2.1", "test sets, metrics and details about the tools used are documented",
         ["estimand", "reproducibility"]),
        ("MEASURE 2.5", "validity and reliability demonstrated, with limitations",
         ["estimate.coverage_receipt", "evidence.completeness"]),
        ("MEASURE 4.2", "measurement results are validated by humans", ["evidence.labels"]),
        ("MANAGE 4.1", "post-deployment monitoring and change management", ["evidence.controls", "protocol"]),
    ],
    "SOC 2 (2017 TSC)": [
        ("CC8.1", "changes are authorised, tested and approved before release", ["verdict", "protocol", "oversight"]),
        ("CC7.2", "anomalies are monitored and evaluated", ["evidence.controls"]),
    ],
}


def level(record: dict[str, Any]) -> str:
    """The assurance level this record supports. Read only from the record itself."""
    ev = record.get("evidence") or {}
    comp = ev.get("completeness") or {}
    calibrated = bool(comp.get("calibrated"))
    from_base = str((record.get("protocol") or {}).get("read_from", "")).startswith("merge-base")
    if not calibrated or not from_base or comp.get("stale_spans"):
        return "AAL-0"
    sigs = (record.get("integrity") or {}).get("signatures") or []
    governed = bool(sigs) and bool((record.get("protocol") or {}).get("codeowners"))
    if not governed:
        return "AAL-1"
    release = (record.get("estimand") or {}).get("name") == "population" and bool(
        (ev.get("judge") or {}).get("transfer_audited")) and bool(ev.get("sealed"))
    return "AAL-3" if release else "AAL-2"


def compliance_refs(record: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Clause pointers, attached to every record (`compliance_refs`)."""
    return [{"framework": fw, "clause": c, "evidence": what, "fields": fields}
            for fw, rows in POINTERS.items() for c, what, fields in rows]


def _get(record: dict[str, Any], dotted: str) -> Any:
    cur: Any = record
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def evidence_pack(ledger_dir: str | Path, out: str | Path, system: str | None = None) -> Path:
    """A Markdown evidence pack: per clause, which verdicts and events in the ledger hold evidence for it."""
    from . import ledger as L

    recs = [r for r in L.records(ledger_dir, system)]
    verdicts = [r for r in recs if r.get("kind", "pull_request") not in L.KINDS or r.get("gvr_version")]
    events = [r for r in recs if r.get("ledger_version")]
    problems = L.verify(ledger_dir)
    lines = ["# Evidence pack", "",
             f"> {DISCLAIMER}", "",
             f"Ledger: `{ledger_dir}` · {len(verdicts)} verdict record(s), {len(events)} event(s) · chain: "
             + ("intact" if not problems else f"**{len(problems)} problem(s)**: " + "; ".join(problems[:3])), ""]
    by_level: dict[str, int] = {}
    for v in verdicts:
        by_level[v.get("assurance_level") or level(v)] = by_level.get(v.get("assurance_level") or level(v), 0) + 1
    lines += ["## Assurance levels", "", "| level | meaning | verdicts |", "|---|---|---:|"]
    lines += [f"| {k} | {m} | {by_level.get(k, 0)} |" for k, m in LEVELS.items()]
    lines += ["", "## Where the evidence for each clause is", ""]
    for fw, rows in POINTERS.items():
        lines += [f"### {fw}", "", "| clause | what the ledger shows | fields | records holding it |", "|---|---|---|---:|"]
        for clause, what, fields in rows:
            n = sum(1 for v in verdicts if any(_get(v, f) not in (None, [], {}) for f in fields))
            lines.append(f"| {clause} | {what} | {', '.join(f'`{f}`' for f in fields)} | {n} |")
        lines.append("")
    if events:
        lines += ["## Oversight and change events", "", "| when | kind | by | summary |", "|---|---|---|---|"]
        for e in events:
            b = e.get("body") or {}
            summary = b.get("reason") or b.get("rationale") or (f"{b.get('count')} labels" if
                                                                 e.get("kind") == "label_batch" else "")
            lines.append(f"| {e.get('created_at')} | {e.get('kind')} | {e.get('actor')} | {str(summary)[:120]} |")
        lines.append("")
    p = Path(out)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
