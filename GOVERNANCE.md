# Governance

CalibraGate is maintained by Akshat Kothari. This file says how decisions are made and how the open formats it
defines (GVR, CLR, the `gen_ai.evaluation.ci.*` attributes) can change.

## Decisions

* **Code and defaults.** The maintainer decides, in public pull requests. A change to a statistical default (the
  interval, the estimand, the look spending, the sampler) needs a `cg x conformance` run in the PR that shows the
  kill criteria in `docs/conformance.md` still hold, or a written reason why a criterion changed.
* **Verdict semantics.** Exit codes, outcome names and the decision rule are a public interface: they change only in
  a minor release, with a changelog entry and a migration note.
* **Security.** Report vulnerabilities privately through GitHub's "Report a vulnerability" on the repository; do
  not open a public issue.

## The open formats

| format | schema | stability |
|---|---|---|
| Gate Verdict Record (GVR) v0 | `schemas/gvr-v0.schema.json` | draft: fields may be added; none removed or re-typed within v0 |
| Calibration Label Record (CLR) v0 | `schemas/clr-v0.schema.json` | draft: same rule |
| Ledger v0 (one file per record, per-system hash chain) | `calibragate/ledger.py` | draft |
| `gen_ai.evaluation.ci.*` span attributes | `docs/drafts/otel-genai-sig-issue.md` | a proposal to the OpenTelemetry GenAI SIG; nothing in it is standard |

* A v1 of a format is cut only after a second, independent implementation reads and writes it (the conformance kit
  in `conformance-kit/` is the test).
* Anyone can propose a field: open an issue titled `[format] …` with the field, its type, why a verdict or label
  needs it, and an example record.
* Records are never rewritten to a new version. A reader of v1 must still read v0.

## What CalibraGate will not become

The scope is a merge gate. Dashboards, production monitoring, trace viewers, red-teaming suites, metric zoos and
judge juries are out of scope (see the roadmap's "never build" list), so the gate stays small enough to audit.

## Compliance claims

The evidence pack (`cg evidence-pack`) maps ledger fields to clauses of the EU AI Act, ISO/IEC 42001, the NIST AI RMF
and SOC 2 as **pointers**. CalibraGate does not claim, and its documentation must not say, that using it makes a
system compliant with anything.
