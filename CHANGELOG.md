# Changelog

## 0.3.0

The gate becomes an exam board: rules come from the base branch, every outcome has its own exit code, and every
verdict is a verifiable record.

**New**
- `evals/gate.toml` with profiles (`annoying`, `costly`, `dangerous`, `regulated`), read from the merge base.
  PRs that edit their own rules get `PROTOCOL_CHANGE` and are graded under main's.
- Outcomes and exit codes: `PASS` 0, `REGRESSION` 1, `NOT_ENOUGH_EVIDENCE` 2, `JUDGE_UNTRUSTED` 3, `STALE` 4,
  `CONTRACT_VIOLATION` 5, `PROTOCOL_CHANGE` 6, `ADVISORY` 10; errors use sysexits codes, never verdict codes.
- `suite` estimand (default) next to `population`; look-spending α·2/(k(k+1)) across repeated verdicts.
- Coverage receipt per verdict and `RECEIPT_ABOVE_TARGET`; the cheapest `next_action` (repeats, labels or cases).
- Gate Verdict Record v0 (JCS digest, hash chain), `calibragate verify`, SARIF, JUnit and OTel event sinks.
- `init`, `label`, `add`, `migrate`, `mcp` (read-only MCP server, legacy and stateless protocol eras), `bench`.
- GateBench v0 and `docs/gatebench.md`; agent skill in `skills/calibragate/SKILL.md`; JSON Schemas in `schemas/`.
- Action: baseline from the base branch, freshness replay with a STALE comment, a comment on every outcome
  including errors, `--look` from `run_attempt`, SARIF/JUnit/record uploads, `fail-on-advisory`.
- SDK: streaming and async-generator model calls, `arun_case`, code fingerprints on `@cg.llm` (an edited prompt
  constant now makes the cassette stale), strict tool replay by default.
- Labels: `?` (unsure) counts at its worst case; no default choice in the terminal labeller.

**Fixed**
- Identical or deterministic runs no longer produce zero-width intervals.
- Labels-only estimates use the Hájek ratio estimator and stay in [0, 1].
- Small-sample tails: Student-t critical values (Welch–Satterthwaite df) and a Jeffreys floor on label residuals.
- Rogan–Gladen arm estimates are consistent with the reported difference.
- SDK objects are hashed by content, never by type name; configuration typos fail with a suggestion.
- The PR comment no longer says "PPI++"; the verdict is explained in plain language.
