# Changelog

## 0.5.0

Easier to start, easier to read.

**New**
- `cg check before.csv after.csv`: compare results you already have. Reads CSV, TSV, JSON and JSONL tables, Promptfoo,
  DeepEval, Inspect AI, EvalShift and JUnit XML. Format and columns are detected. One file with both versions works too.
  `--graded-by code|human|ai` says who decided pass or fail.
- `calibragate.compare(before, after)` for notebooks: files, lists of rows or DataFrames.
- `cg status` (or just `cg`): what is set up, what is missing, the next step. `cg explain WORD`: verdicts and terms in plain
  words. Mistyped commands get a suggestion.
- `cg record` and `cg check` need no arguments: one recording, `evals/run.jsonl`, compared with main's version from git.
- `exact = true` for a Python grader that defines what is correct: no human grades needed.
- `cg check --open` opens the report; `--details` prints the statistics.
- `cg init` picks the grader from the provider, model and endpoint your code uses, imports `promptfooconfig.yaml`, and adds
  the step that installs your agent's packages in CI. `cg add` reads a CSV of questions. `cg label` works on result files.

**Changed**
- The terminal result starts with the answer, the cases that got worse and the next step. It says when a test set is too
  small to confirm your limit at all.
- The first pull request, when main has no recording yet, passes and says that it sets the baseline. It used to fail.
- Usage errors exit with 64. They exited with 2, which means `NOT_ENOUGH_EVIDENCE`.
- `clr export` warns when it marks every label as not written by the change's author, and takes `--surface`.
- Removed the untested MLflow plugin and the unpublished `calibragate-core` package.

**Fixed**
- A pull request that edits the code of its own Python grader is now a `PROTOCOL_CHANGE`. It went unnoticed before.
- `cg record` with only draft cases, or when every run failed, no longer reports success.
- Cases that are in only one of the two runs are reported. They were dropped silently.
- An unknown model price shows as unknown, not $0.00.
- An edit made in the same second as a commit, keeping the file size, could be missed by `cg store`: the old recording was
  then taken as current.
- A draw that nobody has started to grade no longer widens the result.
- `cg init` could suggest a function that takes no question, or miss the agent when a parent folder was called `build` or
  `tests`. `grader.lock` now records the rubric, and a model edited only in `gate.toml` gets a warning.

## 0.4.1

What broke when 0.4.0 met real services: live DeepSeek runs, Langfuse, LangSmith, and exports from Inspect AI, EvalShift
and PydanticAI. The fixtures in `tests/fixtures/` are now real.

**New**
- Action inputs `ledger`, `ledger-store` (`artifact` or `branch`), `sign` and `agent-queries`, all off by default. Two
  jobs that finish together cannot fork the chain: the later one is graded again on top of the first.
- Pointer files: `store put --ref FILE` writes one line that pins a stored recording by digest, accepted wherever a run
  file is. `store ledger-get` / `ledger-put`; `store push` exits 75 when someone else pushed first.
- `verify --identity` checks which workflow signed the records. `queue pull` counts drawn items nobody has graded.
- `import-graded --role/--scorer`; `.eval` files with Zstandard compression (extra `inspect`).
- GateBench: a sizing table (cases, repeats, labels, tolerance, grader) and track f from real result pairs.
- `check --model` writes `result.json` and honours `--json`, `--md`, `--report` and `--gvr`.

**Fixed**
- Zero-decorator recordings of OpenAI-compatible APIs could not be replayed: redaction took the `created` timestamp for
  a phone number and broke the stored JSON. JSON is now redacted value by value. **Re-record 0.4.0 captures.**
- A run read back from the store had its cases reordered, which changed its run id, so its human labels were ignored.
- The agent fingerprint changed when the recorded code was committed. It now depends on file contents only.
- Signature bundles were read as ledger records, and signatures were checked without a signer, so every signed ledger
  failed `verify`.
- `--agent-queries` crashed while writing the PR comment.
- EvalShift importer: the field names were guesses and all wrong; it now reads `raw.jsonl` with `scores.jsonl`.
- PydanticAI traces: the question and answer were read as empty.
- Langfuse: traces go through OTLP (the ingestion API no longer takes them). LangSmith: the newest feedback wins, EU
  workspaces work, and runs that are still being ingested are retried.
- An agent that crashes on replay is reported as a crash. `store pull` no longer drops unpushed recordings.
- Workflow templates: `nightly-aa.yml` lacked a required flag; `modelbot.yml` put feed text into the shell script.

**Changed**
- Agent fingerprints differ from 0.4.0. `LANGFUSE_BASE_URL` is preferred over `LANGFUSE_HOST`.

## 0.4.0

Recordings without decorators, verdicts you can look at more than once, and a ledger an auditor can follow.

**New**
- Zero-decorator capture: `record` patches the OpenAI and Anthropic SDKs (sync, async, streaming) and
  `httpx`/`requests` for configured model hosts; step attribution from OTel GenAI spans, then framework names, then
  `file:line`. Request keys are JCS digests with volatile fields normalised; the serving fingerprint is recorded and a
  mismatch counts as stale. Replay is a 1:1 multiset per repeat that goes live at the first divergence and reports
  `replay_validity`.
- Content-addressed recording store (`store`): orphan `calibragate/data` branch by default; folder, Actions artifact,
  S3 and OCI backends; `store://<agent_fingerprint>` wherever a run file is accepted. Reads all three OTel GenAI
  semconv generations and OpenInference; `lint --semconv` pins one.
- `cg` command, `evals/gate.toml` everywhere (CLI, Action, pytest plugin), strict config validation with JSON
  Schemas for the gate and grader configs.
- `check --until decided`: group-sequential looks with exact boundaries (O'Brien–Fleming to pass, Pocock against
  harm); betting confidence sequences for unbounded loops; Benjamini–Hochberg and gatekeeping for secondary metrics.
- `judge-swap` (anchor audit with TOST on sensitivity, specificity and ΔJ), `drift` (experimental e-process),
  `holdout` (experimental sealed split with a query budget), `conformance` (the statistical kill criteria).
- Ledger: one ULID file per record, a hash chain per system, label batches chained before their verdict, signed
  `protocol_change` and `oversight.override` events, Sigstore keyless signing (`--sign`, extra `sign`).
- `control`: a live control arm when the baseline is old or serving changed; new outcome `ENVIRONMENT_DRIFT`, exit 7.
- GVR v0 complete (`assurance_level`, `evidence.*`, `oversight`, `compliance_refs`); CLR v0 for labels (`clr`);
  in-toto attestations (`attest`); a `calibragate.gate` OTel span with proposed `gen_ai.evaluation.ci.*` attributes;
  `conformance-kit/`; `evidence-pack` with pointers to EU AI Act, ISO/IEC 42001, NIST AI RMF and SOC 2 clauses.
- MCP server with six tools (`check_change`, `explain`, `what_would_decide`, `rerecord`, `request_labels`,
  `status`); writes to the rules are refused as `PROTOCOL_CHANGE`; per-branch query counts reach the PR comment.
- GateBench v1: mutation operators on real cassettes, nine gate rules, tracks a–f including model swap (replay vs
  live); `scripts/gatebench_charts.py`.
- `queue push/pull` for Langfuse and LangSmith annotation queues; `import-graded inspect|evalshift`.
- `modelbot` and a scheduled workflow template; a nightly A/A and control-arm template; `badge`.
- Six framework examples, Inspect / Langfuse / MLflow integrations, `GOVERNANCE.md`, `CONTRIBUTING.md`,
  `server.json` for the MCP Registry, and an OpenAI Evals migration guide.

**Fixed**
- Skipped labels are kept apart from `?` and imputed at the worst case for the verdict being tested.
- Profiles: `costly` grace period for advisory verdicts; `annoying` still blocks a grader-error REGRESSION;
  `regulated` requires CODEOWNERS, signed records and the population estimand for releases.
- Rich markup in error messages is escaped; a cp1252 console no longer crashes on non-ASCII help text.
- Committed artifacts live under `evals/`, not the gitignored `.calibragate/`; a mined `contract.yaml` is found
  automatically; degenerate mined budgets are skipped.
- Sync `run_case` works inside a running event loop; JSON errors name the file; bad `module:function` specs exit
  cleanly; every CLI argument has help text; mypy is clean (`py.typed`).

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
