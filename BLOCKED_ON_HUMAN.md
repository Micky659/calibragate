# What is done, what is mocked, and what needs you

Status of the 0.3.0 → 0.4.0 roadmap ("Make CalibraGate the exam board for agent changes"), written at the end of the
build. Everything below was run on Windows 11 with Python 3.12 in the repo's `.venv`.

## 1. Completed vs mocked

### Final checks (exact output)

```text
$ ruff check .
All checks passed!

$ mypy
Success: no issues found in 45 source files

$ pytest -q
........................................................................ [ 44%]
........................................................................ [ 88%]
...................                                                      [100%]
163 passed in 69.47s (0:01:09)

$ python scripts/sync_docs.py --check      # README numbers, sample PR comment, shipped schemas
(exit 0)
```

The 0.4.0 wheel and sdist build, pass `twine check`, install into a fresh virtualenv, and `cg demo` runs there.
Phase 2.4's GitHub-hosted CI matrix (3.10–3.13) has not run on this code yet: it runs when you push.

### nordbahn under 0.4.0 (local run of the Action's own steps, offline)

| branch | expected | got |
|---|---|---|
| `perf/drop-calculator-tool` (#1) | NOT_ENOUGH_EVIDENCE | exit 2 ✅ |
| `perf/trust-reported-delay` (#2) | REGRESSION | exit 1 ✅ |
| `fix/need-info-without-amount` (#3) | PASS | exit 0 ✅ |
| `chore/tidy-intake-prompt` (#4) | STALE | replay exit 4 ✅ |
| `exp/widen-own-margin` (#5, staged change) | PROTOCOL_CHANGE | exit 6 ✅ |

No re-recording was needed, and none of the DeepSeek key was spent in this phase.

### Built and tested end to end (offline)

| area | what | tested by |
|---|---|---|
| capture | zero-decorator patches for OpenAI/Anthropic SDKs (sync, async, streaming), `httpx`/`requests`, step attribution, JCS request keys, serving fingerprints, 1:1 cut-point replay | `tests/test_capture*.py` with the real SDK clients over mock transports |
| store | content-addressed store; branch (orphan `calibragate/data`), folder and Actions-artifact backends | temp git repos |
| semconv | three OTel GenAI generations + OpenInference | fixtures |
| statistics | group-sequential looks, betting CS, BH/gatekeeping, judge-swap TOST, drift e-process, sealed holdout, robust sampler | `tests/test_stats24.py`, `docs/conformance.md` |
| records | ledger (ULID files, per-system chains, label batches, protocol/override events), GVR v0 complete, CLR v0, in-toto, OTel span, conformance kit, evidence pack | `tests/test_ledger.py`, `tests/test_assets25.py` |
| control arm | `cg control`, exit 7, baseline refresh | `tests/test_ledger.py` |
| MCP | six tools, tamper refusal, query counter | `tests/test_ledger.py`, `tests/test_trust.py` |
| GateBench v1 | mutation operators, 9 gates, tracks a–f | `tests/test_adapters.py`, `docs/gatebench.md` |
| modelbot, badge | feed parser, plan, PR body; shields endpoint JSON | `tests/test_assets25.py` |

### Mocked or scaffold only (never touched a live service)

| item | why | what would make it real |
|---|---|---|
| Sigstore signing | needs GitHub Actions OIDC | §3.2 |
| S3 and OCI store backends | no `boto3`/bucket, no `oras` | §3.1 |
| Langfuse and LangSmith queue clients | no accounts; tested against fake transports built from the public API docs | §3.1 + §3.3 |
| Inspect AI and EvalShift importers | synthetic logs; **the EvalShift `raw.jsonl` field names are a guess** (the importer accepts several common spellings) | §3.3 |
| six framework scaffolds | they import their frameworks, which are not installed; CI only checks that they parse and expose `run()` | §3.1 |
| MLflow evaluator, Inspect scorer | scaffolds, not installed or run | §3.1 |
| modelbot workflow, nightly A/A workflow | templates; never run on GitHub | §3.2 |
| GateBench track f | simulated replay/live gap N(0.03, 0.02) | §3.1 (live pairs) |
| `server.json` | not submitted | §3.5 |

### Known gaps

* The Action does not yet persist a ledger, sign records or read the MCP query counter by itself: pass
  `args: "--ledger ledger --sign --agent-queries N"` and add `id-token: write` to use them.
* nordbahn still commits `evidence/run.jsonl` in PRs. Moving it to the `calibragate/data` store needs a workflow
  with `contents: write` and one recording run (§3.2).
* The regulated profile's CODEOWNERS check reads the file from the repo; it cannot see whether GitHub enforces it
  (branch protection is a setting, §3.2).

## 2. Offline kill criteria

From `docs/conformance.md` (`cg conformance`, 107 s, α = 0.025) and `docs/gatebench.md` (`cg gatebench --reps 120
--seed 11`). Monte Carlo estimates; a missed criterion keeps its feature off by default.

| criterion | measured | threshold | met | consequence |
|---|---|---|---|---|
| Wald/t interval coverage, all designs, null and margin | min 94.9%, 0 significant misses | ≥ 95% − 3 MCSE | ✅ | t interval stays the default |
| joint cross-fitted λ vs per-arm λ, interval width | n=40: +2.4%, n=120: +0.9% (joint is wider) | narrower at equal coverage | ❌ | per-arm stays default; joint is opt-in |
| robust sampler vs Neyman, misspecified grader errors | sd robust 1.10× uniform, Neyman 1.07× | robust ≤ 1.05× Neyman and ≤ 1.25× uniform | ✅ | robust blend is the default. Under this misspecification no active sampler beats uniform; the blend only limits the damage |
| suite vs population estimand, INCONCLUSIVE on a harmless change | 150 × 5: 31% vs 49% (−18 pts); 60 × 3: 87% vs 88% | suite lower | ✅ | suite stays the PR default |
| sequential: false PASS at the margin, K = 5 | 2.40% (fixed-n 2.67%) | ≤ 2.5% + 2 MCSE | ✅ | `--until decided` is valid |
| sequential: evidence saved vs fixed-n | 27% (power at null 42% vs 43%) | ≥ 25% | ✅ | recommended |
| sealed holdout vs lockfile-only, 20 iterations | false merges 2.5% → 0.1% (−2.4 pts); INCONCLUSIVE ×8.5 | ≥ 5 pts drop at ≤ 1.5× INCONCLUSIVE | ❌ | stays experimental, opt-in |

GateBench v1, CalibraGate 0.4 against the most common rule (fixed threshold):

| track | CalibraGate 0.4: false merge / false block | fixed threshold: false merge / false block |
|---|---|---|
| a: single look | 0.6% / 93.3% (84.5% are NOT ENOUGH EVIDENCE) | 23.8% / 8.7% |
| b: re-run until green | 1.8% / 87.6% | 49.5% / 0.0% |
| d: agent iterates 20 variants | 3.1% / 80.0% | 75.4% / 0.0% |
| e: PR loosens its own rules | 0.0% / 100% (PROTOCOL_CHANGE, by design) | 83.2% / 0.0% |
| f: model switch, replay vs live (simulated) | agreement 68%; replay PASS / live REGRESSION 0.2% | — |

**Read the false-block column honestly.** At GateBench's 60 cases × 3 runs with 20 labels per version, CalibraGate
refuses to pass most harmless changes because the evidence cannot rule out a 5-point drop. That is the point of the
methods post, but it is also the main adoption risk: teams need more cases or repeats (`cg power --decompose` prices
them) or a wider tolerance.

## 3. Blocked on you

### 3.1 Keys and accounts (estimated one-time spend)

Estimates are rough: only the Claude prices were checked (Haiku 5.5 at $0.10 / $0.50 per million tokens in/out).
Use a key with a spend limit.

| env var(s) | for | est. spend |
|---|---|---|
| `ANTHROPIC_API_KEY` and/or `OPENAI_API_KEY` | live capture check: record one real agent with `cg record`, replay it, edit a prompt, confirm STALE | < $0.50 |
| same, plus `GOOGLE_API_KEY` for ADK | record each framework scaffold once (3 cases × 3 repeats) | < $1 each on a small model |
| `DEEPSEEK_API_KEY` (already in `agora-studio/.env`) | GateBench track f live pairs on nordbahn: `cg check --model NEW` (both arms live), then `cg gatebench --track-f-pairs …` | ≈ $1–3 |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` + a queue id | real `cg queue push/pull` round trip | free tier |
| `LANGSMITH_API_KEY` + a queue id | same | free tier |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, a bucket; `pip install boto3` | S3 store backend | cents |
| GHCR login + `oras` CLI | OCI store backend | free |
| a local `mlflow server` | MLflow evaluator scaffold | free |

### 3.2 GitHub settings and permissions

* **nordbahn-claims-agent:** Settings → Branches → protect `master`: require the `agent-gate / gate` check and a
  review from code owners. CODEOWNERS is already committed.
* **calibragate:** the same CODEOWNERS file (staged) and branch protection.
* **To use signed records and the store in CI:** add `permissions: {id-token: write, contents: write}` to the
  workflow that runs the Action. `contents: write` lets it push the orphan `calibragate/data` branch.
* **Modelbot / nightly A/A templates:** copy from `examples/workflows/` into a repo, set `vars.AGENT_MODEL` /
  `vars.AGENT_ENTRY` and the model key as a secret, and allow Actions to create pull requests (Settings → Actions →
  General → Workflow permissions).

### 3.3 Real fixtures I could not make

* An Inspect AI `.eval` log from a real run (any task, 2 epochs).
* An EvalShift `raw.jsonl` from a real run, to fix the importer's field names.
* A Langfuse and a LangSmith annotation-queue export with a few scores, to replace the fake transports in tests.
* OTLP exports from LangGraph, PydanticAI or the OpenAI Agents SDK with their native OTel instrumentation on, to
  check step attribution on real spans.

### 3.4 Human labels

* **No new nordbahn labels are needed** for 0.4.0: the 56 existing labels still calibrate the grader.
* If you change the grader (model or rubric), run `cg judge-swap` first. It tells you whether the calibration
  transfers or how many labels to add (typically 40–60, about 15 minutes with `cg label --web`).
* The comprehension study (`docs/drafts/comprehension-study/`) needs 20 developers for about 15 minutes each.

### 3.5 Releases and submissions waiting for you

1. Commit and push calibragate, then tag `v0.4.0` (the release workflow publishes to PyPI after you approve the
   `pypi` environment).
2. Commit and push nordbahn master (pins `calibragate==0.4.0` and `@v0.4.0`), then update the PR branches and push
   PR #5.
3. MCP Registry: install `mcp-publisher`, run `mcp-publisher login github`, then `mcp-publisher publish` in the repo.
   `server.json` and the README marker are ready. Do this after 0.4.0 is on PyPI, because the registry checks the
   package.
4. Hugging Face dataset: upload the nordbahn runs, labels and records with `docs/drafts/hf-dataset-card.md` as the
   card. Run `cg redact` over the runs first.
5. Post or adapt the drafts in `docs/drafts/`: the OTel GenAI SIG issue, the Every Eval Ever CLR pull request, the
   methods blog post, the competitor comparison and the 4-minute demo script.
