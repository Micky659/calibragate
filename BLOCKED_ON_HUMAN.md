# What is done, what is not, and what needs you

Status at 0.4.1: the pass that replaced mocks with real services. Run on Windows 11, Python 3.12, and repeated in a
clean copy with a fresh Python 3.11 environment.

## 1. Verified live, and not

```text
$ ruff check .                        All checks passed!
$ mypy                                Success: no issues found in 45 source files
$ pytest -q                           187 passed
$ python scripts/sync_docs.py --check (exit 0)
```

### Real fixtures (`tests/fixtures/`)

| fixture | made with | what it uncovered |
|---|---|---|
| `inspect_refund_mini.eval` | Inspect AI 0.3.298 on `deepseek-flash`, 2 samples × 2 epochs | `.eval` files use Zstandard, which Python's `zipfile` cannot read |
| `evalshift/` | EvalShift 1.8.1, `deepseek-flash` vs `deepseek-v4-pro`, 3 cases × 2 samples | every guessed field name was wrong; scores live in a separate `scores.jsonl` |
| `pydantic_ai_otlp.json` | PydanticAI 2.83 with native OTel, one tool call | question and answer were read as empty; step attribution was right |
| annotation queues | live push and read-back on Langfuse Cloud and LangSmith (EU) | see below; **pulled grades are waiting for you (§2.1)** |

**Do the platforms keep item ids and π?** Yes, both. π is not shown to reviewers: the platform holds a salted SHA-256
commitment to it, which came back unchanged from both. Labels whose commitment is missing or does not match go to
diagnostics (κ) only, as Ruling H2 asks. Tests cover a platform that drops the metadata.

### Live DeepSeek runs (2026-12-22, $0.40 in total)

| check | result |
|---|---|
| zero-decorator capture | record, offline replay without a key (exit 0), one prompt word changed → STALE (exit 4). The first try failed: redaction had broken the recorded JSON. Fixed |
| model switch `deepseek-flash` → `deepseek-v4-pro` on nordbahn, 99 runs per arm | PASS |
| GateBench track f, same switch judged on replayed tools | replay and live agree: both PASS, 100.0% → 100.0%, gap 0.0 points. One switch with no regression in it: it does not show that replay would catch one |

### Still never run against the real thing

| item | why |
|---|---|
| Sigstore signing of a record | needs a GitHub Actions identity; the first nordbahn pull request after the migration does it. The command lines were checked against the real sigstore 4.6 client |
| six framework scaffolds (`examples/frameworks/`: OpenAI Agents SDK, Claude Agent SDK, LangGraph, PydanticAI, CrewAI, ADK) | frameworks not installed; the defaults need OpenAI, Anthropic or Google keys. PydanticAI itself ran on DeepSeek, the scaffold did not |
| MLflow evaluator, Inspect scorer (`integrations/`) | `mlflow` not installed; Inspect ran with its own scorer, not with ours |
| S3 and OCI store backends | no bucket, no `oras` |
| modelbot and nightly A/A workflows | templates: YAML, shell and every `cg` flag are checked by actionlint 1.7.12 and unit tests; never scheduled |

### Known gaps

* A pull request that changes nothing the agent does (docs only) is still graded like any other and can get
  NOT_ENOUGH_EVIDENCE, because the gate compares main's recording with itself as if it were a second sample.
* Two repositories sharing one data branch are not supported. Fork pull requests cannot write or sign records.
* The regulated profile reads CODEOWNERS from the repository; it cannot see whether GitHub enforces it.

## 2. Waiting for you

### 2.1 Six clicks: grade the test items

1. Langfuse, 3 items, score "pass or fail": open your project at <https://cloud.langfuse.com>, then **Human Annotation**
   and the queue whose id is in `.env`.
2. LangSmith, 3 items, feedback key `correct`, 1 or 0. Open **Annotation queues → calibragate-test** at
   <https://eu.smith.langchain.com>.

Grade what you see: does the answer match the reference? Then `cg queue pull` turns them into the last two fixtures.
The draw manifests are in `.calibragate/live-queues/` (not in git).

### 2.2 GitHub settings

* **nordbahn-claims-agent:** Settings → Branches → protect `master`: require `agent-gate / gate` and a code-owner review.
  Leave `calibragate/data` unprotected, or let GitHub Actions bypass: the workflow pushes to it.
* **calibragate:** the same for `master`.

### 2.3 Optional keys

| env var | for | est. spend |
|---|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` | run each framework scaffold once | < $1 each on a small model |
| `LANGFUSE_BASE_URL` (or the older `LANGFUSE_HOST`), `LANGFUSE_ANNOTATION_QUEUE_ID`, `LANGSMITH_ANNOTATION_QUEUE_ID` | already in `.env`; only needed again on another machine | free |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, a bucket | S3 backend | cents |

### 2.4 Releases and submissions

1. calibragate: commit, push, tag `v0.4.1`, approve the `pypi` environment. Then `mcp-publisher publish` for the registry.
2. nordbahn: store the recording, push `calibragate/data`, then push `master`. A new pull request makes the first signed
   record.
3. Hugging Face: `dist/hf-nordbahn-dataset/` is redacted, scanned and ready to upload. Its card says MIT: change it if you
   want another licence.
4. Drafts in `docs/drafts/`: OTel GenAI SIG issue, Every Eval Ever pull request, methods post, comparison, demo script.
5. The comprehension study needs 20 developers for about 15 minutes each.

## 3. Offline kill criteria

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
| f: model switch, replay vs live | see `docs/gatebench.md`: measured live, replay and live agree: both PASS, 100.0% → 100.0%, gap 0.0 points. One switch with no regression in it: it does not show that replay would catch one | — |

**Read the false-block column honestly.** At 60 cases × 3 runs with 20 labels per version, CalibraGate refuses to pass
most harmless changes, because that little evidence cannot rule out a 5-point drop. `docs/gatebench.md` ("How big must
a test set be?") now says what it takes: grade with code where possible, buy labels before repeats, and pick a
tolerance the design can resolve.
