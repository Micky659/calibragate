# Reference

How CalibraGate reaches a verdict, and the commands beyond `check`, `record` and `label`. New here? Start with the
[README](../README.md) or the [setup guide](setup.md).

## How a verdict is made

1. **The question** (`estimand`): the paired change in *true* pass rate, either on *these* cases (`suite`, the
   default) or on cases like these (`population`). Each case is one unit; repeats sharpen it.
2. **The grader is corrected, not trusted.** With labels drawn from both runs, each version is corrected with its
   own labels (prediction-powered inference), because a grader can be more lenient on one version than the other.
   λ, the weight on the grader, is chosen per version and falls back to labels only when a few labels can't show the
   grader helps (ρ < 1/√(m−2)). With only a shared calibration set, Rogan–Gladen with the
   [Lee et al.](https://arxiv.org/abs/2511.21140) interval. With nothing, the raw grader, and the verdict is
   `ADVISORY` or, under the `dangerous` and `regulated` profiles, `JUDGE_UNTRUSTED`.
3. **No zero-width intervals.** Per-case rates are shrunk toward the run's pooled rate, with Bessel's correction.
   Label residuals get a Jeffreys floor. The critical value is Student's t, with Welch–Satterthwaite degrees of
   freedom across cases and labels.
4. **The rule.** `PASS` if the lower bound clears −tolerance; `REGRESSION` if the upper bound is below 0; otherwise
   `NOT_ENOUGH_EVIDENCE`, with the cheapest of more repeats, labels or cases to settle it.
5. **Looks are counted.** The k-th verdict on the same PR uses α·2/(k(k+1)), so re-running until green keeps the
   total error ≤ 2α. In the Action the look is `github.run_attempt`; with `--ledger` it is the number of earlier
   records for the PR.
6. **A coverage receipt.** Every verdict reports how often *this exact design* (cases, repeats, labels, grader
   accuracy) would approve a change that is exactly at the tolerance, by simulation. When that exceeds α, the
   `RECEIPT_ABOVE_TARGET` check says so.

| profile | tolerance | one-sided α | not enough evidence | no labels |
|---|---:|---:|---|---|
| `annoying` | 10 pts | 5% | warns | advisory |
| `costly` (default) | 5 pts | 2.5% | blocks | advisory |
| `dangerous` | 3 pts | 2.5% | blocks | blocks |
| `regulated` | 3 pts | 2.5% | blocks | blocks |

## The rules live on main

`evals/gate.toml` (profile, tolerance, grader, files) is read from the **merge base**, not from the PR. Cases may
be added, but not removed or edited; labels and cached grader verdicts are append-only; and new labels must come
from the sampler. The file of a Python grader is compared too; modules it imports
are not, so keep the grader in one file. Any other change to `evals/` makes the verdict `PROTOCOL_CHANGE`, and the PR is graded under
main's rules. Add `evals/` and `.github/workflows/` to CODEOWNERS and make the check required. The legacy
`calibragate.yaml` layout of 0.2 still works and is anchored the same way.

## Every verdict is a record

`--gvr verdict.json` writes a **Gate Verdict Record** ([schema](https://github.com/Micky659/calibragate/blob/master/schemas/gvr-v0.schema.json)):

- **contents:** what was decided, under which rules (with their digest and where they were read from), the
  estimand, the estimator and why it was chosen, the coverage receipt and the evidence digests;
- **integrity:** an RFC 8785 (JCS) SHA-256 digest that chains to the previous record.

`calibragate verify` detects edits. The same result goes out as SARIF (code scanning), JUnit (any CI test tab),
OpenTelemetry `gen_ai.evaluation.result` events and an HTML report.

## Recordings outside the pull request, and signed verdicts

By default `evals/run.jsonl` is committed with the change. Two open pull requests then conflict on that file: after merging
one, record the other again. To keep recordings out of your pull requests and every verdict in a signed chain, on the orphan branch
`calibragate/data`:

```bash
cg store put runs/pr.jsonl --paths app evals/cases.yaml --ref evals/run.ref   # commit run.ref: one line
cg store push                                                                 # the recording itself
```

```yaml
permissions: { contents: write, id-token: write, pull-requests: write, checks: write }
# ...
  with:
    candidate: evals/run.ref          # pins the recording by digest, so nobody can swap main's baseline
    agent: app.agent:run
    ledger: ledger
    ledger-store: branch              # default "artifact": uploaded, nothing pushed
    sign: "true"                      # Sigstore, keyless; logged publicly with your repository's name
```

## Commands for larger setups

| | |
|---|---|
| **Zero-decorator capture** | `cg record module:fn` patches the OpenAI and Anthropic SDKs (sync, async, streaming) and `httpx`/`requests` for configured model hosts. Steps are attributed from OTel GenAI spans, then LangGraph / Agents SDK names, then `file:line`. Replay is 1:1 per repeat and goes live at the first divergence or serving change |
| **Recording store** | recordings live outside the PR, content-addressed under an agent fingerprint: an orphan `calibragate/data` branch by default, or a folder, Actions artifacts, S3 or OCI (`cg store`). The PR commits a one-line pointer with the recording's digest |
| **Sequential verdicts** | `cg check --until decided`: group-sequential looks (O'Brien–Fleming to pass, Pocock against harm) instead of re-running until green; anytime-valid intervals for unbounded loops |
| **Judge swap & drift** | `cg judge-swap` audits whether calibration transfers to a new grader (TOST on sensitivity, specificity and ΔJ) or says how many labels to collect; `cg drift` is an experimental anytime monitor |
| **Ledger** | `--ledger ledger/`: one ULID file per record, a hash chain per system, label batches chained before the verdict they feed, signed `protocol_change` and `oversight.override` events; `--sign` uses Sigstore keyless signing in Actions; `cg verify ledger/ --identity …` checks who signed |
| **Control arm** | `cg control` re-records 5–10% of cases live when the baseline is old or the serving model changed; exit 7 and a refreshed baseline if the world moved |
| **MCP server** | six tools for coding agents: `check_change`, `explain`, `what_would_decide`, `rerecord`, `request_labels`, `status`. Anything that touches the rules is refused as `PROTOCOL_CHANGE`; ten or more queries on a branch show up in the PR comment |
| **Label queues** | `cg queue push/pull --to langfuse\|langsmith`: blind items; a label counts only if the platform still holds the item's sampling record unchanged |
| **Importers** | `cg import-graded inspect\|evalshift`: keep Inspect AI scorers or EvalShift results; CalibraGate calibrates them |
| **Records** | GVR v0 complete, CLR v0 for labels (`cg clr`), in-toto attestations (`cg attest`), a `calibragate.gate` OTel span, a [conformance kit](https://github.com/Micky659/calibragate/tree/master/conformance-kit) and `cg evidence-pack` (pointers to EU AI Act, ISO/IEC 42001, NIST AI RMF and SOC 2 clauses, never a compliance claim) |
| **Modelbot & badge** | a weekly workflow that certifies a switch off a retiring model and opens a PR ([template](https://github.com/Micky659/calibragate/blob/master/examples/workflows/modelbot.yml)); `cg badge` for a "gated by CalibraGate" badge |
| **Examples** | the same agent in six frameworks ([`examples/frameworks`](https://github.com/Micky659/calibragate/tree/master/examples/frameworks)) and Inspect and Langfuse [integrations](https://github.com/Micky659/calibragate/tree/master/integrations) |

## Also in the box

| | |
|---|---|
| **Record & replay** | `@cg.tool`, `@cg.llm`, `@cg.agent` emit [OpenTelemetry GenAI](https://github.com/open-telemetry/semantic-conventions-genai) spans. Model calls replay by request hash *and* by a fingerprint of the calling code and the module constants it reads, so editing a prompt constant fails as `STALE`. Streaming and async agents are recorded; tool replay is strict by default |
| **Counterfactual blame** | replays each regressed case with one step restored to main's output, or a new step removed; the earliest repair is the cause |
| **Behavioural contract** | mined from main's passing runs: tool order, precedence, schemas, citation grounding, distribution-free token and latency budgets |
| **Grader health** | κ, sensitivity, specificity and Youden J against humans; ΔJ between versions; verbosity and consistency probes (cached per grader fingerprint); the grader fingerprint invalidates stale calibration |
| **Model migration** | `calibragate migrate --base-env MODEL=a --cand-env MODEL=b` runs both arms live, interleaved, and writes a certificate |
| **Production → test** | `calibragate add trace.json` turns a production trace into a case |
| **For coding agents** | `calibragate mcp --result result.json`, a read-only MCP server that counts the agent's verdict queries, and [`skills/calibragate/SKILL.md`](https://github.com/Micky659/calibragate/blob/master/skills/calibragate/SKILL.md) |
| **pytest** | `@pytest.mark.agent_eval(...)` with `agent_run.assert_gate("main.jsonl")` |

