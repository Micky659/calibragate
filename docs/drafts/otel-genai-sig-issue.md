# Draft issue for open-telemetry/semantic-conventions (GenAI SIG)

**Title:** Proposal: `gen_ai.evaluation.ci.*` attributes for a statistical evaluation verdict

**Area:** gen-ai · evaluation

## What

`gen_ai.evaluation.result` describes one score on one response. CI pipelines that gate agent changes also emit a
**verdict over many runs**: an estimate with an interval, a decision rule and whether it blocked the merge. Today each
tool invents its own attributes for that. We propose a small, optional namespace on a span (or event) named after the
evaluation:

| attribute | type | example | meaning |
|---|---|---|---|
| `gen_ai.evaluation.ci.verdict` | string | `PASS` | the decision; tools may use their own vocabulary, but SHOULD map to `pass`/`fail`/`inconclusive` in `.verdict.class` |
| `gen_ai.evaluation.ci.blocking` | boolean | `false` | whether the decision blocks a merge or release |
| `gen_ai.evaluation.ci.estimand` | string | `suite` | what the estimate is about (`suite`: these cases; `population`: inputs like them) |
| `gen_ai.evaluation.ci.estimate` | double | `-0.012` | the estimated change in the metric |
| `gen_ai.evaluation.ci.lower` / `.upper` | double | `-0.031` / `0.007` | interval bounds |
| `gen_ai.evaluation.ci.level` | double | `0.9` | interval coverage |
| `gen_ai.evaluation.ci.margin` | double | `0.05` | tolerated loss, if a non-inferiority rule is used |
| `gen_ai.evaluation.ci.cases` | int | `150` | number of paired cases |
| `gen_ai.evaluation.ci.estimator` | string | `ppi` | how the interval was computed |
| `gen_ai.evaluation.ci.calibrated` | boolean | `true` | whether grader error was measured against human labels |
| `gen_ai.evaluation.ci.grader_fingerprint` | string | `ca5277d9d59e` | identifies the grader (model, prompt, settings) |
| `gen_ai.evaluation.ci.protocol_digest` | string | `sha256:…` | digest of the rules the verdict was made under |
| `gen_ai.evaluation.ci.record_id` / `.record_digest` | string | ULID / `sha256:…` | link to a full verdict record, if one is kept |

## Why

* Without the interval and the estimand, a "pass rate went from 86% to 84%" event cannot be told apart from noise.
* Without the grader fingerprint and protocol digest, two verdicts are not comparable.
* All attributes are optional and flat, so existing backends index them without new types.

## Prior art

A reference implementation emits these attributes on a `calibragate.gate` span (`calibragate/gvr.py:to_otel_span`)
and links to a JSON verdict record with a published schema (`schemas/gvr-v0.schema.json`). We are happy to rename
anything to fit the SIG's conventions and to start as `development` stability.

## Open questions for the SIG

1. Span, event, or both? A verdict has a duration (the evaluation job), so we lean to a span.
2. Should `verdict.class` be required to keep dashboards tool-neutral?
3. Is `estimand` too statistics-specific for the general namespace, or exactly the missing piece?
