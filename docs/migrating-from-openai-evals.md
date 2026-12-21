# Moving from OpenAI Evals (or any hosted eval) to CalibraGate

**Keep your graders, get a calibrated verdict, stay vendor-neutral.**

If your evals already run as a dataset plus graders, you have most of what CalibraGate needs. What changes is what
happens to the scores: instead of a dashboard number you compare by eye, every pull request gets a decision
(PASS, REGRESSION, NOT ENOUGH EVIDENCE…) with the worst case it cannot rule out, from rules the PR cannot edit.

## Map your pieces

| you have | in CalibraGate |
|---|---|
| a JSONL dataset of `{input, ideal}` | `evals/cases.yaml` (or `.jsonl`): `id`, `input`, `expected` |
| a "model-graded" rubric | `[grader] type = "llm"` with the same rubric text |
| a string-match or Python grader | `[grader] type = "python"`, `function = "module:fn"` returning `{"pass": bool, "reason": str}` |
| an Inspect AI task with scorers | keep it: `cg import-graded inspect log.eval` and grade with `calibragate.adapters:imported_score` |
| a pass-rate threshold ("ship if ≥ 85%") | `tolerance = N` points relative to main; a threshold alone cannot tell noise from a regression |
| human spot checks | `cg label` (blind, drawn by CalibraGate) or a Langfuse/LangSmith queue via `cg queue` |

## Steps

1. `pip install calibragate` and `cg init` in the agent repo. It writes `evals/gate.toml`, a workflow and a
   CODEOWNERS entry for the rules.
2. Convert the dataset: one case per item, keep the item ids (they become case ids, so history lines up).
3. Copy your grader. An LLM grader keeps working as it is; CalibraGate fingerprints it (model, prompt, temperature)
   so a change to it shows up as a protocol change, not a silent shift in scores.
4. Record main once: `cg record agent:run --out evals/baseline.jsonl` (or let the Action do it from the store).
5. Label 40–60 answers blind (`cg label`). This is the step hosted evals skip: it measures how often your grader is
   wrong, and the verdict corrects for it. Until you label, the verdict says "uncalibrated" and is advisory.
6. Add the Action. PRs that do not touch the agent replay recorded calls and cost nothing.

## What you give up, and what you get

You give up a hosted dashboard; CalibraGate has none on purpose. You get a decision that holds its stated error
rate (simulated in `docs/conformance.md`), a record of every verdict (`ledger/`) and no lock-in: the run format is
OpenTelemetry GenAI spans, the records are JSON with a published schema, and graders can be any model or none.
