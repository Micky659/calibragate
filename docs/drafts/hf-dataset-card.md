---
license: mit
pretty_name: nordbahn agent-change cassettes
task_categories: [text-generation]
tags: [agents, evaluation, ci, opentelemetry, llm-as-judge, calibration]
size_categories: [n<1K]
---

# nordbahn agent-change cassettes

Recorded runs of a small rail-delay compensation agent (the nordbahn case study for CalibraGate) on its main branch
and on three pull requests, plus 56 blind human labels of the grader. A fourth pull request changed a prompt without
re-recording; it has no run of its own, which is the point (the gate calls it stale).

## Contents

| file | what |
|---|---|
| `runs/main.jsonl` | baseline: 33 cases × 3 repeats, OpenTelemetry GenAI spans (model calls, tool calls, outputs) |
| `runs/pr{1..3}.jsonl` | the same 33 × 3 for: drop the calculator tool; trust the reported delay; ask for missing information |
| `cases.jsonl` | the 33 synthetic claims with reference answers computed from the charter |
| `labels.jsonl` | 56 blind human labels (version hidden), with inclusion probabilities |
| `labels.clr.jsonl` | the same labels as CLR v0 records |
| `judgments.jsonl` | the LLM grader's verdicts, keyed by grader fingerprint |
| `verdicts/pr{1..3}.json` | CalibraGate 0.4.1 verdict records (GVR v0) |

## Intended use

Benchmarking merge gates for agents: does a gate block PR 2 (a real regression), pass PR 3, and refuse to decide on
PR 1 at this sample size? Also: grader calibration methods, replay-based evaluation.

## Data

All claims, passengers and trips are synthetic. Model outputs come from a hosted model through an OpenAI-compatible
API; the runs went through `cg redact` before publishing (it found nothing to remove). 33 cases are too few for population
claims; treat results as about these cases.

## Citation

Kothari, A. CalibraGate: calibrated merge gates for AI agents. https://github.com/Micky659/calibragate
