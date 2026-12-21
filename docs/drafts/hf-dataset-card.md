---
license: apache-2.0
pretty_name: nordbahn agent-change cassettes
task_categories: [text-generation]
tags: [agents, evaluation, ci, opentelemetry, llm-as-judge, calibration]
size_categories: [n<1K]
---

# nordbahn agent-change cassettes (draft card)

Recorded runs of a small rail-delay compensation agent (the nordbahn case study for CalibraGate) on its main branch
and on four pull requests, each with a known effect, plus 56 blind human labels of the grader.

## Contents

| file | what |
|---|---|
| `runs/main.jsonl` | baseline: 33 cases × 3 repeats, OpenTelemetry GenAI spans (model calls, tool calls, outputs) |
| `runs/pr{1..4}.jsonl` | the four PRs: drop the calculator tool; trust the reported delay; ask for missing info; tidy the prompt |
| `labels.jsonl` | 56 blind human labels (version hidden), with inclusion probabilities and seed (CLR v0) |
| `judgments.jsonl` | the LLM grader's verdicts, keyed by grader fingerprint |
| `verdicts/*.json` | CalibraGate verdict records (GVR v0) for each PR |

## Intended use

Benchmarking merge gates for agents: does a gate block PR 2 (a real regression), pass PR 3, and refuse to decide on
PR 1 at this sample size? Also: grader calibration methods, replay-based evaluation.

## Data

All claims, passengers and trips are synthetic. Model outputs come from a hosted model through an OpenAI-compatible
API; secrets and identifiers were scrubbed with `cg redact` before publishing. 33 cases are too few for population
claims; treat results as about these cases.

## Citation

Kothari, A. CalibraGate: calibrated merge gates for AI agents. https://github.com/Micky659/calibragate
