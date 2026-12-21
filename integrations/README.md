# Integrations with model-neutral hosts

Small scaffolds that bring CalibraGate's verdict to tools teams already run. None of them change CalibraGate's
rules: they feed it runs and labels, or show its verdict.

| folder | host | what it does |
|---|---|---|
| `inspect/` | Inspect AI | keep Inspect's scorers; `import-graded inspect` turns two eval logs into a calibrated verdict |
| `langfuse/` | Langfuse | cookbook: blind labelling through a Langfuse annotation queue, round-tripped with `cg queue` |
| `mlflow/` | MLflow | an evaluator plugin that logs the verdict, interval and record digest to an MLflow run |

There is deliberately no Promptfoo plugin.
