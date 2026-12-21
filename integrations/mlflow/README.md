# CalibraGate MLflow evaluator (scaffold)

Logs a CalibraGate verdict to an MLflow run, so model-registry promotions can require a PASS.

```bash
pip install -e integrations/mlflow
```

```python
import mlflow
with mlflow.start_run():
    mlflow.evaluate(data="runs/pr.jsonl", evaluators="calibragate",
                    evaluator_config={"baseline": "runs/base.jsonl", "config": "evals/gate.toml"})
```

Logged: metrics `calibragate_delta`, `calibragate_lower`, `calibragate_upper`, `calibragate_pass_rate`; tags
`calibragate.verdict`, `calibragate.record_id`, `calibragate.record_digest`; artifact `calibragate/result.json`.
