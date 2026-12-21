"""MLflow evaluator plugin: `mlflow.evaluate(..., evaluators="calibragate")` (scaffold).

Runs `calibragate check` on (baseline, candidate) run files and logs the verdict. Untested against a live MLflow
server; see BLOCKED_ON_HUMAN.md in the CalibraGate repository."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from mlflow.models.evaluation import EvaluationResult, ModelEvaluator
from mlflow.tracking import MlflowClient

from calibragate.cli import main as cg


class CalibraGateEvaluator(ModelEvaluator):
    def can_evaluate(self, *, model_type=None, evaluator_config=None, **kwargs) -> bool:
        return bool(evaluator_config and evaluator_config.get("baseline"))

    def evaluate(self, *, model=None, model_type=None, dataset=None, run_id=None, evaluator_config=None,
                 **kwargs) -> EvaluationResult:
        cfg = evaluator_config or {}
        candidate = cfg.get("candidate") or getattr(dataset, "path", None) or kwargs.get("data")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            args = ["check", cfg["baseline"], str(candidate), "--json", str(out), "--no-fail"]
            if cfg.get("config"):
                args += ["--config", cfg["config"]]
            cg(args)
            r = json.loads(out.read_text(encoding="utf-8"))
            d = r["estimate"]["delta"]
            metrics = {"calibragate_delta": d["estimate"], "calibragate_lower": d["lo"], "calibragate_upper": d["hi"],
                       "calibragate_pass_rate": r["estimate"]["cand"]["estimate"]}
            client = MlflowClient()
            if run_id:
                for k, v in metrics.items():
                    client.log_metric(run_id, k, float(v))
                client.set_tag(run_id, "calibragate.verdict", r["verdict"])
                client.set_tag(run_id, "calibragate.record_id", (r.get("gvr") or {}).get("id", ""))
                client.set_tag(run_id, "calibragate.record_digest", (r.get("gvr") or {}).get("digest", ""))
                client.log_artifact(run_id, str(out), artifact_path="calibragate")
        return EvaluationResult(metrics=metrics, artifacts={})
