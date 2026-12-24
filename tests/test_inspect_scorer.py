"""Exercise the scorer through Inspect, not just the import of an existing log."""

import pytest


def exact_match(input, output, expected):
    return {"pass": output == expected, "reason": f"{input} got {output}, expected {expected}"}


def test_inspect_scorer_reuses_judgments(tmp_path, monkeypatch):
    inspect_ai = pytest.importorskip("inspect_ai")
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import CORRECT, INCORRECT
    from inspect_ai.solver import generate

    from integrations.inspect.calibragate_scorer import calibragate_grader

    config = tmp_path / "gate.toml"
    config.write_text(f'[grader]\ntype = "python"\nfunction = "{__name__}:exact_match"\n', encoding="utf-8")

    def run():
        task = inspect_ai.Task(
            dataset=[Sample(input="2+2?", target="4"), Sample(input="2+3?", target="5")],
            solver=generate(),
            scorer=calibragate_grader(str(config)),
        )
        outputs = [ModelOutput.from_content(model="mockllm", content="4") for _ in range(2)]
        (log,) = inspect_ai.eval(
            task, model="mockllm/model", model_args={"custom_outputs": outputs},
            display="none", log_dir=str(tmp_path / "logs"),
        )
        assert log.status == "success", log.error
        results = {}
        for sample in log.samples:
            score = sample.scores["calibragate_grader"]
            results[sample.input] = (score.value, score.explanation)
        return results

    monkeypatch.delenv("CALIBRAGATE_OFFLINE", raising=False)
    expected = {
        "2+2?": (CORRECT, "2+2? got 4, expected 4"),
        "2+3?": (INCORRECT, "2+3? got 4, expected 5"),
    }
    assert run() == expected

    # A fresh scorer must read the on-disk cache: an offline miss raises instead of grading.
    monkeypatch.setenv("CALIBRAGATE_OFFLINE", "1")
    assert run() == expected
