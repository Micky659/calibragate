"""An Inspect AI scorer backed by a CalibraGate grader config (scaffold).

    from calibragate_scorer import calibragate_grader
    Task(dataset=..., solver=..., scorer=calibragate_grader("evals/gate.toml"))

The verdicts are cached in CalibraGate's judgment cache, keyed by the grader fingerprint, so `cg check` reuses
them instead of grading twice.
"""

from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState

from calibragate.evaluate import Config
from calibragate.judge import Judge


@scorer(metrics=[accuracy()])
def calibragate_grader(config: str = "evals/gate.toml"):
    cfg = Config.load(config)
    judge = Judge(cfg.judge, cfg.judgments)

    async def score(state: TaskState, target: Target) -> Score:
        v = judge.judge(state.input_text, state.output.completion, target.text)
        return Score(value=CORRECT if v.passed else INCORRECT, explanation=v.reason)

    return score
