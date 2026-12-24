"""Plain-language meanings of every verdict and term CalibraGate prints. `cg explain` reads this."""

from __future__ import annotations

import difflib

VERDICTS: dict[str, tuple[int, str, str]] = {
    "PASS": (0, "The change is not worse than main by more than you allow. That is shown, not assumed: even the bad end "
                "of the likely range is within your limit.", "Merge."),
    "REGRESSION": (1, "The agent got worse, and chance is an unlikely explanation.",
                   "Look at the cases that got worse and fix the change."),
    "NOT_ENOUGH_EVIDENCE": (2, "The test set is too small or too noisy to tell. It does not mean the change is bad.",
                            "Do the cheapest next step it names: more runs, more cases or a few human grades. Running the "
                            "same check again gives the same answer."),
    "JUDGE_UNTRUSTED": (3, "The AI grader is not reliable enough here to decide anything.",
                        "Grade a few answers yourself with `cg label`."),
    "STALE": (4, "The recording was made with different code, so it says nothing about this change.",
              "Run `cg record` and commit the new recording."),
    "CONTRACT_VIOLATION": (5, "The agent broke a rule it used to follow, such as calling tools in the right order.",
                           "Fix the agent, or change the rule in a separate pull request."),
    "PROTOCOL_CHANGE": (6, "The pull request changes the grading rules it is graded by. It was graded under main's rules.",
                        "Move the rule change into its own pull request, or have a code owner approve it."),
    "ENVIRONMENT_DRIFT": (7, "Something outside your code changed (the model provider, an API), so the old baseline is no "
                             "longer a fair comparison.", "Record the baseline again on main."),
    "ADVISORY": (10, "A result, but nobody has checked whoever decided pass or fail. It never blocks a merge.",
                 "Grade a few answers with `cg label`. If code or a person decided pass/fail, say so with --graded-by."),
}

TERMS: dict[str, str] = {
    "baseline": "The run your change is compared with: main's recording, or your \"before\" file.",
    "recording": "A file with everything the agent did on each test case. CI replays it, so no model is called. Also "
                 "called a cassette.",
    "case": "One test question for your agent, with a description of a right answer.",
    "repeats": "Running each case several times. Agents answer differently each time; repeats separate that from real change.",
    "tolerance": "The biggest drop in pass rate you accept, in points. With 5, going from 90% to 85% is the limit. Set in "
                 "evals/gate.toml or with --tolerance.",
    "points": "Percentage points: from 90% to 85% is a drop of 5 points.",
    "confidence interval": "The range the real change is likely in. A small test set gives a wide range.",
    "margin of error": "How far the real change could be from the measured one. If it is bigger than your tolerance, even "
                       "an unchanged agent cannot pass: the test set is too small for that tolerance.",
    "grader": "Whatever decides pass or fail: your code, a person, or an AI model with a rubric. Also called a judge.",
    "human labels": "Answers a person graded without seeing which version wrote them. They show how often the AI grader is "
                    "wrong, so the result can be corrected.",
    "true pass rate": "The pass rate after correcting the AI grader's mistakes with human labels.",
    "profile": "How strict to be: annoying (10 points), costly (5, the default), dangerous or regulated (3).",
    "suite": "The verdict is about exactly these test cases. The other choice is population: cases like these, which needs "
             "far more of them.",
    "estimand": "What the verdict is about: `suite` (these cases) or `population` (cases like these).",
    "look": "One try at a verdict. Each new try with new evidence gets a stricter test, so retrying until it passes does "
            "not work.",
    "kappa": "Agreement between the AI grader and people beyond chance: 1 is perfect, 0 is a coin flip.",
    "coverage receipt": "A simulation of your exact setup that shows how often it would wrongly approve a bad change.",
    "contract": "Rules found in main's passing runs, such as which tool is called first. Optional; `cg x mine` writes it.",
    "blame": "Which step of the agent caused the drop.",
    "drift": "The model provider changed something, although your code did not.",
}
ALIAS = {"cassette": "recording", "ci": "confidence interval", "interval": "confidence interval", "judge": "grader",
         "label": "human labels", "labels": "human labels", "margin": "tolerance", "pts": "points", "receipt": "coverage receipt",
         "cases": "case", "population": "suite", "κ": "kappa", "looks": "look", "repeat": "repeats", "regressed": "REGRESSION",
         "inconclusive": "NOT_ENOUGH_EVIDENCE"}


def lookup(word: str) -> tuple[str, str, str | None] | None:
    """(name, meaning, what to do) for a verdict, an exit code or a term."""
    w = " ".join(word.strip().lower().replace("-", " ").replace("_", " ").split())
    w = ALIAS.get(w, w)
    for name, (code, meaning, todo) in VERDICTS.items():
        if w in (name.lower(), name.lower().replace("_", " "), str(code)) or w == name:
            return f"{name} (exit {code})", meaning, todo
    return (w, TERMS[w], None) if w in TERMS else None


def nearest(word: str) -> list[str]:
    known = [*(v.lower().replace("_", " ") for v in VERDICTS), *TERMS, *ALIAS]
    return difflib.get_close_matches(word.lower(), known, n=3)
