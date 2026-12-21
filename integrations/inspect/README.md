# CalibraGate for Inspect AI

Keep your Inspect tasks and scorers. Run the task on the base branch and on the PR, then let CalibraGate turn the two
logs into a decision with an interval and human-checked grading:

```bash
inspect eval task.py --model "$MODEL" --epochs 3 --log-dir logs/base   # on main
inspect eval task.py --model "$MODEL" --epochs 3 --log-dir logs/pr     # on the PR
cg import-graded inspect logs/base/*.eval --out runs/base.jsonl
cg import-graded inspect logs/pr/*.eval --out runs/pr.jsonl
cg check runs/base.jsonl runs/pr.jsonl --md comment.md
```

with `evals/gate.toml`:

```toml
[grader]
type = "python"
function = "calibragate.adapters:imported_score"   # Inspect's own scores are the grader
```

Inspect's scorer is then the AI grader that CalibraGate calibrates: label a few answers blind (`cg label`), and
the verdict corrects for how often the scorer is wrong. Epochs become repeats; sample ids become cases.

`calibragate_scorer.py` goes the other way: an Inspect scorer that asks a CalibraGate grader config, so the same
grader (and its fingerprint) is used in Inspect and in the gate.
