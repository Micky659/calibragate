# Comparing result files

```bash
cg check before.csv after.csv
```

CalibraGate detects the format from the content, prints what it read, and stops with a question when something is
ambiguous. It never calls a model for this.

## What it reads

| source | how to get the file |
|---|---|
| a table | CSV, TSV, JSON or JSONL with one row per result. Excel: save the sheet as CSV |
| Promptfoo | `promptfoo eval -o results.json` (or `.csv`) |
| DeepEval | the `test_run_*.json` in your results folder (`DEEPEVAL_RESULTS_FOLDER`) |
| Inspect AI | the `.eval` or `.json` log. Newer `.eval` logs need `pip install "calibragate[inspect]"` |
| EvalShift | the run folder: `cg check .evalshift/runs/ID` |
| pytest, or any JUnit XML | `pytest --junitxml=after.xml` |

## The columns

```csv
id,passed,input,output
refund-late-train,1,"My train was late...","You get 10 EUR."
```

- **Case:** `id`, `case_id`, `test_id`, `name` or similar. Without one, the `input` is used, and without that the order of
  the rows. Name it yourself with `--id-col`.
- **Pass or fail:** `passed`, `success`, `correct`, `result`, `score` or similar, as 1/0, true/false or pass/fail. Name it
  with `--pass-col`. Scores between 0 and 1 pass from 0.5 up; for any other scale say where a pass starts: `--pass-at 4`.
- **Repeats:** the same case on several rows counts as several runs of it. Three or more per case tell noise from change.
- `input`, `output` and `expected` are optional. `output` is needed to grade answers with `cg label`.

An empty pass/fail cell is an error, because dropping the row could hide a failure. Cases that appear in only one of the
files are listed and left out of the comparison.

## Both versions in one file

- A `version`, `model` or `variant` column: `cg check results.csv --before old-prompt`. Another column name: `--by COLUMN`.
- Two columns such as `before` and `after`, or `main` and `pr`: `cg check results.csv`.
- A Promptfoo file with two prompts: `cg check results.json --before 1:`.

With more than two versions, name both: `--before X --after Y`.

## Who decided pass or fail

| `--graded-by` | effect |
|---|---|
| `code` | an exact match, a unit test, a JSON check: taken as correct |
| `human` | a person graded the answers: taken as correct |
| `ai` (assumed when you don't say) | the result is `ADVISORY`: an AI grader can be wrong, and wrong differently on the two versions |

JUnit XML counts as `code` unless you say otherwise. To turn an AI-graded comparison into a full verdict, grade a few
answers yourself. You see them shuffled, without the version or the AI's grade:

```bash
cg label before.csv after.csv --web
cg check before.csv after.csv
```

In a repository whose `evals/gate.toml` names a grader, that grader is used on the answers in the files, unless you pass
`--graded-by`.

## In CI

Commit the results file, for example `evals/results.csv`, and give it to the Action. It is compared with the same file on
the base branch:

```yaml
- uses: Micky659/calibragate@v0.5.0
  with:
    candidate: evals/results.csv
    args: "--graded-by code"
```

A results file cannot be replayed, so CI cannot tell whether it came from this code. A recording (`cg record`) can.
