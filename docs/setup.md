# Setting up a repository

`cg status` shows where you are and the next step. This page has the detail.

## 1. `cg init`

It looks for your agent framework, a function that takes one question and returns the answer, the model and endpoint your
code uses, and a `promptfooconfig.yaml` to take cases from. It writes:

| file | what it is |
|---|---|
| `evals/gate.toml` | the rules: how big a drop you allow, your agent, the grader |
| `evals/cases.yaml` | your cases, or ten drafts to fill in |
| `evals/grader.lock` | pins the AI grader's model |
| `.github/workflows/calibragate.yml` | runs the check on pull requests |
| `.github/workflows/calibragate-bot.yml` | lets you answer in the pull request with `/cg` comments |
| `.claude/skills/calibragate/SKILL.md` | tells coding agents how to work with the gate |

Files that exist are kept. The agent is a guess: check `agent = "module:function"` in `evals/gate.toml` and in the workflow.

## 2. Cases

```yaml
cases:
  - id: refund-late-train
    input: "My train was 75 minutes late. Ticket cost 40 EUR. What do I get back?"
    expected: "25% of the fare: 10 EUR."
```

`cg add FILE` imports them from a CSV with an `input` and an `expected` column, a Promptfoo config, OpenAI Evals, Langfuse
or a production trace. A handful is enough to try it. See
[how many you need](../README.md#how-many-cases-repeats-and-labels) for a gate that can say `PASS`.

## 3. Who decides pass or fail

**Code, if it can.** No API key and no human grades needed:

```toml
[grader]
type = "python"
function = "evals.grader:check"
exact = true          # this check is the definition of a correct answer
```

```python
# evals/grader.py
def check(input, output, expected):
    return expected in output
```

Leave `exact` out if the check is only an approximation. The result is then advisory until you grade some answers.

**An AI grader otherwise.** `cg init` sets one up. It needs its API key when you run `cg check` locally; its grades are saved
in `evals/judgments.jsonl`, so CI needs none. Results stay advisory until you grade about a dozen answers per version with
`cg label --web`; under the default profile an ungraded setup starts blocking after 14 days.

## 4. The baseline

```bash
cg record
git add evals .github .claude && git commit -m "Add CalibraGate"
```

On a pull request that adds the first recording there is nothing to compare, so the check passes and says so. Once it is
merged, every later pull request is compared with it.

## 5. Each change

Change the agent on a branch, run `cg record`, then `cg check`, and commit `evals/` with the change. If you forget to
record again, CI answers `STALE`.

To make it count, require the check in branch protection and add `/evals/` and `/.github/workflows/` to CODEOWNERS.
