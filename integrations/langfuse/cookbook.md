# Cookbook: blind human labels through a Langfuse annotation queue

CalibraGate corrects an AI grader with a few human labels. If your team already reviews traces in Langfuse, label
there: CalibraGate draws the items, pushes them as **blind** traces (question, reference, answer; no version, no grader
verdict), and reads back the labels for exactly those items.

1. In Langfuse, create a score config for pass or fail (boolean, 0/1 numeric, or categories such as Pass/Fail) and
   an annotation queue that uses it. Note the queue id (the last part of the queue's URL).
2. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_ANNOTATION_QUEUE_ID` and, if you are not on the EU
   cloud, `LANGFUSE_BASE_URL` (the older `LANGFUSE_HOST` still works).
3. Draw and push:

   ```bash
   cg queue push runs/base.jsonl runs/pr.jsonl --to langfuse --budget 20
   ```

   This writes `evals/queue-manifest.json`: the drawn items with their inclusion probabilities π and the seed. Commit
   it; it is what makes the labels usable for design-based inference.
4. Reviewers work through the queue in Langfuse as usual.
5. Pull:

   ```bash
   cg queue pull --to langfuse
   cg check runs/base.jsonl runs/pr.jsonl
   ```

Labels on traces that CalibraGate did not draw are never used in the estimate (the sampling design would not hold);
`--other other.json` keeps them for the grader-agreement (κ) diagnostic.

If the queue asks for several scores, name the pass/fail one with `--score-name`. A drawn item nobody has graded yet
counts at the worst case, not as missing.

**Why the sampling probability is not in the trace.** π would tell a reviewer something about the item, so the platform
only gets a salted SHA-256 commitment to (item, version, π, seed), and the manifest keeps the values. On `pull` the
commitment is read back: a label counts in the estimate only if it still matches. If a platform dropped the metadata,
or the manifest was edited after the draw, those labels are used for agreement (κ) only. Checked live on 2026-12-22:
Langfuse Cloud and LangSmith (EU) both returned item ids and commitments unchanged.

The same flow works with LangSmith: `--to langsmith` with `LANGSMITH_API_KEY` and `LANGSMITH_ANNOTATION_QUEUE_ID`. EU
workspaces are found automatically; for a self-hosted one set `LANGSMITH_ENDPOINT`.
