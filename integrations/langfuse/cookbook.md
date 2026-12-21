# Cookbook: blind human labels through a Langfuse annotation queue

CalibraGate corrects an AI grader with a few human labels. If your team already reviews traces in Langfuse, label
there: CalibraGate draws the items, pushes them as **blind** traces (question, reference, answer; no version, no grader
verdict), and reads back the labels for exactly those items.

1. In Langfuse, create a score config `correct` (boolean or 0/1 numeric) and an annotation queue that uses it. Note
   the queue id.
2. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and (if not EU cloud) `LANGFUSE_HOST`.
3. Draw and push:

   ```bash
   cg queue push runs/base.jsonl runs/pr.jsonl --to langfuse --queue <QUEUE_ID> --budget 20
   ```

   This writes `evals/queue-manifest.json`: the drawn items with their inclusion probabilities π and the seed. Commit
   it; it is what makes the labels usable for design-based inference.
4. Reviewers work through the queue in Langfuse as usual.
5. Pull:

   ```bash
   cg queue pull --to langfuse --queue <QUEUE_ID>
   cg check runs/base.jsonl runs/pr.jsonl
   ```

Labels on traces that CalibraGate did not draw are never used in the estimate (the sampling design would not hold);
`--other other.json` keeps them for the grader-agreement (κ) diagnostic.

The same flow works with LangSmith: `--to langsmith` with `LANGSMITH_API_KEY` and a feedback key `correct`.
