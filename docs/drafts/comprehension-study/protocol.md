# PR-comment comprehension study (protocol draft)

**Question:** does the current comment (Variant B) let a developer make the right merge decision faster and more
often than a conventional metrics comment (Variant A)?

* **Participants:** 20 developers who review PRs weekly; none involved in CalibraGate. Within-subjects: each sees both
  variants on different scenarios, order counterbalanced (Latin square over 4 scenarios).
* **Scenarios:** regression, not enough evidence, protocol change, pass (the same four verdicts as nordbahn PRs 2, 1,
  5, 3), shown as static GitHub-styled mockups (`variant-a.md`, `variant-b.md`).
* **Tasks per comment** (timed, think-aloud recorded):
  1. Would you merge this PR? (merge / don't merge / need more information)
  2. How much worse could the agent be, at most? (free text, scored against the comment's worst case)
  3. What would you do next? (scored: matches the comment's next step or an equivalent)
  4. Is this verdict calibrated against human labels? (yes / no / can't tell)
* **Primary outcome:** correct decision on task 1 (merge only on PASS; "need more information" counts as correct for
  NOT ENOUGH EVIDENCE). **Secondary:** worst-case answer within 2 points; time to decision; SUS-style 5-item trust
  scale.
* **Analysis:** paired difference in correct-decision rate with an exact McNemar test; report all counts. With 20
  people × 2 scenarios per variant the study can detect large effects only; treat it as formative.
* **Success:** B ≥ 85% correct decisions and ≥ 20 points better than A on task 2. If B fails task 4 for more than 3
  people, the calibration phrase gets redesigned.
