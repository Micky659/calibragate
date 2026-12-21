# 4-minute launch demo: nordbahn (script)

**Setup on screen:** browser with `github.com/Micky659/nordbahn-claims-agent/pulls`, a terminal in the repo, the
CalibraGate README in a second tab. Font size large. No live model calls: everything replays from recordings.

| time | on screen | say |
|---|---|---|
| 0:00–0:20 | the nordbahn README | "This is a small agent that decides rail-delay compensation claims. It has a test suite of 33 claims, each run three times. Five pull requests are open against it. Every one of them is being judged by CalibraGate." |
| 0:20–0:55 | PR #2 comment | "PR 2 made the agent trust the delay the passenger reports. The comment says REGRESSION: the pass rate fell from 99 to about 20 out of 100, and even the best case is 62 points worse. It points at the resolver step, and at the rule the agent broke: look up the trip before computing. One next step." |
| 0:55–1:35 | PR #1 comment | "PR 1 removed the calculator tool; the model does the arithmetic. The pass rate dropped 3 points, which could be noise. CalibraGate does not guess: NOT ENOUGH EVIDENCE, could be up to 8 out of 100 worse, blocked under this repo's rules. Open 'Can I trust this?': it tells me 60 more repeats would decide it, and what that costs." |
| 1:35–2:05 | PR #3 history | "PR 3 was blocked on its first push: one answer cited a policy section that doesn't exist. Fixed in a follow-up commit, and now it PASSes, with the worst case stated." |
| 2:05–2:40 | PR #5 comment | "PR 5 is the interesting one. Same change as PR 1, but it also widened its own tolerance from 5 to 15 points. Under its own rules it would pass. CalibraGate reads the rules from main, not from the PR: PROTOCOL_CHANGE, a code owner has to approve. The PR can't grade itself." |
| 2:40–3:15 | terminal: `cg verify ledger/` then `cg evidence-pack ledger --out pack.md` | "Every verdict is a hash-chained record. Edit one, delete one, and verify fails. The evidence pack maps the records to audit clauses, as pointers, not as a compliance claim." |
| 3:15–3:45 | README "How a verdict is made" | "Under the hood: a calibrated interval. The AI grader was checked against 56 blind human labels, and the estimate corrects for its errors. The error rates are simulated in the repo; GateBench compares it against the rules teams use today." |
| 3:45–4:00 | `pip install calibragate` | "It's open source, on PyPI, and runs as a GitHub Action. Your graders, your model, no dashboard." |

**Do not say:** "guarantees", "compliant", or any number not in the PR comments or `docs/conformance.md`.
