# Why a 3-point margin can't PASS on 50 cases, and what we did about it

*Draft for the CalibraGate blog. Numbers from `scripts/margin_simulation.py` and `docs/conformance.md`.*

A team writes 50 test cases for their agent, runs each three times, and sets a rule: a pull request may not cost more
than 3 points of pass rate. It sounds strict and cheap. It is neither.

## The arithmetic

Take a change that does **nothing**. Run both versions on the same 50 cases, three times each, and compute a 90%
interval for the difference. In our simulation (cases with realistic, uneven pass rates around 85%):

| cases | how often a do-nothing change PASSes | typical interval width |
|---|---|---|
| 50 | **20%** | 12.5 points |
| 150 | 38% | 7.4 points |
| 400 | 71% | 4.5 points |
| 800 | 93% | 3.2 points |

At 50 cases the interval is four times wider than the margin. An honest gate fails to clear four out of five
harmless changes. A gate that clears them anyway is not measuring anything: it is reading noise and calling it a
pass. (In GateBench, a fixed-threshold gate lets through 24% of real regressions for exactly this reason.)

## The three things that are usually done, and why they fail

1. **Compare the two pass rates by eye.** 86% vs 84% looks like a drop. It is inside the noise.
2. **Raise the threshold until it stops flapping.** Now real regressions pass too.
3. **Re-run until it passes.** Each re-run is another look; after five, a 5% error rate is closer to 20%.

## What CalibraGate does instead

* **Says NOT ENOUGH EVIDENCE out loud**, with the worst case it cannot rule out ("could be up to 9 out of 100 worse"),
  and blocks or warns according to the repo's profile. That is the honest answer at 50 cases.
* **Tells you what would decide it**: `cg power --decompose result.json` prices the options: more repeats, more
  cases, or more human labels on the grader.
* **Changes the question when that helps**: the default estimand is "these cases" (the suite), not "all future
  inputs". For the question a merge gate is asking, that cuts NOT ENOUGH EVIDENCE from 49% to 31% at 150 cases × 5
  repeats in our simulation, at the same error rate.
* **Lets you look again without cheating**: `cg check --until decided` adds repeats one look at a time with
  group-sequential boundaries. Simulated false-pass rate stays at 2.4% (nominal 2.5%), and it needs 27% less
  evidence than a fixed design.
* **Corrects for the grader**: an AI grader that is wrong 1 time in 20 biases every pass rate. A few dozen blind human
  labels measure that and remove it (prediction-powered inference), instead of trusting a high agreement score.

## The takeaway

A margin is a promise about the worst case. On 50 cases you cannot keep a 3-point promise. Either widen the margin to
what the suite can resolve, add evidence, or accept that the honest answer is "not enough evidence", and make the
tool say so instead of guessing.
