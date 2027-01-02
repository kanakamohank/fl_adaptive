# Session rules

Rules written as prose have not stopped these mistakes. Each rule below is
therefore paired with **a check that runs**, or it is not a rule, it is a
hope. The instance counts are measured from this repo.

---

## 1. A test must never freeze a state of the results tree

**Measured: 4 instances.** Tests asserting `"already complete: [1, 2, 3]"`,
`"will run: [1..10]"`, `"7 cells / 7.9 h"`. Each failed *because the
experiment succeeded*. A test that goes red on progress teaches the reader
to ignore red.

**Rule.** If an expectation depends on what is on disk, derive it from disk
in the test, and assert the *relationship* (e.g. `done + todo == asked`,
`todo` is non-empty). Freeze only arithmetic that cannot move.

**Check.** `src/tests/test_preflight_kets.py` now derives every split via
`VC.load`. New frozen lists are caught in review by grepping the diff for a
literal seed list next to a tree-derived string.

---

## 2. A metric is implemented once

**Measured: 14 instances recorded in the repo's own comments, plus 2 more
this session** — the client-seeding collision test recomputed the keying
formula inline (so it stayed green whatever the code did), and the AUC
extraction was inline in `main()` (so scoring a probe needed a copy).

**Rule.** A test calls the production function. If a variant is needed, add
an option to the real code first. No reimplementation in a test, ever —
including "just the formula".

**Check.** `src/tests/test_cohort_scorer_extraction.py::test_the_inline_loop_is_gone_from_main`
fails if the loop is re-inlined. `test_client_seeding.py` reads
`torch.initial_seed()` after calling the real method.

---

## 3. Client-keyed randomness goes through a stable identity

**Measured: 3 instances, same bug** — cohort sampling, the verification
roll, the synthetic detector. All three hashed Flower's cid, which comes
from `os.urandom` on every run. None was caught by reading code; all three
were caught by comparing two runs.

**Rule.** Nothing is seeded from a cid. Use `_stable_id()`.

**Check.** `src/tests/test_reproducibility_register.py` fails if any
seeding call in `src/` is absent from `docs/REPRODUCIBILITY_REGISTER.md`,
and fails outright if a decision is hashed from a raw cid again.

---

## 4. Fixing one site means sweeping the class

**Measured: twice this session.** The sampler was fixed for exactly this
defect; the scheduler was left. The scheduler was then fixed; the synthetic
detector was still open — found only because the register forced an
enumeration.

**Rule.** When a defect is fixed, grep for every other call site of the
same shape *before* reporting it fixed, and list each as fixed, safe (with
the reason), or open (with which arms it touches). "I did not check" is not
an allowed answer.

**Check.** The register's table is the enumeration, and its test makes the
table mandatory.

---

## 5. Check the populations before comparing two numbers

**Measured: once, and it inverted a conclusion.** Two runs scored 778 and
775 rows — a 3-row difference. The row *sets* were 85% disjoint (200
shared, Jaccard 0.1478). The AUC gap was mostly population churn, not the
quantity under test. Restricted to shared rows the gap was 0.0143 instead
of 0.0245.

**Rule.** Before quoting a difference between two runs, report the overlap
of the populations the two numbers were computed over. If overlap is low,
the headline metric is the wrong instrument — say so and pick another.

**Check.** None automatable yet. It goes in the answer template below as a
required line.

---

## 6. One change per comparison

**Measured: once.** The probe pair after the seeding fix also turned on
`--deterministic-strict`. Two changes, one pair, zero degrees of freedom —
the result could not be attributed either way. Separately, all six pairwise
gaps showed the within-condition gaps sitting *inside* the cross-condition
range, with the smallest gap of all crossing conditions.

**Rule.** A probe pair tests one change. If two must move, run both pairs.
And before claiming an improvement from one pair, print all pairwise gaps —
if a cross-condition gap is smaller than a within-condition one, there is
no effect to report.

**Check.** `experiments/run_overnight.sh` records the flags of each probe
and refuses to compare two probes whose configs differ in more than the one
field under test.

---

## 7. A result is not reproducible unless its commit is clean

**Measured: 4 of 4 probes** carried `provenance.git_dirty = true`. The
recorded sha pinned nothing.

**Rule.** A run that claims determinism runs from a clean tree, judged by
`provenance.git_dirty_code` -- NOT `git_dirty`. The whole-tree flag is True
for every run, because a run writes into `results/` while it runs; probe E
recorded `git_dirty=true` on 2026-12-30 when its only uncommitted content
was its own output. A field that is always True answers nothing.

**Check.** `experiments/run_overnight.sh` aborts on a dirty tree unless
`ALLOW_DIRTY=1` is set, and prints the sha it ran.

---

## 8. Say "still running"

A result not yet received is never reported, predicted, or summarised.

---

## Answer template

Every analysis answer, in this order:

1. The answer, one or two sentences.
2. 3–6 bullets, each with a number and where it came from (file, script,
   settings).
3. **Population line** — for any comparison: what the denominator covers
   and how much the two populations overlap.
4. **Attribution line** — what changed between the things compared, and
   whether the effect can be attributed to one of them.
5. Next step.
6. Corrections, if any — "earlier I said X; it is Y, because Z".
7. Evidence the guidelines were followed.

---

## Before reporting any number

- Pasted from a tool output in this session, not retyped.
- The script reproduced a known anchor first. (`verify_claims.py` 26/26;
  `verify_detector_cohort.py` 11/11, AUC all 0.5151.)
- Absolute words ("all", "every", "none", "identical") verified over the
  full population, not a sample.
- Measured vs likely labelled; what is not ruled out, named.

---

## 9. A duration is measured, not estimated — and from the right field

**Measured: once, 2026-12-30.** `run_overnight.sh` quoted "~45 min" per
cell and "~16.5 h" total, both invented. The truth is in
`total_time_seconds`: **68.2 min** for probe_c, 68.1 for probe_d, and a
median of **67.5 min** over the 152 `long500` cells on disk (min 64.3, max
77.2) — which reproduces `preflight_kets.MEDIAN_CELL_MINUTES = 67.5`
exactly. The real total is ~25 h, not 16.5.

**And a near-miss worth recording.** Reaching for a number, the first field
that looked right was `round_times`. Summing it gives 1,298 min per cell —
**19× the truth**, because it adds up the parallel clients' time, not wall
clock. Two in-repo sources then disagreed by 19×, and the rule below is the
only reason a 20-day estimate was not reported to the user as fact.

**Rule.** Quote a duration only from `total_time_seconds`, and say so. When
two sources for the same quantity disagree, stop and resolve before
reporting either — the disagreement is the finding.

**Check.** `MEDIAN_CELL_MINUTES` carries its provenance in a comment and is
reproducible by reading `total_time_seconds` across `results/long500/**`.

---

## 10. An unattended process must never be able to ask a question

**Measured 2026-12-30, and it cost most of a day.** The first real launch
finished probe E at 12:51 UTC, then called `git push`, which printed
`Username for 'https://github.com':` and waited. A background job that
reads the terminal is suspended by the shell (SIGTTIN), so the run froze
there. Probe F never started. For **five hours** it was indistinguishable,
from git and from the pushed status file, from a slow run — three
scheduled checks reported "no change" and could not tell the difference.

**Rule.** Anything launched with `&`, `nohup` or a scheduler runs with
prompts disabled, so a missing credential FAILS instead of ASKING. And any
credential a long job will need is tested at minute 0, with a `--dry-run`
or equivalent, not discovered at minute 68.

**Rule, second half.** Separate *producing* a result from *delivering* it.
The commit is what makes work recoverable; the push is only delivery. A
delivery failure must never end a run that has already produced results.

**Check.** `src/tests/test_overnight_runner.py` — six tests: git cannot
prompt, the credential check precedes the compute, `push_results` is never
chained to control flow, and `NO_PUSH` skips the push but still commits.

**Diagnostic lesson.** "No change" from the outside is not evidence of
progress. When a long job reports nothing for more than ~1.5× its expected
step time, the next question is "is it blocked on input?", not "is it slow?"

---

## Rule 11 — A gate nobody can afford is a gate nobody runs

**Measured 2027-01-02.** Five `run_suite.sh --all` runs in one session cost
414–460 s each, ~37 minutes of a day's wall clock. The fast subset covers
903 of the 915 runnable tests in 90 s–4.5 min. So why was `--all` being
run at all?

**Because a fast run was FORBIDDEN from recording a green state.** The
recording rule read "this run excluded the slow integration tests, so it
cannot stand behind one. Use `--all`." Every turn that needed the gate
therefore had to pay full price, and editing any file listed in
`SLOW_SRC` promoted the *entire* slow set rather than the part whose
inputs had moved. The incentive pointed at the expensive branch, so the
cheap branch was never taken and the saving existed only on paper.

**Rule.** The cheap path must be able to satisfy the gate, or it will not
be used. When a check is skipped for cost, state the condition under which
the last full check still stands, and let the cheap run record against
that condition — rather than barring it and hoping the expensive run gets
paid for.

**What that condition is here.** A fast run may record a green state when
`results/` is unchanged since the last recorded green, because the slow
tests all read that tree and the recorded green already stands behind them
on the same inputs. A change to `results/` still promotes the whole slow
set. A change to a slow test's own source, or to the `experiments/` module
it exercises, runs *that* file in a second invocation which must return
zero failures before anything is recorded. The narrowing is from "all slow
tests" to "the slow tests whose inputs moved" — not from "checked" to
"unchecked".

**Check.** `experiments/run_suite.sh` prints which branch it took on every
run, and names each slow file it added back.

**Cost lesson, separate from the rule.** Review is not where to save time.
The adversarial passes in this session caught an inverted inequality
(`MDE 0.0396 "larger than" the 0.0526 headroom`), a tolerance that the
data already breached (±0.02 against a measured 0.0221), two fabricated
file paths and a claim sentence resting on an unported script. The suite
is where the waste was.
