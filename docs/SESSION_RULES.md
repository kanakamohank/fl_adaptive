# Session rules — paste at the start of every session

A gate to run **before** analysis, not a checklist to review afterwards.

Each rule exists because it was actually broken, and the count is how many
times. Counts are from one project's history; the rules are general. Keep
the counts — they say which rules to spend attention on.

---

## Part 1 — The gate. Run before any number is produced.

Do not report a single number until all six are done. If one cannot be
done, say so instead of reporting the number.

### G1. Read every setting where it is defined, never off a name. **(2)**
Directory names, file names, table names and field names drift from what
they contain. A folder named `R100` held `num_rounds: 40`. Before using any
data, print the settings that matter from the config/schema itself.

### G2. Diff the two things you are about to compare. **(1)**
Print a side-by-side table of every setting and mark mismatches. A
"baseline" that differs on six settings is not a baseline. Do this even
when both came from the same batch, campaign or table.

### G3. State the denominator and what it excludes. **(6 — the most common
failure, by a wide margin.)**
For every rate, write what is on the bottom and what is *not* in it. Real
misses: a cost over the wrong population; a rate over a subset table;
a share whose denominator was 84% a different class; a rate measured only
on rows that a prior filter had already selected; two distinct populations
pooled into one denominator.

### G4. Check the direction of the statistic before naming the result. **(1)**
A p-value has no direction. Find the sign convention in the code — which
argument is which group, which way positive points — and name the winner
from that, not from a neighbouring statistic. `z = +0.861` was reported as
"no effect" when it meant the opposite.

### G5. Name the independent unit. **(1)**
30 observations from 10 subjects × 3 runs is **pseudo-replication**. Test at
the level that was actually randomised. If the only significant p-value
comes from the inflated unit, the result is not significant.

### G6. Decompose any monotone trend before calling it a finding. **(1)**
A clean trend in noisy data is the most seductive artefact. Ask what rises
*mechanically* with the x-axis. One trend of 0.20 → 0.59 turned out to be
90% a downstream consequence of the thing being measured; the part that
could support the claim moved the other way.

---

## Part 2 — Grouping. Check whenever new data lands. **(8)**

Analysis code silently pools records that are different experiments. The
fix each time was adding a field to the grouping key — **eight separate
times**: policy/floor, theta_low + noise, rescale, detector + recall,
byzantine_fraction, the gate's copy of the same, the gate's blindness to the
detector repair, and the two loaders' blindness to it. Three of those were
the same field missed in a second and third script after being fixed in the
first.

1. Print the group key for every group, with its member list. A member list
   with repeats (`[1,1,2,2,3,3]`), or a count that is not
   `groups × expected`, means two things are pooled.
2. Check that the key contains **every** setting from G1 that varies across
   the data.
3. **Cross-check two independent scripts against each other.** Two of our
   own scripts disagreeing is how the last grouping bug was found.

---

## Part 3 — Stop signs. Halt and explain; never round over.

- **Two of our own numbers disagree.** Find the cause before quoting either.
- **A result is surprising, or unusually clean.** Decompose before believing.
- **A check fails.** The claim or the check is wrong; publish neither.
- **An absolute word** ("only", "all", "none", "no X can", "every") is about
  to be written. Run the full-population query or delete the word.
- **A bound or theorem is about to be used as a conclusion.** Write out the
  step from the bound to the claim. One upper bound was read as if it were
  a prohibition; writing the step out showed it permitted 3× the effect it
  was supposed to forbid.

---

## Part 4 — Scripts, not sentences

- A number quoted in conversation but **not printed by a committed script is
  not a result.** Six of eight corrections in one document existed only
  because the claim came before the script.
- Every headline number gets an **anchor** — an expected value with a
  tolerance tight enough to fail on drift — in a script that exits non-zero
  on mismatch. Anchors catch guesses: one failed because 0.333 was an
  estimate and 0.3512 was the measurement. (That anchor has since moved
  again, to 0.3445 at n = 10 — which is the point: an anchor that moves when
  the data grows is working.)
- Each script prints its own denominators.
- **Never smoke-test against live output directories.** Write to scratch. **(2)**
- A variant needed for a what-if goes in as an **option on the real code**,
  never as a copy. A copy is a different experiment wearing the same name.
- **A verdict printed as a string literal is not a result.** If a script
  states a conclusion ("nothing is significant", "all rows pass"), it must
  *derive* that line from the values it just computed. One script asserted
  "nothing is significant at the seed level" in a `print` sitting directly
  beneath a loop whose own output contradicted it, and the false line
  propagated into three documents.
- **A declared endpoint with no committed code is an unverified claim**,
  however many times it has been quoted. Check that each endpoint named in a
  plan has a function behind it before reporting any number for it.

---

## Part 4a — Statistics that look fine and are not

- **Compute the attainable floor before reading any null.** With a paired
  permutation or sign-flip test the smallest reachable two-sided p is
  2 / 2^(number of *non-tied* pairs). A "not significant" at or above its
  own floor is uninformative **by construction** and must never be reported
  as evidence of no effect. Ties cost informative pairs, so count the ties.
- **Never rank a test statistic across groups of different n.** A `z` or `t`
  grows with sample size, so ordering them across arms measures sample size,
  not effect. Compare an effect size — a rate, a ratio, a standardised
  difference. A "monotone trend" in `z` across four arms was withdrawn for
  exactly this.
- **Say which endpoint, every time.** A result on a secondary or exploratory
  endpoint is not the registered result, even when it is significant and the
  registered one is not — especially then. State whether the endpoint is
  biased toward the thing being tested.
- **Split any composite endpoint into its parts before interpreting it.** A
  difference that looks like "detects faster" was 100% a restatement of
  "detects more", in different units.
- **`or` is not a null check when 0 is a legal value.** `cfg.get("seed") or
  cfg.get("fallback")` silently discards seed 0. Write the `is None` test.

---

## Part 4b — When the same bug returns

If a defect has the same *shape* as one you have fixed before, stop fixing
instances.

- **Count the instances.** Thirteen times in one repo a field that defines
  which runs belong to which experimental group was added to one script and
  missed in another, and the scripts then silently disagreed. Each fix added
  another copy of the extraction to another file — the same mistake with a
  longer fuse.
- **Move the definition to one place and make a test assert the callers
  share it**, not merely that each is correct today. Asserting that three
  modules reference the *same function object* catches a future copy; three
  passing unit tests do not.
- **The rule applies to every duplicated thing, not just the one that bit
  you.** After moving a duplicated FIELD to one place, the next week a
  duplicated LIST did the same damage: three scripts each held their own
  copy of the experiment arms, a new arm reached two of them, and an
  entire arm vanished from the figures while every check still passed.
  When you centralise one thing, grep for its siblings the same day.
- **A check only covers what is in its own list.** Anchors that iterate a
  list cannot notice something missing FROM that list, so they pass
  while the output is incomplete. Pair every "all anchors reproduced"
  with a count of what was analysed.
- **Identity belongs in the LABEL as well as the key.** Grouping can be
  correct while the report is ambiguous: two rows printed identically and
  were told apart only by a cost column.
- **Add the guard that fails loudly on the next one.** A test that walks the
  grouping function's AST and checks the fixture covers every field it reads
  turns the fourteenth instance into one clear failure instead of several
  opaque ones elsewhere.
- **Before a new experiment, ask what it would need that nothing has
  needed yet.** The thirteenth instance was found that way — by asking what a
  second attack type would require — and not by a failure, which means no
  run was wasted on it.
- **A number that is "part of the experiment's identity" is anything that
  changes what was done**, not just what was measured: the policy, the
  thresholds, the detector, whether an attack existed, *which* attack, and
  any repair to the mechanism under test.

---

## Part 5 — How to answer

1. **The answer**, in one or two sentences.
2. **3–6 bullets**, each with a number and the script that printed it.
3. **Measured vs inferred**, labelled.
4. **Corrections**, if any — what was wrong, why, what is right.
5. **Next step** — one recommendation, not a menu.

Max ~25 lines unless long-form is asked for. No reviewer transcripts, no
draft versions, one consolidated answer. Define any jargon in five words.
Explain so a beginner could repeat the explanation to someone else.

---

## Part 6 — Reviews

- Give reviewers the **code and the raw output**, not prose, and tell them to
  attack denominators, coverage, absolute words, units, and
  cause-vs-correlation.
- **Verify a reviewer's load-bearing claims yourself before accepting them.**
  Reviewers are also wrong: one asserted a figure was irreproducible when it
  reproduces under a derivation that had simply never been written down.
- Fix everything found **before** replying. One answer.
- When a reviewer finds a gap, **add the rule to Part 1** — do not only fix
  the instance.

---

## Why reviewers keep finding gaps

Three causes, in order of damage:

1. **The checks were run as a review response, not as a precondition.** Every
   G-rule is cheap and takes minutes. Run after the analysis, they only
   confirm a conclusion already formed.
2. **A fresh reader has no stake in the previous answer.** Once a result has
   been called "the strongest finding", the next number gets read for
   whether it fits. The query that killed it was one nobody had run.
3. **Pooling produces plausible numbers, not errors.** Silent group merging
   yields a believable figure rather than a crash — which is why Part 2 is
   mechanical rather than a matter of care.

---
---

# Project-specific appendix

Everything above is general. Put project-specific rules below this line, so
the general gate stays portable.

## fl_adaptive

## Verification effort: match it to the blast radius

**Agreed 2026-12-27.** Running everything on every turn was costing ~25
minutes a turn and most of it was not earning anything. The rule is now
proportional, not uniform.

**Run the FULL suite** (`pytest src/tests`, ~15 min) and diff the failure
set against baseline when the change can reach code that is not obviously
local:

- anything under `src/` (the pipeline, strategy, clients, attacks)
- a shared helper, a grouping key, or anything imported by more than one
  script — `verify_claims.load`, `cell_identity`, `verify_detector_cohort.auc`
- a refactor, a rename, or a signature change
- before any commit that lands a NEW claim in a document

**Run only the affected test files** (~1-4 min) for a change whose reach
you can name:

- one experiment script, with its own test file
- a preflight, a runbook, output wording, comments
- a doc-only edit touching no code

**Always, regardless of size:**

- `verify_claims.py` (26 anchors) if the change touches the loader, a
  filter constant, or anything that selects cells — this is what catches
  arm contamination, and it has caught it twice
- the specific verify script for any number being reported
- an expert reviewer on code, and an adversarial pass on any analysis that
  changes a claim. **This is not negotiable** — the reviewer loop caught
  the KeTS arms being scored on different client-rounds, which would have
  been reported as overturning the thesis, and a 522x scale bug that made
  a "composite" statistic secretly a single term.

**Never skip the full suite because a turn feels small.** The test is
whether you can *name* what the change can reach. If you cannot, run
everything.

**Settings that must be in every grouping key and every config diff:**
`num_rounds`, `label_noise_client_fraction`, `label_noise_rate`,
`byzantine_fraction`, `theta_low`, `pretrain_loss_var_rescale_lo/hi`,
`detector_mode`, `synthetic_detector_recall`, `synthetic_detector_fpr`,
`verification_policy`, `backoff_s`, `uniform_apply_trust_floor`.

**Known denominator traps:**
- Cost is `num_verified / (num_verified + num_promoted)`, **not** over
  `cohort_size`.
- Hazard is flags over **exposure appearances**, not over attacker count —
  otherwise an arm is rewarded for leaving attackers uncaught.
- `bvd_max_z` is recorded almost only where the client was **verified**
  (21.8% coverage), so any separation from it is post-selection.
- Attacker budget share must be **split at the first flag**; the headline
  figure is ~90% re-verification of attackers already caught.
- Honest denominators must separate **clean** from **noisy-label** clients;
  they flag at very different rates (0.0337 vs 0.0125).

**Known naming traps:**
- `results/*_R100_*` directories contain `num_rounds: 40`.
- `detector_mode: "synthetic"` flags clients by a coin weighted on **ground
  truth**. Any result from it measures the scheduler, not a defence, and must
  be labelled so wherever it appears.

**Independent unit:** the **seed**, not the attacker. N attackers are
`10 clients × seeds`.

**Scripts that must stay green (each exits non-zero on drift):**
`verify_claims.py` (26 anchors), `verify_information_bound.py`,
`verify_auc.py`, `verify_attack_damage.py`,
`verify_targeting_decomposition.py`, `analyse_long500.py`.

**Testing the campaign runner writes to the live log.** `run_long500_all.sh`
sets `LOG="${RESULTS_DIR:-results/long500}/campaign.log"`, so *any* dry-run or
guard test appends to the committed log. Always pass
`RESULTS_DIR=/tmp/<scratch>` when exercising the runner for anything other
than a real campaign. Happened three times: twice overwriting summary files
(restored), once appending 11 lines of a guard test. The log is append-only so
nothing was destroyed, but it is still Part 4's rule being broken by the
person who wrote it.

**Never commit or push unless asked.** Develop on the session's named branch.
