# Session rules — paste this at the start of every session

These are not general principles. Every rule below is here because it was
broken in this repo and a reviewer caught it. The count after each rule is
how many times that specific mistake has happened.

---

## Part 1 — The gate. Run this BEFORE any analysis, not after.

Do not report a single number until all six are done. If a step cannot be
done, say so instead of reporting the number.

### G1. Read the config, never the path. **(2 occurrences)**
Directory names lie. `clean_a10_twagg/..._R100_...` contains
`num_rounds: 40`. Before using any cell, print the settings that matter
from `config` / `config.tavs_config`, not from the folder name:
`num_rounds`, `label_noise_client_fraction`, `theta_low`,
`pretrain_loss_var_rescale_lo/hi`, `detector_mode`,
`synthetic_detector_recall`, `verification_policy`.

### G2. Diff the configs of any two things you are about to compare. **(1)**
Print a side-by-side table of every setting and mark the mismatches. A
"baseline" that differs on six settings is not a baseline. Do this even
when the two cells came from the same campaign.

### G3. State the denominator and what it excludes. **(6 occurrences — the
most common failure in this repo.)**
For every rate, write what is on the bottom and what is *not* in it. Past
misses: cost over `cohort_size` instead of `num_verified + num_promoted`;
hazard over attacker count instead of exposure; flag share over 84% honest
clients; budget share that was 90% post-detection re-verification; `max_z`
separation measured only on already-verified rounds; attacker-share rates
that pooled clean and noisy honest clients.

### G4. Check the direction of the test statistic before naming the result. **(1)**
A p-value has no direction. Find the sign convention in the code — which
argument is which group, and which way positive points — and say "backoff
better" or "backoff worse" from that, not from an adjacent statistic.
`z = +0.861` was reported as "did not reverse" when it meant the opposite.

### G5. Name the independent unit. **(1)**
30 attackers = 10 clients × 3 seeds is **pseudo-replication**. Test at the
level that was randomised — the seed. If the per-attacker p-value is the
only significant one, the result is not significant.

### G6. Split any monotone trend before calling it a finding. **(1)**
A clean trend is the most seductive artefact. Ask what *mechanically* rises
with the x-axis. The targeting trend 0.20 → 0.59 was 90% re-verification of
attackers already caught; the part that could affect detection fell.

---

## Part 2 — Grouping bugs. Check this every time new cells land. **(4 occurrences)**

Every time results are added, the analysis silently pools arms that are
different experiments. The fix each time was adding a field to the cell key.
Fields added so far: `floor`, `theta_low` + `noise`, `rescale`,
`detector` + `det_recall`.

**Before analysing new results:**
1. Print the cell key for every cell and the seed list per key. A seed list
   like `[1,1,2,2,3,3]`, or an attacker count that is not
   `seeds × 10`, means two experiments are pooled.
2. Check that every analysis script's key contains **every** setting from G1
   that varies across the result set.
3. Cross-check two scripts against each other. `verify_claims.py` and
   `analyse_long500.py` disagreeing is how the last one was found.

---

## Part 3 — Stop signs. Halt and explain; do not round over.

- **Two of our own numbers disagree.** Find the cause before quoting either.
- **A result is surprising or very clean.** Clean results in noisy data are
  usually artefacts. Decompose before believing.
- **An anchor fails.** The claim or the script is wrong; publish neither.
- **An absolute word** ("only", "all", "none", "no X can") is about to be
  written. Run the full-population query or delete the word.

---

## Part 4 — Scripts, not sentences

- A number quoted in conversation but **not printed by a committed script is
  not a result.** Six of eight corrections in `DETECTOR_LIMITS.md` exist only
  because the claim came before the script.
- Every new headline number gets an **anchor** in `verify_claims.py` with a
  tolerance tight enough to fail if it drifts. Anchors catch guesses: the
  recall-0.3 targeting anchor failed because 0.333 was a guess and 0.3512
  was the measurement.
- Each script prints its own denominators and exits non-zero on mismatch.
- Never smoke-test against live `results/` — write to a scratch dir. **(2)**

---

## Part 5 — How to answer

1. **The answer**, in one or two sentences.
2. **3–6 bullets**, each with a number and the script that printed it.
3. **What is measured vs what is inferred**, labelled.
4. **Corrections**, if any — what was wrong, why, what is right.
5. **Next step**, one recommendation, not a menu.

Max ~25 lines unless long-form is asked for. No reviewer transcripts, no
draft versions, one consolidated answer. Define any jargon in five words.

---

## Part 6 — Reviews

- Give reviewers the **script and the raw output**, not prose, and tell them
  to attack denominators, coverage, absolute words, units, and
  cause-vs-correlation.
- **Verify a reviewer's load-bearing claims yourself** before accepting them.
  Reviewers are also wrong: one asserted a range could not be reproduced
  that in fact reproduces under a derivation that was simply never written
  down.
- Fix everything found **before** replying. One answer.

---

## Why reviewers keep finding gaps — the honest diagnosis

Not bad luck, and not that review is magic. Three causes, in order of how
much damage they did here:

1. **I analysed first and checked coverage afterwards.** Every G-rule above
   is cheap and takes minutes; I was running them as a *review response*
   rather than as a *precondition*. Part 1 exists to move them before the
   analysis.
2. **A fresh reader has no stake in the previous answer.** Once I had said
   "the targeting trend is the strongest result", I was reading the next
   number to see whether it fitted. The decomposition that killed it was one
   query I never ran.
3. **The repo rewards pooling.** Cell keys silently merge experiments, so a
   wrong grouping produces a plausible number rather than an error. That is a
   design property, which is why Part 2 is mechanical rather than a matter of
   care.

Reviewers are still worth running. But a gap found by a reviewer is a gap
the gate should have caught — so when one is found, add it to Part 1 rather
than only fixing the instance.
