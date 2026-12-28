# The final position

**As of 2026-12-24, with every queued experiment closed.** This page states
what the thesis claims, what it does not, and how strong each claim is. It
is the page to defend; `HEADLINE.md` explains the result from scratch,
`DETECTOR_LIMITS.md` holds the full tables and the 23 corrections.

**Reproduce everything:**

```bash
python3 experiments/verify_claims.py                      # 26 anchored claims
python3 experiments/verify_targeting_decomposition.py     # endpoints, 20 anchors
python3 -I experiments/verify_damage_before_detection.py  # exposure and damage
python3 -I experiments/verify_attack_damage.py            # attack cost
python3 -I experiments/verify_detector_cohort.py          # detector AUC
python3 -I experiments/verify_auc.py                      # dose curve
python3.13 experiments/make_figures.py                    # six figures, 13 anchors
```

---

## 1. The claim, in one sentence

> **Trust-adaptive verification scheduling does not beat a cost-matched
> fixed rate in this setting — and the reason is not the schedule. A
> schedule can only concentrate checks where a detector points, and ours
> operates at chance (AUC 0.5151).**

The corollary is the part worth defending, because it generalises beyond
this implementation: **the ceiling on any verification schedule is the
detector it schedules.** Where the detector cannot sort, concentrating
checks is strictly worse than spreading them, because concentration creates
a blind spot and buys nothing to pay for it.

---

## 2. How to read the evidence grades

Every claim below carries one of three grades. The distinction that matters
is the third, and it is the methodological spine of this work:

| grade | meaning |
|---|---|
| **ESTABLISHED** | significant on the registered seed-level exact test, with an attainable floor **below** α = 0.05 — the test could have failed to detect it and did not |
| **MEASURED** | a number with a stated source, reported without a significance claim |
| **UNTESTABLE** | the attainable floor is **at or above** α, so the test could not have returned a significant answer whatever the truth. **This is not a null.** |

The *attainable floor* is the smallest p the exact sign-flip test could
return given how many seeds are non-tied: `2 / 2^(informative seeds)`. Four
of this campaign's apparent nulls were untestable rather than negative, and
one earlier conclusion was wrong because that distinction was missed
(`PREREGISTRATION.md` B8a).

---

## 3. What is ESTABLISHED

**3.1 Both attacks demonstrably cost accuracy.** Against a no-attack
control differing in exactly one chosen setting, 10 seeds, whole run:

| attack | cost | exact p | floor |
|---|---|---|---|
| ALIE | **−0.0116** | 0.0020 | 0.0020 |
| sign_flip (backoff) | **−0.0665** | 0.0020 | 0.0020 |
| sign_flip (fixed rate) | **−0.0673** | 0.0020 | 0.0020 |

All ten seeds agree in direction in every row. sign_flip costs **5.7×**
ALIE. This is the premise everything else rests on, and it is measured.

**3.2 Against the real detector, backoff loses the registered primary
endpoint.** Never-caught fraction, 10 seeds, paired, exact sign-flip:
**21 vs 10 of 100** attackers never caught, **exact p = 0.0156** (floor
0.0156 — attained because 7 of 7 informative seeds move the same way, the
most extreme outcome available). *This is the campaign's one clean
registered result and it goes against the method.*

**3.3 Backoff leaves attackers unflagged for longer.** +92.6 attacker-
appearances per seed (p = 0.0312) and **+444.4 attacker-rounds** (p = 0.0391)
at the real detector.

**3.4 That extra exposure costs nothing measurable.** Over the window in
which it accrued: **+0.0001** accuracy — the *wrong direction* for a damage
story — p = 0.8379 against a floor of 0.0020. A real null.

**3.5 Against an attack with a real cost, the schedule changes nothing.**
sign_flip, 10 seeds, cost-matched to 5.1%: paired accuracy difference
**+0.0008, exact p = 0.6289**, floor **0.0020**. The test could have found
an effect and did not, so this is a **genuine negative result** — and it is
9× below the practical threshold fixed in advance (`PREREGISTRATION.md`
B10.5). Every secondary agrees: exposure +4.0 appearances (p = 0.85), load
+18.4 attacker-rounds (p = 0.87), RMTTD +0.89 (p = 0.71), log-rank
z = −0.737 (p = 0.46).

**3.6 The direction of the schedule's effect turns with detector quality,
and the mechanism is a trade.** RMTTD at τ = 100, split into its two
mandated components:

| detector | coverage (cure) | speed (timing) | total | exact p |
|---|---|---|---|---|
| real BVD | **+11.00** | −1.90 | **+9.10** | 0.0312 |
| synthetic 0.3 | +2.00 | **−8.27** | **−6.27** | 0.0469 |

**Backoff is consistently faster and consistently worse at coverage.** What
detector quality changes is which term dominates. That is one mechanism, not
a sign flip.

**3.7 One seed-level win for backoff exists, on a non-primary endpoint.**
At recall 0.3, attackers caught within 4 appearances: exact **p = 0.0059**.
Reported because it is real; it decides nothing, because that endpoint
rewards front-loading and front-loading is what backoff does — which is
exactly why `PREREGISTRATION.md` B2 declined it as primary.

---

## 4. What is MEASURED but carries no significance claim

- **The detector operates at chance.** AUC **0.5151** pooled and **0.5220**
  at full verification, where nothing is rationed at all.
- **It is not blind to the attack in principle.** Same detector, same honest
  pool, dose curve **0.5555 → 0.8486 → 0.9881** at z = 1 → 5 → 10. At the
  dose we run, the attack sits below honest heterogeneity.
- **The "targeting" trend is an artefact.** The attacker budget share rises
  (0.1954 → 0.3445 → 0.4571 → 0.5878) but splits into an **at-risk** part
  that *falls* (0.0564 → 0.0291 → 0.0147 → 0.0082) and a post-flag part that
  rises. Only at-risk checks can cause a detection, so the headline cannot
  speak to detection. 91.5% of the recall-0.3 figure is post-flag.
- **Verification cost is attack-dependent.** sign_flip runs at 0.2920
  against ALIE's 0.2135 — 37% more — for the same scheduler.

**4.1 A second, orthogonal detector does not lift the ceiling either — at
this dose.** KeTS's temporal self-consistency signal (a client against its
own previous update) was logged on the same 10 cells and scored on the same
client-rounds. At the registered stratum (gap = 1):

| score | AUC advantage over BVD | seeds favouring | exact p | floor |
|---|---|---|---|---|
| KeTS d (the paper's composite) | +0.0342 | 8 of 10 | **0.0703** | 0.0020 |
| cosine *(exploratory)* | +0.0450 | 8 of 10 | 0.0879 | 0.0020 |
| L2 *(exploratory)* | +0.0341 | 8 of 10 | 0.0723 | 0.0020 |

**A genuine null** — the floor is 0.0020, so the test could have found a
difference and did not. Only `kets_d` was pre-specified; B12 registered the
stratum but not a score, so the other two are exploratory.

**4.2 But at ten times the dose, both detectors work — and the temporal one
leads.** The dose arm (z = 10, now **10 seeds**, `ai-100` cells) measures
the mechanism:

| | AUC at gap 1, z = 1 | AUC at gap 1, z = 10 |
|---|---|---|
| KeTS d | 0.5423 | **0.7745** |
| L2 | 0.5422 | **0.7746** |
| cosine | 0.5597 | 0.6258 |
| BVD, same cells | 0.5151 | **0.6672** |

Class separation moves with it: L2 goes from **+0.09** to **+1.08**
standard deviations (**11.8×**), cosine from −0.13 to −0.45.

**What this settles, and what it does not.** *Measured:* the temporal
signal is not blind to ALIE — it was swamped at z = 1. So §4.1's null is
about **amplitude**, not about the signal being the wrong thing to measure.
At 10 seeds the lead is **+0.1390 AUC, 10 of 10 seeds, exact p = 0.0020 at
a floor of 0.0020** on the pre-registered score — significant, where the
3-seed version could not be. (The exploratory cosine **fails**: p = 0.9629,
5 of 10. Reporting the best of the three would be selection after the fact.)

**4.3 The lead is BVD's weakness, not KeTS's strength.** Stratifying by how
many clients were actually verified in the round — BVD's score is 0 by
construction when it has no peers — the lead does not survive:

| min verified cohort | KeTS | BVD | difference | seeds favouring | exact p | rows |
|---|---|---|---|---|---|---|
| ≥ 1 | 0.7849 | 0.6458 | **+0.1391** | 10/10 | 0.0020 | 2,552 |
| ≥ 2 | 0.7846 | 0.6609 | +0.1236 | 10/10 | 0.0020 | 2,375 |
| ≥ 3 | 0.7927 | 0.6907 | +0.1020 | 9/10 | 0.0039 | 1,823 |
| ≥ 5 | 0.8063 | 0.8016 | **+0.0047** | 6/10 | 0.8027 | 647 |

Read the two detector columns, not the difference: **KeTS is flat and BVD
rises.** Tested within seed (cohort ≥ 5 minus cohort ≥ 1), not eyeballed:
KeTS **+0.0214, 6/10, p = 0.3223** against a floor of 0.0020 — a genuine
null; BVD **+0.1558, 10/10, p = 0.0020**. The whole gradient is BVD's.

So the claim is **"BVD degrades as its reference set is starved, while the
temporal signal does not care"** — not "temporal beats spatial". An external
statistical review confirmed the convergence is real and not a power
artefact: resampling the cohort ≥ 1 rows down to the cohort ≥ 5 size and
class balance 2,000 times detects a +0.139 effect in **98.2%** of draws. The
honest ceiling on any residual advantage at cohort ≥ 5 is the 95% CI
**[−0.033, +0.043]**, i.e. at most about 30% of the cohort ≥ 1 size — *small*,
not *absent*.

**Correction (2026-12-28), twice.** This section previously said KeTS
"scores where BVD **structurally cannot**". That is wrong: BVD's score is
identically 0 by construction **only at cohort 1**, which is **7.7%** of
BVD-scored client-rounds (1,004 of 13,102), not the bulk; at cohorts 2–4 it
produces a real ordering and is merely poor. The right word is **degrades**.
The operational figure is that **cohorts 1–4 are 73.5%** of BVD-scored
client-rounds (9,629 of 13,102), and **cohorts 0–4 are 74.4%** (9,749).
Earlier answers in this project quoted **8.4%** and described 74.4% as
"cohorts 1–4"; 8.4% does not reproduce from the data (nearest is 8.6% for
cohort ≤ 1), and 74.4% is the 0–4 band. All four figures are now computed by
`verify_kets_detector.py` from the runs, with the full cohort distribution
printed so the parts reconcile, rather than carried as literals.

**Open inconsistency, not yet diagnosed:** 120 client-rounds (0.9%) log
`num_verified == 0` and still carry a `bvd_max_z`. A cohort of zero cannot
produce a score, so either the counter or the score is wrong for those rows.

**Also withdrawn:** an earlier version cited the z = 1 arm's sign reversal
(+0.0254 → −0.0364) as supporting evidence. Its matched-n power is **6.8%**
(CI −0.157 to +0.085). It is uninformative and has been dropped.

**The one experiment that would overturn this** is implemented and has not
been run: `bvd_reference_all_sampled` widens BVD's reference centre from the
verified cohort to every returned client. If BVD's small-cohort AUC rises
with it, the weakness is a fixable implementation defect rather than a
property of spatial detection, and neither this section nor the original
"KeTS beats BVD" claim survives as worded. Prep: `preflight_kets.py
--dose 10 --refall`; scoring: `verify_kets_detector.py --dose 10 --refall`
(measured 11.2 h for 10 cells).

*Caveats that apply to the whole of §4.3:* the cohort strata, and the choice
of cohort ≥ 1 as the decisive one, were picked **after** seeing the data —
PREREGISTRATION Part B12 registers the gap stratification only. Eight
p-values are reported across §4.2–4.3 with no multiplicity correction (at
four independent tests the family-wise error rate at 0.05 is about 0.185).
And the strata are **post-treatment**: `num_verified` is set by the scheduler
from trust, which the detector's own outlier verdict updates, so a change to
the detector can change which rounds fall in each stratum.

*(Mechanism, from the code: ALIE is `update − z × the client's own
per-coordinate standard deviation`. At z = 1 the poison is one unit of
"normal wobble for me", which is precisely what a temporal test measures —
the attack is calibrated against that instrument. At z = 10 it no longer
fits inside the envelope.)*

- *(Numbering note: 4.1 and 4.2 above were added 2026-12-27 when the KeTS
  arms landed; the bullets above them are the original §4 content.)*

---

## 5. What is UNTESTABLE, and why that is a finding

The registered primary endpoint (never-caught) is **degenerate nearly
everywhere the campaign looked**:

| arm | informative seeds | attainable floor | |
|---|---|---|---|
| real BVD | 7 of 10 | 0.0156 | testable, and significant |
| synthetic 0.3 | 2 of 10 | **0.5000** | untestable |
| synthetic 0.5 | 0 of 3 | **1.0000** | untestable |
| synthetic 0.9 | 0 of 3 | **1.0000** | untestable |
| sign_flip | 5 of 10 | **0.0625** | untestable, only just |

Once a detector is good enough to catch nearly everything, "never caught" has
almost no variance, and no number of seeds creates any. **B8's
two-adjacent-qualities clause is therefore unsatisfiable at every quality
available** — not failed, unsatisfiable. The honest lesson for any future
plan: check an endpoint's variance at *each arm it will be tested on* before
registering it as primary.

---

## 6. What the thesis explicitly does NOT claim

1. **No impossibility or information-theoretic ceiling.** The original claim
   was withdrawn; a Pinsker bound is an upper bound, and it *permitted* more
   targeting than was observed.
2. **No registered positive result for backoff.** The one seed-level win is
   on an endpoint declined as primary for a stated reason.
3. **No general law that schedules never matter.** §3.5 is one attack, one
   detector, non-adaptive, attacking from round 0.
4. **No multiplicity-adjusted significance.** The registered Holm family is
   under-specified; the adjusted p for the main result runs 0.0156 (m = 1)
   to 0.1250 (m = 8) and the registered text does not settle it (B5a). The
   arithmetic is published rather than the flattering end.
5. **No defence result from the synthetic detectors.** They read ground
   truth; the code says so and so does every table that uses them.
6. **No claim about an adaptive adversary.** None was run.

---

## 7. The methodological contribution

This is defensible as a contribution in its own right, and §9 of
`DETECTOR_LIMITS.md` is the evidence: **23 recorded corrections**, each with
what was wrong, why, and the rule that now prevents it.

Three are worth stating as transferable findings:

- **Compute the attainable floor before reading any null.** Four of this
  campaign's apparent nulls were untestable. One published conclusion was
  wrong for want of this check, and the fix — `attainable_floor()` — is six
  lines.
- **A verdict printed as a string literal is not a result.** Three scripts
  asserted conclusions their own output contradicted. All now derive them.
  The class recurred *after* being fixed once, because the first fix did not
  grep for siblings.
- **Identity fields and arm lists belong in one place.** Fourteen instances
  of one bug shape — a field or an arm threaded through one script and
  missed in another — including one that silently dropped an entire arm from
  the figures while every anchor still passed.

**Everything is anchored.** 26 claims, 20 decomposition anchors, 23 damage
anchors, 13 figure anchors — 82 in all; each script exits non-zero if any
number moves.
That is how the sign_flip cells were proved not to contaminate the ALIE
arms (26/26, twice).

---

## 8. What an examiner will press on, and the honest answer

**"Isn't this just a negative result?"** No — §3.2 and §3.5 are *registered*
negatives with floors below α, which is a stronger statement than "we found
nothing". And §3.6 gives a mechanism, not just an absence.

**"Your detector is broken, so what does this test?"** It tests the
schedule, which is the thesis. The dose curve (§4) shows the detector works
at 10× the dose, so "broken" is the wrong word — it is *swamped at this
amplitude*. And the corollary in §1 is about exactly that regime.

**"Three seeds is not an experiment."** Agreed, which is why every arm that
mattered went to 10, and why every 3-seed figure is labelled with its 0.250
floor rather than quoted as a result. The 3-seed sign_flip values were
*noise* — the direction flipped at 10 seeds, and nothing had been concluded
from them.

**"You changed your conclusions repeatedly."** Twenty-three times, each
recorded with its cause. That is the audit trail, not a weakness in it.

---

## 9. What remains open

| | what it would decide | cost |
|---|---|---|
| **On-off adversaries** (`TODO.md` 3) | `THREAT_MODEL.md` names the attacker's choice of *when to start* as the capability that decides the thesis. Every cell attacks from round 0 — the case most favourable to backoff. Also the only route to per-attacker damage attribution. | not scoped |
| **B5 family definition** (`TODO.md` 2) | whether any adjusted p is claimable | no compute |
| **Stealth–damage frontier** (`TODO.md` 4) | where an attacker would actually sit | ~16 h |
| **Hybrid architecture** (`TODO.md` 5) | inert at AUC 0.5151 | design decision |

**The honest summary of what is missing:** the adaptive and on-off
adversaries. The thesis tests schedules against an attacker that does not
react to being scheduled, and §1's corollary predicts that an attacker who
learns the backoff rule would ride it — which is the obvious next attack and
has not been run.
