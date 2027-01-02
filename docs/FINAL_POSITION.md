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
> is not distinguishable from chance at this attack dose: with the
> reference-set defect repaired and both arms re-run at 10 seeds, the
> repaired arm's AUC is 0.5080, 95% CI [0.4766, 0.5395], and the
> defect-for-defect comparison between arms is −0.0013 (budget-matched,
> 5/10 seeds positive, p = 0.9238).**

**Reading the two AUC figures.** The campaign number quoted elsewhere is
**0.5151**, pooled over all rows of the cells `VC.RUNG1B_B` selects
(`verify_detector_cohort.py:376` — a config selector, not a directory).
The number above is **0.5080**, the mean of ten per-seed whole-pool AUCs
over `results/z1_repair_20261231T090919Z`. They are
different populations *and* different estimators, so the pair is not a
before/after: 0.5151 → 0.5080 is not a measured drop. Pooled over the
re-run published tree the figure is **0.4998** (`score_path`); the
published-arm mean of per-seed AUCs over the same ten seeds is **0.4989**,
CI [0.4828, 0.5150]. The repair's measured effect is the contrast in §4.4,
not the gap between 0.5151 and 0.5080.

**The two arm AUCs and the −0.0013 are different estimands.** The arm means are whole-pool, one per seed; the headline contrast is budget-matched. So 0.5080 − 0.4989 = +0.0091 is the `whole` row (+0.0092), not the `budget` row. Do not subtract the two arm means and call it the repair's effect.

**Why the sentence stops there.** An earlier draft added "no single
recorded per-client signal separates attackers within a round above AUC
0.5692 at this dose, against 0.9396 at ten times the dose". Those four
numbers come from a session scratchpad script that is not in the
repository and has no repo implementation, so nobody can reproduce them
(`NEXT_DETECTOR.md` §2.1 carries them, flagged, with the port listed as
open work). An absolute in the thesis's central sentence needs
full-population proof from committed code; until the scorer is ported, the
claim is not made here.

> ### ⚠ The second sentence is weaker than it was (2026-12-29, updated 2026-12-30)
>
> **The first sentence stands.** "Scheduling does not beat a fixed rate at
> matched cost" is a separate, directly measured result and nothing below
> touches it.
>
> **The second sentence rests on a detector we have shown was
> mis-configured.** AUC 0.5151 is still exactly what the published
> configuration gives — `verify_claims.py` reproduces it. But §4.4 shows
> that configuration was starving BVD: it compared each client only
> against others *verified* that round, and under rationing there are
> often none. Repairing that at z = 10 took BVD from 0.6458 to **0.9108**.
>
> **The z = 1 repair arm now has all 10 seeds, and the answer is
> AMBIGUOUS — not the clean null the 3-seed result suggested.** Two
> contrasts on the same data disagree:
>
> | contrast | mean change | seeds | exact p |
> |---|---|---|---|
> | pooled, all scored rows | **+0.0142** | 6/10 | **0.4336** |
> | matched client-rounds only (2,492 shared) | **+0.0333** | 7/10 | **0.0293** |
>
> Pooled AUC is **0.5311** repaired against **0.5151** published.
>
> **Why neither is decisive.** (a) The pooled test could only have
> detected an effect of **≥ +0.055 AUC** at 80% power; its 95% CI is
> **[−0.025, +0.053]**, which still admits an effect of the size that
> would matter. So it is "no effect detected", not "no effect". (b) The
> matched-row contrast conditions on being scored in both arms, which is
> post-treatment, so it is a selected subset rather than an unbiased
> estimate. (c) ~~The effect tracks the run batch.~~ **Withdrawn
> 2026-12-30: it tracks the SEED, not the batch.** Seeds 1–3 score a
> higher BVD AUC in **all five** 10-seed arms in `results/long500`,
> including `SIGNFLIP_U`, which uses a different attack and no repair
> (+0.0341, permutation p = 0.0167); the five are +0.0176, +0.0931,
> +0.0248, +0.0268, +0.0341, same sign throughout. Low seeds appear to
> draw data partitions where attackers are more separable. **Pairing by
> seed already removes this**, which is why the paired test is the one
> that counts, and the split is fragile anyway — dropping seed 1 takes it
> from p = 0.0250 to p = 0.1111.
>
> **So the corollary stays SUPPORTED, not established — but now for one
> reason, not three: statistical power.** The repaired
> detector is near chance at this dose on every reading (0.5311 pooled,
> and 0.5061 on the newly scoreable cohort-1 rows), so the ceiling
> argument is very unlikely to be overturned — but the arm disagrees with
> itself and that must be resolved before the word "established" is used.
> `TODO.md` item 6 asked for seeds 11–20 in one batch.
>
> **2026-12-30: adding seeds will not fix it, and we now know why.** Two
> runs of the SAME seed, same config, same commit and same hash seed give
> AUC **0.6051** and **0.6590** — a gap of **0.0539**, which is **3.8×**
> the effect under test and as large as the entire spread across ten
> different seeds (sd 0.0547). Client training is unseeded:
> `torch.manual_seed` runs only in the driver
> (`end_to_end_pipeline.py:398`) while clients execute in separate Ray
> worker processes, and `CIFARCNN` applies `nn.Dropout(0.25)` in train
> mode, so every client draws a different dropout mask on every run. The
> per-run noise has to be removed before this question can be answered at
> any number of seeds. See `TODO.md` item 7.
>
> **This does not touch §4.4.** The z = 10 repair is +0.2650 on 10 of 10
> seeds — five times this noise floor.
>
> **Controls that did hold.** The repair unambiguously acted: rows scoring
> exactly 0 go **1,419 (13.02%) → 0**, and **all 2,492** shared
> client-rounds have a different `max_z`. (The structural zeros themselves
> are worth only **+0.0021** AUC, so their removal is not the mechanism.)
> The operating point got worse while the ranking did not: recall
> **0.1518 → 0.0706** (10/10 seeds, p = 0.0020) because `tau_z` is a fixed
> threshold and median `max_z` fell 31%; at a **matched flag rate** the
> repaired arm is better on both axes (recall 0.1643 vs 0.1518, precision
> 0.2357 vs 0.2092). Accuracy did not move (0.5699 vs 0.5697, p = 0.9180).
>
> **Correction.** An earlier version of this box reported the 3-seed
> figure (pooled 0.5960, 3/3 seeds up) and said the conclusion "probably
> survives". At 10 seeds the pooled figure is **0.5311**. The 3-seed
> number was not merely noisy — those three cells are the batch that
> carries the entire effect, which is now the open question.
>
> ---
>
> ### ✅ RESOLVED 2027-01-01. The corollary is now SUPPORTED on clean data.
>
> Everything above describes cells produced before run-to-run
> non-determinism was fixed. **Both arms have now been re-run from scratch
> at 10 seeds under determinism-fixed code** (`results/z1_repair_*` and
> `results/z1_published_*`, 2026-12-31), differing by exactly one flag.
>
> | contrast | mean change | seeds | exact p | floor |
> |---|---|---|---|---|
> | **budget-matched** (equal verified cohort; the only confound-free one) | **−0.0013** | 5/10 | **0.9238** | 0.0020 |
> | matched client-rounds | −0.0042 | 3/10 | 0.7051 | 0.0020 |
> | pooled, all scored rows | +0.0092 | 4/10 | 0.5195 | 0.0020 |
> | dead ties (max_z = 0) dropped from both arms | +0.0025 | 6/10 | 0.8105 | 0.0020 |
>
> **The repair changes nothing at the campaign dose.** Two of the four
> contrasts flip sign relative to the 7-seed interim, and the attainable
> floor is now **0.0020**, so the exact test *can* reach significance and
> does not.
>
> **Neither arm is distinguishable from chance:** repaired **0.5080**, 95%
> CI **[0.4766, 0.5395]**; published **0.4989**, CI **[0.4828, 0.5150]**
> (Student-*t*, df 9). Both contain 0.5 — but the repaired interval also
> reaches 0.5395, which would be a usable detector, so this is "not
> distinguishable from chance", **not** "at chance".
>
> **Three objections from the older text, re-examined. Two are closed,
> one is not.**
> (a) *Run noise.* Two runs of the same seed, same commit, same hash seed
> are now **bit-identical** — `results/det_probe_g` vs `det_probe_h` agree
> on all 791 scored rows, all 500 rounds of verified sets, and
> `server_losses` to **0.000e+00** over all 501 entries. The 0.0539 gap
> that blocked this question is gone.
> (b) *Statistical power — partly.* The n=10 MDE is **0.0396**, smaller
> than a 0.05 lift, so this is well powered against an effect worth acting
> on. It is **not** powered against the effect actually on the table: §2.1
> of `NEXT_DETECTOR.md` puts the available headroom at 0.0526 — *above* the
> MDE, so a full-headroom effect would have shown — and the part the repair
> actually captured at 0.0173, *below* it. Say "no effect worth acting on",
> not "no effect".
> (c) *The seed-1-3 batch effect — NOT closed; it reproduces.* On the new
> data the repaired arm still scores higher on seeds 1–3: mean **0.5424**
> against **0.4933** for seeds 4–10, a gap of **+0.0492** (it was +0.0931
> before). Seeds 8, 9 and 10 all score below 0.5 (0.4839, 0.4618, 0.4644)
> and the mean falls toward zero as seeds are added — but the split itself
> survives. **Pairing by seed removes it from the test**, which is why the
> paired contrast is the one that counts; it is not evidence that the
> split went away.
>
> **Why, mechanistically.** `NEXT_DETECTOR.md` §2.1, now ported to
> `experiments/verify_signal_ceiling.py` with 16 tests, scores every
> per-client scalar the pipeline logs as its own detector within a round.
> The best deployable one reaches **AUC 0.5496** at this dose against
> **0.9396** at z=10, putting the repair at 65% of a **0.0471** headroom
> here and 100% of 0.2107 at z=10 — **it had almost nothing to win.** The
> absolute gain is 0.0306; the paired arm contrast is still −0.0013,
> p = 0.9238. *(The 7-seed figures 0.5692 / 0.0526 / ~33% that this
> paragraph carried until 2027-01-02 are superseded; see §2.1's
> correction.)*
>
> **Wording that is now defensible.** "Operates at chance" claims more than
> the data supports — the repaired CI contains both 0.5 and 0.5395. Use
> **"not distinguishable from chance at this dose"**. An earlier draft
> added "with a measured ceiling of ~0.57 on any single recorded signal",
> which would be stronger because it supplies the reason — but that
> ceiling is not reproducible from this repository, so it cannot go in the
> claim. See `NEXT_DETECTOR.md` §2.1.
>
> **§1's one-sentence claim was reworded on 2027-01-01** to "is not
> distinguishable from chance at this attack dose", carrying the repaired
> 0.5080, CI [0.4766, 0.5395], and the budget-matched contrast. §4's
> bullet was reworded to match. **It does *not* carry the 0.5692 ceiling:
> a later pass removed that, because its source is a session scratchpad
> that was never committed. The recommended wording two paragraphs above,
> "with a measured ceiling of ~0.57", is withdrawn for the same reason —
> see `NEXT_DETECTOR.md` §2.1's warning box. The old wording was not wrong about the number — it
> overstated what an interval containing both 0.5 and 0.5395 can support.
>
> **Superseded above.** The pooled 0.5311 / +0.0142 / 6-of-10 / p 0.4336
> and matched +0.0333 / 7-of-10 / p 0.0293 figures earlier in this box come
> from cells produced *before* the determinism fixes and **must not be
> pooled with the numbers here**. Likewise "adding seeds will not fix it"
> and the pointers to `TODO.md` items 6 and 7: both items are now CLOSED.
>
> **Reproduce this block:**
> `python3 -I experiments/verify_detector_cohort.py --arm-contrast
> results/z1_repair_20261231T090919Z results/z1_published_20261231T090919Z`,
> with `src/tests/test_arm_contrast.py` (13 tests) pinning the definition
> and `src/tests/test_arm_contrast_anchors.py` (11 tests, `slow`) pinning
> these values against the trees on disk.

The corollary is the part worth defending, because it generalises beyond
this implementation: **the ceiling on any verification schedule is the
detector it schedules.** Where the detector cannot sort, concentrating
checks can only lose to spreading them, because concentration creates a
blind spot and buys nothing to pay for it. Note the antecedent: *cannot
sort*. What we measured is that we cannot tell whether ours sorts — its
interval reaches 0.5395 — so in this campaign the corollary is applied to a
detector we have not proved blind. What carries the result here is the
direct measurement: the schedule did not steer (attackers drew **0.1954**
of the budget against a 0.20 base rate,
`verify_targeting_decomposition.py`).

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

- **The detector is not distinguishable from chance — as published.** AUC
  **0.5151** pooled and **0.5220** at full verification, where nothing is
  rationed at all.
  *(Updated 2027-01-01. With the reference-set defect repaired and BOTH
  arms re-run from scratch at 10 seeds under determinism-fixed code, the
  repaired arm gives **0.5080**, 95% CI **[0.4766, 0.5395]**, and the
  confound-free paired contrast is **−0.0013, 5/10, p = 0.9238** against
  an attainable floor of 0.0020 — the test can reach significance and does
  not. Reproduce with
  `python3 -I experiments/verify_detector_cohort.py --arm-contrast results/z1_repair_20261231T090919Z results/z1_published_20261231T090919Z` (both arms' intervals and all four contrast metrics; pinned by `src/tests/test_arm_contrast_anchors.py`).
  The earlier 3-seed figure of 0.5960 was the batch that carried the whole
  effect; at 10 seeds it is gone.)*
  **Wording matters here:** the interval contains 0.5 but also reaches
  0.5395, which would be a usable detector. The data does not establish
  that the detector IS at chance — it fails to distinguish it from
  chance, which is a weaker and defensible claim.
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

**4.3 The lead was BVD being starved of peers — and repairing that
reverses the result.** Stratifying by how many clients were actually
verified in the round (BVD's score is 0 by construction when it has no
peers), the KeTS lead shrinks to nothing:

| min verified cohort | KeTS | BVD as published | difference | seeds | exact p |
|---|---|---|---|---|---|
| ≥ 1 | 0.7849 | 0.6458 | **+0.1391** | 10/10 | 0.0020 |
| ≥ 2 | 0.7846 | 0.6609 | +0.1236 | 10/10 | 0.0020 |
| ≥ 3 | 0.7927 | 0.6907 | +0.1020 | 9/10 | 0.0039 |
| ≥ 5 | 0.8063 | 0.8016 | **+0.0047** | 6/10 | 0.8027 |

KeTS is flat across strata (**+0.0214 within seed, p = 0.3223** against a
floor of 0.0020 — a genuine null) while BVD climbs (**+0.1558, 10/10,
p = 0.0020**). So the gap was BVD's weakness, not KeTS's strength.

**4.4 The repair works, and it overturns §4.3 (run 2026-12-29).** This
section used to end by naming `bvd_reference_all_sampled` as the unrun
experiment that could overturn it. It has now been run: 10 seeds, z = 10,
identical in every other setting. Widening BVD's reference centre from the
verified cohort to every returned client does not merely recover it —
**repaired BVD overtakes the temporal detector**:

| min verified cohort | KeTS | BVD published | BVD repaired | repair gain | seeds | exact p |
|---|---|---|---|---|---|---|
| ≥ 1 | 0.7849 | 0.6458 | **0.9108** | **+0.2650** | 10/10 | 0.0020 |
| ≥ 2 | 0.7846 | 0.6609 | 0.9132 | +0.2522 | 10/10 | 0.0020 |
| ≥ 3 | 0.7927 | 0.6907 | 0.9159 | +0.2252 | 10/10 | 0.0020 |
| ≥ 5 | 0.8063 | 0.8016 | 0.9345 | +0.1329 | 10/10 | 0.0020 |

Inside the repaired arm the ordering **flips**: KeTS − BVD is **−0.1215 /
−0.1177 / −0.1097 / −0.1002**, with **0 of 10** seeds favouring KeTS
(p = 0.0020). Per-seed the repair gain runs **+0.194 to +0.321**, and the
two distributions do not overlap (published max 0.6944 < repaired min
0.8688). KeTS itself barely moves (0.7849 → 0.7893), so the reversal is
entirely BVD's.

**Why this is the reference set and not just two different runs.** The two
arms are separate 500-round feedback loops, so they do not contain the same
client-rounds and a naive comparison could be measuring anything. Two
checks close that off, both computed by `verify_kets_detector.py --dose 10
--refall`:

1. **Exact cohort sizes**, which hold the mix of cohort sizes fixed, give
   **+0.2386, 10/10, p = 0.0020** (range +0.1605 to +0.2758).
2. **A placebo at cohort 10**, where every returned client is verified so
   the two arms use the *same* reference set by construction and the flag
   cannot act. There the gain is **+0.0026**. The gain decays monotonically
   with cohort size — **+0.3816** at cohort 1, +0.2727, +0.2814, +0.2177,
   +0.2018, +0.1425, +0.1307, +0.0838, +0.0305, **+0.0026** at cohort 10 —
   which is the shape a reference-set effect must have and a run-to-run
   difference need not.

**The operationally honest effect size is smaller than the headline.** Only
checks *before* an attacker is first flagged can cause a detection; those
are 161 rows (published) and 113 (repaired), 2–4% of scored attacker rows.
On them the gain is **+0.1244, 10/10, p = 0.0020**, not +0.2650. Quote
+0.1244 for "detection improvement" and +0.2650 only as the pooled AUC
change.

**It also improves the model**, which was not the point of the flag:
whole-run mean accuracy **+0.0225, 10/10, p = 0.0020**; last 100 rounds
**+0.0117, 10/10, p = 0.0020**. (The last-20-round figure, p = 0.0039, does
not survive Bonferroni over the 14 tests in this section; these two do, as
do every repair and ordering p-value above, which adjust to 0.0280.)

**What this does NOT establish.** (a) `bvd_reference_all_sampled` changes
**three** things at once, not one: the centre's width, *and* it switches
leave-one-out on (it is disabled below cohort 3), *and* it rebases the σ²
scale from 1–4 clients to 10. "The reference set was starved" is the most
natural reading, not an isolated one. (b) Every returned client now shapes
the centre, **attackers included**. At 20% Byzantine the 9-member median
absorbs them; above 20% this is **untested**. (c) The repaired arm verifies
*less* (mean cohort 2.5964 → 2.3194) and logs more zero-cohort rows
(120 → 178, 0.92% → 1.51%) — both unexplained.

**Corrections this run forced.** Two arguments in the previous version of
this section were wrong, though their numbers were right. First, it said
KeTS "scores where BVD **structurally cannot**"; the repair shows BVD can
score there perfectly well given a reference set, so the word was wrong
twice over. Second, a draft defended the comparison by saying the repaired
arm faced a *harder* cohort mix; re-weighting the published arm to the
repaired arm's mix moves it 0.6866 → **0.6857**, i.e. −0.0009, so that
argument is worth nothing and is replaced by the placebo above. A third
claim — that KeTS is "unchanged", offered as a control — holds at cohort ≥ 1
(95% CI ±0.036) but **not** at cohort ≥ 5, where the CI is
**[−0.0507, +0.1067]**, wide enough to contain the −0.1002 gap it was meant
to support.

*Caveats that apply to the whole of §4.3–4.4:* the cohort strata, and the
choice of cohort ≥ 1 as the decisive one, were picked **after** seeing the
data — PREREGISTRATION Part B12 registers the gap stratification only. The
strata are **post-treatment**: `num_verified` is set by the scheduler from
trust, which the detector's own outlier verdict updates. Multiplicity is
handled above by Bonferroni over all 14 tests.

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
