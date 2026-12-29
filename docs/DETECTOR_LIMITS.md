# Does trust-adaptive verification beat a fixed rate?

### Measured: the direction turns with detector quality; the one seed-level result that survives is on a non-primary endpoint biased towards backoff; the registered primary endpoint cannot be settled at recall 0.3; and the attack it was all measured against DOES cost accuracy over 500 rounds (ALIE −**0.0116** whole run, exact p = **0.0020** at a floor of 0.0020, 10 of 10 seeds) — the earlier “no measurable damage” was a 40-round finding and is superseded.

> ## Three claims on this page are retracted
>
> See `docs/PREREGISTRATION.md` Part A. In short: §2's "only seed-level
> significant result" was never significant (exact p = **0.125**, not
> 0.047); the crossing table omitted recall 0.5, the one arm that does
> **not** cross and the one carrying p = 0.008; and every "not significant"
> at 3 seeds is uninformative by construction, because the smallest
> attainable two-sided permutation p at n = 3 is **0.250**.
>
> **§5 is superseded in the thesis's favour.** A 500-round no-attack control
> now exists at **10 seeds**, differing from the attacked arm in exactly one
> setting. ALIE's damage there is **−0.0171** as the mean of the last 20
> rounds (95% CI [−0.0207, −0.0135]) and **−0.0174** at the final round
> (95% CI [−0.0200, −0.0148]), **10 of 10 seeds negative**, exact
> **p = 0.0020** against a floor of 0.0020 — about 1.7 accuracy points, and
> **established**, against "no measurable damage" at 40 rounds. Over the
> whole run 1-500 the figure is **−0.0116**, also at p = 0.0020.
> `PREREGISTRATION.md` **Part C-RESULT addendum** — note Part C itself
> opens with the 3-seed table as originally recorded, which is deliberate;
> the addendum below it carries these figures.
>
> *(Corrected 2026-12-27: this block previously gave the final-round CI as
> [−0.0268, −0.0074] with "all 3 seeds negative" and said "the exact test
> still returns 0.250, the n = 3 floor, so the direction is consistent but
> not established". The control reached 10 seeds on 2026-12-24; the CI,
> the seed count and the verdict above are the current ones.)*
>
> **Updated 2026-12-21:** §§2, 3, 5, 6 and the §9 ledger are now at n = 10.
> §10's summary has been updated too. Where a figure differs from a script,
> the script is right — run the commands in §8.

**Rewritten 2026-12-20**, then corrected again the same day after the
recall-0.3 arm landed and an independent re-derivation of it. The original
claim — an information-theoretic impossibility result — **does not hold**,
and §9 records all twenty-three corrections. This version contains only claims a
committed script reproduces.

Companion pages: `docs/THREAT_MODEL.md` (the setting), `docs/ANALYSIS.md`
(the maths), `docs/ONE_PAGER.md` (the scheduling result in full).

**Terms, five words each.** *Appearance*: a round where a client is sampled.
*Check*: a round where the server verified that client. *Recall (d)*: chance
of flagging a faulty client, given a check. *FPR (f)*: chance of flagging an
honest client. *Hazard ratio*: relative rate of getting caught. *Censored*:
an attacker never caught at all.

---

## 1. The one-paragraph answer

We built a scheduler that checks trusted clients less often (`backoff`) and
asked whether it catches attackers faster than checking everyone at a fixed
rate, for the same budget. **The direction turns as the detector improves**
— against our real detector backoff is behind, at synthetic recall 0.3 and
0.5 it is ahead.

At the seed level, the only independent unit, the picture is split and the
split is the finding:

- On the **registered primary endpoint** (never-caught fraction), backoff is
  **worse** against the real detector — 21 vs 10 of 100 never caught, exact
  p = 0.0156. That is the campaign's one clean registered result, and it
  goes against the method.
- At **recall 0.3 the primary endpoint cannot be settled at all**: 98 of 100
  and 100 of 100 attackers are caught, so 8 of 10 seeds are exactly tied and
  the smallest p the test could return is **0.5000**. The observed p *is*
  0.5000. This is uninformative by construction, **not** evidence of no
  effect.
- On a **non-primary** endpoint (caught within 4 appearances) recall 0.3 is
  significant, p = 0.0059 — but that endpoint rewards front-loading, which
  is what backoff does, so it is biased towards backoff and decides nothing.
- On the **secondary** endpoint (RMTTD, §2a) the sign **reverses** between
  detector qualities, and at recall 0.3 it is driven by speed, not coverage.

And **the attack it was all measured against DOES damage the model over 500
rounds** — ALIE costs −**0.0116** over the whole run, exact p = **0.0020**
at a floor of 0.0020, with 10 of 10 seeds agreeing (§5).
*(Superseded 2026-12-27: this sentence said the attack "does no measurable
damage to the model", which was a 40-round finding. The security premise it
called missing is now supplied.)*
So the honest state of the work is: a consistent direction, one
registered result that goes the wrong way, a second quality on which the
registered endpoint is untestable, and a security premise that now holds
all of it.

---

## 2. What was measured, in one table

All rows from `python3 experiments/analyse_long500.py`, cost-matched,
paired on seeds, log-rank censoring-aware.

| detector | cost (backoff vs fixed) | matched | never caught | log-rank z | p | direction |
|---|---|---|---|---|---|---|
| **real BVD (~0.15)** | 0.2135 vs 0.2194 | 2.8% | **21 vs 10 of 100** | **−1.721** | **0.085** | backoff behind |
| **synthetic 0.3** (n = 10) | 0.1984 vs 0.2087 | 5.2% | 2 vs 0 of 100 | **+3.453** | **0.001** | **backoff ahead** |
| **synthetic 0.5** | 0.2317 vs 0.2392 | 3.2% | 0 vs 0 of 30 | **+2.632** | **0.008** | **backoff ahead** |
| synthetic 0.9 | 0.3155 vs 0.3205 | 1.6% | 0 vs 0 of 30 | −0.745 | 0.456 | saturated |

**Read the sign, not the p-value.** In `logrank(survival(backoff),
survival(uniform))` the statistic is `z = (O − E)/√V` over the backoff arm,
so **positive z means backoff detected faster**.

**The sign turns between real BVD and recall 0.3, and that is the only part
of this column that is interpretable.** The magnitudes are **not** comparable
across rows: `z` grows with the number of attackers, and these rows do not
have the same number — real BVD and recall 0.3 are at n = 10 seeds (100
attackers), recall 0.5 and 0.9 are still at n = 3 (30). Recall 0.3's
**+3.453** therefore does **not** mean it beats recall 0.5's **+2.632**; it
mostly means it has 3.3× the attackers.

> **Correction (2026-12-22).** An earlier version of this section read the
> sequence **−1.721 → +0.861 → +2.632** as the statistic "moving
> monotonically with detector quality". That was wrong twice over: the
> +0.861 was the 3-seed value (it is +3.453 at 10 seeds), and a `z` is not
> a comparable effect size across arms of different n. The monotone claim
> is **withdrawn**. What survives is the **sign change** alone.
>
> *(Corrected 2026-12-27: this sentence also offered "the targeting trend in
> §5, which is a rate and is comparable". Two errors — the targeting trend
> is in **§3**, not §5, and §3 **withdraws** it as mostly an artefact of
> post-flag re-verification. It is not available as support.)*

Recall 0.9 falls back only because the problem saturates — every attacker
is caught in about one appearance in both arms, leaving nothing to
differentiate.

**These log-rank p-values are attacker-level and therefore
pseudo-replicated** (100 "attackers" are 10 clients × 10 seeds, one
randomisation per seed). They are descriptive only. The seed-level tests
below are the ones that count.

**At the seed level — the only unit actually randomised.** Endpoint:
attackers caught within 4 appearances (`s_max_appearances`). The test is
`PREREGISTRATION` B4's **exact paired sign-flip**; the t-test is shown
only as the assumption-bearing version.

| detector | per-seed differences | t | **exact p** | |
|---|---|---|---|---|
| real BVD (n = 10) | [0, 1, −1, 1, 0, 1, 2, −2, 0, 0] | 0.56 | **0.7812** | not significant |
| **synthetic 0.3 (n = 10)** | [2, 2, 7, −1, 1, 3, 4, 2, 2, 2] | 3.67 | **0.0059** | **significant** |
| synthetic 0.5 (n = 3) | [2, 0, 5] | 1.61 | 0.5000 | not significant |
| synthetic 0.9 (n = 3) | [−1, 0, 0] | −1.00 | 1.0000 | not significant |

> **Correction (2026-12-22).** This section previously asserted that
> **nothing** in the campaign is significant at the seed level. The
> recall-0.3 seeds 4–10 falsify that: the arm is significant here on the
> exact test, p = 0.0059. The sentence was a hardcoded line in
> `verify_targeting_decomposition.py` that the script's own output had
> already contradicted; it is now computed rather than asserted.

**This is significant, and it is still not a registered positive result.**
`PREREGISTRATION` B2 chose never-caught as the primary endpoint *precisely
because* "caught within k appearances" rewards a schedule for front-loading
its own checks — and front-loading is exactly what backoff does (§3 of the
script: backoff checks every client more often at appearances 2–4, honest
ones included). So this endpoint is biased **towards** backoff by
construction. It is reported because it is real, not because it decides
anything.

The recall-0.5 row's p = 0.008 quoted elsewhere is an attacker-level figure
and is anti-conservative — it must not be quoted without this caveat.

---

## 2a. The secondary endpoint, and why the sign reverses

`PREREGISTRATION` B3's secondary endpoint is **restricted mean time to
detection at τ = 100 appearances** — average appearances until an attacker
is caught, with never-caught attackers entering at 100. **Positive means
backoff took longer, i.e. backoff is worse.** B3 requires it to be reported
with its two components, because one of them is just the primary endpoint in
different units:

- **cure** = 100 × (difference in never-caught rate). This is B2 restated.
- **timing** = the remainder. This is the only part about *speed*.

| detector | total | = cure | + timing | exact p |
|---|---|---|---|---|
| real BVD (n = 10) | **+9.10** | +11.00 | −1.90 | 0.0312 |
| synthetic 0.3 (n = 10) | **−6.27** | +2.00 | **−8.27** | 0.0469 |
| synthetic 0.5 (n = 3) | −2.60 | 0.00 | −2.60 | 0.2500 (= floor) |
| synthetic 0.9 (n = 3) | +0.23 | 0.00 | +0.23 | 0.7500 |

**The mechanism, in one sentence: backoff trades tail coverage for speed.**
Against the real detector the tail dominates — the +9.10 is almost entirely
cure (+11.00), meaning backoff loses because more attackers are never caught
at all, and it is *slightly* faster on the ones it does catch. At recall 0.3
the tail nearly vanishes (2 vs 0 never caught), so what is left is speed, and
backoff wins it decisively: timing **−8.27** appearances.

**What this does and does not establish.** *Measured:* the sign of the total
reverses between the two qualities, and the reversal is carried by the
timing component. *Not established:* that the trade is worth taking. Whether
you prefer "catches faster" or "catches more" is a property of the detector
and the deployment, not of the schedule — and at recall 0.3 the two
qualities disagree about which endpoint is even measurable. *Not ruled out:*
that the recall-0.3 timing win is partly the same front-loading artefact
that inflates the "caught within 4" endpoint.

Neither p-value here is Holm-adjusted; per `PREREGISTRATION` B5a no adjusted
p is claimable while the family is under-specified, and at m = 4 the 0.0469
would not clear α.

**Reproduce:** `python3 experiments/verify_targeting_decomposition.py`,
section 6. Before 2026-12-22 this endpoint had **no committed
implementation** and its figures came from an ad-hoc calculation; the
numbers above are the first that a script in the repo reproduces, and 20
anchors in that script now hold them.

---

---

## 2b. Does the exposure difference cost anything? No — measurably not

§2a shows backoff leaves attackers unflagged for longer against the real
detector. The obvious next question is what that costs, and it is the
quantity the whole method trades against. `verify_damage_before_detection.py`
measures it from runs already on disk.

**Exposure** is attacker-appearances spent attacking while not yet flagged —
the `exposure_appearances` field that `verify_claims.hazard()` already
divides by, so block 1 reproduces its flag rate exactly (0.023519 both ways).

| arm | backoff exposure | fixed-rate exposure | paired diff | exact p |
|---|---|---|---|---|
| real BVD | 3,359 | 2,433 | **+92.6 /seed** | 0.0312 |
| recall 0.3 | 840 | 1,466 | **−62.6 /seed** | 0.0469 |
| recall 0.5 (n = 3) | 84 | 162 | −26.0 /seed | 0.2500 (= floor) |
| recall 0.9 (n = 3) | 61 | 54 | +2.3 /seed | 0.7500 |

As attacker-**rounds** of unflagged presence, real BVD is **+444.4** per seed
(p = 0.0391) and recall 0.3 is **−309.0** (p = 0.0508). So the schedule moves
exposure by a large, significant amount, in the direction §2a predicts.

**And accuracy does not follow.** Paired backoff-minus-uniform accuracy, over
the window in which that exposure actually accrued:

| arm | exposure window | whole run | last 20 rounds |
|---|---|---|---|
| real BVD | +0.0001 (p = 0.84) | −0.0000 (p = 0.96) | −0.0017 (p = 0.11) |
| recall 0.3 | +0.0014 (p = 0.027) | +0.0009 (p = 0.16) | −0.0001 (p = 0.92) |

**The headline of this section:** +444 attacker-rounds of extra exposure
produced an accuracy change of +0.0001 in the *wrong direction* for a damage
story, and nothing anywhere near significance. The recall-0.3 figure that
does clear 0.05 holds in **one window of three** and is labelled not robust
in the script for that reason.

**Why, in one line of arithmetic.** The no-attack control says ALIE costs
**−0.0116** accuracy over the whole run (10 seeds, exact p = 0.0020;
−0.0174 at the final round alone, −0.0171 as the 20-round mean). Backoff's
extra 444 attacker-rounds
are about 27% of its ~1,617 total, so even a perfectly linear damage model
predicts ≈0.003 — under the seed-to-seed spread. **There is no room in this
attack for the schedule to matter.**

**What that settles.** It is not that backoff is harmless. It is that *this
experiment cannot tell*, and no number of extra seeds on ALIE will change
that, because the ceiling is the attack's own weakness. A defence claim needs
an attack with a cost. That was the dependency — and it has now been run.

---

## 2c. The sign_flip arm at n = 10: the campaign's first genuine negative result

**Completed 2026-12-24, 10 seeds per arm**, real BVD, cost-matched to
**5.1%** (0.2920 vs 0.3068). Note the cost itself: sign_flip runs at
**0.2920** against ALIE's 0.2135 — a **37% higher** verification cost for
the same scheduler, which is why the matched rate had to be re-measured
rather than reused.

**Why this one is different from everything above it.** Every other null in
this campaign sat at its own attainable floor, so it could not have
returned a significant answer whatever the effect. Here the primary
endpoint's floor is **0.0020** and the observed p is **0.6289** — the test
*could* have found an effect and did not. By `PREREGISTRATION.md` B9's own
definition, **that is a real negative result**, and it is the first one the
campaign has produced on this question.

**The registered primary endpoint (B10.2), paired accuracy, whole run:**

| | value |
|---|---|
| backoff − fixed rate | **+0.0008** |
| exact sign-flip p | **0.6289** (floor 0.0020) |
| practical threshold (B10.5) | 0.0071 — the observed effect is **9× smaller** |

**Every secondary endpoint agrees, and all are now real nulls** (floor
0.0020 unless stated):

| endpoint | value | exact p |
|---|---|---|
| exposure difference | +4.0 appearances | 0.8477 |
| unflagged load | +18.4 attacker-rounds | 0.8652 |
| RMTTD total | +0.89 (= cure +2.00 + timing −1.11) | 0.7051 |
| log-rank | z = −0.737 | 0.461 |
| never caught | 6 vs 4 of 100 | 0.7500 (floor **0.0625**, still > α) |

**All five registered predictions held** (B10.6), including the awkward one:
never-caught remains uninformative by construction even at 10 seeds — 5 of
10 seeds tie, so its floor is 0.0625, *just* above α. That endpoint has now
failed to be testable at three different detector qualities and one
different attack.

> **The 3-seed result was noise, exactly as its floor warned.** At n = 3 this
> arm showed never-caught **0 vs 1** (backoff better) and a log-rank of
> z = −0.012. At n = 10 it is **6 vs 4** (backoff slightly worse) and
> z = −0.737. The direction flipped. Nothing was concluded from the 3-seed
> values precisely because every one of them sat at the 0.250 floor — and
> that restraint turned out to be correct.

**What it establishes, stated carefully.** Against an adversary that costs
**−0.0665** accuracy — 5.7× ALIE, established at exact p = 0.0020 — with ten
seeds and a floor of 0.002, the
choice between trust-adaptive backoff and a cost-matched fixed rate changes
**nothing measurable**: not accuracy, not exposure, not detection time, not
coverage. The standing objection to §2b — *"exposure and damage look
decoupled only because ALIE is too weak"* — is now answered on its own
terms.

**What it does not establish.** One attack, one detector, non-adaptive,
attacking from round 0 (B10.7). A null here is evidence about *this*
adversary, not a general law that schedules never matter. *(Superseded 2026-12-27: this paragraph said the absolute damage figure was
"still a **3-seed** number" and that extending the control was "the cheapest
remaining strengthening: 7 cells, ~7.8 h". **The control reached 10 seeds on
2026-12-24**, so both statements are stale. The table below is the n = 10
result.)*

**First, the premise finally holds.** Against the same no-attack control
(differing in exactly one setting), measured over the whole run:

| attack | accuracy cost vs control | per-seed |
|---|---|---|
| ALIE | **−0.0116** | exact p = **0.0020**, 10 of 10 seeds |
| **sign_flip** (backoff) | **−0.0665** | exact p = **0.0020**, 10 of 10 seeds |
| **sign_flip** (fixed rate) | **−0.0673** | exact p = **0.0020**, 10 of 10 seeds |

**sign_flip costs 5.7× what ALIE costs**, with all ten seeds agreeing. The
campaign finally has an adversary whose detection could buy something. (The
previously quoted −0.0656 was from 40-round cells; −0.0665 is the 500-round
figure against the real control.)

*(Superseded 2026-12-27: this paragraph said sign_flip's damage was "still a
3-seed figure" and would stay one "until the no-attack control is extended".
The control reached 10 seeds on 2026-12-24. **Measured at n = 10**:
sign_flip backoff −**0.0665** and fixed rate −**0.0673** against the
control over the whole run, each at exact p = **0.0020** against a floor of
0.0020, with 10 of 10 seeds agreeing — the table above.)*

**The schedule result is above, at n = 10.** The 3-seed schedule figures
that stood here until 2026-12-24 — never-caught 0 vs 1, log-rank
z = −0.012, accuracy difference −0.0028, and an RMTTD split of
−2.77 = cure −3.33 + timing +0.57 — are **superseded**. Every one of them
sat at the 0.250 floor, and the never-caught direction flipped when the
seeds arrived. They are recorded here only as the worked example of why
a number at its floor must not be read as a result.

**Two cautions on reading the table.** The "exposure window" is per-arm (the
round by which 90% of that arm's load accrued) and is **not comparable across
arms**: an arm that never catches some attackers carries load to the horizon,
so real BVD's window is rounds 1–426 (85% of the run, because 21 of 100 are
never caught) while recall 0.5's is 1–50. Compare each arm with itself across
windows. And the arms are cost-matched to 2.8%, which bounds but does not
remove the possibility that any accuracy difference reflects verification
cost rather than attacker exposure.

---

**The crucial caveat, and it is not small.** The synthetic detector flags
clients by a coin weighted on **ground truth**
(`tavs_esp_strategy.py:2030`, `synthetic_detect`). The code's own comment says these runs
measure *the scheduler under a chosen detector strength and are NOT a
defence result*. The significant row is a controlled experiment, not a
deployable system.

---

## 3. Why detector quality is the hinge

Targeting requires that a flag carry information. We measured how much
(`python3 experiments/verify_information_bound.py`):

| cells | d | f | log-likelihood ratio of one flag | KL per check |
|---|---|---|---|---|
| clean (noise 0.0) | **0.1548** | **0.1422** | **+0.0853 nats** | **0.000642** |
| **40% label noise** | **0.0437** | **0.0211** | **+0.7279 nats** | **0.009469** |

Denominators: **2,086** attacker checks and **8,588** honest checks on the
clean cells (n = 10); 1,809 and 9,578 on the noisy ones (n = 3). Both rows are printed by
`verify_information_bound.py` (blocks 1 and 5) and anchored there.

**The flag is more informative where the thesis actually lives.** The old
version of this page quoted the clean row alone, which understated the
statistic on the configuration it was describing by a factor of **14.74**.

In plain words: **on the clean cells a flag moves your belief that a client
is an attacker from 20.0% to 21.4%.** That is a weak statistic, and it is
why the scheduler has little to steer by.

**Withdrawn: the attacker-budget-share trend.** This page previously offered
the monotone rise in attacker share of the verification budget (**0.1954** →
0.3445 → 0.4571 → 0.5878 across the four detectors) as the mechanism's
dose-response. It is mostly an artefact.
`verify_targeting_decomposition.py` splits each figure at the moment the
attacker is first flagged:

| detector | at-risk share | post-flag share | total |
|---|---|---|---|
| real BVD | **0.0564** | 0.1390 | **0.1954** |
| synthetic 0.3 (n = 10) | **0.0291** | 0.3154 | 0.3445 |
| synthetic 0.5 | **0.0147** | 0.4425 | 0.4571 |
| synthetic 0.9 | **0.0082** | 0.5795 | 0.5878 |

The **at-risk** share — the only budget that can cause a detection — *falls*
as the detector improves. The rise is backoff re-verifying attackers it has
**already caught**, whose trust has collapsed: **91.5%** of the recall-0.3
figure is post-flag. A better detector catches sooner, leaving less at-risk
time and more post-flag time, so the trend is a downstream consequence of
the thing being measured. It cannot speak to detection.

**What this does *not* establish.** The previous version of this page turned
the KL into a Pinsker bound and claimed no schedule could ever target. That
inference was wrong twice over, and §9 gives the arithmetic. The honest
statement is descriptive: *at this operating point the flag is a weak
statistic, and the measured targeting is at the base rate.* It is not a
statement about all possible policies. `verify_information_bound.py`
block 6 now prints what the bound actually permits, so the mistake
cannot be made again from this data.

---

## 4. Why the detector is weak here: signal-to-noise, not mis-measurement

`python3 -I experiments/verify_auc.py` — same detector, same honest pool
(n = 4,885), only the perturbation amplitude changes:

| ALIE dose | n | AUC |
|---|---|---|
| z = 1 | 482 | **0.5555** (near chance) |
| z = 5 | 422 | **0.8486** (clearly separable) |
| z = 10 | 449 | **0.9881** (almost perfect) |

**A detector that measured the wrong quantity could not reach 0.988 by
scaling the same perturbation.** At z = 1 the perturbation is ~17.5% of the
update norm, which sits under the honest heterogeneity floor from Dirichlet
α = 1 partitioning plus 40% label noise. BVD is not blind to ALIE's
structure; it is blind to *small* ALIE.

For the record, what BVD actually computes
(`algo3_bvd_aggregation.py:60-103`): per block, the **squared L2 distance to
a leave-one-out median of the other verified clients**, on **ESP-projected**
blocks, divided by an EMA of the cohort median distance, then **max over
blocks**. Not a per-coordinate statistic. And ALIE's σ̂ here is the
attacker's **own within-client** mini-batch spread
(`projection_independent.py:257-290`), so the attack cannot shape BVD's
denominator.

---

## 5. Does the attack hurt? At 500 rounds, yes — corrected

Every result above measures whether the defence can **see** the attack. This
section measured whether the attack **hurts**, and its answer changed when
the 500-round control landed.

**The earlier answer — "it does not, measurably" — was from 40-round cells
and is superseded.** The control reached **10 seeds on 2026-12-24**, so the
500-round figures are no longer 3-seed numbers. Against a control differing
in **exactly one** setting (`byzantine_fraction` 0.0 vs 0.2; 14 other
settings checked identical, all 500 rounds complete):

| window | n | ALIE damage | 95% CI | exact p | floor | source |
|---|---|---|---|---|---|---|
| whole run 1-500 | 10 | **−0.0116** | — | **0.0020** | 0.0020 | `verify_damage_before_detection.py` |
| mean of last 20 rounds | 10 | **−0.0171** | [−0.0207, −0.0135] | **0.0020** | 0.0020 | `verify_attack_damage.py` |
| final round | 10 | **−0.0174** | [−0.0200, −0.0148] | **0.0020** | 0.0020 | `verify_attack_damage.py` |

**10 of 10 seeds agree in direction in every row**, and each p sits exactly
at its floor — the most extreme outcome the test can return, so the test
could have failed to detect this and did not. **This is an established
effect of about 1.2 to 1.7 accuracy points, depending on the window.**
*(An earlier version of this paragraph quoted −0.0171 as a 3-seed figure
at the 0.250 floor with "the magnitude is not established". That was true
when written and is now wrong.)*

**Always say which window.** The three rows above differ by a factor of 1.5
and all three are correct; a figure quoted without its window is not
checkable.

The 40-round figures below are kept for the contrast, and are a **different
configuration**, not a different estimate of the same thing.

`python3 -I experiments/verify_attack_damage.py` — final clean accuracy,
seed-paired against the no-attack control, 10 matched seeds:

| arm | Δ accuracy | 95% CI | seeds worse |
|---|---|---|---|
| **ALIE** | **−0.0126** | **[−0.0301, +0.0048]** (includes zero) | 7/10 |
| sign_flip | −0.0656 | [−0.0920, −0.0392] (excludes zero) | 10/10 |

**A crude sign-flip does 5.2× the damage of the sophisticated attack the
whole thesis is built around** — that ratio is **0.0656 / 0.0126 on these
40-round cells**. On the 500-round cells the same ratio is **5.7×**
(0.0665 / 0.0116), which is the figure §2c and `FINAL_POSITION.md` quote.
Both are right; they have different bases, so neither should be quoted
without saying which.

On these **40-round** cells ALIE's damage is not distinguishable from zero
(CI includes zero, 7 of 10 seeds). **That does not carry over to 500
rounds**, where it is established at p = 0.0020 — see the table above.

*"The detector cannot see it"* is not a security claim until *"it"* is shown
to cost something.

**Coverage, and it limits the claim sharply.** The directories are named
`R100`; the config says `num_rounds: 40`, in all three arms. These are
**40-round runs — 8% of the 500-round horizon** — so they cannot settle
whether damage accumulates over 500 rounds. They also differ from the
long500 cells on five further settings (label noise 0.4 vs 0.0, theta_low
0.3 vs 0.0, rescale 0.6,1.5 vs 0.5,20.0, detector bvd vs synthetic);
`verification_policy: backoff` is the only match. A matched 500-round
control now **exists** (**10 cells, seeds 1–10**; see §5 above) — an earlier
version of this paragraph said none existed, which is the claim §5 corrects
and which survived here for two revisions. No attacked cell carries a
`full_verify` arm, so that control is the only no-attack reference.

Two more measured facts that belong next to it:

- **79.1% of all flags land on honest clients** in the clean cells (1,221
  honest vs 323 attacker, n = 10), and 71.9% in the noisy cells (202 vs 79). The
  defence down-weights roughly three honest clients per attacker.
- **The noisy-honest cohort is flagged least**, not most — attacker 0.0437,
  clean-honest 0.0337, **noisy-honest 0.0125**. This **falsified** the
  prediction that flag-driven resets would re-target the noisy group.
  Measured fact; the cause is not established.

---

## 6. Honest negative and limiting findings

Collected here rather than scattered, because each one constrains what the
thesis may claim.

1. **The headline comparison is at n = 10 and still does not clear the
   registered bar.** The log-rank is p = 0.085 (descriptive only — the
   curves cross, see §2). The registered primary endpoint (never-caught)
   gives exact p = **0.0156** unadjusted. The registered correction is
   **under-specified**: the adjusted p runs from 0.0156 (m = 1) to 0.1250
   (m = 8) depending on how B5's family is read, and the registered text
   does not settle it. So the conclusion rests on the
   **two-adjacent-qualities clause**, which is unmet at any m.
   See `docs/PREREGISTRATION.md` B5a.
2. **The real-BVD operating point was measured on cells with zero noisy
   clients**, while the configuration the thesis describes has 40%. Both
   rows are now in §3; they differ by **14.74×** in KL.
3. **δ on `max_z` is post-selection, and it fell at n = 10.** The score is
   recorded almost only where the client was already verified. δ moved
   **0.0811 → 0.0464** with three more seeds, so the fixed-sample
   requirement rose **1,192 → 3,650 checks** and the shortfall against
   available scored appearances went **55× → 168×**. Three extra seeds made
   the weak-detector finding stronger, not weaker.
4. **The accuracy difference between arms is below the noise floor** —
   −0.0017 against a 0.0034 repeat-run floor.
5. **Cells span two machines and library versions** (**49** cells on one, 25
   pre-provenance). Any comparison across them carries that as a confound.
6. **The cheap detector has nothing to ration and the expensive one was
   never run.** Scheduling only has economic force under client-paid
   proof-of-training (~450 s per proof). Every measurement here is
   server-side statistical detection, where verification is nearly free.
7. **Every attacker-level comparison is pseudo-replicated.** Attacker-level
   p-values treat each client-seed pair as an independent unit when it is
   not — there is one randomisation per seed. That is **10 clients × 10
   seeds = 100 units** on the arms at n = 10 (real BVD, recall 0.3,
   sign_flip) and **10 × 3 = 30** on recall 0.5 and 0.9, which are still at
   3 seeds. Either way those p-values are anti-conservative and are
   **descriptive only**.
   *(Superseded 2026-12-27: this item previously said "10 clients × 3 seeds"
   and "at the seed level nothing in the campaign is significant". Both are
   wrong now. The arms that matter went to 10 seeds, and at the **seed**
   level the campaign has several significant results — never-caught
   **p = 0.0156**, caught-within-4 at recall 0.3 **p = 0.0059**, and every
   attack-damage row at **p = 0.0020**. The seed-level test is the
   registered one and it is where the campaign's conclusions come from.)*
8. **The attacker-budget-share metric is ~90% post-detection** and cannot be
   used as evidence about detection (§3). The at-risk component moves
   opposite to the headline.
9. *(Superseded 2026-12-27: this item said "the damage measurement is 40
   rounds, not 500, on a configuration that differs from the campaign on six
   settings". A 500-round no-attack control differing in **exactly one**
   setting now exists at 10 seeds, and §5 reports it. The 40-round cells are
   retained only as a contrast.)*

---

## 6a. A second detector, and what it showed (added 2026-12-28)

This document had no entry for KeTS, although the sharpest result about
detector limits in the project came from it. Summary; full detail in
`FINAL_POSITION.md` §4.1–4.3, figure 7, and `verify_kets_detector.py`.

**The question.** §3 argues the hinge is detector quality, resting on one
detector. So a second, *orthogonal* one was logged on the same cells:
KeTS's temporal self-consistency — a client against **its own previous
update**, needing no peers at all.

**At the campaign dose (z = 1): a genuine null.** KeTS d leads BVD by
**+0.0342**, 8 of 10 seeds, **p = 0.0703** against a floor of 0.0020. The
test could have found a difference and did not. A second detector does not
lift the ceiling here.

**At z = 10: both work, and KeTS leads** — **+0.1390**, 10 of 10 seeds,
**p = 0.0020** at a floor of 0.0020.

**But the lead is BVD's weakness, not KeTS's strength**, which is the part
that belongs in a document about detector *limits*:

| min verified cohort | KeTS | BVD | difference | exact p |
|---|---|---|---|---|
| ≥ 1 | 0.7849 | 0.6458 | **+0.1391** | 0.0020 |
| ≥ 5 | 0.8063 | 0.8016 | **+0.0047** | 0.8027 |

Tested within seed rather than eyeballed: KeTS changes **+0.0214** across
strata (6/10, p = 0.3223 — a genuine null against a floor of 0.0020) while
BVD changes **+0.1558** (10/10, p = 0.0020). The whole gradient is BVD's.

**So the limit this adds to §4 — and the one it removes (2026-12-29).**
§4 says the detector is weak here because of signal-to-noise. KeTS looked
like a second, independent weakness: BVD scores a client against its
verified peers, and when verification is rationed there are often none.
Its score is 0 by construction at cohort 1 — **7.7%** of BVD-scored
client-rounds in that arm (1,004 of 13,102) — and poor at cohorts 2-4,
which with cohort 1 are **73.5%**.

**But that limit turned out to be an implementation choice, not a property
of spatial detection.** `bvd_reference_all_sampled` widens the reference
centre from the verified cohort to every returned client. Run at 10 seeds:

| min verified cohort | BVD as published | BVD repaired | gain | seeds | exact p |
|---|---|---|---|---|---|
| ≥ 1 | 0.6458 | **0.9108** | **+0.2650** | 10/10 | 0.0020 |
| ≥ 5 | 0.8016 | 0.9345 | +0.1329 | 10/10 | 0.0020 |

Repaired BVD also overtakes KeTS at every stratum (0 of 10 seeds favour
KeTS, p = 0.0020). That it is the reference set, and not a run-to-run
difference, is shown by a **placebo at cohort 10** — where both arms use
the same reference set by construction — of **+0.0026**, with the gain
decaying monotonically from **+0.3816** at cohort 1. Full detail,
including the smaller operational effect size (**+0.1244** on the
pre-flag checks that can actually cause a detection) and what the repair
does *not* establish, is in `FINAL_POSITION.md` §4.4.

**So the honest limit for this document is narrower than it was:** BVD as
*configured here* was starved of peers. Spatial detection under rationing
is not thereby shown to be weak — the opposite, once the centre is
estimated from everything the server already holds.

**Corrected:** this section previously said BVD "degrades as its reference
set is starved", and an earlier version said it "structurally cannot"
score at small cohorts. The first is right about the published
configuration and wrong as a statement about the method; the second was
wrong twice over.

---

## 7. What would actually settle this

In order. Each is cheap relative to what it decides.

1. **A no-attack baseline for the 500-round campaign.** **DONE.** **10
   cells, 500 rounds, seeds 1–10** (counted directly: 10 of 10 cells under
   `results/long500/r500/*pol-backoff*tlow000/skip00/` have
   `byzantine_fraction == 0`), differing from
   the real-BVD arm in exactly one setting. ALIE's damage there is
   **−0.0174** at the final round (95% CI [−0.0200, −0.0148]) and
   **−0.0171** as the 20-round mean (95% CI [−0.0207, −0.0135]), **10 of
   10 seeds**, exact p = **0.0020** against a floor of 0.0020 — so the
   magnitude **is** established. **This item is DONE.**
   *(Superseded 2026-12-27: it previously read "3 of 3 seeds ... the exact
   test returns 0.250, the floor at n = 3, so the direction is consistent
   and the magnitude is not established". The control reached 10 seeds on
   2026-12-24.)*
2. **At least one attack arm that demonstrably hurts** (sign_flip already
   does: −0.0656, CI excludes zero). Re-run the backoff-vs-fixed comparison
   against it. If scheduling matters, it matters against an attack with a
   cost.
3. ~~**Damage before detection**~~ — **DONE 2026-12-22**,
   `verify_damage_before_detection.py` (16 anchors, 18 unit tests, zero new
   compute — it is analysis of runs already on disk). **Exposure and damage
   are decoupled at this attack strength**: against the real detector backoff
   leaves **+444.4 attacker-rounds** more unflagged exposure (exact
   p = 0.0391) and ends up **+0.0001** accuracy *better* over that window
   (p = 0.8379) — the wrong sign for a damage story and indistinguishable
   from zero. The reason is arithmetic: the entire attack costs **−0.0116**
   accuracy over the whole run, so a 27% slice of the exposure predicts
   ~0.003 even under a perfectly linear damage model, which is below the
   seed-to-seed noise. **"Backoff leaves attackers at large longer" is true
   and measured; that it costs accuracy is not shown, and cannot be shown
   with this attack.** See §2b.
   *Per-attacker* attribution remains impossible here — accuracy is global
   and all ten attackers start within a few rounds — and needs staggered
   start times (item 3 of `TODO.md`).
4. **Recompute the headline on the 40%-noise cells** so §2 and §5 describe
   one system.
5. **Seeds 4–10 on the recall pairs**, sized at the **seed** level, not the
   attacker level. **Done for recall 0.3** (n = 10, landed 2026-12-22); the
   recall-0.5 and 0.9 pairs are still at n = 3 and their exact tests cannot
   return below 0.250 whatever the effect. Recall 0.5 needs ~12 seeds.

**Deliberately not next: the spectral/correlation detector.** It was the
previous version's recommendation. It is withdrawn — see §9, item 3.

---

## 8. Reproducing every number here

All commands from the repository root. Each script prints its own
denominators and exits non-zero if an anchor stops reproducing.

| § | Numbers | Command |
|---|---|---|
| 2 | cost, censoring, log-rank z and p | `python3 experiments/analyse_long500.py` |
| 2, 3 | 26 headline anchors | `python3 experiments/verify_claims.py` |
| 2, 3 | at-risk/post-flag split, seed-level tests | `python3 experiments/verify_targeting_decomposition.py` |
| 3, 5, 6 | d, f, LLR, KL, flag rates, coverage | `python3 experiments/verify_information_bound.py` |
| 4 | the dose-response curve | `python3 -I experiments/verify_auc.py` |
| 5 | accuracy damage with CIs | `python3 -I experiments/verify_attack_damage.py` |

**Measured vs inferred.** Measured, and printed by the script named on its
row: every number in §§2–5 and §6 **except the four listed next**.

**Quoted here but printed by no script** — each is traceable but none is
reproduced by a command above, which by §9's own rule means it is not yet a
result:

| number | § | where it comes from |
|---|---|---|
| ~17.5% of the update norm | 4 | median `alie_perturbation_ratio` 0.1748, from `verify_dc.py` on a *different* result set (the 40-round ALIE runs) |
| 0.0034 repeat-run noise floor | 6.4 | an earlier control re-run (0.7866 vs 0.7898); the −0.0017 it is compared against *is* printed |
| ~450 s per proof | 6.6 | `docs/THREAT_MODEL.md`, from the zkFL literature, not from our runs |
| 32.2–53.4% permitted share | 9.1 | **printed** by `verify_information_bound.py` block 6, with the derivation stated |

**Inferred, not measured:** the signal-to-noise reading in §4 (the dose
curve is measured; "below the heterogeneity floor" is the best available
interpretation, not a proof), the cause of the clean-vs-noisy flag gap in
§5, and the d_eff figures in §9.3 (see the caveat there).

---

## 9. Corrections — what the previous version got wrong

Every item was verified against our own code or data before being accepted.

1. **"No verification schedule can beat random allocation."** Withdrawn. The
   argument put a Pinsker bound on the flag sequence and read it as
   prohibitive. Two independent errors: (a) Pinsker gives an **upper** bound
   on total variation, and TV ≤ 0.179 at n = 10 *permits* an attacker budget share of
   **32.2–53.4%** against a 19.5% measured share — **more** than the 45.7% the page
   attributed to its own "phase transition", so the bound never bound at
   20%; (b) the KL is between two Bernoulli **flag** distributions, so it
   constrains only policies that read the flag bit, not ones reading the
   continuous score — which is exactly the direction the same page called
   open. "20.0% is the information floor" is false; the measurement and the
   bound were two unconnected facts.
2. **"The bound is tight."** On the configuration the thesis is actually
   about (40% label noise) the KL is **14.74× larger** at n = 10 (it was 4.04× at n = 7) and Pinsker at
   100 checks gives 0.688 — vacuous. The tight-looking number came from the
   no-noise cells only.
3. **"A cross-client correlation detector is the open direction."**
   Withdrawn. The accumulation gain was claimed as √20 ≈ 4.5× from ~20
   co-sampled rounds per client pair. But BVD only ever sees **verified**
   clients (`tavs_esp_strategy.py:1185-1193`: `V_ids = returned - P_ids`,
   and projections are built only for `V_ids`). At our measured cost of
   0.2135 a pair is co-**verified** 500 × (10/50)² × 0.2135² ≈ **0.91**
   times. The gain is ~0.95×, so the requirement it was meant to relax
   rises from d_eff ≳ 1,300 to **≳ 30,900**. **Caveat on those three
   figures:** they all rest on a 28,000 per-round d_eff threshold that came
   from an uncommitted synthetic sweep, against a d_eff that was never
   measured. The arithmetic is right (28,000/0.91 ≈ 30,900, on the same law
   that gives 28,000/4.5² ≈ 1,300) but the base is not a measured number,
   so read this item as "the gain evaporates", which **is** measured, not
   as a threshold.
4. **"BVD measures exactly the quantity ALIE controls."** False on the code
   twice (see §4), and falsified outright by the dose-response curve.
   Replaced with the signal-to-noise account.
5. **The Gur-Ari citation was used backwards.** It was cited as a prior
   against the correlation idea. The paper finds the top subspace holds most
   of the gradient norm and is explicitly silent on the bulk — which is a
   prior that consensus deflation *works*.
6. **Four numbers quoted before a script existed.** δ 0.0771 → **0.0811**;
   "~1,549 appearances" → **~1,192**, and on the correct post-selection
   basis the shortfall is **55×**, not 12×; KL multiples 355×/1015× were
   superseded: at n = 10 the script prints **559×**/**1293×** (recall 0.5) and
   **2252×**/**3700×** (recall 0.9), matched-f and f=0.05 respectively --
   but their basis (f = 0.05) was unstated; flag rates
   .0425/.0349/.0118 → **.0437/.0337/.0125**.
7. **Pinsker's *j* was read against appearances, not checks.** KL is per
   check; a client gets ~21 checks here, not 100.
8. **`analyse_long500.py` had a grouping bug.** Its cell key omitted the
   detector, so synthetic-detector cells pooled into the real-BVD arm and it
   printed 16-of-150 and p = 0.134 where `verify_claims` printed 14-of-70.
   Caught because two of our own scripts disagreed. This was the **fourth**
   key addition to that file, after policy/floor, tlow+noise, and rescale.

### Corrected again after the recall-0.3 arm landed

9. **"Recall 0.3 did not reverse the sign."** Wrong. `z` carries the
   **same** sign as recall 0.5's, and in this file positive means **backoff
   better**. The error was reading the hazard ratio (a *rate* statistic that
   was near-neutral at n = 3) instead of the direction of the *timing*
   statistic. The two measure different things: backoff's catch rate was
   equal, its median delay was **3 vs 9 appearances**. *(At n = 10 the
   figures are z = +3.453 and hazard 1.7103×; the 3-seed values quoted in
   the original entry were 0.98× and +0.861.)*
10. **"The monotone targeting trend is the strongest surviving result."**
    Withdrawn within one message of being made. The trend is ~90%
    re-verification of attackers already caught; the at-risk component falls
    (§3). A clean monotone trend in noisy data was taken at face value
    instead of being decomposed.
11. **Every attacker-level p-value is anti-conservative.** 30 attackers are
    10 clients × 3 seeds; 100 are 10 × 10. Recall-0.5's p = 0.008 is one of
    these (§2). The independent unit was never named. *(The original entry
    added "at the seed level nothing is significant". That is now false —
    see correction 13.)*
12. **"These are R100 cells."** They are **40-round** cells; the directory
    name says R100 and the config says `num_rounds: 40`. The damage figure
    covers 8% of the campaign horizon, not 20%. A setting was read off a
    path instead of from the config.

### Corrected again when recall 0.3 reached n = 10 (2026-12-22)

13. **"Nothing in the campaign is significant at the seed level."** False
    from the moment seeds 4–10 landed: recall 0.3 is significant on the
    caught-within-4 endpoint, exact p = 0.0059 (§2). The claim survived
    because it was a **hardcoded `print` line** in
    `verify_targeting_decomposition.py` sitting directly beneath a loop
    whose own output contradicted it. It is now computed from the results.
    *Lesson: a conclusion printed as a string literal is not a result; if a
    script states a verdict, the script must derive it.*
14. **"The log-rank statistic moves monotonically with detector quality."**
    Withdrawn. `z` scales with the number of attackers, and the arms do not
    share one: recall 0.3 is n = 10 (100 attackers) while recall 0.5 and 0.9
    are n = 3 (30). Recall 0.3's +3.453 exceeding recall 0.5's +2.632 is
    mostly sample size. Only the **sign change** is interpretable.
    *Lesson: never order a test statistic across groups of different n —
    compare an effect size.*
15. **"B8's two-adjacent-qualities clause fails."** Too strong, and wrong in
    kind. At recall 0.3, 8 of 10 seeds are exactly tied on the primary
    endpoint (98/100 vs 100/100 caught), leaving 2 informative seeds and an
    attainable floor of **0.5000** — the observed value. The clause is
    **untestable** on that endpoint, not failed. *Lesson: before reading a
    null, compute the smallest p the test could have returned;
    `attainable_floor()` now does this and the script labels it.*
16. **B3's secondary endpoint had no committed implementation.** RMTTD at
    τ = 100 was a *registered* endpoint whose figures came from an ad-hoc
    calculation outside the repo. It is now in
    `verify_targeting_decomposition.py` §6 with 12 anchors and 14 unit
    tests; the implementation reproduces the previously quoted +9.10 /
    +11.00 / −1.90 exactly. *Lesson: a registered endpoint without
    committed code is an unverified claim, however often it is quoted.*
17. **A latent seed-0 defect.** Two functions keyed runs by
    `cfg.get("seed") or cfg.get("random_seed")`; 0 is falsy, so seed 0 would
    be silently re-keyed and every seed-0 run collapsed onto one key. No
    committed result is affected — the campaign's seeds are 1–10 — but the
    idiom was wrong and is replaced by an explicit `_seed_of()`.
    *Lesson: `or` is not a null check when 0 is a legal value.*
18. **The synthetic detector was cited at the wrong line.** This page said
    `tavs_esp_strategy.py:2002` for several revisions; line 2002 is the
    `return` of an aggregation method. The synthetic detector is
    `synthetic_detect()` at **line 2030**, documented at lines 414–424. The
    wrong line was then copied into a new page before being checked.
    *Lesson: a file:line citation is a claim like any other — open it before
    repeating it, and never inherit one from another document.*
19. **"ALIE costs −0.0171 over 500 rounds" never said over which rounds.**
    The number was the **final round alone** — a single evaluation point,
    the noisiest estimator available. Five documents presented that
    one-point estimate as "the 500-round damage" without naming the window.
    *(Figures updated 2026-12-27: the −0.0171 and the CI
    [−0.0268, −0.0074] in this item were the **3-seed** values. At the
    control's current 10 seeds the three windows are: whole run 1-500
    **−0.0116**; 20-round mean **−0.0171**, CI [−0.0207, −0.0135];
    final round **−0.0174**, CI [−0.0200, −0.0148] — all at exact
    p = 0.0020 against a floor of 0.0020. The lesson below is unchanged and
    is exactly why these three are now always quoted with their window.)* Both are now printed side by side by
    `verify_damage_before_detection.py` block 5, each with a reproduce check.
    *Lesson: a time window is a setting. State it explicitly, every time —
    "at 500 rounds" is not a window.*
20. **The attack type was never part of a cell's identity** — the thirteenth
    field of this kind. `run_long500_all.sh` hardcoded `--attack-types alie`,
    and **neither** `analyse_long500.py` **nor** `verify_claims.py` extracted
    it, so the first `sign_flip` cell to land would have been pooled straight
    into the ALIE arms, and every anchored ALIE claim would have widened
    silently. Caught before any such cell existed, by asking what the next
    experiment would need rather than by a failure.
    *Lesson, and this one is structural: the previous twelve fixes each added
    **another copy** of the extraction to **another script**, which is the
    same mistake with a longer fuse. The definition now lives once, in
    `experiments/cell_identity.py`, and a test asserts all three scripts
    import the same function object. Fix the class, not the instance.*

### Corrected when the sign_flip arm landed (2026-12-23)

21. **The attack type was in the grouping key but not in the printed
    label.** The arms were separated correctly — no pooling — but the report
    printed two rows reading `backoff s=1.0 [t0.0 n0.0 r0.5,20 bvd]`,
    distinguishable only by their cost. Correct grouping with an ambiguous
    label is its own failure: a reader cannot tell which experiment a row
    describes. *Lesson: a field that is part of a cell's identity belongs in
    the LABEL as well as the key.*
22. **Three scripts each kept their own copy of the campaign's arm list,
    and adding sign_flip reached only two of them** — so the figures
    silently dropped an entire arm while every anchor still passed, because
    the anchors only check arms that are *in* the list. This is instance 14
    of the recurring bug shape, one level up: not a missing field but a
    **missing arm**. The list now lives once, as `verify_claims.CAMPAIGN_ARMS`,
    and a test asserts all three scripts share the same object.
    *Lesson: the Part 4b rule in `SESSION_RULES.md` was written for fields
    and should have been applied to every list the scripts duplicate. When a
    fix says "move the definition to one place", that applies to the next
    duplicated thing too, not only the one that bit you.*

### Corrected when the control reached 10 seeds (2026-12-24)

23. **`verify_attack_damage.py` printed a hardcoded verdict its own output
    had already contradicted** — correction 13's bug shape, recurring. The
    block read *"all three seeds agree ... the exact test returns 0.250,
    which is the FLOOR at n=3 ... n=3 cannot establish significance"*, while
    two lines above it the script was printing **n = 10** and **p = 0.002**.
    Its header still said "seeds 1-3" as well. The paragraph is now
    **derived** from the computed p, floor and seed count, so it states
    "established effect" or "at its floor, uninformative" according to what
    was actually measured.
    *Lesson, for the second time: a script that states a conclusion must
    derive it. Correction 13 fixed one such line in one file and I did not
    grep for its siblings — the same omission as correction 22, where
    centralising one duplicated thing left the next one in place. **When a
    bug class is found, search for every instance that day.***

**A note on how the fixes behaved.** Adding field 11 to `group()` immediately
failed four tests in `test_control_never_pools.py`, including the AST guard
added two corrections earlier — one loud failure in one file rather than
three opaque `KeyError`s surfacing later in the analysis scripts. That is the
first time this bug shape was caught by the repo instead of by a reader.

**The practice lessons, now standing.**
- A number quoted in conversation but not backed by a committed script is
  not a result. Six of the first eight corrections exist only because the
  claim came before the script.
- **Read a setting where it is defined, never off a name** (item 12).
- **Name the independent unit before quoting a p-value** (item 11).
- **Decompose any clean monotone trend before believing it** (item 10).
- **Check the direction of a test statistic, not a neighbouring one**
  (item 9).
- **A verdict printed as a string literal is not a result** (item 13).
- **Never rank a test statistic across groups of different n** (item 14).
- **Compute the attainable floor before reading a null** (item 15).
- **A registered endpoint without committed code is an unverified claim**
  (item 16).

These are now the gate in `docs/SESSION_RULES.md`, to be run *before*
analysis rather than after a reviewer finds the gap.

---

## 10. What the thesis can honestly claim today

- A **direction that turns with detector quality**, cost-matched and
  seed-paired: the log-rank statistic changes **sign** between real BVD and
  recall 0.3 and stays positive at 0.5, with recall 0.9 saturating. Only the
  sign is interpretable — the magnitudes are not comparable across arms of
  different n (§2, correction 14). The synthetic rows read ground truth, so
  they measure the scheduler, not a defence.
- One **registered, seed-level, significant result** — and it goes
  **against** the method: against the real detector backoff leaves **21 vs
  10 of 100** attackers never caught, exact p = 0.0156 on the pre-registered
  primary endpoint.
- A **mechanism for the reversal**, measured and decomposed (§2a): backoff
  **trades tail coverage for speed**. The RMTTD difference is +9.10
  appearances at real BVD, almost all of it the never-caught component
  (+11.00), and −6.27 at recall 0.3, almost all of it timing (−8.27).
- A **significant result on a non-primary endpoint** at recall 0.3 (caught
  within 4 appearances, exact p = 0.0059), reported with the caveat that the
  endpoint rewards front-loading and so favours backoff by construction.
- A **measured dose-response curve** (AUC 0.5555 → 0.8486 → 0.9881) showing
  that detectability of a variance-envelope attack is a signal-to-noise
  question, not a structural blind spot.
- A **set of negative and falsified findings** (§§5–6) that are honest and
  reproducible, including one that undercuts the project's own premise, and
  a **worked example of how a clean trend can be an artefact** (§3) that is
  itself a methodological contribution.

What it **cannot** claim: any impossibility or information-theoretic
ceiling; **a registered positive result for backoff** — the one significant
seed-level win is on a non-primary endpoint chosen against precisely because
it favours front-loading, and at recall 0.3 the primary endpoint is
untestable (floor 0.5000); any targeting claim from the budget-share
metric; or that the detector works against an adaptive adversary.

*(Corrected 2026-12-27: this list also withheld "any security consequence,
until the damage result is established at more than 3 seeds". That
condition is now **met** — the no-attack control reached 10 seeds on
2026-12-24 and ALIE's damage is established at exact p = 0.0020 against a
floor of 0.0020, 10 of 10 seeds. The damage premise is no longer a
limitation of this page.)*
