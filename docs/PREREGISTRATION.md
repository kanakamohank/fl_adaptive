# Pre-registered analysis plan — written before seeds 4–10

**Written 2026-12-20, before the additional seeds exist.** That is the only
thing that makes this document worth anything. Once the data is seen, no
honest version of it can be written.

It exists because of what happened earlier the same day: the log-rank
analysis failed, so I searched for an endpoint that worked, ran eight
post-hoc tests across two endpoints and four detectors, found one at
t = 2.49, and reported it as "the only significant result". An exact test
later returned **p = 0.125**. That is a textbook garden-of-forking-paths
failure, and no amount of care after the fact repairs it. The fix is to fix
the endpoints first.

---

## Part A — Retractions. True regardless of any future data.

These are wrong today and will still be wrong when the seeds land, so they
are withdrawn now rather than at the next rewrite.

### R1. "The only seed-level significant result" — withdrawn.

Claimed: backoff is significantly worse on never-caught at real BVD,
t = +2.49 against a critical 2.447 (df = 6).

The seed differences at n = 7 were **[0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0]** —
four nonzero, **three exact ties**. An exact paired sign-flip test over all
2⁷ assignments gives **p = 16/128 = 0.1250**.

**Update at n = 10** (seeds 8–10 landed after this retraction was written):
the differences are **[0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0, 0.1, 0.1, 0.1]** —
**7 of 10 moved, all the same direction**, exact p = **16/1024 = 0.0156**,
which satisfies B8's "at least 6 of 10" rule. The retraction below still
stands for what it retracts: the t = 2.49 result was never significant *at
n = 7*. What changed is that the endpoint became significant on its own
terms at n = 10 — while **still failing** the registered Holm correction
(0.1250) and the two-adjacent-qualities clause. See Part B. The t-test's 0.047 came from
fitting a normal distribution to something that is 3/7 point mass at zero.
Holm over the 6 computable tests gives **0.2834**.

**Correct statement at n = 7:** *four of seven seeds moved, all in the same
direction, exact p = 0.125.* Not significant, before or after correction.

**Correct statement at n = 10:** *seven of ten seeds moved, all in the same
direction, exact p = 0.0156; Holm-adjusted **0.0625** over the amended
family of 4 (see B5a). Does not clear α = 0.05, and B8's
two-adjacent-qualities clause is separately unmet.* Note that 0.1250 appears
in this document with two unrelated meanings — the n = 7 exact p, and the
n = 8-family Holm value now superseded by B5a.

### R2. Selective presentation of the crossing curves — withdrawn.

The cumulative-detection table showed **real BVD** and **recall 0.3**, both
of which cross. It omitted **recall 0.5** — the arm carrying the p = 0.008
log-rank result, and the **only arm whose curves do not cross** (0 sign
changes over k = 1…120; max negative difference +0.000).

Not deliberate; the effect is the same. Any future version prints all four
arms or none.

### R3. "Not significant at 3 seeds" presented as evidence of no effect — withdrawn.

The smallest attainable two-sided permutation p at n = 3 is **2/2³ =
0.250**. Every n = 3 row in `DETECTOR_LIMITS.md` §2 therefore **cannot**
reach 0.05 whatever the true effect. Reporting them as "not significant"
implies evidence of absence; it is absence of evidence by construction.

At n = 7 the floor is **2/2⁷ = 0.016**. At n = 10 it is 0.002.

### R4. The 40-round damage result does not generalise — superseded.

`verify_attack_damage.py` reported ALIE damage −0.0126, CI [−0.0301,
+0.0048], 7/10 seeds, and the document read that as "no measurable damage".
Two problems: those cells are **40 rounds**, and a CI that includes zero is
not evidence of no effect — it permitted up to 3 accuracy points of loss.
The 500-round control (below) now shows damage of about 1.7 points with all
three seeds agreeing. **Superseded, in the direction that helps the
thesis.**

---

## Part B — The pre-registered plan for seeds 4–10

### B1. The independent unit is the **seed**.

Not the attacker. Ten attackers in a cell are one randomisation, not ten.
Every reported test is a paired test across seeds. Attacker-level p-values
may be printed as descriptive only, labelled as such, and never as the
headline.

### B2. Primary endpoint: **never-caught fraction**, per seed.

Backoff minus uniform, paired on seed. Chosen because it is the one
endpoint that does not reward a schedule for front-loading its own checks
(see B6), and because it is the quantity a defender actually cares about —
an attacker that is never caught is a defence failure regardless of timing.

### B3. Secondary endpoint: **restricted mean time to detection, τ = 100 appearances**.

τ = 100 is fixed now: it is one client lifetime at 500 rounds, cohort 10,
50 clients. Never-caught attackers enter at τ.

**Pre-declared caveat, measured before this plan was written:** the RMTTD
difference at real BVD is **+7.9 appearances, of which the never-caught
component is +11.4 and the timing component is −3.5**. So RMTTD at τ = 100
is largely a restatement of B2 with the sign supplied by it, and the sign is
τ-dependent (at τ = 8 it is −0.27, at τ = 120 it is +10.35). RMTTD is
therefore reported **alongside** its two components, never as independent
corroboration of B2.

> **Status note (2026-12-22).** Until this date **no committed script
> computed this endpoint** — the figures above, and every RMTTD number
> quoted in conversation, came from an ad-hoc calculation outside the repo.
> That is a registered endpoint resting on an unverified claim, which the
> project's own rules forbid. It is now implemented in
> `verify_targeting_decomposition.py` (`rmttd_by_seed`,
> `rmttd_components`), anchored, and covered by 14 unit tests. **At n = 10
> the real-BVD figures are +9.10 = cure +11.00 + timing −1.90** (exact
> p = 0.0312); the +7.9 / +11.4 / −3.5 above was a smaller-n measurement and
> is superseded. The structure it predicted — cure dominates, timing
> opposes — is confirmed.

### B4. Test: **exact paired sign-flip permutation**, two-sided, α = 0.05.

Not the t-test. The seed differences contain exact ties and n is small;
normality is not available. The t-test may be printed beside it for
reference, labelled as the assumption-bearing version.

### B5. Multiplicity: **Holm across the whole family**.

The family is (2 endpoints) × (number of detector arms analysed). Any
result reported as significant carries its Holm-adjusted p. No result is
promoted to the headline on an unadjusted p.

### B5a. AMENDMENT, dated 2026-12-21, REVISED same day — B5's family is under-specified and no adjusted p is claimable

**Recorded as an amendment, not a retro-edit.** B5 stands as written; this
says what it got wrong. **This section was itself wrong once and is corrected
here** — the first version claimed m = 4 and "the verdict is unchanged under
every defensible family". Both claims were false.

**The arithmetic, in full, so nothing is hidden by a choice of m:**

| family size m | Holm-adjusted p | |
|---|---|---|
| 1 | **0.0156** | clears α = 0.05 |
| 2 | **0.0313** | clears |
| 3 | **0.0469** | clears |
| 4 | 0.0625 | fails |
| 6 | 0.0938 | fails |
| 8 | 0.1250 | fails |

**Two arguments the first version of this section made, both wrong:**

1. *"A quantity declared non-independent cannot inflate the family."* Not a
   statistical fact. Holm controls the family-wise error rate under
   **arbitrary** dependence, so dependence never removes a hypothesis from a
   family. The valid reason to exclude the secondary endpoint is different
   and narrower: **B8 defines a positive result on the primary endpoint
   alone**, so the family for a B8 claim is a primary-endpoint family. That
   is a definition-of-family argument, and it was buried under the wrong one.
2. *"m = 2 is unavailable because dropping arms post hoc is forking."*
   Self-refuting. The n = 3 permutation floor of 0.250 is fixed by **sample
   size**, was known before any seed landed, and is independent of every
   observed effect. Excluding tests that cannot reject at **any** effect size
   is the standard logical-constraint (Shaffer) adjustment, not a forking
   path — and `docs/TODO.md` item 2 prescribes exactly that rule
   ("n below the level where the floor exceeds α — decided on the design,
   never on the observed p"). This section declined to apply its own rule.

**Where that leaves us, stated so it cannot be read as a choice.** Applying
B8's primary-endpoint restriction **and** the logical-constraint exclusion
consistently gives **m = 1 → p = 0.0156, which clears α = 0.05.** Applying
B5's literal text gives m = 8 → 0.1250, which does not. Both readings are
defensible from the registered text, and **the registered text does not
determine which is right.**

**So no adjusted p can be claimed as *the* result.** That is a genuine
pre-registration failure — B5 under-specified the family — and it is
recorded as a failure rather than resolved in whichever direction suits the
conclusion. What is determinate:

- **The unadjusted exact p is 0.0156**, on the registered primary endpoint,
  with the registered test, in the registered direction, with 7 of 10 seeds
  moving against a registered requirement of ≥ 6.
- **B8's second clause is not satisfied regardless of m**: the same
  direction on two adjacent detector qualities. Recall 0.3 is now at n = 10
  and the clause is **untestable** there — see B8a. *(This bullet read
  "unmet … recall 0.3 is at n = 3, where nothing can reach 0.05" until
  2026-12-22. The arm has since landed and the reason changed: it is not
  seed count.)*

**The conclusion "not a registered positive result" therefore rests on
clause (b) alone, not on the correction.** The first version of this section
said the opposite. Any future write-up must say which clause carries the
conclusion, because at m ≤ 3 the correction does not.

**Also reconciled:** Part A quotes "Holm over the 6 computable tests gives
0.2834". That is **not** a third family size, as the first version of this
section said — 0.2834 = 6 × 0.04723, i.e. Holm applied to the **retracted
t-test p = 0.047** that R1 discards two lines earlier. It is Holm on a number
R1 itself rejects, and it should not be read as bearing on 0.0156 at all.

### B6. Endpoints that are **excluded** from confirmatory analysis.

- **"Caught within k appearances"** for any k. Measured: backoff verifies
  attackers **1.5–1.9× more often** in their first four appearances than
  uniform does, in every arm. The endpoint rewards the schedule's shape.
  It may be reported as a descriptive mechanism finding, never as evidence
  that one schedule detects better.
- **Attacker share of the verification budget.** Measured to be ~90%
  re-verification of attackers already flagged; the at-risk component moves
  opposite to the headline.
- **Log-rank**, as the primary test. The curves cross in three of four arms,
  so proportional hazards does not hold. Reported as descriptive only.

### B7. Stopping rule.

Seeds 1–10 per arm, analysed **once**, when all ten are present. No interim
look, no stopping early on a favourable result. If a run fails, it is
re-run under the same seed; the analysis waits.

### B8. What would count as a positive result.

A **primary-endpoint** difference (B2) at **exact p < 0.05 after Holm
(B5)**, in the same direction, on at least two adjacent detector qualities.
Anything less is reported as a direction, not a result.

### B8a. AMENDMENT, dated 2026-12-22 — B8's second clause is untestable at recall 0.3, and B9's precondition does not hold there

**Recorded as an amendment, not a retro-edit.** B8 and B9 stand as written.

**What was assumed.** B9 says a non-significant primary endpoint at n = 10
is a *real* negative result "where the floor is p = 0.002 and power is
adequate". The floor of 0.002 is 2/2¹⁰ — the floor when **all ten seeds are
informative**.

**What was measured** (`verify_targeting_decomposition.py` §5, 10 seeds per
arm):

| arm | never-caught diffs | informative seeds | attainable floor | observed p |
|---|---|---|---|---|
| real BVD | [0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0, 0.1, 0.1, 0.1] | 7 | 0.0156 | **0.0156** |
| recall 0.3 | [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | 2 | **0.5000** | **0.5000** |

At recall 0.3 the detector catches 98 of 100 attackers under backoff and 100
of 100 under uniform. The primary endpoint is therefore **nearly
degenerate** at that recall: eight seeds differ by exactly zero, two
informative seeds remain, and the smallest p the registered exact test can
return is 0.5000. It returns 0.5000.

**Consequences, stated plainly.**

1. **B8's second clause cannot be satisfied or refuted at recall 0.3.** It is
   untestable on this endpoint, not unmet. Adding seeds will not help: the
   ties are structural, not sampling noise.
2. **B9 does not apply to the recall-0.3 arm.** Its stated precondition —
   floor 0.002, adequate power — is false there. A non-significant result at
   a floor of 0.5 is uninformative by construction and must not be reported
   as a negative result.
3. **Both observed p-values sit exactly at their own floors.** For real BVD
   that is the *most extreme outcome available* and is significant; for
   recall 0.3 the floor is above α, so the same fact is uninformative. The
   two must not be described in the same words.
4. **The conclusion "not a registered positive result" still stands**, and
   now rests on clause (b) being *unsatisfiable* at the only adjacent
   quality available, rather than on the Holm correction (which at m ≤ 3
   does not carry it) or on seed count.

**What the campaign should have registered, for any future plan.** An
endpoint's *attainable floor given the observed ties* must be computed and
reported beside every non-significant result. `attainable_floor()` in
`verify_targeting_decomposition.py` now does this and the script labels any
p sitting at its floor. A plan that fixes a primary endpoint without
checking that the endpoint has variance at every arm it will be tested on
can produce an untestable clause, which is what happened here.

### B9. What would count as a negative result.

Primary endpoint not significant at n = 10, where the floor is p = 0.002 and
power is adequate for the effect sizes observed at n = 3–7. That is a real
negative result — unlike n = 3, where nothing can be concluded.

> **See B8a (2026-12-22):** this holds only where the seeds are
> informative. At recall 0.3 eight of ten tie and the floor is 0.5000, so
> B9's precondition fails and its conclusion must not be drawn there.

---

## Part B10 — Registered plan for the sign_flip arm at n = 10

**Written 2026-12-23, before seeds 4–10 of that arm exist.** The 3-seed
result is already on disk and is summarised in `DETECTOR_LIMITS.md` §2c; this
section fixes what the extension would have to show, so the answer cannot be
chosen after the fact. Part A of this document records what happened the last
time an endpoint was picked after seeing the data.

### B10.1 The question this arm answers, which is not B8's question

B1–B9 ask whether backoff *detects* better. This arm asks the prior
question: **against an attack that demonstrably costs accuracy, does the
choice of schedule change the outcome at all?** ALIE could not answer it —
it costs only −0.0122, so no schedule effect could clear the noise
(§2b). sign_flip costs **−0.0709**, 5.8×, so the question becomes askable.

### B10.2 Primary endpoint for this arm: the paired accuracy difference

Backoff minus fixed rate, mean server accuracy over **rounds 1–500**, paired
per seed, **exact sign-flip test**, two-sided, α = 0.05.

**Why not B2's never-caught.** Because it is degenerate here and that is
already measured, not guessed: at n = 3 it is 0 vs 1 of 30, giving per-seed
differences [0.0, −0.1, 0.0] and an attainable floor of **1.0000**. An
endpoint that cannot return a significant answer is not a primary endpoint.
It is still reported, as a secondary, **with its floor beside it**.

**Why accuracy is the right primary here.** The attack's cost is in
accuracy, so "does the schedule matter" means "does it change what the
attack costs". Measuring that directly needs no assumption about which
detection statistic is the relevant one.

### B10.3 Secondary endpoints, reported with floors, never as the headline

Never-caught fraction; RMTTD at τ = 100 with its cure/timing split;
exposure in attacker-rounds. Each is reported beside
`attainable_floor()`, and a p at or above its own floor is labelled
uninformative rather than null.

### B10.4 The rule that must be applied BEFORE reading any result

Compute the attainable floor first. If the floor exceeds 0.05, that endpoint
is **uninformative by construction** for this arm and may not be reported as
evidence of no effect — the lesson of B8a, where recall 0.3's 0.5000 was
mistaken for a failed clause.

### B10.5 A practical-significance threshold, fixed now

The attack costs **−0.0709** (the 3-seed figure available when this was
written; −0.0665 at 10 control seeds, which does not move the threshold
materially). A schedule difference smaller than **0.0071**
(10% of the attack's own cost) is declared in advance to be **not
practically meaningful**, whatever its p-value. This is recorded now so that
a statistically significant but tiny difference at n = 10 cannot be
presented as the method working.

### B10.6 Registered predictions, so they can be wrong

Stated before the seeds exist, from the 3-seed values:

| quantity | 3-seed value | prediction at n = 10 |
|---|---|---|
| accuracy difference (backoff − fixed) | −0.0028 | stays within **±0.0071**, i.e. below the B10.5 threshold |
| its exact p | 0.7500 (= floor) | **does not clear 0.05** |
| log-rank z | −0.012 | stays within **±1.5** |
| sign_flip damage vs control | −0.0709 | stays within **±0.015** of it |
| never-caught floor | 1.0000 | **still above 0.05**, i.e. still uninformative |

**If the accuracy difference clears 0.05 AND exceeds 0.0071, the conclusion
in §2c is wrong and must be retracted**, not qualified. That is the point of
writing it down.

### B10-RESULT. What the seeds returned (2026-12-24), against the predictions above

**The plan was followed as written. All five predictions held.**

| B10.6 prediction | returned | |
|---|---|---|
| accuracy difference within ±0.0071 | **+0.0008** | correct |
| its exact p does not clear 0.05 | **0.6289** | correct |
| log-rank z within ±1.5 | **−0.737** | correct |
| damage within ±0.015 of −0.0709 | **−0.0709** | correct, but trivially — the control was still 3 seeds, so this pairing could not change. Settled properly by B11: −0.0665 |
| never-caught floor still above 0.05 | **0.0625** | correct, and only just |

**The primary endpoint (B10.2) returns a REAL negative result, not an
uninformative one.** Its attainable floor is **0.0020** — the test could
have detected an effect at α = 0.05 and did not. By B9's own definition that
is a genuine negative, and it is the campaign's first on this question. The
observed difference is also **9× smaller** than the B10.5 practical
threshold, so it fails on both the statistical and the practical criterion
that were fixed in advance.

Every secondary agreed, all now with floors of 0.0020: exposure +4.0
appearances (p = 0.8477), unflagged load +18.4 attacker-rounds (p = 0.8652),
RMTTD +0.89 (p = 0.7051). `DETECTOR_LIMITS.md` §2c has the full table.

**B10.5 was worth fixing in advance.** Nothing cleared significance, so the
threshold was never load-bearing — but it was written before the data and
would have stopped a tiny significant difference being sold as the method
working. That it was not needed is not evidence it was unnecessary.

**One prediction deserves attention rather than a tick.** Never-caught's
floor is 0.0625 — above α, so *still* uninformative by construction, at ten
seeds. That endpoint has now failed to be testable at three detector
qualities (recall 0.3, 0.5, 0.9) and at a second attack. B2 chose it for a
good reason, and it has turned out to be unmeasurable nearly everywhere the
campaign has looked. Any future plan should check an endpoint's variance at
each arm it will be tested on *before* registering it as primary — the
lesson B8a drew, now with a fourth instance behind it.

### B10.7 What this arm cannot settle whatever it returns

It is one attack, one detector, non-adaptive, attacking from round 0. A null
here is evidence about *this* adversary, not a general claim that schedules
never matter. `THREAT_MODEL.md` names the attacker's start-time choice as
the capability that would decide the thesis, and no on-off arm has been run.

---

## Part B11 — Registered plan for extending the NO-ATTACK CONTROL to n = 10

**Written 2026-12-24, before seeds 4–10 of the control exist.**

### B11.1 What this does and does not decide

The attacked arms are at 10 seeds; the control is at 3. A paired comparison
can only use the seeds both sides share, so **every damage figure in this
campaign is still a 3-seed number sitting at its 0.250 floor** — including
the −0.0709 that the whole sign_flip argument rests on.

**It decides:** whether the attacks demonstrably cost accuracy. That is the
*premise* of §2c.

**It does not touch:** the schedule comparison. B10's primary endpoint is
backoff vs fixed rate, both already at 10 seeds, and neither arm involves
the control. **No result in §2c can change because of this run.** Saying so
now prevents a later temptation to re-read the schedule conclusion in light
of a stronger premise.

### B11.2 Endpoints

Primary: **attacked − control**, mean server accuracy over rounds 1–500,
paired per seed, exact sign-flip, α = 0.05 — computed separately for ALIE
and for sign_flip. Secondary: the final-round and last-20-round windows,
reported together so the window is never left implicit (correction 19).

### B11.3 Registered predictions

From the 3-seed values, which were unusually consistent:

| quantity | 3-seed value | prediction at n = 10 |
|---|---|---|
| sign_flip damage | −0.0709 (−0.0624, −0.0788, −0.0714) | stays within **±0.015**, and its exact p **clears 0.05** |
| ALIE damage | −0.0122 (−0.0068, −0.0190, −0.0108) | stays within **±0.010**, and its exact p **clears 0.05** |
| sign_flip ÷ ALIE | 5.8× | stays between **3× and 9×** |
| B10 primary (accuracy difference) | +0.0008, p = 0.6289 | **unchanged**, because the control is not in that comparison |

**If either damage figure fails to clear 0.05 at ten seeds**, the premise of
§2c is weaker than claimed and the section must say "direction consistent,
magnitude not established" rather than quoting the figure as fact.

### B11.4 The floor rule still applies

Compute `attainable_floor()` first. All three control seeds agree in sign
for both attacks, so if that holds at ten the floor is 0.002 and a null
would be a real one. If seeds disagree, the floor rises and a non-significant
result may again be uninformative rather than negative.

### B11-RESULT. What the control seeds returned (2026-12-24)

**All four predictions held.**

| B11.3 prediction | returned | |
|---|---|---|
| sign_flip damage within ±0.015, p clears 0.05 | **−0.0665**, p = **0.0020** | correct |
| ALIE damage within ±0.010, p clears 0.05 | **−0.0116**, p = **0.0020** | correct |
| ratio between 3× and 9× | **5.7×** | correct |
| B10 primary unchanged | **+0.0008, p = 0.6289** — byte-identical | correct |

**Every p sits at its floor of 0.0020, and here that is the strong case,
not the weak one:** the floor is attained because *all ten seeds agree in
direction*, which is the most extreme outcome available — and 0.0020 clears
α = 0.05 comfortably. Contrast the 3-seed version, where the floor was
0.250 and attaining it meant nothing could be concluded. Same arithmetic,
opposite reading, which is exactly why B11.4 requires the floor to be
computed before the p is interpreted.

**The premise of §2c is now measured rather than assumed.** Both attacks
demonstrably cost accuracy; the sign_flip arm is anchored to an adversary
whose harm is established at p = 0.0020.

**And the conclusion is unchanged, as registered.** B11.1 said this run
could not touch the schedule comparison, and it did not: +0.0008 before and
after, to the digit. Writing that down in advance is what makes it a check
rather than a coincidence.

**Windows, stated explicitly** (correction 19): whole run **−0.0116**,
last 20 rounds **−0.0171**, final round **−0.0174** — all at p = 0.0020.
The 3-seed values were −0.0122 / −0.0192 / −0.0171; note that the old
final-round figure and the new 20-round figure are both −0.0171, which is a
coincidence and not the same quantity.

---

## Part C — The 500-round control result

Run before this plan and reported here because it is the premise everything
else rests on. `python3 -I experiments/verify_attack_damage.py`.

The control differs from the rung-1b attacked arm in **exactly one
setting** (`byzantine_fraction` 0.0 vs 0.2); fourteen others were checked
identical, all 500 rounds complete, seeds 1–3.

| endpoint | damage (attacked − control) | 95% CI | per-seed | exact p |
|---|---|---|---|---|
| final round | **−0.0171** | [−0.0268, −0.0074] | −0.0151, −0.0146, −0.0216 | 0.250 |
| mean of last 20 rounds | **−0.0192** | [−0.0368, −0.0016] | −0.0144, −0.0273, −0.0158 | 0.250 |

> **This prose, like the table above it, is the record as written at
> 3 seeds. See the Part C-RESULT addendum below for the current figures:
> the size is **1.2–1.7** accuracy points, not 1.5–2, and it **is**
> established.**

**How to read it, with the floor stated.** The t interval excludes zero and
all three seeds agree in direction, but the exact test returns 0.250, which
is the **floor at n = 3** and cannot improve whatever the effect. So: the
direction is consistent and the size is about **1.5–2 accuracy points**, but
n = 3 cannot establish significance by any assumption-free test.

**What it changes.** `DETECTOR_LIMITS.md` §5 *said* the attack does no
measurable damage and that this undercut everything above it — that section
was itself corrected on 2026-12-27 and now reports the established damage.
At 500 rounds it reads the other way: the damage is consistent across seeds and
of a size worth defending against. **The missing security premise is
plausibly present after all** — at 40 rounds it simply had not accumulated.

**What it does not change.** Nothing about whether *backoff* beats a fixed
rate. That is still undecided, and is what Part B exists to decide.

### Part C-RESULT addendum (2026-12-27) — the control reached 10 seeds

**The table above is left exactly as recorded**, because a preregistration
is a record of what was observed when. It was correct at seeds 1–3. The
control was extended to **10 seeds on 2026-12-24** (10 of 10 cells under
`results/long500/r500/*pol-backoff*tlow000/skip00/` have
`byzantine_fraction == 0`, seeds 1–10), and these are the current figures:

| endpoint | n | damage | 95% CI | exact p | floor |
|---|---|---|---|---|---|
| whole run 1-500 | 10 | **−0.0116** | — | **0.0020** | 0.0020 |
| mean of last 20 rounds | 10 | **−0.0171** | [−0.0207, −0.0135] | **0.0020** | 0.0020 |
| final round | 10 | **−0.0174** | [−0.0200, −0.0148] | **0.0020** | 0.0020 |

**What changed, and what did not.** The 20-round mean moved from −0.0192
to −0.0171 and the final round from −0.0171 to −0.0174 — both within the
3-seed intervals, so nothing is contradicted. What changed is the
**verdict**: at n = 3 every p sat at the 0.250 floor and the magnitude was
*not established*; at n = 10 every p is **0.0020, exactly at the new
floor**, with 10 of 10 seeds agreeing, so the magnitude **is** established.
This is the clearest worked example in the campaign of why a p at its floor
must never be read as a null.

Sources: `verify_damage_before_detection.py` block 5 (whole run);
`verify_attack_damage.py` (20-round mean, final round). Both reproduced
their committed anchors on 2026-12-27.

---

## Part C2 — Registered prediction for the detector-repair validation run

**Written before the run.** One cell, seed 1, `REFALL=1`, otherwise identical
to the rung-1b backoff arm. Command in Part E.

The repair widens BVD's reference centre from the verified clients to every
sampled client. It removes two measured holes: the client-rounds at
verified-cohort 1 where the centre is the client itself and `max_z` is 0 by
construction (**1,363 of 10,895 checks = 12.51%** over the full 10-cell
arm; 963 of 7,620 = 12.64% when this was written at 7 cells), and
the cohort-3 case where `others` has exactly 2 members so `torch.median`
returns an elementwise minimum rather than a centre (flag rate 0.3019 against
0.1447 overall at n = 10, 0.1435 at n = 7; 25.6% of all scored
client-rounds).

### What I predict, and what would falsify the change

| quantity | stock (measured) | prediction | reasoning |
|---|---|---|---|
| cohort-1 client-rounds | 963 | **0** | the reference is always 9 others |
| verified-cohort distribution | mean 2.13, 66.3% below 3 | **unchanged** | the *schedule* is untouched; only the centre's basis moves |
| recall | 0.158 | **rises** | previously-unflaggable rounds become flaggable |
| FPR | 0.135 | **rises** | same mechanism, and honest clients are the majority |
| **AUC** | **0.5265** | **stays near 0.53** | AUC is flat in cohort size already: 0.5263 below 3, 0.5469 at ≥5, **0.5205 at full verification** |
| settled σ² | — | **rises, possibly by ~100×** | a synthetic check gave 0.0669 → 18.8 |
| honest `max_z` median | — | **falls** | synthetic check gave 5.918 → 1.685 against `tau_z` = 5.0 |

*The AUC row is left exactly as registered — retro-editing a prediction
destroys the only thing it is for. A first attempt at this note was spliced
between table rows and silently broke the last two predictions out of the
table, which is why it sits here. For the record, those three inputs are now
**0.5045 / 0.5576 / 0.5220** at n = 10, and the stock pooled AUC the
prediction was anchored to is **0.5151**, not 0.5265. The prediction's logic
is unaffected: AUC is still flat in cohort size.*

**The falsification condition, stated so it cannot be reinterpreted after the
fact: if AUC rises materially above ~0.53, that is evidence of a BUG in the
change, not evidence that the repair improves detection.** Discrimination
cannot come from widening a reference when it is already flat at full
verification. The most likely bug of that shape would be reference clients
leaking into the scored set, which `test_only_scored_clients_can_be_flagged`
guards but does not prove at scale.

**What the run cannot tell us.** Whether the repair helps the *thesis*. It is
a correctness fix. If AUC is unchanged, the right conclusion to publish is
"the repair removes 12.51% structurally dead checks and a false-positive
generator, and leaves detection where it was" — which is an honest claim and
strengthens the redesign argument rather than weakening it.

**Because `tau_z` was calibrated on the old σ scale, recall and FPR are not
comparable across the two detectors at a fixed `tau_z`.** AUC is, because it
is threshold-free. So AUC is the primary read of this run, and recall/FPR are
descriptive only until `tau_z` is recalibrated.

---

## Part B12 — Registered analysis plan for the KeTS temporal signal

**Registered 2026-12-26, BEFORE the instrumented run exists.** Every number
below is measured from the ten cells already on disk
(`verify_claims.RUNG1B_B`), not from the run being planned.

### The problem this plan solves

KeTS compares a client's update to **its own last stored update**
(Algorithm A.2, lines 2-3: `ClientsUpdates[c][-1]`), i.e. the last round in
which that client **participated**. KeTS's own experiments run at **80 of
100 clients per round** (their Table 1), so that gap is typically ~1.25
rounds. Our campaign samples **10 of 50**, so the gap is ~5. Comparing an
update to one from five rounds ago is a different measurement, because the
global model has moved further in between.

**This has nothing to do with our backoff schedule.** Backoff rations
*verification*; the KeTS signal is computed from *participation*, and the
cohort draw is `rng.sample` over the full partition map with no trust,
streak or flag input (`tavs_esp_strategy.py:920-923`).

### Measured: the gap is NOT confounded with being an attacker

Full population, all 10 cells, **49,500** consecutive-appearance gaps
(9,941 attacker + 39,559 honest; parts reconcile to the total exactly):

| | attacker | honest |
|---|---|---|
| mean gap | **4.936** | **4.964** |
| median gap | 4 | 4 |
| 90th pct | 11 | 11 |
| share at gap = 1 | **0.2028** | **0.2049** |
| appearances per client per cell | 100.4 | 99.9 |

Cohort size was **exactly 10 every round** (min = max = 10). So the gap
adds **noise, not bias**: it cannot inflate or deflate the AUC in favour of
either class. What it *can* do is dilute the signal, pushing KeTS's AUC
toward 0.5 and making it look worse than it is — which would be unfair to
KeTS and could produce a false "both detectors are near chance".

### Registered analysis

1. **PRIMARY: `kets_gap == 1` only.** This is the regime KeTS's method
   assumes. Measured yield over the 10 cells: **2,016 attacker + 8,107
   honest = 10,123** observations, against BVD's **2,086 + 8,588 = 10,674**
   checks — **96.6%** of BVD's attacker count. The comparison is therefore
   power-matched without any change to the run.
2. **SECONDARY: all gaps, stratified.** Pool across strata by standardising
   within each gap value, using all **49,500** observations. Registered as
   secondary because it needs a modelling choice the primary does not.
3. **DIAGNOSTIC, registered now so it cannot be chosen after the fact:**
   report AUC as a function of gap (strata 1-5 at least; measured yields
   2,016 / 1,576 / 1,216 / 1,027 / 848 attacker observations). If AUC falls
   as the gap grows, that is evidence the dilution is real and that KeTS's
   80% participation regime matters.

### What is deliberately NOT done

**We will not raise participation to match KeTS's 80%.** It would make the
gap ~1.25, but the cells would no longer be the ones BVD's published
**0.5151** was measured on, and the head-to-head would stop being paired.
A matched-participation arm is a separate experiment, not this one.

### Registered predictions

* **B12-P1.** The gap distribution in the instrumented run will match the
  table above (mean gap 4.9-5.0 for both classes), because cohort sampling
  is unchanged. If it does not, the instrumented run is not the same arm.
* **B12-P2.** The gap = 1 stratum will yield 1,900-2,150 attacker
  observations over 10 cells.
* **B12-P3.** KeTS's AUC at gap = 1 will be **at least** its AUC pooled
  over all gaps. Registered because the opposite would mean the dilution
  argument is wrong and the plan needs revisiting.

### B12-RESULT. What the instrumented arms returned (2026-12-27/28)

Recorded here because every other registered prediction in this file has a
RESULT section and this one did not — the script printed the outcomes and
nothing wrote them down. All figures from
`experiments/verify_kets_detector.py` (add `--dose 10` for the dose arm).

| prediction | outcome |
|---|---|
| **B12-P1** gap distribution matches (mean 4.9–5.0 both classes) | **HELD.** attacker 4.936 (n = 9,941), honest 4.964 (n = 39,559); share at gap 1 0.2028 vs 0.2049 |
| **B12-P2** gap = 1 yields 1,900–2,150 attacker observations | **SKIPPED, not held or failed.** The stratum has 2,016 attacker observations at z = 10, inside the band — but the band was written for the z = 1 arm and the script reports it as SKIPPED rather than claiming a hit on a different arm |
| **B12-P3** AUC at gap 1 ≥ AUC pooled over gaps | **HELD.** 0.7745 vs 0.6025 at z = 10 |

**The primary endpoint.** At z = 1, KeTS d leads BVD by **+0.0342**, 8 of
10 seeds, **p = 0.0703** against a floor of 0.0020 — a genuine null: the
test could have found a difference and did not. At z = 10 the lead is
**+0.1390**, 10 of 10 seeds, **p = 0.0020** at a floor of 0.0020.

**What was NOT registered, and is therefore exploratory.** B12 registers
the gap stratification and no score. So: (a) the cosine and L2 scores are
exploratory — cosine *fails* at z = 10 (p = 0.9629, 5/10), and reporting
the best of three would be selection after the fact; (b) the **cohort**
stratification in `FINAL_POSITION.md` §4.3, and the choice of cohort ≥ 1 as
the decisive stratum, were both chosen after seeing these results. Eight
p-values are reported across that section with no multiplicity correction
(FWER ≈ 0.185 at four independent tests at 0.05). The cohort strata are
also **post-treatment**: `num_verified` is set by the scheduler from trust,
which the detector's own outlier verdict updates.

---

## Part D — Open items this plan does not cover

1. **The cohort-1 defect.** At cohort 1 BVD's reference list is empty, the
   centre becomes the client itself, and `max_z` is exactly 0 — **1,363 of
   10,895 scored client-rounds (12.51%) in the full 10-cell z = 1 campaign
   arm**, all unflaggable (178 attacker checks when this was first counted
   at 7 cells). This is a correctness repair, not an analysis choice, and it
   should land **before** seeds 4–10 so every seed runs the same detector.
   If it lands after, seeds 1–3 and 4–10 are different experiments and the
   plan above is void.

   > **Figure corrected 2026-12-28.** This read "12.92% of 7,456 checks" in
   > one place and "963 of 7,620 scored client-rounds (12.92%)" in another
   > — two denominators for one quantity, and both from when the arm had 7
   > cells. Measured over the full 10-cell arm: **1,363 of 10,895
   > BVD-scored client-rounds = 12.51%** at verified-cohort 1. The
   > conclusion is unchanged; the number was stale and internally
   > inconsistent. Source: `verify_claims.load(**RUNG1B_B)` with
   > `verify_kets_detector.bvd_scores`, full cohort distribution printed.

   > **Status 2026-12-29: the repair never landed INSIDE the campaign, and
   > that is the safe outcome; it has now been run as a SEPARATE ARM.**
   > `bvd_reference_all_sampled` stays **defaulted off**, so every seed in
   > every committed campaign arm ran the same detector and the plan above
   > is intact. The repair was run on 2026-12-29 as its own 10-seed arm at
   > z = 10 (`refall` in the filter key, so it cannot pool into any
   > published arm — `verify_claims.py` still reproduces all 26 claims).
   >
   > **It works, and it changes the reading of this item.** BVD's AUC at
   > verified-cohort ≥ 1 goes **0.6458 → 0.9108** (+0.2650, 10/10 seeds,
   > p = 0.0020), and repaired BVD then beats the temporal detector at
   > every stratum. A cohort-10 placebo, where the flag cannot act, gives
   > **+0.0026**, with the gain decaying monotonically from +0.3816 at
   > cohort 1. So the "defect" named above is real and fixable — it was
   > never a property of spatial detection. See `FINAL_POSITION.md` §4.4.
   >
   > **The 12.51% is arm-specific; do not carry it across arms.** That is
   > the z = 1 campaign arm (1,363 of 10,895). In the **z = 10 instrumented
   > arm** the same quantity is **7.7% (1,004 of 13,102)**, and cohorts 1–4
   > together are **73.5%** (cohorts 0–4: 74.4%). Both are measured by
   > `verify_kets_detector.py`, which prints the full cohort distribution so
   > the parts reconcile. An earlier answer in this project quoted 8.4% for
   > the z = 10 arm; that does not reproduce and is withdrawn.
2. **On-off adversaries.** Every cell attacks from round 0. The threat model
   names the attacker's choice of start time as decisive. Untested.
3. **The stealth–damage frontier** over ALIE dose z, and a scheduler run at
   a dose that both damages and is hard to detect.
4. **Whether the hybrid architecture is worth building.** It is inert while
   the free score sits at AUC 0.525.

---

## Part E — Commands

**Repaired-detector seeds 2-3** (Part C2 follow-up, ~2.3 h). Backoff only:
every quantity the validation reads — AUC, recall, FPR, the cohort-1 count,
the `max_z` distribution — is measured WITHIN a backoff cell, so a matched
uniform arm would cost 68 min per seed for nothing.

```
PLAIN_ONLY=1 BACKOFF_ONLY=1 REFALL=1 BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="2 3" HOURS=3 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
```

**What these two cells decide.** Seed 1 gave AUC 0.5584 (stock) → 0.6813
(repaired), which crossed the Part C2 falsification line. Investigation found
a legitimate mechanism rather than the suspected bug: 149 cohort-1 rows that
previously scored `max_z` = 0 for **both** classes were forced ties pinning
AUC at 0.5 by construction, and removing them raises AUC arithmetically. But
seed 1's *stock* AUC was already 0.5584 against the 10-seed pooled 0.5265, so
one seed cannot separate "the repair removed dead rows" from "seed 1 runs
high". **Registered reading: if the repaired 3-seed mean AUC lands near 0.55
the rise was seed noise; if it holds near 0.65+ the forced-tie removal is
real.** Either way it is a correctness result, not a detection gain — the
repair cannot create separation that is absent at full verification (0.5220
at n = 10; the 0.5205 in the registered row above is the n = 7 value).

**Both as one overnight job** (~8 h total). `;` rather than `&&`, because the
validation is an independent experiment on a different detector in a
different directory — an incomplete seed arm is no reason to skip it. Each
exit code is echoed so an incomplete arm is visible in the output rather than
discovered at analysis time.

```
nohup bash -c '
PLAIN_ONLY=1 MATCH_P=0.213 BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="8 9 10" HOURS=9 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
echo "===== SEEDS 8-10 finished, exit=$? ====="
REFALL=1 BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="1" HOURS=1.5 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
echo "===== REPAIR VALIDATION finished, exit=$? ====="
' > queue_tonight.out 2>&1 &
```

Exit codes: **0** complete, **1** a cell failed or the budget ran out (count
the seeds on disk before analysing), **2** refused at the argument check.

**Order, fixed 2026-12-20: the six seed cells first, then the validation
cell.** Recorded because B7 says the primary endpoint is analysed **once**,
when all ten seeds are present — so the analysis happens after the first
command below and is not revisited when the second lands. The two write to
different directories (`_refall` vs not) and run different detectors, so
neither outcome bears on the other: a bug found in the repair would not
invalidate the seed cells, and a null at n=10 would not excuse the repair.

```
# Seeds 8-10 on the rung-1b arm, taking the PRIMARY endpoint from n=7 to
# n=10 (Part B). Six cells, ~7 h, UNREPAIRED detector so they extend the
# committed seeds 1-7 rather than forming a separate experiment.
PLAIN_ONLY=1 MATCH_P=0.213 BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="8 9 10" HOURS=9 \
  PY=.venv/bin/python3 bash experiments/run_long500_all.sh
```

**What these six cells can and cannot settle.** The exact sign-flip test
depends only on how many seeds move in the same direction: 5 of 10 gives
p = 0.0625, **6 of 10 gives 0.0312 and clears**, 7 gives 0.0156. We observe
**4 of 7** moving, which projects to ~5.7 at n=10. So the extension resolves
the primary endpoint **only if at least 6 of the 10 seeds move.** It buys the
experiment, not the answer.

**Recall 0.5 and 0.9 are deliberately excluded.** Their never-caught
differences are identically [0, 0, 0] — every attacker is caught in both arms
— so the primary endpoint has zero variance there and no number of seeds can
make it move. Extending those two arms to n=10 would cost 28 cells (~32 h)
and contribute nothing to B2. Recall 0.3 (+14 cells) is a second decision,
to be taken only after real BVD reports.

**The detector these run on is known-defective**, and that is accepted
deliberately: the defect is symmetric (11.9% of backoff's attacker checks at
cohort 1 against 11.3% of uniform's), so it wastes detection equally in both
arms and does not bias the comparison. Any write-up must say so: *measured on
a detector with AUC 0.53 and a documented 12.51% dead-check rate affecting
both arms equally.*

```
# The detector-repair validation cell (Part C2). One cell, ~68 min.
REFALL=1 BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 PLAIN_SEEDS="1" HOURS=3 \
  PY=.venv/bin/python3 bash experiments/run_long500_all.sh
# Lands in .../pol-backoff_..._tlow000_refall/ -- its own directory, so it
# cannot be confused with an unrepaired cell by --skip-completed.
```

## Reproducing Part C

```
python3 -I experiments/verify_attack_damage.py          # both control blocks
python3 -I experiments/verify_targeting_decomposition.py # crossing + exact tests
python3 experiments/verify_detector_cohort.py            # the cohort-1 defect
python3 experiments/verify_claims.py                     # 26 anchors
```
