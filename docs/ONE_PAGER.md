# When does trust-adaptive verification beat a fixed rate?
### It depends on the detector, and we measure where the sign changes

**Heading changed 2026-12-20.** It previously read "A negative result, and
the conditions under which it reverses". That no longer matches the
evidence, on two counts. The negative result — backoff losing on the real
BVD detector — does **not clear the pre-registered bar** (hazard 0.6358×;
exact p = 0.0156 unadjusted at 10 seeds, 0.0625 after the amended Holm correction (B5a)). The only **significant** detection result in the
campaign at the *attacker* level is the *positive* one at a synthetic
detector of recall 0.5 (hazard 1.93×, p = 0.0085). Calling the work "a
negative result" would overstate the one that is weakest and bury the one
that is strongest.

The caveat that keeps the claim honest: every significant *positive* result
uses a **synthetic detector that reads ground truth**, so it is a controlled
experiment, not a deployable system.

**Updated 2026-12-22, at n = 10 on two arms.** On the **real** detector the
primary endpoint is no longer underpowered — it is significant and it goes
**against** backoff (21 vs 10 of 100 never caught, exact p = 0.0156). At the
**seed** level, the only independent unit, there is now exactly one
significant win for backoff, at recall 0.3, and it sits on an endpoint
(caught within 4 appearances) that the preregistration explicitly declined
as primary because it rewards front-loading. So the sharpest honest summary
is: **the one registered result goes against the method; the wins are on
endpoints or detectors chosen in backoff's favour.**

**Terms.** *Appearance-round*: a round in which a client is sampled. *d*:
probability a faulty client is caught, given it is checked this round.
*on-off adversary*: behaves honestly for a while, then defects.

**The setting (full model: `docs/THREAT_MODEL.md`).** A server samples a
cohort each round and may *verify* a client's update. Verification is the
expensive operation. It is treated abstractly as a cost `c` per check and a
detection probability `d`, with two instantiations: **partial
proof-of-training**, where `d = 1 − (1 − m/E)^k` follows from the fraction
of SGD steps proved and `c` is the **client's** prover time (~450 s full vs
24 s at 5%; ~54.7 min per ResNet-50 proof in zkFL); and **server-side
statistical detection**, where `c` is negligible. The adversary is
**Byzantine**; label-noise clients are present as honest background
heterogeneity, not as the detection target. Rationing verification saves
*participants'* compute, not the aggregator's.

**The mechanism under test.** `p(verify) = max(p_min, (j+1)^(−s))`, `j` =
consecutive clean checks — "behave well, get checked less". At least six FL
papers use this control loop (zkVFL, Pro-ZkFL, VFL-TS, ZKP-DTN, Pan & Tang,
HiAudit-FL); the mechanism predates FL, appearing in Dodge's CSP-1 (1943)
continuous sampling plans, which already price relaxation against outgoing
defect rate. **None of them tests whether it beats checking at a fixed
rate.** That is the question here.

**Result 1 — a cost/delay analysis, exact for a false-positive-free detector (derived, validated; full derivations and the convergence proof in `docs/ANALYSIS.md` P0.1–P0.6).** Because
the streak advances only on a check, the chain solves in closed form:

&nbsp;&nbsp;&nbsp;&nbsp;`E[appearance-rounds to detection] = Σᵢ (1−d)ⁱ · min(1/p_min, (j+i+1)^s)`

while honest cost grows as `T^(1/(1+s))` — `O(T)` at `s=0`, `O(√T)` at
`s=1`. Validated against Monte Carlo of the same chain (49.59 vs 49.60).

**Result 2 — the mechanism is priced, not refuted.** Against an **on-off
adversary** (honest for `T` appearances, then defects), compared with a
fixed rate **matched on cost**, backoff is worse on worst-case delay — but
by a **bounded constant**, not unboundedly. Measured against the real
schedule, the ratio converges to exactly **(1+s)**: at T=20,000, d=0.5 it is
1.250 / 1.500 / 1.754 / 2.015 for s = 0.25 / 0.5 / 0.75 / 1.0. So the
reviewer's prediction that the products tie at `T/d` with `s` cancelling was
right in scaling; the residue is the factor (1+s) ≤ 2.

**Three qualifications — two cut the loss, one deepens it:**

* **With the configured floor, and a perfect detector, the loss nearly
  disappears.** At `p_min = 0.05` (what the system runs; an earlier table
  used 0) the ratio at s=1.0 falls from 2.22 to **1.38** at T=500 and
  2.13 to **1.09** at T=2000. **But that assumes zero false positives.**
  Put the measured 10.7% honest flag rate into the same chain — honest
  streaks reset when the detector misfires — and the ratio goes back up to
  **2.43** (T=500) and **2.18** (T=2000), because the attacker now arrives
  at its defection with a streak of **14**, not 34.
* **Correlated misses cut it further.** A deterministic detector against a
  fixed strategy misses the same client repeatedly. In the fully-correlated
  limit the ratio is **(1+s) for every `d`** (1.99 at d = 0.9, 0.5, 0.211
  and 0.142 alike), so the "penalty grows as `d` falls" pattern is an
  artifact of assuming independent misses, and is withdrawn.
* **The fixed rate is a member of the same family.** `p(verify) =
  max(q, p_min, (j+1)^(−s))` becomes a fixed rate when `p_min = p` with
  large `s`. So this is not mechanism A losing to mechanism B; it is that
  **the family's optimum against a late defector sits at its boundary**.

**Result 2b — with a realistic detector the cost saving also goes.** The
economic case for backing off is that cost grows as `T^(1/(1+s))` rather
than `T`. That law assumes the detector never misfires. Fitted growth
exponents over T = 250…2000 at `p_min = 0.05`:

(Both columns use `fpr` = 0.107, measured on the 40-round arm. The
rung-1b runs operate at **14.35%**, so these rows understate the
false-positive effect at the current operating point; recomputing them at
the operating rate is outstanding.)

| s | fpr = 0 | fpr = 0.107 (measured, 40-round arm) | law predicts |
|---|---|---|---|
| 0.5 | 0.670 | **0.974** | 0.667 |
| 1.0 | 0.772 | **0.890** | 0.500 |

At the measured false-positive rate the cost is **near-linear in T** — the
sublinear saving, which is the whole reason to back off, is largely gone.
(Even at fpr = 0 the s=1 exponent is 0.772 rather than 0.500, because the
floor makes cost linear once it binds.) So the honest summary is that with
a realistic detector backoff **neither saves much cost nor matches a fixed
rate on worst-case delay**.

**Result 3 — the answer is a game, and it depends on two things we must
state.** Defect time is swept as a free axis, and every cell is bracketed
between **independent misses** (each check a fresh coin) and **fully
correlated misses** (a deterministic detector either can see this attacker
or never can). The truth is in between. At the realistic setting
`p_min = 0.05`, `fpr = 0.107`, `d = 0.211`, `T = 500`, `s = 1.0`:

| defect at | 0 | 10 | 25 | 50 | 200 | 500 |
|---|---|---|---|---|---|---|
| ratio band | **0.14–0.65** | 0.55–1.06 | 0.83–1.33 | 1.10–1.59 | 1.79–2.21 | **2.07–2.43** |

* **Worst case (attacker picks the worst moment): backoff loses, 2.07–2.43×.**
  The minimax never favours backoff at any `s` tested, and the loss grows
  with `s` — at `s = 0.5` it is only 1.34–1.52, so **gentler decay is safer**.
* **Under a prior on when attacks start, the answer flips.** Expected ratio:
  immediate defection **0.14–0.65** (backoff clearly wins); geometric with
  mean 50 appearances **0.54–1.05** (a wash to a win); uniform over the
  horizon **1.13–1.59** (loses).
* **Crossover is bracketed at t ≈ 8–50 appearance-rounds** — the bands
  straddle 1 from defect-at-10 (0.55–1.06) through defect-at-50
  (1.10–1.59), so the table does not support a tighter bracket than that.
  Far earlier than the ~80 I reported before adding false positives.

So the defensible claim is conditional and must name both assumptions:
*backoff beats a fixed rate only against adversaries that defect within the
first ~10% of the horizon, and never in the worst case.* (The geometric
prior with mean 50 still scores a wash-to-win because its mass near `t = 0`,
where the ratio is 0.14–0.65, dominates the expectation — not because the
ratio at `t = 50` is favourable; it is 1.10–1.59.)

**Corollary — a schedule cannot exceed its detector.** `p(verify)` depends
on the clean streak, which resets only when the detector fires. Our detector
is real but barely so. **Updated again at n = 10** (2,086
attacker checks, 8,588 honest — `verify_information_bound.py` block 1):
recall **15.48%** against a false-positive rate of **14.22%**, a **1.27 pp**
gap with pooled z = **1.48**, **p = 0.140**.

**This reverses the previous revision, which must be said plainly.** At 7
seeds the gap was 3.4 pp with p = 0.029, and on that basis this paragraph
*withdrew* the earlier reading that BVD is "statistically indistinguishable
from its own false-positive rate". At 10 seeds the gap is not significant,
so **the withdrawal is itself withdrawn** and the original reading stands:
on this data BVD's recall is not distinguishable from its false-positive
rate. Three revisions, two directions — which is what 7 seeds buys. A detector that flags attackers 17.8% of the time and
honest clients 14.4% of the time has almost no discriminative power,
so attacker and honest skip rates still coincide (47.5% vs 47.4%), and
a schedule keyed on its verdict has almost nothing to key on. This
follows from Result 1 and is reported as a corollary, not a finding.

**Supporting negative result.** Stealth here is a *detector design* limit,
not an information-theoretic one: under a χ² benchmark for an unknown attack
direction, detection needs Δ ≳ (2·D)^(1/4) ≈ 38 at model dimension **D = 1.1M**
(written `D`, not `d`, which is reserved above for the per-check detection
probability), and we measure Δ ≈ 157. The signal is present; the detector
discards it by compressing each client to one scalar. (The estimate is
coarse — many `τ` are exactly zero at this dimension — so the margin over
the threshold is directional, not a measured quantity.)

**Validity.** An earlier attacker arm executed zero attacks while appearing
to show a successful defence; every run now logs `attack_execution` and no
number is read before `executed > 0`.

**Result 4 — the empirical frontier, after two corrections (measured).**
11 cells at 500 rounds, 50 clients / 10 per round, 100 appearance-rounds per
client; ALiE z=1, 20% Byzantine, `p_min = 0.05` (`results/long500`,
`experiments/analyse_long500.py`).

**4a. Cost: the backoff rule decays, but the system it sits in does not.**
An earlier version of this section compared the whole arm's verification
rate to the model and reported 5.56× at `s`=1. That statistic is **mechanism
-independent** — applied to the fixed-rate arm, which contains no backoff at
all, it returns 5.58×. It measures only the gap between a realised rate and a
no-reset model. The quantity the backoff rule actually governs is the
**roll-conditional** rate, `P(verify | the client reached the roll)`:

| s | roll-conditional rate | model (no resets) | vs the law |
|---|---|---|---|
| 0.25 | 0.791 | 0.472 | 1.67× |
| 0.5 | 0.622 [0.609, 0.638] | 0.278 | 2.24× |
| 1.0 | **0.412 [0.403, 0.423]** | **0.136** | **3.02×** |

So the rule *does* decay with the streak, at 1.7–3.0× the false-positive-free
law. What swamps it is that **78% of backoff's checks never reach the roll**:
they are forced by the `theta_low` trust floor
(`algo1_tavs_scheduler.py:547-549`). At `s` = 1, 851 of 3840 checks came from
the roll. Decomposing the non-monotone total rate (0.59 → 0.85 → 0.84 → 0.77
→ 0.75) gives a forced component that switches on between rounds 100 and 200
and a roll component that falls monotonically, 0.50 → 0.19. **The saving is
real and is then drowned by a floor outside the law.**

**4a-bis. The rescale window was the blocker; fixing it makes the cost law
nearly hold (measured).** The behaviour score is
`1 − clip((raw − lo)/(hi − lo), 0, 1)` (`tavs_esp_strategy.py:1360-1380`) and
the streak resets at score ≤ 0.8, i.e. raw ≥ `lo + 0.2(hi − lo)`. At the
shipped window `(0.6, 1.5)` that threshold is **0.780** while the signal's own
median is **2.57**, so the score pins near 0 and the streak resets on ~88% of
checks. Widening it to `(0.5, 20.0)` moves the threshold to 4.40. Measured at
`s`=1, floor off, no noise, 3 seeds:

| window | streak reset | roll-conditional | vs the law | arm cost |
|---|---|---|---|---|
| (0.6, 1.5) | ~88% | 0.780 | 5.71× | 0.7817 |
| **(0.5, 20.0)** | ~23% | **0.205** | **1.50×** | **0.2130** |

**The mechanism works once its state variable is allowed to advance.** The
cost law was never refuted; it was never tested. Predictions from
`experiments/schedule_dryrun.py`, committed before the run, were 0.233
roll-conditional and 0.241 arm cost against 0.205 and 0.213 measured —
a schedule-only simulator calibrated on the signal distribution predicts
these runs to within ~10%, in seconds rather than a night.

**4a-ter. Repeatability.** The same cell re-run on the same machine gives cost
0.7866 against 0.7898 (**0.41%**) and late accuracy 0.5536 against 0.5502.
That is the noise floor any claim has to clear. Runs are not bit-identical.

**4b. Backoff detects worse in every comparison, and at 10 seeds two of
three tests now clear 0.05 — but not the registered bar.** The headline
pairing — `s`=1, floor off, no noise, working rescale, cost matched to
**2.8%** (0.2135 vs 0.2194) — runs to **10 seeds per arm**:

| | backoff | fixed rate |
|---|---|---|
| attackers caught | **79/100** | **90/100** |
| **never caught in 500 rounds** | **21** | **10** |
| hazard per appearance at risk | 0.0235 | 0.0370 |
| late accuracy | 0.5710 | 0.5727 |

**The accuracy difference is below the noise floor and must not be read as
a security consequence.** −0.0017 against a repeat-run noise floor of
0.0034 (4a-ter): a rerun of the *same* configuration moves accuracy more
than the two arms differ.

**Correction to this paragraph's previous version.** It said the thesis "has
no no-attack baseline". It now has one: a 500-round control differing from
this arm in exactly one setting measures ALIE's damage at whole run 1-500 **−0.0116**; mean of last 20 rounds **−0.0171** (95% CI [−0.0207, −0.0135]); final round **−0.0174** (95% CI [−0.0200, −0.0148]) — each at exact **p = 0.0020** against a floor of 0.0020, with **10 of 10 seeds** agreeing —
about 1.2 to 1.7 accuracy points depending on the window. So the attack
costs something, and the size **is** established. What remains unmeasured is
damage done *before* detection, which is the quantity a verification
schedule actually trades against. **Detection delay is still a proxy for a
harm whose size before detection is unknown**, but no longer for a harm
whose existence or total size is unknown.
*(Updated 2026-12-27: previously −0.0171 with CI [−0.0268, −0.0074] at
3 of 3 seeds. The control reached 10 seeds on 2026-12-24.)*

Hazard ratio **0.6358×**, backoff worse in **7 of 10 seeds** (3 ties). At
n = 10, two of three tests clear 0.05 and one does not: exact sign-flip on
never-caught **p = 0.0156**, Fisher on never-caught **p = 0.0494**, log-rank
**p = 0.085** (descriptive only — the curves cross). **The registered bar is
still unmet**: the registered Holm family is under-specified — the adjusted p runs 0.0156 (m = 1) to 0.1250 (m = 8) and the registered text does not settle it (`PREREGISTRATION.md` B5a) —
and the two-adjacent-qualities clause turned out to be **untestable** on the
primary endpoint at recall 0.3 — that arm is now at n = 10 and 8 of its 10
seeds are exact ties, giving an attainable floor of 0.5000. See
`docs/PREREGISTRATION.md` Part B and `DETECTOR_LIMITS.md` §2a.

**Adding seeds attenuated the effect rather than confirming it**, which is
worth stating plainly: hazard ratio 0.71× (3 seeds) → 0.52× (4) → 0.65× (7)
→ **0.6358×** (10), and log-rank p 0.380 → 0.100 → 0.194 → **0.085**. The
4-seed point was the outlier; the estimate has been stable from 7 seeds on.
A power calculation at the *attenuated* effect size needs **15 seeds per
arm** (~34 h), not the 7 projected from the 4-seed figure.

**4b-bis. RESOLVED — the theory does explain the measurement, once the
streak-reset term is added and the two reset rates are kept apart.** Result
1 assumes the streak only ever advances. The real chain resets it, and with
`r` = P(reset | checked, not detected) the recurrence is
`E_j = 1/p(j) + (1−d)[(1−r)E_{j+1} + r·E_0]`, which solves exactly to

&nbsp;&nbsp;&nbsp;&nbsp;`E_0 = [Σᵢ bⁱ / p(i)] · (1−b)/d`, with `b = (1−d)(1−r)`

reducing to Result 1 at `r` = 0. Implemented as `delay_with_resets` and
pinned against Monte Carlo of the same chain at four settings (within 5%),
plus the `r` = 0 reduction — `src/tests/test_delay_with_resets.py`, 5 tests.

**The key is that the two reset rates differ.** Honest false positives set
the arm's *cost*; the *attacker's* reset rate sets the delay — and before
its first flag an attacker is by definition unflagged, so its measured
score-based reset rate is **0.000**. It slides down the backoff curve
unimpeded while honest misfires inflate the budget. Using the honest `r` on
both sides is what made an earlier version of this paragraph predict backoff
would win.

On that basis, at `d` = 0.155 (0.163 at n = 7) and both arms measured at a cost of
0.213–0.218:

| | predicted | measured (mean exposure) |
|---|---|---|
| backoff | 36.6 appearances | ≥ 33.4 (14/70 censored) |
| fixed rate | 28.2 appearances | ≥ 24.8 (6/70 censored) |
| **hazard ratio** | **0.77×** | **0.65×** |

Both measurements sit just below their predictions, which is what censoring
must do to a mean. **The mechanism is now stated rather than guessed:
backoff loses because false positives tax its budget without helping against
the attacker it has not yet caught.**

Corrections absorbed here: an earlier claim of "0.79× predicted, 0.65×
measured, same direction" was computed on an inconsistent cost basis; the
subsequent retraction, which said the theory predicts backoff *wins*, used
the honest reset rate for the attacker. Both are superseded by the
asymmetric treatment above. The gap between the measured roll rate
and the known reset paths is **now closed**: a diagnostic cell with
per-cause counters shows the streak resets on **14.82%** of verified
client-rounds, **all of it `is_outlier`** — 0.00% from a low behaviour
score and 0.00% from the missing-score default I had suspected. Inverting
the chain at that rate predicts a roll-conditional rate of 0.207–0.226
against 0.2121 measured, so the accounting reconciles. My earlier figure of
"1.5% outliers" was the **rung 1** rate (175/11725) misapplied to rung 1b,
whose true rate is **14.35%** (1070/7456) — the rescale change that let
streaks grow also made BVD fire ten times more often.

What survives is the direction. **Correction: these five comparisons are
NOT independent**, as an earlier version of this line claimed — 0.71× is
the 3-seed subset of the 7-seed cell that gives 0.65×, so they share
backoff cells outright, and all five share one codebase and one dataset.
A sign test over them is therefore invalid and is withdrawn. What is left
is five hazard ratios all below 1 — 0.92×, 0.93×, 0.65×, 0.52×, 0.71× —
which is a consistent direction and not a significance claim. The
never-caught gap,
which is both the most meaningful measure and the closest to significance.
**The defensible claim is that backoff buys its cost saving out of attacker
coverage; the size of that price is bounded by this evidence but not
pinned by it.**

**4b-prior. De-confounded, backoff detects worse — consistently, but still short
of significance.** The fixed-rate arm originally had no `theta_low` floor
while backoff took 78% of its checks from one, so cost was matched but
composition was not. Re-running the fixed rate **with the same floor**
(solved to `p` = 0.412 so total cost matches, not 0.7591, which would have
overshot) removes that:

| backoff `s`=1.0 vs | no floor (confounded) | **+floor (de-confounded)** |
|---|---|---|
| realised cost | 0.7591 vs 0.7587 | 0.7591 vs **0.7174** |
| attackers never caught | 9 vs 5 | **9 vs 3** |
| hazard ratio | 0.65× | **0.52×** |
| seeds where backoff is worse | 2 of 3 | **3 of 3** |
| log-rank | p = 0.412 | **p = 0.198** |
| late accuracy | +0.0006 | **−0.0028** |

**Removing the confound made the gap larger, not smaller** — the direction I
flagged as possible when the floor's sign was unknown. Two things make this
conservative rather than flattering: the fixed-rate arm wins while spending
**5.5% less** (0.7174 vs 0.7591 — the floor fires less often without backoff,
so the solved `p` undershot), and it is now worse in **all three seeds**
rather than two. Still **not significant**: log-rank p = 0.198, Fisher on
never-caught 9/30 vs 3/30 p = 0.104, sign test p = 0.25 at n = 3. A power
calculation gives ≥16 seeds per arm, so this is a sample-size problem, not a
measurement one.

The loss also grows with `s`, as the theory predicts — hazard ratios at
matched cost (floorless arm, 3 seeds each): **0.92× at `s`=0.25, 0.93× at
`s`=0.5, 0.65× at `s`=1.0**.

* **Detection is bimodal, not a per-check coin.** Of 70 backoff
  attacker-instances **in the noisy floored cells (rung 4, s ∈ {0.5, 1.0},
  3 seeds each plus s=0.25)**, 51 caught and **19 never caught** (27%) —
  a different cell set from 4b's 21 of 100, which is rung 1b at 10 seeds;
  most catches inside 5 appearance-rounds. That is a plateau in the survival
  curve — a cure-rate problem, not proportional hazards — so the single
  hazard statistic above confounds "what share is detectable at all" with
  "how fast the detectable ones fall". The right analysis is a mixture, which
  3 seeds cannot identify.
* **Why the floor fires, measured.** Trust is an EMA whose fixed point is
  the client's mean behaviour score, so a client averaging below
  `theta_low` = 0.3 is floored for good. Final trust at `s`=1, seed 1:
  **noisy-honest clients end at 0.000, all 20 of 20 below the floor**;
  clean-honest median 0.844 (9 of 20 still below); Byzantine median 0.880.
  Splitting the floored checks, **99.5% are relapse and 0.5% are start-up**
  (16 of ~2,900), so `initial_trust` = 0.25 is not the cause and lowering it
  would only add start-up cost. `theta_low` and the noise fraction are the
  only levers that matter.
* **The trust signal does not separate attackers.** Byzantine clients end
  with *higher* median trust (0.880) than clean-honest ones (0.844). The
  floor is therefore not a de-facto attacker detector; it mostly pins
  label-noise clients. Attackers that kept trust above the floor were caught
  10 of 17 times, against 11 of 13 for those that fell below — consistent
  with the floor doing detection work on low-trust clients only.
* **The floor is strongly associated with detection; its causal sign is
  unmeasured.** Giving the fixed rate the same floor raised its catch rate
  (27 of 30 vs 25 of 30) at lower cost. Counting each attacker's own checks
  up to its flag, the roll supplies 48.9% of checks but only 31.4% of
  catches (16 of 51; binomial p = 0.009), so forced checks are
  over-represented. This is **association, not cause**: a client is
  floor-forced *because* its trust already fell below `theta_low`, so the
  floor selects exactly the clients about to be flagged. Also unresolved:
  16 of 21 catches at `s`=1 land in rounds 1–100, where the floor is least
  active, and BVD scores against the verified-cohort median, so cohort
  composition differs between forced-heavy and roll-heavy rounds. **The
  sign of the floor's effect on detection is unmeasured**, and the existing
  runs cannot settle it.
* *Measured:* 4a in full, including the roll/forced split from
  `num_verified − num_decoys`; 4b's counts, costs and the log-rank. *Not
  established:* that backoff detects worse at matched cost, and whether the
  trust floor helps or hurts.

**Result 5 — the strong-detector pair: the prediction failed, and the
failure is the finding (measured).** Three seeds per arm with a synthetic
detector at recall 0.9, false-positive rate 0.05, cost matched to 1.6%
(0.3155 vs 0.3205). **Predicted before the run: hazard ratio 5.54×, backoff
winning decisively. Measured: 0.89×** — a tie.

**Why the prediction failed is more useful than the prediction.** At `d` =
0.9 every attacker is caught almost immediately in *both* arms — **30/30
caught, median delay 1.0 appearance, zero never-caught**. There is no
headroom left for a schedule to win or lose in. The experiment hit a
ceiling, exactly the risk flagged when it was proposed.

The cost prediction failed too, and diagnostically: predicted 0.1624,
measured **0.3155**. The model assumed honest clients reset at the
false-positive rate of 0.05; the instrumented counters show backoff's
realised reset rate is **55.5%**. That is not a modelling slip in the
chain — it is the population changing underneath it:

| | attacker share of the verification budget | reset rate |
|---|---|---|
| uniform (population-proportional) | **20.3%** | 22.3% |
| **backoff** | **58.8%** | **55.5%** |

**Backoff spends 59% of its budget on the 20% of clients who are
attackers — a 2.9× targeting advantage.** It concentrates scrutiny on
clients that keep failing checks, which is precisely what the mechanism is
for, and nothing in the closed form anticipates it because the chain models
one client in isolation.

**Result 5a — and with a weak detector it targets nothing.** The same
measurement on the BVD cells:

| detector | backoff's attacker share | uniform's | targeting |
|---|---|---|---|
| BVD, `d` = 0.155 | **19.5%** | 20.4% | **0.96× — none** |
| synthetic, `d` = 0.9 | **58.8%** | 20.3% | **2.90×** |

**A schedule can only target what its detector can see.** With a weak
detector backoff backs off indiscriminately, which is why it loses at
matched cost (Result 4b); with a strong one it targets sharply, but the
detector is then good enough that targeting buys nothing. **The value of
backing off is contingent on detector quality, and budget concentration
measures that contingency directly rather than inferring it from delay.**

The untested regime is the interesting one: a detector strong enough to
support targeting but weak enough to leave headroom — roughly `d` ∈
[0.3, 0.6]. Neither run so far sits there.

**Result 5b — at recall 0.5 the predicted reversal happens, and it is
significant (measured).** Three seeds per arm, cost matched to 3.2%
(0.2317 vs 0.2392). Predictions were committed before the run.

| | predicted | measured |
|---|---|---|
| backoff targeting | 46.8% | **45.7%** |
| uniform targeting | ~20% | **20.4%** |
| hazard ratio | 1.81× | **1.93×** |
| attackers caught | 30/30 both | **30/30 both** |

**log-rank z = +2.632, p = 0.0085** — the first significant detection
result in the campaign, and it favours **backoff**. Late accuracy 0.5782
vs 0.5796, still inside the 0.0034 noise floor, so this is a detection
claim and not an accuracy one.

The three-point targeting curve is now measured end to end:

| detector | backoff targeting | hazard ratio |
|---|---|---|
| BVD, `d` = 0.155 | **19.5%** | 0.6358× (loses) |
| synthetic, `d` = 0.3 (n = 10) | 34.5% | **1.7103× (wins, p = 0.001)** |
| synthetic, `d` = 0.5 | **45.7%** | **1.93× (wins, p = 0.008)** |
| synthetic, `d` = 0.9 | 58.8% | 0.89× (tie, ceiling) |

**The sign changes with detector quality, and the middle is where backing
off pays.** Too weak and the schedule has nothing to steer by; too strong
and there is nothing left to win. Both ends were measured before the
middle, which is why the result looked like a flat negative for so long.

Recall 0.3 is now a **complete pair at 10 seeds** (landed 2026-12-22,
superseding this paragraph's 3-seed figures). Cost 0.1984 vs 0.2087 matched
to 5.2%, never caught **2 vs 0 of 100**, hazard **1.7103×**, median delay
**3 vs 9 appearances**, log-rank z = **+3.453**, p = 0.001 — attacker-level
and therefore descriptive only. Targeting **34.5%**.

**What the 10 seeds settled, and it is not what was expected.** This arm was
queued to test the registered *two-adjacent-qualities* clause
(`PREREGISTRATION` B8) on the **primary** endpoint, never-caught fraction.
It cannot: at recall 0.3 almost every attacker is caught in both arms
(98/100 and 100/100), so **8 of the 10 seeds are exactly tied**, leaving two
informative seeds and an attainable floor of **p = 0.5000** — which is
precisely the observed value. The clause is **untestable** here, not failed.

> **Correction (2026-12-22).** Two statements in earlier versions of this
> paragraph are withdrawn. (1) "It is underpowered, not null" — the 3-seed
> power argument was right in form but the n = 10 data shows the limit is
> not seed count, it is that **the endpoint is nearly degenerate at this
> recall**; more seeds will not fix a tie. (2) "It is the only detector
> quality that can ever satisfy the clause" — an absolute claim that the
> data now contradicts, since this quality cannot satisfy it either.

**What they did show.** On the **secondary** endpoint (RMTTD at τ = 100) the
sign **reverses**: +9.10 appearances at real BVD against **−6.27** here, and
the reversal is carried by **timing (−8.27)**, not coverage (+2.00). And on
a **non-primary** endpoint, attackers caught within 4 appearances, recall 0.3
is seed-level significant (exact p = 0.0059) — reported with the caveat that
this endpoint rewards front-loading and so favours backoff by construction.
`DETECTOR_LIMITS.md` §2a has the full decomposition.

**Limits.** Results 2 and 3 are analytical. Result 4 tests them: the
backoff rule's own cost does decay, at 1.7–3.0× the law, but is swamped by a
trust floor outside it; the detection comparison is **undecided and
confounded** (log-rank p = 0.412, and the arms differ in the trust floor as
well as the schedule). `d` = 0.211 remains the operating point of Result 3's
band although Result 4 rejects a single `d`; that band should be
reparameterised by the never-detectable fraction, measured here at 19/70. Defect time *is* now a swept axis and the answer is reported at
its worst case, not at one pinned time; the cost law is measured with the
false-positive term (Result 2b) rather than assumed; `q = 0` throughout.
The remaining gap is empirical, not analytical. Experiments are 40 rounds (~8 appearances/client) — too short to
observe a ~111-round detection delay, so Results 2 and 3 are analytical,
computed from the real schedule, and the 500-round frontier now exists with a
cost-matched fixed-rate arm at `s` = 1.0 (Result 4), but at three seeds the
detection difference is not significant; separating the arms needs more
seeds, not more rounds. `p_min` never binds in the 40-round runs (max verifications
per client 17, floor active only from streak 19 at `s = 1`); it does bind in
the analytical sweep over T = 250…2000, which is why the `s = 1` exponent is
0.772 rather than the law's 0.500. Skip-parity needs ground
truth, so it is an evaluation metric. Setting is cross-silo.

**What this contributes.** A mechanism in current use across at least six FL
papers is **priced** against a cost-matched fixed rate, which none of the
six reports: with a false-positive-free detector it costs a bounded factor
**≤ (1+s)** in worst-case detection delay against a late defector, and at
the measured false-positive rate `fpr = 0.107` that bound **breaks** — the
worst case is **2.07–2.43× at s = 1**, above (1+s) = 2. It wins only against
early defection. The more interesting half of the result is the second
clause: false positives, not the decay exponent, are what decide whether
backing off is affordable. The analysis that prices it is the same analysis proposed to
justify it. This is a constant factor, not a refutation — it bounds the
mechanism rather than killing it.
