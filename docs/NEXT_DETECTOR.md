# What detector to build next

**Opened 2027-01-01. Revision 6.** (§15 = revision 2, §16 = 3, §17 = 4,
§18 = 5, §19 = 6.) A new
project, grounded in what the current campaign measured. Four parallel
investigations ran into this page: a measurement arm over the stored results,
a forensic arm on why the reference-set repair did not lift AUC, a formalism
arm mapping mathematics and physics onto the problem, and a literature arm on
the published state of the art. A fifth pass verified the first draft and
found ten wrong numbers and one structural error; §15 lists what changed.

Every number carries its source. Where something is inferred rather than
measured, it says so. **Read §15 before quoting anything from revision 1.**

---

## 0. The decision, in one paragraph

Averaging weak per-round evidence across 500 rounds **does not work for
mean-type statistics**, and we measured why: averaging cancels round-to-round
noise but cannot cancel the fact that each honest client holds permanently
different data. For `update_norm` that fixed per-client offset caps mean
accumulation at **AUC 0.5935**; the best accumulator we found (a tail-count
statistic the cap does not cover) reaches **0.6261**. Either way, **no
strategy in a 1,274-cell scan reaches a POOLED 0.70** (per-seed maxima do
reach 0.70–0.76; see §3.2). And at the full 10 seeds the
reference-set repair delivers **nothing**: budget-matched **−0.0013, 5/10,
p = 0.9238**, with neither arm's own AUC distinguishable from chance
(§2.2; the repaired interval also reaches 0.5395). One hypothesis
survives: a **matched filter against the attack's known algebraic form**,
which projects onto a direction rather than averaging over heterogeneity. It
cannot be tested from stored data. If it fails, the honest contribution is
the **impossibility curve**, which the literature arm finds is unpublished.

---

## 1. The setting, stated exactly

| | |
|---|---|
| clients | 50, 10 sampled per round, 500 rounds |
| data | CIFAR-10 with real human label noise (`cifar10n`, "worst" label set) |
| heterogeneity | Dirichlet split, **alpha = 1.0, never varied** (see §10.1) |
| adversaries | 20% Byzantine, **persistent** |
| model | `cifar_cnn`, **d = 1,147,466 parameters** (measured: `sum(p.numel() for p in CIFARCNN().parameters())`; no projection key is set in these configs) |
| attack | ALIE, `u = delta − z·sigma_hat`, at z = 1 (campaign dose), z = 5 and z = 10 |
| aggregation | trust-weighted, backoff policy s=1.0, p_min=0.05, theta_low=0.0 |

**Persistent adversaries, full-population check.** The three result trees hold
**172 runs**. **162** carry `byzantine_00…09` as the Byzantine set; the other
**10** are `byzantine_fraction = 0.0` clean cells with no attackers. So the
set is identical in every attack run — checked over all 172, not sampled.

**Attack magnitude, measured.** `alie_perturbation_ratio`, recorded by the
production attack code (`projection_independent.py`), over 7,058 attacker
rows per arm **at 7 seeds**: median **0.17627**, mean **0.1762**, min
0.0841, max **0.251988** (repair arm; the published arm's 7-seed max is
0.254047 — they are different arms, not a discrepancy). **At the full 10
seeds the max is 0.266824 (repair) / 0.271242 (published).** The attack
changes an update by about **17.6%** of its magnitude — and honest clients
already differ from each other by more.

---

## 2. Three established results this project starts from

### 2.1 The per-round information ceiling

Scoring every recorded per-client signal as a detector in its own right,
within round, on the rows BVD scored. **Seed counts differ between rows and
are stated.** Ported to `experiments/verify_signal_ceiling.py` on
2027-01-02 with 16 tests; reproduce with
`python3 -I experiments/verify_signal_ceiling.py` (ALL ANCHORS REPRODUCED).

| dose | seeds | best deployable signal | BVD published | BVD repaired | headroom | captured |
|---|---|---|---|---|---|---|
| **z=1** | **10** | **0.5496** (`update_norm`) | **0.5025** | **0.5331** | **0.0471** | **65%** |
| **z=10** | 10 | 0.9396 (`cosine_vs_simple_mean`) | 0.7289 | 0.9399 | **0.2107** | 100% |
| *z=1 (superseded, 7 seeds)* | 7 | *0.5692* | *0.5166* | *0.5339* | *0.0526* | *~33%* |
| *z=10 (superseded, 7 seeds)* | 7 | *0.9406* | *0.7254* | *0.9382* | *0.2152* | *~99%* |

> ### Correction, 2027-01-02: the z=1 row moved when the port ran at 10 seeds
>
> The scorer is now committed and every figure above is reproducible. Two
> things came out of porting it.
>
> **The z=1 row was a 7-seed figure and does not survive the full sample.**
> Ceiling **0.5692 → 0.5496**, BVD published **0.5166 → 0.5025**, headroom
> **0.0526 → 0.0471**, captured **~33% → 65%**. The z=10 row reproduces
> *exactly* (0.9396 / 0.7289 / 0.2107) because it was always 10 seeds.
> The conclusion is unchanged and slightly strengthened: the z=1 ceiling
> is **lower** than published, so there was even less for the repair to
> win. The captured share rose only because its denominator shrank — the
> absolute gain is 0.0306, and the paired test on the arms still returns
> −0.0013, p = 0.9238.
>
> **The ceiling is the PUBLISHED arm's, not the max of the two.** Headroom
> means "what BVD as published had available", so the reference point must
> come from the arm it ran in. Measured, the two arms' ceilings differ by
> **0.0078** at z=10 (0.9396 against 0.9474) because the repair changes
> which client-rounds get scored; taking the max would fold an arm's own
> gain into its own headroom. `test_headroom_uses_the_published_arms_ceiling_not_the_max`
> pins this.
>
> **What "deployable" excludes, and why** — each reason is in the code and
> a test requires one: `num_examples` (**0.9572, identical at z=1 and
> z=10** — no attack-strength signal can be dose-invariant; it names the
> attacker partitions), `cosine_vs_weighted_mean` (circular: the weights
> come from trust, which the detector drives), and the three `bvd_*`
> fields (the detector cannot bound itself). Without those exclusions the
> "ceiling" is 0.9572 at both doses, which measures the leak, not the
> signal.
>
> **Estimand note.** BVD here is 0.5025 *within round*, not the 0.4989 /
> 0.5080 whole-pool figures in §2.2. Different stratification, different
> number; do not subtract across the two. **The repair worked — it simply
> had almost nothing to win at z=1.** Only the available headroom differs,
> by 4.5×.

### 2.2 The repair delivers nothing — now at the full 10 seeds

Both arms re-run under determinism-fixed code, differing by exactly one flag
(`--bvd-reference-all-sampled`; verified: exactly 2 config keys differ, that
flag and `output_dir`).

| metric | n=7 (revision 1) | **n=10 (final)** | positive | exact p | floor |
|---|---|---|---|---|---|
| **budget-matched** | +0.0081, 5/7 | **−0.0013** | 5/10 | **0.9238** | 0.0020 |
| matched-identity | +0.0029, 2/7 | **−0.0042** | 3/10 | 0.7051 | 0.0020 |
| whole-pool | +0.0175, 4/7 | **+0.0092** | 4/10 | 0.5195 | 0.0020 |
| dead ties dropped | +0.0099, 4/7 | **+0.0025** | 6/10 | 0.8105 | 0.0020 |

**Two of the four metrics flip sign on the full data.** The mean falls toward
zero as seeds are added — what you expect if the true effect is zero and seed
1 was an outlier.

Per seed:

| seed | repaired | published | whole-pool | matched | budget |
|---|---|---|---|---|---|
| 1 | 0.6101 | 0.5156 | +0.0945 | +0.0805 | +0.0673 |
| 2 | 0.5135 | 0.4812 | +0.0324 | −0.0097 | +0.0287 |
| 3 | 0.5037 | 0.5129 | −0.0092 | −0.0346 | −0.0479 |
| 4 | 0.4789 | 0.4932 | −0.0143 | −0.0197 | −0.0400 |
| 5 | 0.5462 | 0.5316 | +0.0147 | −0.0036 | +0.0435 |
| 6 | 0.5066 | 0.4902 | +0.0164 | +0.0101 | +0.0017 |
| 7 | 0.5112 | 0.5234 | −0.0121 | −0.0026 | +0.0036 |
| **8** | **0.4839** | 0.5053 | −0.0215 | −0.0663 | −0.0535 |
| **9** | **0.4618** | 0.4695 | −0.0077 | +0.0046 | −0.0002 |
| **10** | **0.4644** | 0.4659 | −0.0015 | −0.0010 | −0.0157 |

**Seeds 8, 9 and 10 all score below 0.5 on the repaired arm.**

**The floor is now 0.0020**, so the exact test *can* reach significance and
does not.

**How well powered, precisely.** The n=10 MDE is **0.0396**. It is smaller
than the z=10 effect (+0.2650), smaller than a 0.05 lift, and **smaller
than the 0.0526 headroom §2.1 puts on this dose** — so a repair that
delivered its full headroom would have shown up here. It is **larger than
the 0.0173 the repair actually captured**, so against the effect really on
the table the test cannot resolve it. So this is a well-powered null
*against an effect worth acting on* and an underpowered one *against the
effect that was really on the table*. **Correction (revision 4):
revisions 2-3 of this section said the MDE was "larger than"/"above" the
0.0526 headroom. 0.0396 < 0.0526; it is below it. Only the comparison
against 0.0173 carries the underpowered reading.** Both statements are
true and the second is the honest caveat. To detect 0.03 needs 16 seeds; 0.05 needs 8;
0.10 needs 4.

**Neither arm is distinguishable from chance** (whole-pool AUC, one per
seed — a different estimand from the budget-matched contrast above, so
their difference is the pooled +0.0092, not −0.0013)**:**

| arm | mean AUC | sd | 95% CI |
|---|---|---|---|
| repaired | **0.5080** | 0.0440 | **[0.4766, 0.5395]** |
| published | **0.4989** | 0.0225 | **[0.4828, 0.5150]** |

Both intervals contain 0.5 and both means sit within 0.008 of it. **That
is "not distinguishable from chance", not "at chance":** the repaired
interval also reaches 0.5395, which would be a usable detector. The data
excludes neither.

### 2.3 refall changes the verification budget — a confound favouring the repair

`sum(num_verified)` drops to **67–75%** of the published arm's (seed 1: 744
vs 1055); 0 of 10 pairs break this. The published arm carries **952 of
7,565** rows (**12.58%**) with `bvd_max_z` exactly 0 — of which **928** are
cohort-1 rows where leave-one-out degenerates, and 24 are not. *(These are
**7-seed** counts. At the full 10 seeds: **1,346 of 10,821 = 12.44%**, of
which 1,312 are cohort-1 and 34 are not. The share is stable; the counts
are not.)* Ties pull AUC
toward 0.5, penalising the published arm. Removing them from both arms cuts
the n=7 whole-pool gap from +0.0175 to +0.0099 — about **44%** of the
apparent gain was dead ties, not separation.

The matched-identity restriction does **not** fix this: it drops 31.9% of
published rows against 6.2% of repaired, and survivors still differ in mean
cohort (3.465 vs 3.049) — **7-seed figures; at 10 seeds 31.85% / 6.07% and
3.451 / 3.055**. Only the budget-matched cell is confound-free.

> **RESOLVED 2027-01-01 — the definition is now executable.** Revision 2
> quoted this number from an ad-hoc script that no repo file contained, and
> three readings of the same English sentence gave −0.0013, −0.0018 and
> +0.0003 — the last flipping the sign. That broke this project's own "never
> a hand-made copy" rule on its headline number.
>
> It is now `verify_detector_cohort.arm_contrast(doc_a, doc_b, "budget")`,
> with `scored_rows` and `equal_cohort_rounds` beside it and 13 tests in
> `src/tests/test_arm_contrast.py`. From the command line (revision 4):
> `python3 -I experiments/verify_detector_cohort.py --arm-contrast
> results/z1_repair_20261231T090919Z
> results/z1_published_20261231T090919Z`. Run through that code the ten
> seeds give
> **−0.0013, sd 0.0398, 5/10, p 0.9238, floor 0.0020** — reproducing the
> figure quoted throughout. The other readings were other definitions, not
> other answers. **Quote only what `arm_contrast` returns.**

---

## 3. The decisive negative: averaging saturates

### 3.1 The question

The per-round ceiling (0.569) is a **per-round** ceiling. Attackers persist
500 rounds; each client is sampled about 100 times (min 69, median 99–101,
max 125). If per-round noise were independent, evidence would grow like √T.
That was the leading hypothesis.

### 3.2 The measurement

Best leak-free multi-round statistic (`cosine_vs_simple_mean`,
count-in-top-decile), z=1 repair arm, 7 seeds, **pooled**:

| T | 5 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|---|---|---|
| AUC | 0.4945 | 0.4848 | 0.5382 | 0.5474 | 0.5681 | 0.5752 | 0.6050 | 0.6249 | **0.6261** |

Growth exponent `p`: **+0.41** (update_norm leak-free at 10 seeds; was
+0.33 at 7), **+0.35** (update_norm raw; was +0.20). √T would be +0.50.

**No strategy reaches pooled AUC 0.70, 0.80 or 0.90 at any T.** A full scan
of **14 signals × 7 accumulators × 13 values of T = 1,274 cells**, of which
**1,270 scored** (4 return no AUC because a class is empty at T=1). Maximum
oriented pooled AUC **0.6112** at 10 seeds (`bvd_sigma_sq`, `cusum_z`,
T=500); it was 0.6261 at 7 seeds. **Cells at or above 0.70: 0. Above 0.80:
0. Above 0.90: 0** — a count over every scored cell, not a sample
(`python3 -I experiments/verify_accumulation.py --full-scan`). **"Pooled" is
load-bearing:** per-seed maxima reach 0.7238, 0.7575, 0.7087 and 0.7000 — the
pooled figure is the right summary because effective units are 10 vs 40 (§8),
but the claim is about the pooled statistic, not about every seed.

### 3.3 Best accumulation per signal (T=500, leak-free)

`cov` is the signal's row coverage — `bvd_*` fields are scored on a minority
of client-rounds and are **not** directly comparable to the 100%-coverage
signals.

| signal | cov | best statistic | AUC | per-round | lift | per-seed spread |
|---|---|---|---|---|---|---|
| `cosine_vs_simple_mean` | 100% | count_topdec | **0.6261** | 0.5391 | +0.0870 | 0.4088–0.7238 |
| `cosine_vs_clean_oracle_mean` | 100% | count_topdec | 0.6186 | 0.5331 | +0.0856 | 0.3550–0.7087 |
| `bvd_max_z` | **15.7%** | count_topdec | 0.5986 | 0.5035 | +0.0951 | 0.4025–0.6813 |
| `update_norm` | 100% | mean_dev | 0.5910 | 0.5376 | +0.0534 | 0.4700–0.6650 |
| `bvd_behavior_score` | **14.8%** | median_z | 0.5893 | 0.5368 | +0.0525 | 0.4662–0.6635 |
| `bvd_raw_dist` | **15.7%** | count_topdec | 0.5794 | 0.5230 | +0.0564 | 0.4412–0.6875 |
| `pretrain_loss_var` | 100% | median_z | 0.5668 | 0.5233 | +0.0435 | 0.4900–0.6325 |
| `memorization_gap` | 100% | median_z | 0.5595 | 0.5211 | +0.0384 | 0.4775–0.7000 |
| `small_loss_fraction` | 100% | mean_dev | 0.5559 | 0.5347 | +0.0212 | 0.4400–0.6900 |
| 5 others | 100% | various | 0.5136–0.5659 | — | ≤+0.052 | straddles 0.50 |

**Why §3.3's per-round column (0.5376, 0.5391) differs from §2.1's ceiling
(0.5692):** they are different definitions of the same idea. §2.1 is the
forensic arm's within-round AUC on the rows BVD scored; §3.3 is the
measurement arm's per-round z-score pooled across all rows, used as the
baseline for its own lift column. Both are internally consistent; the lift
figures are computed against §3.3's own baseline. Decomposed, the path is
0.5692 → 0.5671 → 0.5453 → 0.5376 across stratification, tree and
residualisation. **Do not subtract a number in one column from a number in
the other.**

### 3.4 Why mean-type accumulation saturates — the mechanism

Variance decomposition of the per-round statistic, `update_norm`:

| quantity | leak-free (10 seeds) | raw (10 seeds) | *leak-free (7)* | *raw (7)* |
|---|---|---|---|---|
| Δ (attacker − honest offset, z-units) | **+0.0749** | **+0.1529** | *+0.1392* | *+0.2186* |
| σ²_w (within-client, round-to-round) | 0.7581 | 0.7406 | *0.7609* | *0.7417* |
| **σ²_b (between-client heterogeneity)** | **0.1778** | **0.1927** | *0.1732* | *0.1877* |
| predicted asymptote `Φ(Δ/√(2σ²_b))` | **0.5500** | **0.5973** | *0.5935* | *0.6394* |
| measured at T=500 | 0.5466 | 0.5971 | *0.5857* | *0.6362* |

> ### Ported 2027-01-02, and the sample changed the numbers
>
> `scratchpad/mr/{extract,multiround,growth}.py` are now
> `experiments/verify_accumulation.py` with 28 tests. **Restricted to
> seeds 1–7 the port reproduces all ten published cells exactly**
> (`--seeds 1,2,3,4,5,6,7` → ALL ANCHORS REPRODUCED), which is what shows
> it is the same computation and not a look-alike. The published figures
> were a 7-seed sample of this same tree; the 10-seed columns above are
> the current sample.
>
> **The conclusion is unchanged and strictly stronger.** √σ²_b / Δ is
> **0.422 / 0.0749 = 5.6** at 10 seeds against 0.416 / 0.139 = 3.0 at 7.
> The attack offset is *smaller* relative to honest heterogeneity than
> published, so accumulation saturates further below usefulness, not
> closer to it. Prediction still tracks measurement closely: 0.5500
> against 0.5466 leak-free, 0.5973 against 0.5971 raw.
>
> **Autocorrelation of the per-round residual** (`update_norm`,
> leak-free, 10 seeds): lag-1 median **+0.1348** attacker / **+0.1658**
> honest; lag-5 **+0.0667** / **+0.0998**. Rounds are close to
> independent, which is the assumption the 1/n term rests on. Prediction matches
measurement to 0.008 and 0.003.

**In plain words.** Averaging over rounds cancels the *round-to-round* noise
(σ²_w). It cannot cancel σ²_b — every honest client has permanently different
data and therefore a fixed personal offset. The spread of those offsets is
**√0.1778 = 0.422**, *5.6 times* the attack's offset of 0.0749 at 10 seeds
(it was 3.0× on the 7-seed figures). Average for a
million rounds and the attacker is still inside the honest cloud.

> **SCOPE — this is the correction that matters most.** The asymptote is
> derived for **mean-type accumulators**, and it is per-signal: `update_norm`
> 0.5935, `cosine_vs_simple_mean` 0.5833, `bvd_max_z` 0.5318. The best
> measured accumulator, `count_topdec`, is a **tail-count statistic the model
> does not cover**, and at 10 seeds it reaches 0.5736 against a mean-type
> asymptote of 0.5500 (0.6261 against 0.5935 at 7 seeds) — **above** both relevant
> asymptotes. So σ²_b caps *averaging*, not *all accumulation*. The
> operative empirical bound is the scan result: **nothing in 1,274 cells
> reaches a pooled 0.70.** Revision 1 stated the 0.5935 figure as a cap on "any
> averaging scheme" and then used the uncapped version to retire seven
> detector families; that was wrong, and §4 is re-graded accordingly.

### 3.5 Autocorrelation is not the cause

Lag-1 autocorrelation of the per-round residual, median over clients:

| signal (leak-free) | attacker | honest | lag-5 (all) |
|---|---|---|---|
| `update_norm` | +0.1282 (n=70) | +0.1663 (n=280) | +0.0906 |
| `cosine_vs_simple_mean` | +0.1704 | +0.2105 | +0.1323 |
| `bvd_max_z` | −0.0231 | −0.0190 | −0.1023 |

**Inferred:** ρ ≈ 0.15–0.21 costs roughly 25–35% of effective sample size.
That rescales n; it cannot create a ceiling.

### 3.6 Positive control — the pipeline is not broken

Same code on the z=10 arm (10 seeds, 50,000 rows), leak-free,
`cosine_vs_simple_mean` count_topdec: per-round **0.7957 → 0.9648 at T=500**.
**For that series** the crossings are **0.7 at T=5 (0.7432), 0.8 at T=10
(0.8110), 0.9 at T=40 (0.9358)**. Raw reaches 1.0000. *(Revision 1 quoted
25/40/50, which are the crossings for the `bvd_raw_dist` / `bvd_sigma_sq`
series — a different signal.)* *Caveat: that cell also carries the `kets`
instrument, so it is a two-change comparison against the z=1 cell, not a
clean dose-only contrast.*

### 3.7 Geometry — a ~1% magnitude change, no visible coherence

- **Magnitude:** `update_norm` median 1.04085 (attacker) vs 1.03023
  (honest) — ratio **1.0103**; per-round effect +0.2466 z-units.
- **Direction:** `cosine_vs_simple_mean` 0.998668 vs 0.998700 — ratio
  **1.0000**; effect −0.2547 z-units. Neither dominates.
- **Within a client** the perturbation is largely coherent:
  `alie_dc_energy_fraction_mean` median 0.673, `alie_pert_cv_mean` 0.728.
- **Attacker–attacker agreement does not reliably exceed honest–honest.**
  Pooled correlation of deviation-from-round-median: att-att −0.0043 vs
  hon-hon −0.0326 for `update_norm` (difference **+0.0283**, over 315 att-att
  and 5,454 hon-hon pairs); cosine +0.0061. **Per seed the sign flips** —
  att-att runs −0.0828 to +0.0667, min/max computed.

**No collusion signature is visible in the recorded scalars at this dose.**
That is weaker than "there is none": this is a scalar
deviation-from-round-median proxy, and centring on the round median induces a
shared negative component in every pair class. True pairwise cosines between
individual clients are not stored. §10 measurement 2 settles it directly.

---

## 4. What this rules out — re-graded

Revision 1 presented this table as measurement. It is a mix. Each row is now
labelled, and the reason given is the one that actually applies.

| approach | status | evidence |
|---|---|---|
| **BVD** (spatial, distance-to-median per block) | **MEASURED dead** | 0.5339 repaired per-round; 0.5986 accumulated |
| **KeTS** (temporal, drift vs own history) | **MEASURED dead** | `experiments/verify_kets_detector.py`, pre-registered (`PREREGISTRATION.md` B12, 2026-12-26), exits 0: **KeTS d 0.5423, cosine 0.5597, L2 0.5422 at gap 1** (2,016 attacker / 8,107 honest rows); pooled over all gaps **0.5163**; **flat in gap** (0.5423 / 0.5151 / 0.5330 / 0.5328 / 0.5176). *Revision 1 gave the wrong reason — "same family, inherits σ²_b" — while the repo held this stronger pre-registered evidence* |
| **FLDetector-style** temporal-drift prediction | **MEASURED by proxy** | the KeTS measurement above scores exactly "temporal drift vs own history" |
| **CUSUM** on these features | **MEASURED dead** | `cusum_z` is one of the 7 accumulators in the 1,274-cell scan |
| **SPRT / e-values** on these features | **INFERENCE** | not among the 7 accumulators; the σ²_b argument applies to their mean-type form only |
| **Reputation / trust** over long horizons | **INFERENCE** | no direct measurement; plausible by family resemblance to the accumulators tested |
| **Spectral / SBM** community detection | **PROXY ONLY** | §3.7 uses scalar deviation correlations, not true pairwise cosines |
| **Per-round RMT** | **CALCULATION** | see §6.1; not a measurement, and revision 1's version used the wrong d |

---

## 5. The one live hypothesis: a σ̂-matched filter

### 5.1 What it is

The attack has a **known algebraic form**: `u = δ − z·σ̂`, a **signed** shift
proportional to the client's own per-coordinate standard deviation. Every
signal we record is a **magnitude** statistic — a norm or a distance — and to
all of them `+σ̂` is indistinguishable from `−σ̂`. That is discarded
information.

The filter is the Neyman–Pearson test for a known signal in noise:

```
s_c = ⟨Σ⁻¹ r_c , σ̂_c⟩ / √(σ̂_cᵀ Σ⁻¹ σ̂_c)
```

`r_c` is client c's residual from the round reference, `Σ` the across-honest
covariance. Degenerate form, needing no covariance estimate:
`ρ_c = corr_j( r̄_{c,j} , σ̂_{c,j} )` across coordinates j. Under attack
E[s] is negative; under honest behaviour ~0. **σ̂ is estimable from the
client's own ~100 recorded updates — the client need not report it.**

### 5.2 Why it could escape the σ²_b trap

It does not average heterogeneity away; it **projects onto a direction
heterogeneity may not occupy**. And d = 1,147,466 coordinates become
replicates rather than a curse: the standard error of a Pearson correlation
over the full parameter vector is **0.00093**.

### 5.3 Its assumptions — both of which can kill it

1. **Honest across-client heterogeneity must not itself align with σ̂.** This
   may fail: honest gradient means and gradient standard deviations are both
   large in the same layers. Whitening or per-block standardisation is the
   mitigation. **Untestable from stored data.**
2. **Coordinates must not be so correlated that 1.1M is effectively 10³.**
   The SE above assumes independence. Block-bootstrapping by layer gives the
   honest figure; this is why §10 measurement 1 specifies it.

**This is a hypothesis, not a finding.** Calling it "the only handle left"
(revision 1) overstated: the influence-function space is unexplored rather
than excluded — the literature search returned nothing across ~8 queries,
which is absence of evidence.

### 5.4 Dose and duration are interchangeable — the design consequence

Per-round AUC 0.5692 is d′ = 0.2466; the z=10 arm reaches d′ = 2.194, a
factor of **8.9**. About 80 *independent* rounds would buy the same factor.
But §3.4 shows the rounds are not independent in the way that matters.
**A filter that raises the per-round d′ converts directly into detection;
more rounds do not.**

---

## 6. Mathematics and physics: what to use, what to drop

| domain | verdict | role |
|---|---|---|
| **Signal detection theory** — Neyman–Pearson, matched filtering, whitening | **BUILD** | the only branch using the attack's known shape |
| **Random-effects / variance components** | **already paid off** | produced §3.4; keep as the design calculator — *and extend it to tail statistics, which it currently does not cover* |
| **Robust high-dimensional statistics** — filter algorithms, breakdown point, `O(σ√ε)` dimension-free error | useful, **wrong goal** | makes the attack *harmless*; never identifies *who*. At ε = 0.2 we are inside the breakdown point, so mitigation is achievable today |
| **Random matrix theory** — Marchenko–Pastur, BBP | dead per-round, **keep as calculator** | predicts the dose at which a spike detaches. Live only on the *accumulated* matrix (n = 50–100, not 10) |
| **Sequential analysis** — SPRT, CUSUM, e-values, confidence sequences | **CUSUM measured dead; the framework is not** | anytime-valid inference remains the right *error-control* wrapper for whatever statistic replaces the current ones |
| **Statistical physics** — replica, SBM thresholds, hard phase | a map, not a detector | one week of threshold calculation to know whether to stop |
| **Optimal transport / information geometry** | mostly dead | Wasserstein between 1.1M-dim distributions from ~100 samples has rate n^(−1/d). Tractable degenerations collapse into §5 |
| **Topological data analysis** | dead | persistent homology on a 50-node cloud whose only structure is one clique; TDA finds shape, we have a mean shift |
| **Quantum formalisms** | **not applicable** | quantum hypothesis testing reduces to classical Neyman–Pearson for classical data. No advantage to claim |

### 6.1 The per-round RMT numbers — corrected

**d = 1,147,466**, n = 10 ⇒ **γ = d/n = 114,747**. BBP population-spike
threshold **√γ = 338.7** (γ^(1/4) = 18.40 in the additive/rectangular
parameterisation). The attack's energy ratio from a 17.6% norm change is
**0.383** — two to three orders below threshold. *(Revision 1 used d =
150,000, giving γ = 15,000 and √γ = 122.5. The error was 7.6× and it made the
gap look smaller than it is.)* The literature is explicit that the exact
normalisation is contested, so treat the gap as order-of-magnitude. With 10
vectors in 1.1M dimensions there is no bulk to detach from; the sample
covariance is rank-9.

### 6.2 Accumulated spectral detection — second-order, not first

P(a given pair co-sampled in a round) = **0.0367**, giving only **18.4
co-sampled rounds per pair** — thin for pairwise similarity. Build similarity
against a *common reference* (the global model trajectory) instead, needing
no co-occurrence and using all ~100 observations per client. *Nuance:*
unequal community sizes (10 vs 40) can make detection possible **below** the
symmetric Kesten–Stigum threshold, so do not declare impossibility from the
symmetric formula. Needs §5 to supply a good per-round edge weight first.

---

## 7. Where this sits in the published literature

> **VERIFICATION STATUS, READ FIRST.** Only six items below were fetched and
> read: arXiv **2612.34076**, **2512.12617** (abstract + full HTML),
> **2509.08089**, **2509.08746**, **2611.10898**, and the **NeurIPS page for
> Errami et al.** Everything else — including page ranges, DOIs and
> verbatim-looking quotations — comes from search summaries. **Verify any
> other citation before it enters a thesis.** The items most load-bearing and
> least verified are flagged ⚠ inline.

### 7.1 The nearest published work

- **Errami, El Hammouti, Bergou, "Stress-Testing Byzantine Defenses under
  Data Heterogeneity"**, NeurIPS 2025 workshop *Reliable ML from Unreliable
  Data*. https://neurips.cc/virtual/2025/125271 — *NeurIPS page fetched.*
  Claims non-IID gives adversaries "a larger leeway for model poisoning" and
  current defences a "false sense of security". FMNIST/SVHN/CIFAR-10 at
  Dirichlet β = 0.3 and 0.5; recalibrates ALIE and IPM to non-IID benign
  variance; best Top-1 under calibrated attack ≤ 24% (β values and 24% from
  snippets of the OpenReview PDF, behind a browser check). **It recalibrates
  attacks *upward*; it never sweeps downward.**
- **Fenaux, Wang, Yan, Chung, Kerschbaum, "Hammer and Anvil"**,
  arXiv:2509.08089 — *abstract fetched, no venue listed.* Taxonomises attacks
  by deviation from the benign mean: large-deviation → "Type 1 / The Anvil"
  (outlier detection + robust aggregation); **small-deviation → "Type 2 / The
  Hammer"**. Ready-made vocabulary for why geometric detectors fail at 17.6%.
  *Despite "Theory" in the title the abstract shows no theorem; full PDF not
  read.*
- ⚠ **Liu et al., GAS**, ICML 2023, PMLR v202 — names gradient heterogeneity
  and dimensionality as root causes. *Snippet only.*

### 7.2 Best-performing defences, and what they assume

- ⚠ **NNM**, Allouah et al., AISTATS 2023, PMLR 206:1232–1300 — each vector
  replaced by the mean of its n−f nearest neighbours, then any robust rule.
  **An aggregation fix, not a detector** — cannot be compared on AUC.
  *Page range from a snippet; not fetched.*
- ⚠ **ARC**, ICLR 2025, arXiv:2405.14432 — *snippet only.*

### 7.3 The measurement-hygiene gap — direct support for our critique

⚠ **Zhang et al., "SoK: Benchmarking Poisoning Attacks and Defenses in FL"**,
arXiv:2502.03801: *"ALIE performs well on MNIST but poorly on CIFAR-10 due to
the small attack hyper-parameter values from the z_max estimation… z_max
requires manual fine-tuning for stronger attack impact."* **Not fetched — and
the whole "papers may report success against a weak dose they never measured"
argument rests on it. Fetch this before citing it.** ⚠ FedSECA
(arXiv:2411.03861) reportedly abandons the z_max formula, setting z_max =
1.0 + δ against an undefended baseline. *Snippet.*

### 7.4 Is there a published limit? No credible one.

- ⚠ **Allouah, Guerraoui, Gupta, Pinot, Rizk**, "Robust Distributed Learning:
  Tight Error Bounds and Breakdown Point under Data Heterogeneity", **NeurIPS
  2023** — under (G,B)-gradient dissimilarity the breakdown point is
  **1/(2+B²)**, below the classical 1/2, proved tight. **Bounds how *many*
  attackers can be tolerated, not how *small* an attack can hide.** *Not
  fetched, despite being reading item #2 — fetch it.*
- **Xiang, Ioannidis, Yeh, Joe-Wong, Su**, arXiv:2611.10898, NeurIPS 2026 —
  *abstract fetched.* Information-theoretic lower bound for
  Byzantine-resilient ERM under heterogeneous clients, for *learning error
  under DP*, not detection. A mimicry construction appeared in a snippet;
  **bound verified, construction not.**
- ⚠ **Zhu, Wang, Pang, Wang, Jiao, Song, Jordan**, AISTATS 2023 — lower
  bounds from robust mean estimation; trimmed mean loses an extra √d.
  *Snippet.*

**The one paper claiming our exact threshold, and why not to cite it.**
*"Spectral Sentinel"*, Animesh Mishra, arXiv:2512.12617, **preprint, no
venue — full HTML read.** Theorem 3 asserts a phase transition at **σ²f² =
0.25** above which "no algorithm can reliably distinguish Byzantine attacks
from honest heterogeneity". Problems found in the text:

1. The threshold is **0.25** in Theorem 3 and §VIII-D but **0.20** in §IX.
2. The proof is a sketch deferring to "information-theoretic bounds".
3. **Table I reports σ²f² between 0.0026 and 0.0556 — the experiments never
   approach 0.25.**
4. §IX-A claims DP noise enables detection "beyond the fundamental phase
   transition boundary" (to 0.35), **contradicting** Theorem 3.

Also not comparable: with f = 0.2, σ²f² = 0.25 requires σ² = 6.25, a
different parameterisation from our ratio of 0.176. **A claim, not a result.**

⚠ **The lineage to borrow instead** (all snippet-level, none fetched):
Baik–Ben Arous–Péché (2005); **Perry, Wein, Bandeira, Moitra**, *Annals of
Statistics* 2018, doi:10.1214/17-AOS1625 — above a critical spike strength
the top eigenvalue reveals the spike, below it carries no information;
Bloemendal–Virág arXiv:1011.1877/1109.3704; **Diakonikolas et al.**, ICML
2017, arXiv:1703.00893 — the spectral filter recipe. **Perry et al. is the
formal backbone of §7.8.2 and §11 and has not been read. Read it first.**

### 7.5 Sequential detection in FL — and why it is now measured dead here

- **ADAPT** — Deressa & Hasan, arXiv:2612.34076 — *abstract fetched,
  preprint.* CUSUM window with drift allowance; beats FLTrust by 2.76–5.22 pp
  final accuracy over three 100-round schedules. **Targets *non-stationary*
  adversaries — detecting *changes*.** Our ALIE attacker is **stationary**:
  no change point exists. Its useful contribution is **negative**: detection
  probability ≤ false-alarm probability + P(query ≥1 affected client), which
  at 10/50 sampled is structurally tight. **Also uses labeled reference
  examples from the evaluation split.**
- ⚠ **FLDetector** — Zhang, Cao, Jia, Gong, KDD 2022, arXiv:2207.09209. The
  canonical "temporal drift vs own history" detector and **the one to beat** —
  and §4 now has a pre-registered measurement of that family. Reported
  failure modes come from *competing* papers; discount accordingly.
  *Not fetched.*
- ⚠ **FLANDERS** — arXiv:2303.16668, IEEE TIFS. Matrix-autoregressive
  forecast, flag residual outliers. **Explicitly scoped to "extreme model
  poisoning".** *Quoted scope from a snippet; not fetched.*
- ⚠ **FedGT** — arXiv:2305.05506. Per-client log-likelihood ratios from noisy
  group tests — right object, single round. *Snippet.*
- ⚠ **FLEX** — Page–Hinkley + EXP3. *Known only as a citation inside ADAPT;
  primary source not located.*

### 7.6 Sidestepping geometry — what each assumes

⚠ *Every row below is snippet-level except where noted.*

| approach | work | server must have | realistic? |
|---|---|---|---|
| Server root/proxy data | **FLTrust**, NDSS 2021, arXiv:2012.13995 | clean root dataset (~100 examples) | **Partly.** An unrepresentative root set **penalises benign clients with different-but-valid distributions** — it converts heterogeneity into false positives. Weakest exactly in our α=1.0 regime |
| Contribution evaluation / Shapley | FedSV arXiv:2502.17526; arXiv:2403.07151; arXiv:2508.21261 | validation set, many coalition re-evaluations | **No, at scale.** And attackable — **ACE**, arXiv:2405.20975 |
| Influence functions | **search returned nothing** | — | **Unexplored.** Closest: FLForensics arXiv:2407.07221 |
| Reputation over long horizons | FLARE arXiv:2511.14715; R2CFL arXiv:2608.08574 | nothing extra | **Cheap but broken by adaptive attackers** — §7.7 |
| Cryptographic attestation / ZKP | zkFL arXiv:2310.02554; ByzSFL arXiv:2501.06953 | proofs of correct computation | **Proves the wrong thing.** A ZKP attests the client ran the stated computation; it cannot attest the *data* was honest. An ALIE attacker running the protocol faithfully passes every proof. **Structurally cannot solve this** — the argument is self-contained and does not depend on the unfetched citations |
| TEE | DarKnight (named only) | trusted hardware everywhere | same limitation plus a hardware root of trust. **Search returned essentially nothing for 2024–26** |
| Redundancy / coded computing | **DRACO**, ICML 2018; arXiv:2401.02380 | data shareable between workers | **No, for FL** — violates the privacy premise |

**The assumption to attack:** ADAPT-R and FLTrust both use labeled reference
examples. A detector needing none is a clean contribution.

### 7.7 Colluder coherence, and the adaptive-attacker counter

⚠ FedCut (arXiv:2211.13389, **authors not captured — verify**);
Representative-Attention Defense (arXiv:2505.10297) reports colluders
"exhibit systematically higher pairwise parameter similarity" — **directly
our hypothesis, and §3.7 finds no such signature in the recorded scalars**;
FLAegis (arXiv:2508.18737); Electronics 2026 doi:10.3390/electronics15173842,
whose coalition guarantee requires "the coalition contribution to the leading
eigenvalue [to] exceed the baseline heterogeneity noise floor" — **a
qualitative statement of exactly the threshold we measured, and at 17.6% it
is not met**. ⚠ Fung et al. arXiv:1808.04866 on the
similarity-vs-effectiveness trade-off.

**The counters to pre-empt:** **CHAMP / "Stealth by Conformity"**,
arXiv:2509.08746 — *fetched* — an adaptive attacker using aggregator feedback
to stay "within the main distribution", **+47.07% average attack success rate
across nine robust aggregation defences on two datasets** (the nine and the
two are not named on the abstract page). ⚠ **"Learning to Evade", Liu et
al., IEEE** — evasion as a POMDP with MCTS, dropping MNIST accuracy to
**26.64%** against MAB-RFL at 20% attackers. **No arXiv id, no venue, no
year — unresolvable as cited. Find it or drop it.**

### 7.8 Five claimable open problems

1. **The detectability curve** — detection quality as a continuous function
   of perturbation-to-heterogeneity ratio at fixed α. We have **three dose
   points available** (z=1, z=5, z=10 — see §10.2), which is a start, not a
   curve. *"Appears to be the first" is the right hedge.*
2. **A proved lower bound in the perturbation-to-heterogeneity ratio.**
   Nobody has written the two-point test "honest non-IID population vs the
   same population with f clients shifted by ε·‖g‖" and bounded the testing
   error. **The BBP apparatus is unused** — but read Perry et al. first.
3. **Sequential accumulation under partial participation.** No published
   SPRT/CUSUM detector for a constant-dose attacker whose per-round signal is
   sub-threshold — **and §3 now shows why, which is itself the result.**
4. **Detection without server-side labeled data under high heterogeneity.**
   The data-free detectors break under non-IID; the ones that work need the
   data. Nobody has closed that square.
5. **Colluder-coherence detection surviving an adaptive decorrelating
   attacker at low dose.**

### 7.9 Five papers to read in full

1. **Errami et al., NeurIPS 2025 workshop** — nearest neighbour; get the
   OpenReview PDF (`2i8VJWKbZM`).
2. **Allouah et al., NeurIPS 2023** — the only rigorous peer-reviewed
   heterogeneity limit. *"They bound the number of attackers; we bound the
   size of the attack."* **Not yet fetched.**
3. **Perry, Wein, Bandeira, Moitra, AoS 2018** — the template for the theorem
   §7.8.2 says nobody has proved. **Not yet fetched; highest priority.**
4. **Zhang et al., SoK arXiv:2502.03801** — the dose-hygiene argument rests
   on it. **Not yet fetched.**
5. **Deressa & Hasan, ADAPT** — closest sequential competitor.

Runner-up: **CHAMP**, as the adaptive-attacker stress test.

---

## 8. Coverage, and why pooled numbers are optimistic

- **z=1:** 2 trees × 10 seeds × 500 rounds × 10 sampled = **50,000
  client-rounds each tree** (the §3 accumulation analysis used the first 7
  seeds = 35,000).
- **Pooled client AUC at T≥25** (7-seed analysis): npos = 70, nneg = 280. At
  T=10 only 45 of 50 clients had been sampled in seed 1 → 65/246.
- **Effective independent units are 10 vs 40, not 70 vs 280** —
  `byzantine_00…09` are the Byzantine set in all 162 attack runs. The
  per-seed spreads in §3.3 are the honest measure of uncertainty.
- **Appearances per client over 500 rounds:** min 69, median 99–101, max 125.
- **Field coverage:** `bvd_max_z` / `bvd_raw_dist` / `bvd_sigma_sq`
  5,491/35,000 (**15.7%**); `bvd_behavior_score` 5,165 (**14.8%**); all other
  signals 35,000/35,000 (100%). Marked in §3.3.
- **"Best statistic" is a max over 98 strategies** with orientation fixed
  from the same data — both bias **upward**, strengthening the negative.
- **Residualisation removes only the *linear* `num_examples` component** and
  may remove genuine signal: the raw figure is an upper bound, leak-free
  the lower end. Both below 0.70.

---

## 9. Label leaks — fields that must never enter a detector

Full-population census, not sampling:

| field | evidence |
|---|---|
| `num_examples` | oriented AUC **0.9581** over all 35,000 rows (**7 seeds**; at 10 seeds the census is 10,041 attacker / 39,959 honest rows); reads **0.9572–0.9573 at BOTH z=1 and z=10** — no real attack signal behaves identically at 1× and 10×. Attackers hold **78.16** examples vs honest **82.32**. Constant within each run (sd = 0 in all 350 client-seeds); varies 1–3 between seeds. **Identity leak from the fixed Byzantine pool under one Dirichlet split** |
| `alie_perturbation_ratio`, `alie_pert_cv_mean`, `alie_pert_cv_min`, `alie_dc_energy_fraction_mean`, `poison_norm`, `attack_intensity` | present on **7,058/7,058 attacker rows and 0/27,942 honest rows** at 7 seeds, **10,041/10,041 and 0/39,959** at 10. They *are* the label |
| `cosine_vs_weighted_mean` (0.6075) | **circular** — its reference mean is built from trust weights the detector sets |

Fine for *characterising* the attack (§1's 17.6% comes from one of them);
**never for detecting it.**

---

## 10. The decisive experiment

### 10.1 What the logging change must actually be

> **Revision 1 specified a 256-dimensional random projection. That was
> wrong and self-defeating.** A random projection does not preserve
> per-coordinate σ̂, so `corr_j(r̄_{c,j}, σ̂_{c,j})` is not computable in the
> projected space at all, and "block-bootstrap by layer" needs original
> coordinates by definition. At 256 dimensions the SE of a correlation is
> **0.0629** against **0.00093** at full d — 68× worse. The hypothesis and
> the instrument contradicted each other.

**Do this instead — compute the statistic server-side and log the scalar.**
The server already receives every update; it can estimate σ̂_c from that
client's own history and form ρ_c without storing 1.1M floats:

1. Add `matched_filter_rho` to the detector's per-client signal record: the
   layer-wise correlation between the client's residual-from-reference and
   its own per-coordinate σ̂, accumulated online.
2. Log it **per layer as well as pooled**, so the layer block-bootstrap is
   possible without the raw vectors.
3. Additionally log, for a **subset of rounds** (say every 25th), the true
   pairwise cosines between sampled clients — 10×10 per logged round, trivial
   in size — which settles §3.7's coherence question directly rather than by
   proxy.
4. Log the projection of the round's attack-free reference onto its own
   leading eigenvector, to test §5.3 assumption 1.

This needs a change to `algo3_bvd_aggregation.py`, tests, and a reviewer —
not a new data format.

### 10.2 Seeds, effect size and the decision rule — fixed in advance

Revision 1 gave a decision rule with no numbers, which repeats the exact
mistake §2.2 documents. Using the **measured** sd of the budget-matched
difference at n=10, **sd = 0.0398**:

| lift to detect | seeds needed (80% power, α=0.05) |
|---|---|
| 0.03 | 16 |
| 0.05 | 8 |
| 0.08 | 5 |
| **0.10** | **4** |
| 0.15 | 3 |

**Pre-registered rule.** Run **10 seeds** — MDE 0.0396, and 10 matches the
campaign design. Declare:
- **Success** if the matched filter's per-round AUC exceeds BVD's by **≥
  0.10** AND the exact sign-flip test returns **p ≤ 0.05**. 0.10 is the
  smallest lift that would take the detector from 0.53 to a figure a
  schedule could act on.
  *A seed COUNT is not a substitute for the p-value:* the test is
  magnitude-weighted, so measured at equal magnitudes 9/10 positive gives
  p = 0.0215 but 8/10 gives **p = 0.1094**, and two different 8/10
  configurations give p = 0.0078 and p = 0.0234. Revision 2 wrote "≥8/10
  (p ≤ 0.0215)", conflating the two. Use the p-value.
- **Failure** if the lift is < 0.03, which 10 seeds can exclude.
- **Inconclusive** between, which triggers one extension to 16 seeds and no
  more.

**A third dose point already exists:** `results/atk_alie_v2_a10_twagg` holds
20 runs with `attack_intensities = [1.0, 5.0, 10.0]` and
`oracle_signal_history` present. The 40-round horizon is adequate for §2.1's
per-round quantity, **not** for §3's accumulation. Score z=5 per-round before
running anything new — it is free and turns two points into three.

### 10.3 What is not measurable from stored data

- Raw update vectors; per-coordinate perturbation direction; true pairwise
  cosines between individual clients.
- BVD per-block internals — only `bvd_max_z`, `bvd_raw_dist`,
  `bvd_sigma_sq`, no per-block arrays.
- Whether the attack direction aligns with the principal axis of honest
  heterogeneity.
- Whether a **contamination-robust wide centre** lifts z=1 above 0.53.
- Whether the attacker-contamination effect (+0.0631, permutation p = 0.0635)
  survives — needs ~20 seeds.
- **Any dependence on α.** Every result here is at **one Dirichlet draw,
  α = 1.0**, never varied. §7.6 argues FLTrust is weakest "exactly in our
  α=1.0 regime", so α is load-bearing and unexamined.
- **Any dependence on the 20% Byzantine fraction.** §6's robust-statistics
  claim ("at ε = 0.2 we are inside the breakdown point") depends on it, and
  `FINAL_POSITION.md` §4.4 already flags above-20% as untested.

---

## 11. The fallback is a result, not a failure

If the matched filter fails, the contribution becomes the **detectability
curve**: detection quality against perturbation-to-heterogeneity ratio, with
§3.4's variance decomposition as the explanation and the BBP/Perry apparatus
as the formal frame. **Concretely:** z ∈ {0.5, 1, 2, 5, 10} at 10 seeds each
— five points, of which z=1 and z=10 exist and z=5 exists at 40 rounds. That
is ~30 new runs at 68 min, about 34 hours. The literature arm found no
published version of this curve and no credible published threshold.

**The retarget if even that fails:** robust aggregation (§6) makes the attack
harmless at ε = 0.2 without identifying anyone. **State explicitly whether
the project's goal is mitigation or attribution** — they have different
answers, and robust statistics wins the first immediately.

---

## 12. Reproducible commands

```bash
cd /home/user/fl_adaptive

# The anchor. Run FIRST, every time, before quoting any number.
python3 -I experiments/verify_detector_cohort.py
#   -> ALL ANCHORS REPRODUCED, AUC all = 0.5151338623735111

python3 -I experiments/verify_auc.py            # dose anchors 0.5555 / 0.8486 / 0.9881
python3 -I experiments/verify_kets_detector.py  # §4's KeTS row: 0.5423 / 0.5597 / 0.5422
python3.13 experiments/analyse_overnight.py --all-probes

# Per-round information ceiling (§2.1) and multi-round accumulation (§3).
# These scripts live OUTSIDE the repo and will not survive the session.
S=/tmp/.../scratchpad/bvd ; SC=/tmp/.../scratchpad/mr
PYTHONPATH=. python3 $S/s6_ceiling.py
python3 -I $SC/extract.py results/z1_repair_20261231T090919Z    $SC/z1_repair.json
PYTHONPATH=. python3 -I $SC/growth.py   $SC/z1_repair.json   # §3.4
PYTHONPATH=. python3 -I $SC/geometry.py $SC/z1_repair.json   # §3.7
PYTHONPATH=. python3 -I $SC/coverage.py $SC/z1_repair.json   # §8, §9
```

> **ACTION REQUIRED.** `growth.py`, `multiround.py` and `s6_ceiling.py` are
> in a temporary directory, and §3.4 is the load-bearing result of this page.
> **Port them into `experiments/` with tests before relying on §3 in a
> thesis.** Until then §3 is not reproducible by anyone but this session.

---

## 13. Corrections carried forward from earlier work

1. **`git_dirty_code` was broken in every cell of this campaign.** It ran git
   from `src/tavs_v2/`, where the pathspec `:!results` excluded a directory
   that does not exist, so the flag read True for every run. Fixed
   2026-12-31 with `:(top,exclude)results`. Code identity for these cells is
   established instead by `git diff <a> <b> -- ':(top,exclude)results'` being
   empty across all 14 shas.
2. **The attacker-contamination result is not significant** — +0.0631 at
   permutation p = 0.0635 over 2,000 within-round label shuffles. A
   mechanism, not a finding.
3. **The z=10 positive control is a two-change comparison** — that cell also
   carries the `kets` instrument.
4. **Two arms of this study had no reviewer agent available** and self-ran
   their review loops. §2.1's ceiling and §3.4's decomposition were each
   independently re-run before being relied on; the literature arm's
   citations were not, beyond §7's fetched/snippet marking.

---

## 14. One-line summary for a supervisor

> Widening the detector's reference set was the right fix and it acted as
> designed, but at the campaign dose it changed nothing measurable: at 10
> seeds the confound-free contrast is **−0.0013, 5/10, p = 0.9238**, and both
> arms' AUC is indistinguishable from chance (repaired 0.5080, CI [0.4766,
> 0.5395] — which also reaches a usable detector). The reason
> is that no single recorded signal separates attackers within a round above
> ~0.55, and accumulating over 500 rounds reaches only 0.6112 — nothing in a
> 1,274-cell scan reaches a pooled 0.70 — because between-client heterogeneity
> (σ²_b = 0.1778) never averages away while the attack offset is only 0.0749.
> The one untested idea is a matched filter against the attack's known
> algebraic form. If that fails, the detectability curve itself is the
> contribution, and the literature has not published it.

---

## 15. What changed in revision 2

Found by an independent verifier that recomputed ~160 values.

**Wrong numbers, corrected:**

| | revision 1 | corrected |
|---|---|---|
| model dimension `d` | 150,000 | **1,147,466** (7.6× error; propagated to γ, √γ, and the correlation SE) |
| γ at n=10 | 15,000 | **114,747** |
| BBP threshold √γ | 122.5 | **338.7** |
| SE of corr over d | 0.0026 | **0.00093** |
| runs checked for the Byzantine set | "all 24" | **172 runs; 162 carry it, 10 are clean cells** |
| max `alie_perturbation_ratio` | 0.2540 | **not a correction** — 0.2540 is the *published* arm's 7-seed max (0.254047), 0.251988 the *repair* arm's. Different arms. At 10 seeds: 0.266824 / 0.271242. And 0.1762 is the mean; the median is 0.17627 |
| `num_examples` attacker/honest | 78.30 / 82.40 | **78.20 / 82.32** |
| zero-z rows that are cohort-1 | "952 … cohort-1" | **928 of the 952** |
| z=10 accumulation crossings | 0.7@25, 0.8@40, 0.9@50 | **0.7@5, 0.8@10, 0.9@40** for the quoted series |
| repair result | n=7 | **n=10 — two metrics flip sign; "ten seeds changes nothing" was false** |

**Structural errors, fixed:**

- **The headline ceiling contradicted the document's own best number.**
  Revision 1 asserted a "hard ceiling of 0.5935 on any averaging scheme" and
  that every client-vs-cohort accumulating detector is capped by it — while
  §3.3 reported 0.6261. The decomposition covers **mean-type** accumulators
  only; the winner is a tail-count statistic. §3.4 now carries the scope
  limit, §0 and §14 are rewritten, and §4 is re-graded from "measured" to a
  labelled mix.
- **§10's logging spec contradicted §5's hypothesis.** A 256-d random
  projection cannot preserve per-coordinate σ̂. Replaced with a server-side
  statistic plus per-layer logging.
- **§10 had no effect size or seed count.** Now pre-registered: 10 seeds,
  success at ≥0.10 lift with ≥8/10 positive, failure below 0.03.
- **§13.1 of revision 1 understated the evidence** — it said the 0.5692
  ceiling was shaky, when it reproduces exactly under the forensic
  definition. The "~600 definitions, residual 0.0031" caveat described a
  different pooled family and is now in §3.3 where it belongs.
- **KeTS was measured and the brief did not say so.** `verify_kets_detector.py`
  is pre-registered and gives 0.5423 / 0.5597 / 0.5422. §4 cited inference
  instead.

**Overclaims softened:** "no collusion signature to find" → "none visible in
the recorded scalars"; "the only handle left" → a hypothesis, with the
unexplored influence-function space noted; "no strategy reaches 0.70" now
says **pooled**; §14's "it worked" → "it acted as designed but changed
nothing measurable".

**Gaps now named:** α never varied; the 20% fraction never varied; the z=5
dose point exists on disk and is unused; signal coverage marked in §3.3;
scratch scripts must be ported into `experiments/`.


---

## 16. What changed in revision 3 (2027-01-01, after the final review)

A second independent verifier recomputed ~19 groups of figures and found the
following. **Revision 2's four metric rows, both arms' CIs, the per-seed
table's other 40 cells, d = 1,147,466, the 172/162/10 census, the KeTS row,
§2.1, and the §15 corrections all verified exact.** These did not:

**The headline was not reproducible — now fixed properly.** Budget-matched
−0.0013 was computed in an ad-hoc script no repo file contained, and three
readings of the printed definition gave −0.0013, −0.0018 and +0.0003, the
last flipping the sign. It is now
`verify_detector_cohort.arm_contrast(a, b, "budget")` with `scored_rows`
and `equal_cohort_rounds`, and **13 tests** in
`src/tests/test_arm_contrast.py`. Through that code the ten seeds give
**−0.0013, sd 0.0398, 5/10, p 0.9238** — the published figure, now
executable. This was this project's own "never a hand-made copy" rule broken
on its most important number.

**Arithmetic.** §2.1's z=10 7-seed row: headroom 0.9406 − 0.7254 = **0.2152**
(was 0.2219), captured **~99%** (was ~96%).

**The decision rule was not decidable.** "≥8/10 positive (p ≤ 0.0215)"
conflated a count with a p-value. Measured at equal magnitudes, 9/10 gives
p = 0.0215 and **8/10 gives p = 0.1094**; two different 8/10 configurations
give 0.0078 and 0.0234. §10.2 now keys on the p-value alone.

**A correction that revision 2 listed but did not apply.** The "pooled"
qualifier on "no strategy reaches 0.70" was added in §3.2 only; §0, §3.4 and
§14 still stated it unqualified, while §3.2's own per-seed column records
maxima of 0.7238, 0.7575, 0.7087 and 0.7000. Now qualified in all four.

**Overclaims corrected.**
- *"A well-powered null"* — only against an effect worth acting on. The
  n=10 MDE is 0.0396, **below** the 0.0526 headroom §2.1 measures (so a
  full-headroom effect was detectable) and **above** the 0.0173 the repair
  captured (so the real effect was not). Both framings now stated.
  *(The "above the 0.0526" wording here was itself wrong; corrected in
  revision 4, §17/1.)*
- *"Both arms sit on chance"* → *"not distinguishable from chance"*. The
  repaired interval reaches 0.5395, which would be a usable detector.
- *"Three objections are now closed"* → **two are.** The seed-1–3 split
  **reproduces** in the new data: repaired mean 0.5424 (seeds 1–3) vs
  0.4933 (4–10), **+0.0492** (was +0.0931). Pairing removes it from the
  test; it did not go away.
- TODO item 7 *"CLOSED"* → *"closed for the measured path"*. The evidence
  is one probe pair on one config; two register sites remain open; and
  `det_probe_h` records `git_dirty_code: true`.

**Stale cross-references fixed.** `experiments/power_analysis.py` anchored
to `docs/TODO.md:576`, text retired when item 6 closed; its default sd is
now declared as frozen history with the current 0.0398 named beside it, and
its test checks that declaration instead of grepping TODO.md.
`FINAL_POSITION.md` now marks its pre-fix figures as superseded. **Its §1
claim sentence, §4 bullet, and the same claim in `HEADLINE.md`,
`docs/README.md`, `DEMO.md` and `FIGURES.md` were all reworded on
2027-01-01** from "operates at chance" to "not distinguishable from chance
at this dose", each carrying the repaired CI [0.4766, 0.5395]. `DEMO.md`'s pre-fix
+0.0142 / +0.0333 passage is marked superseded.

**Seed counts labelled.** §1, §2.3 and §9 quoted 7-seed figures inside a
10-seed revision. Each now carries both: zero-z rows 952/7,565 (12.58%) →
**1,346/10,821 (12.44%)**; leak census 7,058/27,942 → **10,041/39,959**;
`num_examples` 78.20 → **78.16**; matched-drop 31.9%/6.2% →
**31.85%/6.07%**.


## 17. Revision 4 (2027-01-01) — what the reviewer found in revision 3

A reviewer recomputed all 21 numbers the rewording inserted. **17
reproduce exactly through repo code, 4 are unverifiable, none is wrong.**
What changed as a result:

**1. The rewording's sweep was incomplete, and §16 above overstated it.**
It claimed six documents; the claim in the rejected wording was still
standing in five more places, **including eight lines below §2.2's own
correction**: §0 ("centred on chance"), §2.2's table header ("Both arms
are at chance"), §2.3 ("sits on chance"), `docs/TODO.md:483` ("Both on
chance"), `docs/KETS_EXTENSION.md:171` ("where the detector is at chance,
concentrating checks is strictly worse"), and `docs/MATH_TUTORIAL.md:127`
("Ours is 0.5151. That is a coin flip with a rounding error") — a seventh
and eighth document carrying the central claim. All eight now agree. The
lesson is the repo's own sweep rule: **fixing one site means grepping
every site of the same shape**, which the rewording did for
"operates at chance" but not for "coin flip", "on chance" or
"strictly worse".

**2. `HEADLINE.md` softened a premise and left its conclusion.** It read
"if the detector points nowhere we can measure … **then concentrating is
strictly worse than spreading out**". "Strictly worse" does not follow
from an interval that reaches 0.5395. Now: no measured reason to expect
concentrating to win, plus the cost concentrating carries, plus the
directly measured outcome (attackers drew **0.1954** of the budget against
a 0.20 base rate, `verify_targeting_decomposition.py`). The same step is
fixed in `KETS_EXTENSION.md`.

**3. The documents leant on the weakest instrument.** They argued "cannot
steer" from an AUC interval. The direct measurement is 0.1954 vs 0.20.
`HEADLINE.md` and `docs/README.md` now lead with that.

**4. "The test can reach significance and does not" is not a power
claim.** The 0.0020 floor is the smallest *attainable* p, not power. The
n=10 MDE is **0.0396**, above the ~0.0173 the repair captured, so the
real effect was below resolution. Only this document said so;
`HEADLINE.md` now does too, and
`test_mde_exceeds_the_captured_effect_but_not_the_headroom` fails if
either comparison flips.

**5. `FINAL_POSITION.md` §1 contradicted its own §4.4.** Pairing "AUC
0.5151 as published; 0.5080 … repaired" read as a measured drop. They are
different populations **and** different estimators (`RUNG1B_B` pooled rows
vs `z1_published_*` mean of per-seed AUCs). Pooled over the re-run
published tree the figure is **0.4998**; the per-seed mean is **0.4989**.
§1 now says so explicitly, as do `docs/README.md` and `DEMO.md`.

**6. §2.1's four ceiling numbers were promoted into the headline
sentence, and they come from a missing scratchpad script.** This is the
exact defect `test_arm_contrast.py` was written to stop, repeated on a
fresh set of numbers. §2.1 now carries a warning box and §1 no longer
makes the claim.

**7. The reproduce command the documents gave did not exist.** Four
documents said to run
`verify_detector_cohort.arm_contrast(repair, published, "budget")`; there
was no `repair`, no `published`, no loader and no CLI, so the reviewer had
to write its own 30-line loader — itself the hand-made copy the rules
forbid. Added to `experiments/verify_detector_cohort.py`:
`load_seeded()`, `arm_interval()`, `t_975()`, `paired_contrast()` and a
`--arm-contrast` CLI. The documented command is now:

```bash
python3 -I experiments/verify_detector_cohort.py --arm-contrast \
  results/z1_repair_20261231T090919Z results/z1_published_20261231T090919Z
```

which prints both intervals and all four metrics in one call.

**8. No test pinned any of these numbers against the real trees.**
`test_arm_contrast.py`'s 13 tests are synthetic fixtures; the CI method
("Student-t, df 9") was implemented nowhere, and the reviewer had to
supply t(0.975, 9) = 2.262 itself. Added
`src/tests/test_arm_contrast_anchors.py` (11 tests, `slow`), which pins
0.5080, both CIs, all four contrast means, their positive-seed counts,
their p-values, the 0.0020 floor, the t-multiplier, the MDE, and the two
properties the wording rests on (the interval contains 0.5 **and** reaches
above 0.53). `t_975()` delegates to `power_analysis.t_ppf`, so there is
one implementation.

## 18. Revision 5 (2027-01-01) — the second reviewer pass on the fixes

A second reviewer checked the revision-4 fixes and found **one of them
stated something arithmetically false**, plus nine smaller defects. All ten
are now fixed. Verdicts it gave: 3 landed, 5 partial, 0 wrong — except the
one below, which revision 4 introduced.

**1. The power claim was backwards, in four documents.** Revision 4 wrote
"the n=10 MDE is 0.0396, larger than the 0.0526 headroom". **0.0396 is
smaller than 0.0526.** The correct reading needs both comparisons: the MDE
is *below* the headroom, so a repair that delivered its full headroom would
have shown up here; it is *above* the ~0.0173 the repair actually
captured, so the real effect was below resolution. Only the second supports
"underpowered". §2.2, §16, §17, `HEADLINE.md` and `FINAL_POSITION.md`
§4.4(b) are all corrected. It survived three reviewer passes because
nothing executed the comparison; now
`test_mde_exceeds_the_captured_effect_but_not_the_headroom` asserts both
directions, and its two reference values are marked in the test as
unverified literals rather than measurements.

**2. The two arm AUCs and the −0.0013 are different estimands, printed
side by side with no note.** `arm_interval` is whole-pool; the headline
contrast is budget-matched. 0.5080 − 0.4989 = +0.0091 is the `whole` row
(+0.0092), **not** the `budget` row. Five documents invited exactly the
subtraction the project's own overlap rule forbids. Each now says so, and
the CLI prints the warning itself. `DEMO.md` additionally attached the
whole-pool 0.5080 to a sentence about full verification, whose figure is
0.5220; now separated.

**3. Both provenance paths added in revision 4 were wrong.** `results/RUNG1B_B`
is not a directory — `RUNG1B_B` is a config selector
(`verify_detector_cohort.py:376`) — and the tree is `z1_repair_*`, not
`z1_repaired_*`. In the one paragraph whose job is naming populations.

**4. `FINAL_POSITION.md` contradicted itself 150 lines apart.** §4.4 said §1
carries "the 0.5692 per-round ceiling", and recommended wording containing
"a measured ceiling of ~0.57", while §1 in the same diff had removed that
claim as unreproducible. The recommendation is withdrawn and §4.4's
mechanism paragraph is marked "a lead, not a result".

**5. "Strictly worse" still stood in `FINAL_POSITION.md` §1's corollary.**
Revision 4 appended a retraction after the sentence instead of rewording
it. Now "can only lose to".

**6. The new tests never ran by default.** They are marked `slow`, and
`run_suite.sh`'s `SLOW_SRC` did not list the file, so the default run
excluded them and, being untracked, the diff gate never fired either. Both
the test and `verify_detector_cohort.py` are now in `SLOW_SRC`.

**7. The one failure-path test was vacuous.** It built a fixture and never
used it, then asserted `SystemExit` on a branch that raises `ValueError`,
so neither branch it claimed to cover was tested. Replaced by four: empty
glob, missing seed segment, duplicate seed, and a checkout path containing
"seed1" (the regex now matches the path *relative to the repo root*, so a
clone under `/home/user/seed1_work/` no longer reads every cell as seed 1).

**8. `--arm-contrast` parsed each tree five times.** Measured 0.92 s +
1.08 s per load against 0.019 s of actual computation, so ~8 s of a 9.8 s
run was redundant. `paired_contrast` now takes an optional `loaded` pair;
the CLI parses once. **Measured after: 2.52 s, down from 9.84 s (3.9x).**
It grows linearly in cells, so this mattered before the seed count did.

**9. The sweep had missed a ninth document.** `docs/PARAMETERS.md:148`
reads 0.498 as "no information" from a point estimate with no interval —
the same inferential step the rewording exists to remove, on a different
dataset. Softened to "no information we can measure".

**10. The test file's own docstring overclaimed.** It implied the tests
pin the documents; they pin code against the trees on disk. Stated plainly
now, with doc-text linting named as the gap that remains.

## 19. Revision 6 (2027-01-02) — `s6_ceiling.py` ported

**The scratch files were not lost.** Revisions 3–5 said the scratchpad was
"wiped" or "gone". It is not: the files are in the session scratchpad at
its absolute path, and a reviewer's `ls scratchpad/bvd/` failed only
because that path is relative to the repo root, where the folder has never
existed. They could not be *reproduced* by anyone outside the session,
which was the real problem — but they were always portable.

`s6_ceiling.py` is now `experiments/verify_signal_ceiling.py`, with 16
tests (14 of them on synthetic fixtures, so the definition is pinned
without a results tree). What porting it found is in §2.1's correction
box: the z=1 row was a 7-seed figure and moved at 10 seeds
(ceiling 0.5692 → **0.5496**, headroom 0.0526 → **0.0471**), while the z=10
row reproduces exactly. The conclusion is unchanged and slightly stronger.

`growth.py`, `multiround.py` and `extract.py` are now
`experiments/verify_accumulation.py` with 28 tests (24 on synthetic
fixtures with known answers — a sqrt(T) curve must return p = 0.50, an
all-noise fixture must return σ²_b ≈ 0). **Both scratch scripts are
ported; none remains.** §3's figures moved at 10 seeds exactly as §2.1's
did, and §3.2/§3.3 now carry both columns with the 7-seed reproduction as
the fidelity check.

**Nothing in §2.1 or §3 is now unreproducible.** Every figure in this
document comes from committed code with anchors. Redraw
`fig5`'s right panel with the repaired arm: `make_figures.py:433`
hardcodes the published arm only, and `FIGURES.md` now says so rather than
describing a point the figure does not contain.
