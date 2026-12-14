# Does trust-adaptive verification beat a fixed rate?
### A negative result, and the conditions under which it reverses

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

**Result 1 — a cost/delay analysis, exact for a false-positive-free detector (derived, validated).** Because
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

| s | fpr = 0 | fpr = 0.107 (measured) | law predicts |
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
achieves 14.2% recall (45/316) against a 10.7% false-positive rate
(344/3202) — a 3.5 pp gap, **not significant** (z ≈ 1.7, p ≈ 0.09), and the
316 checks cluster within ~10 attackers × 10 seeds, so the effective n is far
smaller. A detector near its own false-positive rate cannot separate
streaks, so attacker and honest skip rates coincide (47.5% vs 47.4%). This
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

**Result 4 — the empirical frontier: the cost law fails, the delay claim is
undecided (measured).** 11 cells at 500 rounds, 50 clients / 10 per round, so
100 appearance-rounds per client; ALiE at z=1, 20% Byzantine, `p_min = 0.05`
(`results/long500`, analysed by `experiments/analyse_long500.py`).

**4a. Backoff saves a fraction of what the analysis promises.** Three seeds
at `s` ∈ {0.5, 1.0}, one at `s` = 0.25:

| s | checks skipped (measured) | model predicts | cost vs model |
|---|---|---|---|
| 0.25 | 9.1% | 52.8% | 1.93× |
| 0.5 | 15.5% [14.9, 16.1] | 72.2% | 3.04× |
| 1.0 | **24.1% [23.2, 24.7]** | **86.4%** | **5.56×** |

The saving also fails to grow with the horizon: the per-100-round
verification rate at `s` = 1 runs 0.59 → 0.85 → 0.84 → 0.77 → 0.75, which is
not monotone, so no cost exponent can be fitted to it. **The `T^(1/(1+s))`
saving is not observed at any `s`.** Seed spread is ≤ 1.5 pp, so this is the
firm half of the result.

**4b. At matched cost, the detection comparison is a coin-flip at this
sample size.** Backoff `s` = 1.0 against a fixed rate set to the cost backoff
actually spent — 0.7591 vs 0.7587, matched to **0.1%** — over the same three
seeds:

| | backoff | fixed rate |
|---|---|---|
| attackers ever caught | 21/30 | 25/30 |
| flag rate per appearance at risk | 0.0171 | 0.0263 |
| never caught | **9** | **5** |
| late accuracy | 0.5015 | 0.5009 |

Pooled, backoff detects at **0.65×** the fixed rate's rate — but the per-seed
ratios are **0.57×, 1.77×, 0.22×**: backoff is worse in only **2 of 3 seeds**.
Sign test p = 0.25; the pooled two-proportion test on 21/30 vs 25/30 gives
z = 1.22, p = 0.22, and that ignores clustering by seed so it *overstates*
certainty. **The direction matches the theory and nothing more; n = 3 cannot
carry this claim.** Median delay among caught attackers (2.0 backoff vs 3.0
fixed) favours backoff, but that is the censoring artefact: backoff leaves
9 attackers uncaught to the fixed rate's 5, so its caught set is enriched
with easy catches. Accuracy is indistinguishable (+0.0006).

* *Measured:* 4a in full, and 4b's counts and costs. *Not established:* that
  backoff detects worse at matched cost — suggestive at 2 of 3 seeds, not
  significant. *Inferred:* the cause of the non-monotone cost. Detector
  firings fall (56 → 13 outliers per 100 rounds) while cost rises, so the
  streak is being reset by something other than the detector, most plausibly
  the trust-score cutoff. **Not ruled out:** the verification-budget cap and
  trust-tier promotion.
* **Detection is bimodal, not a per-check coin.** Across the backoff cells,
  of 70 attacker-instances 51 were caught and **19 never caught in 500
  rounds**; most catches land within 5 appearance-rounds. Per-attacker
  detection therefore sits near 1 or near 0 — the **fully-correlated** end of
  the Result 3 band, where the ratio is exactly `(1+s)` and the
  `d`-dependence vanishes. A single `d` of 0.211 does not describe this
  detector.

**Limits.** Results 2 and 3 are analytical. Result 4 tests them:
the cost law is refuted at three seeds, and the delay claim is **undecided**
— the measured direction agrees but n = 3 gives p = 0.22. `s` = 0.25 has one
seed and no matched arm; `s` = 0.5 has one matched seed. Defect time *is* now a swept axis and the answer is reported at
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
