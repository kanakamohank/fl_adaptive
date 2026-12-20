# Why verification scheduling cannot win at our detector

### Two impossibility results, one explained failure, and the single measurement that decides what comes next

**Status 2026-12-20.** This page is the consolidated answer to one question:
*backoff only beats a fixed rate in controlled experiments — what would it
take to make it work on a real detector?* Three independent research lines
were run. Two of them close off whole families of solutions with bounds, not
with failed experiments. The third opens one, conditional on a quantity
nobody has measured.

Companion pages: `docs/ONE_PAGER.md` (the scheduling result itself),
`docs/THREAT_MODEL.md` (the setting), `docs/ANALYSIS.md` (the maths).

**Terms, five words each.** *Appearance*: a round where a client is sampled.
*d*: chance of catching a faulty client, given it is checked. *Recall*: same
thing. *FPR*: chance of flagging an honest client. *Marginal*: one
coordinate's own spread, ignoring other clients. *Gram matrix*: the table of
all pairwise inner products. *d_eff*: how many dimensions a client's
residual actually fills.

---

## 1. The short version

We assumed the problem was the *schedule*. It is the *score*.

| Direction | Verdict | The bound that settles it |
|---|---|---|
| A better statistical **test** on the current score | **Closed** | δ = 0.081 → ~1,192 appearances needed; a client gets ~100 |
| A better verification **schedule** | **Closed** | KL = 0.0023 nats/check → separation ≤ 0.342 over a client's whole life |
| A better **score** | **Open, gated** | Signal exists (0.0182 of energy in a shared direction); viability turns on d_eff |

The first two are not "we did not try hard enough". They hold for *any*
test and *any* policy, including ones nobody has invented.

---

## 2. Result A — no test can rescue the current score

**Claim.** On BVD's `max_z`, attackers and honest clients are separated by
**δ = 0.0811** standardised units. Accumulating evidence across a client's
appearances cannot close that gap within the client's lifetime.

Measured on the 7 rung-1b backoff cells (`verify_information_bound.py §3`):

| group | mean `max_z` | sd | n (client-rounds) |
|---|---|---|---|
| attacker | 3.238 | 2.283 | 1,524 |
| honest | 3.060 | 2.178 | 6,096 |
| | | **pooled sd 2.200** | **δ = 0.0811** |

A sequential test (CUSUM, SPRT, e-value, conformal martingale — the family
does not matter) needs on the order of **1,192 appearances** at this δ
(two-sided, α = 0.05, power 0.80, so n ≈ 7.849/δ²). With 50 clients,
cohort 10 and 500 rounds, a client appears about **100 times**. We are short
by a factor of **12**.

**What this rules out.** Every "watch the client over time and accumulate"
design. The information is not there to accumulate.

---

## 3. Result B — no schedule can target, either

**Claim.** At our measured operating point, *no* verification policy can
push the attacker's share of the verification budget far from the
population base rate. Random allocation is near-optimal.

Operating point, measured on the real runs: recall **d = 0.1629**
(n = 1,492 attacker checks), false-positive rate **f = 0.1387**
(n = 5,964 honest checks).

| quantity | value | meaning in words |
|---|---|---|
| log-likelihood ratio of one flag | **+0.1609 nats** | how much one flag tells you |
| KL divergence per check | **0.002342 nats** | information per check, averaged |
| prior 0.200 → after one flag | **0.2270** | a flag barely moves belief |

Pinsker's inequality caps the total-variation separation *any* decision rule
can reach after *j* checks at `√(j · KL / 2)`:

| checks on one client | maximum achievable separation |
|---|---|
| 1 | 0.034 |
| 10 | 0.108 |
| **100 (a whole client lifetime)** | **0.342** |

**This reframes the headline result.** Our measured attacker budget share is
**20.0%** at d = 0.163 — equal to the population base rate, no targeting at
all. That is the **information floor, not backoff's failure.**

At the synthetic detectors the KL is far larger. Two bases, because they
differ and the basis must be stated:

| synthetic recall | KL at matched f = 0.1387 | KL at the f those cells actually ran (0.05) |
|---|---|---|
| 0.5 | 0.3693 nats = **158×** | 0.8304 nats = **354×** |
| 0.9 | 1.4680 nats = **627×** | 2.3762 nats = **1014×** |

Either way the bound is vacuous within 5 checks, and the measured targeting
duly jumps to **45.7%** (d = 0.5) and **58.8%** (d = 0.9).

So the three-point detector sweep is not a comparison of heuristics. It is a
**phase transition in detector informativeness**, and we have measured both
sides of it plus the bound that separates them.

---

## 4. Why BVD was always going to fail on this attack

The mechanism, stated plainly:

> **ALIE constrains per-coordinate marginals. BVD measures per-coordinate
> marginals. We built a detector that measures exactly the quantity the
> attack is designed to control.**

Evidence (`experiments/verify_auc.py`, 20 result files under
`results/atk_alie_v2_a10_twagg/`): BVD `max_z` separates armed attackers
from honest clients with **AUC = 0.5555** (482 armed z = 1 attacker-rounds
vs 4,885 honest client-rounds). Near chance — and now *explained*, not
merely observed. This is the strongest form the negative result can take:
not "the detector underperformed" but "the detector measures the wrong
object, and here is the number".

**What the attack does not constrain** is the *inner product between two
clients' updates*. Nothing in ALIE's construction bounds it.

---

## 5. Where the remaining signal is, and what it costs

`u = δ − z·σ̂` with σ̂ ≥ 0 elementwise, so the perturbation is **one-signed
by construction**. A one-signed perturbation has a component along the
per-tensor all-ones direction, which is bit-identical across every client.

Measured (`experiments/verify_dc.py`, 632 armed z = 1 attacker-rounds):

| quantity | median |
|---|---|
| perturbation energy in the shared (DC) direction | **0.5962** |
| perturbation-to-update norm ratio | 0.1748 → ρ = **0.0306** |
| perturbation coefficient of variation | 0.8595 |
| **energy share in a provably shared direction** | **σ_shared = 0.0182** |

**It is nearly free to measure.** With n = 10 clients and d = 1.1M
parameters you never form a d×d covariance; you form the **10×10 Gram
matrix** of pairwise inner products. That is exact, costs ~6×10⁷ flops
(≈ 30 ms/round), and needs no random projection.

*Correction to an earlier answer.* I previously computed that detecting this
would need k ≈ 2.62M projected dimensions and called it hopeless. That
figure was the cost of preserving **per-coordinate distances**. Preserving
**45 inner products between 10 vectors** costs nothing, because the Gram
construction is lossless. The earlier conclusion was wrong for that reason.

---

## 6. The one quantity that decides everything

Whether a correlation-based detector works turns on **d_eff** — how many
dimensions honest clients' residuals actually fill after the consensus
direction is removed. It is **not measured**, anywhere in this project.

Synthetic random-matrix check, using our real ρ and DC share, top eigenvalue
of the hollow residual-correlation matrix, 2 attackers in a cohort of 10:

| honest d_eff | signal z-score |
|---|---|
| 1,100,000 (isotropic) | **+30.9** |
| 10,000 | +0.3 |
| 1,000 | −0.1 |
| 200 | −0.9 |

**Overwhelming or completely dead, with nothing in between.** Per-round
viability needs d_eff ≳ **28,000**. Accumulating across the 500-round
schedule gives each client pair ~20 co-sampled rounds ((10/50)² × 500), a
√20 ≈ 4.5× gain, dropping the requirement to d_eff ≳ **1,300**.

**The way to bet is against us.** Gur-Ari et al. (2018) found SGD gradients
concentrate in a subspace of roughly the class count — for CIFAR-10, ten
dimensions. That is about the gradient's own top subspace, not about
residuals after consensus deflation, so it is not decisive. But it is a
published prior pointing at the dead row of that table, and it should be
stated before any detector is written, not after.

---

## 7. The second risk: we would flag the wrong group

Our configuration carries **20 noisy-label honest clients** against **10
attackers**. The noisy group is twice the size and has real, persistent
correlation. Any spectral or graph method finds the largest correlated
community first — and that community is legitimate.

A related prediction was already **falsified** on our own data. The
sequential-testing memo predicted that reset-on-flag would re-target the
noisy-honest cohort. Measured on the rung-4 cells:

| class | checks | flags | flag rate |
|---|---|---|---|
| attacker | 1,809 | 79 | 0.0437 |
| clean-honest | 3,891 | 131 | 0.0337 |
| **noisy-honest** | **5,687** | **71** | **0.0125** |

Noisy-honest clients are flagged **least** — 0.29× the attacker rate, the
opposite of the prediction. **Measured fact.** The *cause* is not
established. One plausible mechanism, untested: with 40% noisy clients,
BVD's cohort median is itself pulled toward noisy behaviour, so clean
clients become the outliers. Settling it needs a noise sweep.

---

## 8. What to do next

**One attack-free instrumented run, about one day.** Log, per round, the
10×10 residual correlation matrix and the per-tensor DC means for **all**
clients — we currently log DC only on the attacker path. From one no-attack
run of the existing pipeline, compute:

1. **d_eff** from the off-diagonals of the correlation matrix. Decides
   whether any correlation-based detector is alive (needs ≳1,300
   accumulated, ≳28,000 per-round).
2. **The honest DC distribution, split by noisy vs clean label group.**
   Decides whether a sign-based test has a clean null.

That run either opens or closes roughly three weeks of detector work. **Do
not write a detector before it.**

Calibration discipline, learned from the uncalibrated-threshold failure: any
threshold comes from an **empirical quantile of an attack-free control run**
plus a permutation null, never from a parametric z-score.

**Honesty about robustness.** The DC signal is trivially defeated by an
adaptive attacker: subtract the per-tensor mean of σ̂ before applying the
perturbation and the shared component vanishes. Any detector built on it
detects *this implementation*, and the thesis must say so rather than claim
robustness.

**Prior art, not yet verified.** Correlation-spike detection is close to
**DnC** (Shejwalkar & Houmansadr, NDSS 2021), built against ALIE
specifically; graph-cut community detection on client updates is close to
**FedCut** (arXiv 2211.13389). Any novelty claim is in the accumulation
across rounds under partial participation and the permutation calibration —
not in the statistic. This must be checked against the literature before it
is written up.

---

## 9. What this does to the thesis

The old framing was weak: *"backoff loses, hazard 0.65×, p = 0.194"* — a
negative result that is not even significant.

The new framing is strong and policy-independent:

> **At a detector this uninformative, no verification schedule can beat
> random allocation, and here is the bound. The detector is uninformative
> because it measures the quantity the attack controls. Here is the
> quantity it does not control, and the one measurement that says whether
> it is reachable.**

Three contributions instead of one inconclusive comparison: a measured
phase transition, an information-theoretic bound explaining the flat side
of it, and a mechanism-level account of why the detector sits there.

---

## 10. Reproducing every number on this page

All commands run from the repository root. Every script prints its own
denominators and exits non-zero if an anchor stops reproducing.

| § | Numbers | Command |
|---|---|---|
| 2, 3, 7 | δ, operating point, LLR, KL, Pinsker, flag rates by class | `python3 experiments/verify_information_bound.py` |
| 4 | AUC 0.5555, n = 482 / 4,885 | `python3 -I experiments/verify_auc.py` |
| 5 | DC 0.5962, ρ 0.0306, σ_shared 0.0182, n = 632 | `python3 -I experiments/verify_dc.py` |
| 3 | targeting 20.0% / 45.7% / 58.8% | `python3 experiments/verify_claims.py` |

`verify_information_bound.py` imports `verify_claims.load()` — the same
filter the headline claims use — so it cannot pool a cell set the headline
numbers do not. `verify_auc.py` and `verify_dc.py` read
`results/atk_alie_v2_a10_twagg/` (20 files).

**Measured vs inferred, stated once.** Measured: δ, the operating point
(d, f), the KL and every bound derived from it, AUC, the DC share, ρ, the
flag rates, the targeting percentages. **Inferred / synthetic:** the d_eff
sweep in §6 (synthetic random-matrix simulation using our real ρ and DC
share, with d_eff *assumed*), and the cause of the clean-vs-noisy flag gap
in §7. d_eff itself is unmeasured; §8 exists to measure it.

---

## 11. Corrections to earlier answers in this line of work

These are corrected here because the numbers were quoted in conversation
before a script existed to reproduce them. Writing
`verify_information_bound.py` is what surfaced them.

1. **δ was reported as 0.0771 (n = 1,681 / 6,634); it is 0.0811
   (n = 1,524 / 6,096).** The earlier figure pooled a wider cell set than
   the rung-1b filter it was attributed to. The conclusion is unchanged and
   slightly weakened in our favour — the gap is still ~12× too large.
2. **The sequential-test requirement was reported as ~1,549 appearances; it
   is ~1,192.** The earlier figure did not follow from the stated δ under
   the stated test. The script now prints the constant (7.849/δ²) so the
   arithmetic is checkable.
3. **The synthetic-detector KL multiples (355×, 1015×) were quoted without
   their basis.** They are correct *at the FPR those cells actually ran*
   (f = 0.05, giving 354× and 1014×). At matched FPR the multiples are
   **158×** and **627×**. Both are now printed; neither changes the
   conclusion, but quoting one without saying which is not acceptable.
4. **Flag rates by class were reported as 0.0425 / 0.0349 / 0.0118; they
   are 0.0437 / 0.0337 / 0.0125.** Earlier counting was per scored
   client-round, not per check. The falsification stands — noisy-honest is
   still flagged least by a factor of ~3.
5. **"k ≈ 2.62M projected dimensions needed" (§5).** Wrong premise: that
   was the cost of preserving per-coordinate distances, not 45 inner
   products. The Gram construction is lossless and costs ~30 ms/round.

**The lesson, added to the practice:** a number quoted in conversation but
not backed by a committed script is not yet a result. Four of the five
corrections above existed only because the script came after the claim.
