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

The seed differences are **[0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0]** — four
nonzero, **three exact ties**. An exact paired sign-flip test over all 2⁷
assignments gives **p = 16/128 = 0.1250**. The t-test's 0.047 came from
fitting a normal distribution to something that is 3/7 point mass at zero.
Holm over the 6 computable tests gives **0.2834**.

**Correct statement:** *four of seven seeds moved, all in the same
direction, exact p = 0.125.* Not significant, before or after correction.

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

### B4. Test: **exact paired sign-flip permutation**, two-sided, α = 0.05.

Not the t-test. The seed differences contain exact ties and n is small;
normality is not available. The t-test may be printed beside it for
reference, labelled as the assumption-bearing version.

### B5. Multiplicity: **Holm across the whole family**.

The family is (2 endpoints) × (number of detector arms analysed). Any
result reported as significant carries its Holm-adjusted p. No result is
promoted to the headline on an unadjusted p.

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

### B9. What would count as a negative result.

Primary endpoint not significant at n = 10, where the floor is p = 0.002 and
power is adequate for the effect sizes observed at n = 3–7. That is a real
negative result — unlike n = 3, where nothing can be concluded.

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

**How to read it, with the floor stated.** The t interval excludes zero and
all three seeds agree in direction, but the exact test returns 0.250, which
is the **floor at n = 3** and cannot improve whatever the effect. So: the
direction is consistent and the size is about **1.5–2 accuracy points**, but
n = 3 cannot establish significance by any assumption-free test.

**What it changes.** `DETECTOR_LIMITS.md` §5 says the attack does no
measurable damage and that this undercuts everything above it. At 500
rounds that reads the other way: the damage is consistent across seeds and
of a size worth defending against. **The missing security premise is
plausibly present after all** — at 40 rounds it simply had not accumulated.

**What it does not change.** Nothing about whether *backoff* beats a fixed
rate. That is still undecided, and is what Part B exists to decide.

---

## Part D — Open items this plan does not cover

1. **The cohort-1 defect.** At cohort 1 BVD's reference list is empty, the
   centre becomes the client itself, and `max_z` is exactly 0 — 963 of 7,620
   scored client-rounds (12.64%), all unflaggable, including 178 attacker
   checks. This is a correctness repair, not an analysis choice, and it
   should land **before** seeds 4–10 so every seed runs the same detector.
   If it lands after, seeds 1–3 and 4–10 are different experiments and the
   plan above is void.
2. **On-off adversaries.** Every cell attacks from round 0. The threat model
   names the attacker's choice of start time as decisive. Untested.
3. **The stealth–damage frontier** over ALIE dose z, and a scheduler run at
   a dose that both damages and is hard to detect.
4. **Whether the hybrid architecture is worth building.** It is inert while
   the free score sits at AUC 0.525.

---

## Reproducing Part C

```
python3 -I experiments/verify_attack_damage.py          # both control blocks
python3 -I experiments/verify_targeting_decomposition.py # crossing + exact tests
python3 experiments/verify_detector_cohort.py            # the cohort-1 defect
python3 experiments/verify_claims.py                     # 25 anchors
```
