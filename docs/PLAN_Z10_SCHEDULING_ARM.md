# Plan: the z = 10 scheduling arm, with the repaired detector

**Written 2027-01-02, BEFORE the missing arm is run.** Every number below
is measured from cells already on disk. The endpoint decisions are fixed
here, in advance, precisely so they cannot be chosen after seeing the
comparison (`PREREGISTRATION.md` B6).

---

## 1. The question

`FINAL_POSITION.md` §1's corollary says *the ceiling on any verification
schedule is the detector it schedules*, and `KETS_EXTENSION.md` turns that
into a falsifiable prediction: **give the scheduler a detector materially
above chance and scheduling should win.**

That prediction has never been tested with a real detector. The only
backoff-vs-uniform pair on disk is `VC.DET3_B` / `VC.DET3_U`, which carry
`detector: 'synthetic', det_recall: 0.3`. Full enumeration of every cell
under the campaign glob, by `(policy, detector, recall, tlow, dose,
kets, refall)`:

| policy | detector | tlow | dose | kets | refall | cells |
|---|---|---|---|---|---|---|
| backoff | bvd | — | z=1 | – | – | 11 |
| backoff | bvd | 000 | **z=10** | kets | – | **10** |
| backoff | bvd | 000 | **z=10** | kets | **refall** | **10** |
| backoff | bvd | 000 | z=1 | – | – | 33 |
| backoff | bvd | 000 | z=1 | – | refall | 10 |
| backoff | bvd | 000 | z=1 | kets | – | 10 |
| backoff | synthetic | 000 | z=1 | – | – | 16 |
| uniform | bvd | — | z=1 | – | – | 36 |
| uniform | synthetic | — | z=1 | – | – | 16 |

**`uniform` has zero cells at z = 10, under any detector.** That single
missing arm is this plan.

## 2. Why z = 10 and not z = 5

z = 5 does not exist in the campaign configuration. Across **all 152
cells** under the campaign glob there are exactly two attack amplitudes on
disk: z = 1 (132 cells) and z = 10 (20 cells). Nothing at z = 2, 3 or 5.

And at z = 10 the detector is already measured as materially above chance
**in the configuration the scheduler runs in**
(`verify_kets_detector.py --dose 10 --refall`):

| detector at z = 10, 500 rounds, 10 seeds | AUC |
|---|---|
| BVD as published (starved reference set) | 0.6458 |
| KeTS | 0.7849 |
| **BVD repaired (`--bvd-reference-all-sampled`)** | **0.9108** |

+0.2650, 10/10 seeds, p = 0.0020 at a floor of 0.0020. The cohort-10
placebo, where both reference sets are already full, moves **+0.0026** —
which is what makes the gain attributable to the reference set rather than
to the scoring.

## 3. THE BLOCKING FINDING: the registered primary endpoint is degenerate here

`PREREGISTRATION.md` B2 fixes the primary endpoint as the **never-caught
fraction**, backoff minus uniform, paired on seed. Measured on the z = 10
backoff arm that already exists (`VTD.rmttd_by_seed`, τ = 100, 10 seeds):

| arm | never-caught per seed |
|---|---|
| z=1 published | 0.0, 0.3, 0.3, 0.1, 0.3, 0.1, 0.3, 0.2, 0.4, 0.1 |
| z=1 instrumented | 0.1, 0.2, 0.1, 0.0, 0.2, 0.2, 0.4, 0.4, 0.4, 0.2 |
| **z=10 instrumented** | **0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0** |

At z = 10 the backoff arm catches every attacker in **9 of 10 seeds**. The
paired difference against any uniform arm is therefore pinned at or near
zero by one side alone, and most seeds will tie exactly.

This is not a guess. It is the failure mode **B8a already measured** at
synthetic recall 0.3: eight of ten seeds tied at exactly zero, two
informative seeds remained, and the attainable floor rose from 0.0020 to
**0.5000** — the registered exact test could not return a significant
answer whatever the effect. B8a's own words: *"an endpoint that cannot
return a significant answer is not a primary endpoint"* (B10.2).

**So running this arm under B2 would spend ~11 hours to produce a
predictably untestable result.** The endpoint must be fixed first.

## 4. The endpoint, pre-registered now

**Primary: restricted mean time to detection (RMTTD), paired on seed,
τ = 25 appearances.** B3's secondary endpoint at z = 1 is promoted to
primary at z = 10, and the reason is mechanical rather than convenient:
B3's own caveat says RMTTD at z = 1 is *"largely a restatement of B2 with
the sign supplied by it"* — at n = 10 the decomposition is cure **+11.00**,
timing **−1.90**, so the never-caught component dominates. At z = 10 the
never-caught component is ~0 by §3, so RMTTD there is **pure timing**,
which is exactly and only what a scheduling claim is about. The endpoint
that was a restatement at z = 1 is the one live endpoint at z = 10.

**Why τ = 25 and not B3's τ = 100.** τ = 100 was fixed for z = 1, where
RMTTD is 33.21 appearances. At z = 10 it is 4.30, so τ = 100 sits 23× above
the scale being measured and the statistic is dominated by the rare
censored attacker. Measured sensitivity on the existing z = 10 backoff arm:

| τ | RMTTD mean | sd | min | max |
|---|---|---|---|---|
| 8 | 1.73 | 0.45 | 1.00 | 2.50 |
| 16 | 2.22 | 0.94 | 1.00 | 4.10 |
| **25** | **2.61** | **1.50** | 1.00 | 5.90 |
| 50 | 3.56 | 3.05 | 1.00 | 10.40 |
| 100 | 4.30 | 4.06 | 1.00 | 11.30 |

τ = 25 is ~6× the mean detection time, so it censors little, and its sd is
a third of τ = 100's. **The full curve is reported every time**, never the
chosen τ alone. This choice is made from the backoff arm only — the arm
that already exists — and therefore cannot be steered by the comparison,
which does not exist yet.

**Co-primary: paired final-round accuracy difference**, following B10.2's
precedent for the sign_flip arm. There is room for it to move: measured
final-round accuracy is **0.3510 (sd 0.0137)** at z = 10 against **0.5699
(sd 0.0129)** at z = 1, so the attack costs ~0.22 accuracy and a schedule
that detects sooner has something real to recover.

**Secondary, reported with floors, never as a headline:** never-caught
fraction (B2), kept so the degeneracy is visible rather than hidden, and
`caught_within_k_by_seed`.

**Test:** unchanged — exact paired sign-flip, two-sided, α = 0.05, with the
attainable floor printed beside every p (B4). Holm across the family
(2 primary + 2 secondary) × 1 arm (B5).

**Decision rule, fixed now.** 10 seeds gives a floor of 0.0020 only when
all 10 are informative; on a tie-heavy endpoint the floor rises and the
result is uninformative by construction. Report the floor first, the p
second. A p at or above its own floor is reported as *untestable*, never
as "no effect".

## 5. What to run

**One arm, 10 seeds.** The backoff partner already exists
(`..._refall_kets_tlow000_ai-100_naive`, 10 cells).

Cost matching is taken from the arm it pairs against, exactly as the z = 1
pair did (its `unif0213` tag came from the z=1 backoff rate of 0.2135):

| arm | mean verification rate | min | max |
|---|---|---|---|
| z=1 backoff published | 0.2135 | 0.2012 | 0.2234 |
| z=1 backoff refall | 0.1490 | 0.1412 | 0.1526 |
| z=10 backoff kets | 0.2596 | 0.2484 | 0.2706 |
| **z=10 backoff kets+refall** | **0.2319** | 0.2140 | 0.2540 |

So the comparator is `--uniform-verify-p 0.232`.

```bash
# From the repo root, on the machine with the venv.
# One cell per seed; ~68 min each (MEASURED from total_time_seconds).
for sd in 1 2 3 4 5 6 7 8 9 10; do
  PYTHONPATH=. .venv/bin/python3 experiments/pilot_skip_comparison.py \
    --arms tavs_skip \
    --num-clients 50 --clients-per-round 10 --rounds 500 \
    --data-split dirichlet --data-alpha 1.0 \
    --label-noise-type cifar10n --cifar10n-label-set worst \
    --cifar10n-path data/cifar10n/CIFAR-10_human.pt \
    --noisy-client-fraction 0.0 --label-noise-rate 0.0 \
    --local-epochs 5 --model-type cifar_cnn \
    --trust-signal pretrain_loss_var --pretrain-loss-var-rescale 0.5,20 \
    --alpha-trust 0.7 --trust-weighted-aggregation \
    --byzantine-fraction 0.2 --attack-types alie --attack-intensities 10.0 \
    --no-adaptive-evasion --log-oracle-signals \
    --verification-policy uniform --uniform-verify-p 0.232 \
    --uniform-apply-trust-floor \
    --theta-low 0.0 --deterministic-strict \
    --bvd-reference-all-sampled --log-kets-temporal \
    --seeds "$sd" --results-dir results/z10_uniform_refall
done
```

Every flag except the four that change is copied from
`run_overnight.sh`'s `common_args()`, which is the single definition the
existing arms were produced from. The four that change, and why:

1. `--attack-intensities 10.0` — the dose. This is the arm.
2. `--verification-policy uniform --uniform-verify-p 0.232` — the
   cost-matched fixed rate, at the partner's measured rate.
3. `--uniform-apply-trust-floor` — **ON**, against the flag's own default.
   The existing `DET3_U` uniform arm carries `tlow: 0.3` while `DET3_B`
   carries `tlow: 0.0`, so the registered z = 1 pair differs in the trust
   floor as well as the policy. Here both arms run `--theta-low 0.0`, so
   the floor is inert in both and the comparison isolates the decay curve,
   which is what the flag's help text says this setting is for.
4. `--bvd-reference-all-sampled --log-kets-temporal` — match the partner
   exactly. The partner is instrumented, so this arm must be too, or the
   pair differs in two things at once (`SESSION_RULES.md` rule 6).

## 5b. The command was SMOKE-TESTED, and it was wrong

**2027-01-02.** Run at `--rounds 2 --local-epochs 1` before committing any
of the 11.4 hours, per `SESSION_RULES.md` ("the credential a long job will
need is tested at minute 0, not discovered at minute 68"). Two findings,
both of which would have cost a run:

1. **The flag was `--kets`, which does not exist.** It is
   `--log-kets-temporal`. The command above would have failed in the first
   second with an argparse error. Corrected.
2. **`uniform_apply_trust_floor` was not part of a cell's identity.** A
   uniform arm with the trust floor and one without shared a `cell_key`,
   so this arm would have pooled silently into `RUNG1B_U`'s numbers.
   `verify_claims.cell_key` now carries `unif_tlow`, defaulting to False so
   every published filter keeps selecting exactly what it did
   (`src/tests/test_cell_identity_unif_tlow.py`, 5 tests). This is the
   fifth time that field has been missed — after `atk`, `refall`, `kets`
   and `z` — and **the first caught before the data landed**; the first
   three were found only after they had moved a published number.

Verified working: flwr 1.45.0 / torch 2.6.0+cpu in this container,
`data/cifar10n/CIFAR-10_human.pt` present, the run completed and wrote
`pilot_results.json`. The cell tag it produced is
`..._pol-uniform_..._atk-alie_refall_kets_unif0232_unif-tlow_tlow000_ai-100_naive`,
which differs from the backoff partner only in `pol-uniform` and the two
`unif*` segments — every other segment matches.

**The selector to analyse it with**, confirmed by running `cell_key` on
the smoke cell:

```python
Z10_UNIFORM = dict(detector="bvd", det_recall=1.0, policy="uniform",
                   p=0.232, tlow=0.0, noise=0.0, rs_hi=20.0, byz=0.2,
                   refall=True, atk="alie", kets=True, z=10.0,
                   unif_tlow=True)
```

*(The smoke run's own numbers are meaningless — 2 rounds, 1 epoch, late
accuracy 0.113. It tested that the command runs and is analysable, not
what it measures.)*

**Runtime: 10 × 68.2 min ≈ 11.4 h**, not the ~23 h an arms-pair would
cost. Only one arm is missing.

## 6. Known confounds, measured not assumed

- **KeTS instrumentation.** Both z = 10 arms are instrumented, so the
  comparison cannot separate instrumentation from dose. Measured inertness
  at z = 1: BVD scores 0.5170 on instrumented cells against 0.5151 on
  uninstrumented (+0.0019), and final accuracy is 0.5694 (sd 0.0151)
  against 0.5699 (sd 0.0129) — a 0.0005 difference inside a 0.013 sd. So
  it is approximately inert on both the detector and the outcome at z = 1.
  **Not measured at z = 10**, because no uninstrumented z = 10 cell exists.
  State this; do not claim it transfers.
- **Reference-set setting is unrecorded in the older dose tree.** The
  40-round `atk_alie_v2_a10_twagg` tree's config holds 29 keys and has no
  `bvd_reference_all_sampled` field at all, so its configuration cannot be
  read back. Any comparison against that tree is uncontrolled on this
  axis.
- **Verification rate is matched in the mean, not per seed.** The
  partner's rate ranges 0.2140–0.2540 across seeds, a maximum deviation of
  **0.0221** from its own mean, so no single fixed rate can hold every seed
  inside ±0.02 — that tolerance would flag a seed before the comparator has
  run. **The tolerance is ±0.025**, which the partner's own spread
  satisfies, and the realised rate is reported per seed either way. A seed
  outside it is reported as rate-mismatched, not dropped.
  *(Corrected 2027-01-02: this section first stated ±0.02, which the
  partner arm already breaches. The test
  `test_the_comparator_rate_is_matched_to_the_partner_it_pairs_against`
  caught it and now pins both bounds.)*

## 6b. A claim made in conversation that this page corrects

On 2027-01-01 I wrote, in chat: *"In the 500-round campaign configuration
the same detector at z = 10 reads 0.6672, not that tree's 0.9881 — a 0.32
gap at the same nominal dose."* Checked against the data, three parts of
that are wrong or under-stated:

1. **"the same detector" is not right.** 0.6672 is BVD with the
   **published, starved** reference set. The repaired figure on the same
   cells is **0.9108**, which sits close to the dose tree's 0.9881. So the
   gap is mostly the reference-set defect, already measured, not an
   unexplained population effect. Presenting 0.6672 as the campaign's
   z = 10 reading, against a repaired arm that exists, overstated the gap.
2. **"at the same nominal dose" under-describes the difference.** The two
   populations differ in more than amplitude: 40 rounds against 500; about
   a third of attackers at z = 10 (the tree cycles `[1.0, 5.0, 10.0]`)
   against all of them; and a different config schema entirely — the dose
   tree's config holds 29 keys, carries `strategy_class` and
   `validate_promotion_feasibility`, and **has no
   `bvd_reference_all_sampled` field at all**, so its reference-set setting
   cannot be read back from the record.
3. **"only z = 1 and z = 10 exist" was asserted from a five-value probe**
   (z ∈ {1, 2, 3, 5, 10}), which is not proof of an absolute. It now has a
   full-population enumeration — every cell under the campaign glob, 152 of
   them, holds either 1.0 or 10.0 — and `cells_by_dose()` plus
   `test_only_two_doses_exist_full_population` keep it honest.

What survives unchanged: z = 5 has no cells in the campaign configuration,
and the recommendation to run at z = 10 rather than z = 5 stands — for the
stronger reason that the repaired detector is measured at **0.9108** there.

## 7. What this arm cannot settle

One dose, one attack, one dataset, one architecture, one detector.
It can **falsify** the corollary — if scheduling still fails to beat the
fixed rate with a detector at AUC 0.9108, "the ceiling is the detector" is
wrong, and that is the strong outcome. If scheduling wins, the mechanism
is confirmed at one point on the dose curve and nowhere else. Neither
result generalises to z = 2–5, which has no cells at all.

## 8. Reproduce every number on this page

```bash
python3 -I experiments/verify_kets_detector.py --dose 10 --refall  # 0.6458/0.7849/0.9108, placebo +0.0026
python3 -I experiments/verify_auc.py --by-seed                     # the dose curve, per seed
python3 -I experiments/verify_detector_cohort.py --arm-contrast \
  results/z1_repair_20261231T090919Z results/z1_published_20261231T090919Z
python3 -I experiments/plan_z10_inputs.py                          # §3, §4, §5 tables
```
