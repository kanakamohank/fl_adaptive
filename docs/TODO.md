# Open work, in priority order

Each item says what it decides, what it costs, and what it blocks. Nothing
here is a nice-to-have: anything that stopped mattering has been deleted
rather than demoted.

---

## 1. Recall 0.3 to n = 10 — the only thing blocking a registered positive

**Why.** `PREREGISTRATION.md` B8 requires the primary endpoint to clear on
**two adjacent detector qualities**. Real BVD cleared unadjusted at n = 10
(7 of 10 seeds, exact p = 0.0156). Recall 0.3 sits at n = 3, where the
permutation floor is 0.250 — it is **uninformative, not contradictory**. It
is the only adjacent quality that can ever contribute, because recall 0.5 and
0.9 have never-caught differences of identically [0, 0, 0] and no number of
seeds moves them.

**Cost.** 14 cells, ~16 h. Seeds 4–10, backoff and matched uniform.

**Overnight command:**

```
nohup bash -c '
DETECTOR_PAIR=1 DET_RECALLS="0.3" DET_FPR=0.05 MATCH_P=0.1987 \
  BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="4 5 6 7 8 9 10" HOURS=18 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
echo "===== RECALL 0.3 seeds 4-10 finished, exit=$? ====="
' > recall03_seeds.out 2>&1 &
```

**Both flag questions resolved before writing the command down**, rather
than after:
1. **`PLAIN_ONLY` is deliberately absent — it would have been dead code.**
   The dispatcher tests `DETECTOR_PAIR` at line 415 and `PLAIN_ONLY` at
   line 434, so with both set `DETECTOR_PAIR` wins, runs
   `det_backoff_stage` + `det_uniform_stage`, and exits before `PLAIN_ONLY`
   is ever read — taking its `MATCH_P` guard with it. Hence point 2.
2. **`MATCH_P=0.1987` is mandatory and unguarded on this path.** It is the
   recall-0.3 backoff cost, not the rung-1b 0.213. `det_uniform_stage`
   honours `MATCH_P` when set and otherwise recomputes the rate from
   whatever cells exist — which adding seven backoff seeds would move,
   changing the uniform tag and forking the arm. Verified: 0.1987 produces
   the `unif0199` tag that the three committed recall-0.3 uniform cells
   already carry, so `--skip-completed` keeps recognising them.

**What it decides.** If recall 0.3 clears at n = 10 in the same direction,
B8 is satisfied and the campaign has a registered positive result — that
trust-adaptive backoff is *worse* than a cost-matched fixed rate at weak
detectors. If it does not clear, the result stands as a consistent direction
with an unmet registered bar, which is still reportable and still honest.

---

## 2. Fix the B5 family definition before any further registered test

`PREREGISTRATION.md` B5 sets the Holm family at (2 endpoints) × (4 arms) = 8.
Four of those tests **cannot** be significant: recall 0.5 and 0.9
never-caught are structurally zero, and recall 0.3 at n = 3 has a 0.250
floor. Including degenerate tests inflates *m* and penalised the one real
test (0.0156 → 0.1250 at the family of 8). **Amended 2026-12-21:** the
defensible family is 4, giving **0.0625** — B3 declares the secondary
endpoint non-independent, so it cannot inflate the family. And it is SIX of
the eight tests that could never reject, not four: the n = 3 permutation
floor of 0.250 binds all three synthetic arms on both endpoints. Recorded in
B5a; the verdict is unchanged at m = 4, 6 or 8.

This is a flaw in how the plan was written, not in the data. It must be
amended **before** the recall-0.3 seeds land, otherwise the amendment is
post-hoc. The amendment should state a rule for excluding structurally
degenerate tests — zero variance, or n below the level where the floor
exceeds α — decided on the design, never on the observed p.

---

## 3. On-off adversaries — never run, and the threat model says they decide it

`THREAT_MODEL.md` names the attacker's choice of *when to start* as the
capability that decides the thesis. Every cell in the campaign attacks from
round 0, which is the case most favourable to backoff: a client with no
history is verified at p = 1.0 on its first appearance and p = 0.5 on its
second. At least one on-off arm is needed before any directional claim about
scheduling generalises.

---

## 4. The stealth–damage frontier over ALIE dose z

Damage is now measurable at 500 rounds (−0.0171, 3/3 seeds) but the arm runs
at z = 1, where AUC is 0.5151. At z = 10 AUC is 0.9881 — trivially
detectable. The useful experiment plots damage against AUC over
z ∈ {1, 3, 5, 10} plus sign_flip, then runs the scheduler at the dose where
damage is significant **and** AUC is intermediate. Without that, every
scheduling result sits at one corner of the trade-off the attack was designed
to exploit.

---

## 5. Decide whether the hybrid architecture is worth building

Free statistical score on every sampled client; expensive proofs allocated by
that score. It is the only framing where rationing has economic force —
`THREAT_MODEL.md` concedes that under server-side detection "there is little
cost to ration". But it is **inert at the measured score quality**: with real
BVD driving the schedule, attackers receive **19.5%** of the budget —
marginally *below* their 20% population share, i.e. no targeting at all. The measured requirement is already in hand
(0.1954 / 0.3512 / 0.4571 / 0.5878 at recall 0.155 / 0.3 / 0.5 / 0.9), so this
is a design decision, not an experiment.

---

## Deliberately not doing

- **Extending recall 0.5 and 0.9 to n = 10.** 28 cells, ~32 h, and the
  primary endpoint has zero variance in both — it cannot move.
- **Swapping BVD for another peer-comparison statistic** (DnC, FedCut,
  spectral). AUC is flat in cohort size, including 0.5220 at full
  verification, and the cross-round accumulation gain evaporates at our
  verification rate (~0.91 co-verified rounds per pair, not ~20).
- **Enabling the repaired detector for the main campaign.** Validated as a
  correctness fix only (AUC +0.067 over 3 seeds, mechanism confirmed in all
  three). Turning it on would require re-running all 21 cells and
  recalibrating `tau_z`, which was set on the old σ scale.
