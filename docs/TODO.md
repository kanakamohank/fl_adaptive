# Open work, in priority order

Each item says what it decides, what it costs, and what it blocks. Nothing
here is a nice-to-have: anything that stopped mattering has been deleted
rather than demoted.

---

## 1. ~~Recall 0.3 to n = 10~~ — **DONE 2026-12-22. The question is answered, and the answer is "untestable".**

**What was expected.** That this arm would decide `PREREGISTRATION.md` B8's
two-adjacent-qualities clause, because recall 0.5 and 0.9 have never-caught
differences of identically [0, 0, 0] and no number of seeds moves them, so
recall 0.3 was the only adjacent quality that could ever contribute.

**What happened.** The seeds landed and the clause turned out to be
**unsatisfiable at this quality too** — for the same structural reason, one
step further along. At recall 0.3 the detector catches 98 of 100 attackers
under backoff and 100 of 100 under uniform, so **8 of the 10 seeds tie
exactly** on the primary endpoint. Two informative seeds remain and the
attainable floor is **0.5000**, which is exactly the observed p.

**So the item did not fail; the premise behind it was wrong.** It assumed the
obstacle was seed count. The obstacle is that the primary endpoint has
almost no variance wherever the detector is good enough to catch nearly
everything. Recorded as `PREREGISTRATION.md` **B8a**.

**What the seeds did buy** (all at n = 10, `DETECTOR_LIMITS.md` §2a):

| | real BVD | recall 0.3 |
|---|---|---|
| never caught (of 100) | 21 vs 10 | 2 vs 0 |
| primary endpoint, exact p | **0.0156** | 0.5000 (= floor) |
| RMTTD total | +9.10 | **−6.27** |
| &nbsp;&nbsp;of which cure | +11.00 | +2.00 |
| &nbsp;&nbsp;of which **timing** | −1.90 | **−8.27** |
| caught-within-4, exact p | 0.7812 | **0.0059** |

The mechanism, measured and decomposed: **backoff trades tail coverage for
speed.** Against a weak detector the tail dominates and backoff loses the
registered endpoint; at recall 0.3 the tail nearly vanishes and backoff wins
decisively on speed. Whether that trade is worth taking is a question about
the detector and the deployment, **not about the schedule** — which is the
honest headline the campaign now supports.

**Still not a registered positive result**, and the reason has changed: not
the Holm correction (at m ≤ 3 it does not carry the conclusion) and not seed
count, but clause (b) being unsatisfiable at every adjacent quality.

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

**Status 2026-12-22: amended in time** (B5a, before the seeds landed), and
the recall-0.3 result has now **vindicated the rule it asked for**. The
degenerate-test problem was real and was worse than B5a stated: recall 0.3
at n = 10 is *also* degenerate on the primary endpoint (8 ties, floor
0.5000), so **seven** of the eight registered tests could never reject, not
six. `attainable_floor()` in `verify_targeting_decomposition.py` implements
the exclusion test on the observed tie structure, and the script now labels
any p sitting at its own floor. The remaining gap is that the rule is
applied in code but still not written into B5 as a *design-time* criterion.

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
(0.1954 / 0.3445 / 0.4571 / 0.5878 at recall 0.155 / 0.3 / 0.5 / 0.9), so this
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
