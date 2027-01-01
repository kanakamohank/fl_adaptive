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

## 2. ~~Fix the B5 family definition~~ — **DONE, amended 2026-12-21 as B5a.**

*Kept because the reasoning is load-bearing for any future registered test.*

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

**Second reason, added 2026-12-22.** Staggered start times are also the
*only* way to get **per-attacker** damage attribution. Server accuracy is one
global number per round, and all ten attackers currently start within a few
rounds of each other, so no slice of accuracy can be assigned to one
attacker. `verify_damage_before_detection.py` measures exposure and damage at
the *cell* level for this reason and says so explicitly.

**Code landed 2026-12-25 — the knob now exists; no run has been done.**
There was no attack-timing option anywhere in the pipeline (verified by grep
over `experiments/pilot_skip_comparison.py` and `src/tavs_v2/*.py`: the only
hits were `trust_weighting_start_round`, an unrelated trust warm-up, and
read-only `first_attack_round` bookkeeping). Rather than script a one-off,
the option was added to the real code:

* `src/attacks/attack_schedule.py` — the three schedules from **ADAPT**
  (arXiv 2612.34076v1, pp. 22-23), so the result is comparable to a published
  threat-timing model instead of one we invented:
  `clean_surge` (0 -> 0.4 -> 0 of the population, boundaries T/3 and 2T/3),
  `gradual_infiltration` (0.1 -> 0.5 linear), `multi_regime`
  (0.10/0.30/0.50/0.20 over four equal blocks).
* `--attack-schedule` on the runner; default **`always`** = the historical
  always-on behaviour, so every stored result reproduces unchanged (asserted
  by test, and the full-suite failure set is byte-identical before and after:
  13 pre-existing failures both ways).
* An inactive attacker calls `behave_honestly()` — it trains honestly that
  round, it does not sit the round out — and reports
  `inactive_this_round=True`, kept separate from `evaded_this_round` so
  "quiet by schedule" and "quiet because it thinks it is watched" never mix.
* A non-default schedule gets its own `sch-<name>` directory segment, so a
  schedule arm cannot overwrite an always-on run or be reused by
  `--skip-completed`.
* **The run is refused before it starts** if `--byzantine-fraction` does not
  fund the schedule's peak. `clean_surge` needs **>= 0.4** and the other two
  **>= 0.5**; the campaign's standing 0.2 funds none of them. A clipped run
  would complete and its numbers would look like the schedule's, which is
  worse than a crash.

Tests: `src/tests/test_attack_schedule.py` (32) and
`src/tests/test_attack_schedule_plumbing.py` (20), all passing. Full suite
after the change: **606 passed, 12 failed** against a pre-change baseline of
**553 passed, 13 failed** — the failing set is the same minus one, because the
`--help` fix below repaired a test that was already red.

**Five defects a reviewer agent found in the first version, all fixed and
all now covered by a regression test:**

1. `multi_regime`'s blocks were a fixed `ceil(T/4)`, which makes the LAST
   block the short one — and at T = 9 the fourth regime (0.20) **never ran at
   all**. A short pilot would silently never exercise the phase the schedule
   exists to test. Now scaled by round index: every regime present at every
   T from 4 to 200 (swept), still exactly 25/25/25/25 at ADAPT's T = 100.
2. The refusal advised a `--byzantine-fraction` that **was itself refused**.
   Demand is rounded half-up, the pool is built by truncation, so at N = 25 a
   0.5 peak needs 13 but `int(25 * 0.5) = 12` — a dead-end loop. The advised
   fraction is now verified against the pool's own formula; swept over 3
   schedules x N = 2..200 (597 cases), zero dead ends.
3. `inactive_this_round` **never left the client**: the metrics forwarder uses
   a whitelist and the key was not in it, so the server labelled an inactive
   round `underlying_client_reported_nothing` — the exact string the code's
   own comment says means "hunt for a plumbing bug". There are now three
   distinct reasons, `inactive_by_schedule` first. *This is the defect that
   falsified the "never mix" claim made in the paragraph above.*
4. Half-up rounding was `int(x + 0.5)` on a float, which rounds a true tie
   DOWN when the float lands just under .5: `gradual_infiltration` at
   T = 100, N = 99, r = 10 is exactly 27/2 = 13.5 and returned **13**. The
   fractions are now exact rationals.
5. Four tests asserted on source text rather than behaviour — including the
   one named for defect 3, which passed while the bug was live. All replaced
   with tests that run the real code path.

**Separately fixed, pre-existing:** `--help` on the runner crashed with
`ValueError: unsupported format character 'B'` — a single `%` in a help
string at line 1159 (`'20% Byzantine'`), which argparse read as a format
specifier. One character. It was breaking
`test_pilot_arms_flag.py::test_help_mentions_arms_and_parser_accepts_it`,
one of the 13 standing failures.

**What is still not done:** no schedule has been run. Note the pool change is
not free — at `byzantine_fraction` 0.4 or 0.5 the arm is **not** cost- or
population-comparable to the existing 0.2 cells, so a schedule arm needs its
own always-on control at the same fraction before any comparison is drawn.

---

## 3b. ~~Damage before detection~~ — **DONE 2026-12-22, and it changes the priority order**

`verify_damage_before_detection.py` — 16 anchors, 18 unit tests, **zero new
compute** (analysis of runs already on disk; `pipeline_results.json` carries
501 per-round accuracies plus `first_attack_round` / `first_flag_round` per
client).

**Result: exposure and damage are decoupled at this attack strength.**
Backoff's extra exposure is real and significant — **+444.4 attacker-rounds**
per seed against the real detector (exact p = 0.0391), **−309.0** at recall
0.3 (p = 0.0508), with the sign reversing exactly as §2a predicts. The
accuracy cost of it is **+0.0001** over that window, in the *wrong* direction
(p = 0.8379).

**Why: arithmetic, not noise.** The whole attack costs −0.0116 accuracy over
the run, so a 27% slice of exposure predicts ≈0.003 even under a linear
damage model — below seed-to-seed spread. `DETECTOR_LIMITS.md` §2b.

**What it does to this list.** It converts item 3c below from "would be nice"
into **the blocking dependency**: no amount of extra seeds on ALIE can show
that scheduling costs accuracy, because the ceiling is the attack's own
weakness. It is now the highest-value remaining experiment, and it is
**blocked by a code defect, not by compute**.

---

## 3c. ~~An attack arm that demonstrably hurts~~ — **COMPLETE at n = 10, 2026-12-24. The campaign's first genuine negative result.**

**What it was for.** Item 3b established that ALIE is too weak for exposure
to cost measurable accuracy, so every scheduling comparison was anchored to
an adversary with no demonstrated cost.

**The premise now holds.** Against the same no-attack control, over the whole
run: **sign_flip −0.0665** against **ALIE −0.0116**. That is **5.7×**, and
at 10 control seeds both are **established** (exact p = 0.0020, all ten
seeds agreeing). The
campaign finally has a consequential adversary.

**And the schedule still does not matter — now shown at n = 10.** The
3-seed schedule figures that stood here until 2026-12-24 (log-rank
z = −0.012, accuracy difference −0.0028, never-caught 0 vs 1) all sat at
the 0.250 floor and are superseded by the result below; the never-caught
direction flipped once the seeds arrived.

### DONE. The extension ran and the answer is a real null.

At n = 10 the registered primary endpoint (`PREREGISTRATION.md` B10.2,
paired accuracy over the whole run) returns **+0.0008, exact p = 0.6289**,
against an attainable floor of **0.0020**. The floor is the point: the test
*could* have found an effect and did not, so by B9's definition this is a
**genuine negative result**, not an uninformative one — the campaign's
first on this question. The effect is also 9× smaller than the practical
threshold fixed in advance. All five registered predictions held.

Every secondary agreed at floor 0.0020: exposure +4.0 appearances
(p = 0.8477), load +18.4 attacker-rounds (p = 0.8652), RMTTD +0.89
(p = 0.7051), log-rank z = −0.737 (p = 0.461).

**The 3-seed figures were noise, as their floor warned**: never-caught went
0 vs 1 to **6 vs 4** and the direction flipped.

**The control is now at 10 seeds too (item 3d, done 2026-12-24)**, so the
damage figures are no longer 3-seed numbers: both are established at
exact p = 0.0020.

`DETECTOR_LIMITS.md` §2c has the full table.

---

## 3d. ~~Extend the no-attack control to 10 seeds~~ — **DONE 2026-12-24.**

**The premise is now established, not merely directional.** With the
control at 10 seeds the damage figures stop being 3-seed numbers at their
0.250 floor:

| | damage vs control | exact p | floor |
|---|---|---|---|
| ALIE | **−0.0116** | **0.0020** | 0.0020 |
| sign_flip (backoff) | **−0.0665** | **0.0020** | 0.0020 |
| sign_flip (fixed rate) | **−0.0673** | **0.0020** | 0.0020 |

All ten seeds agree in direction in every row, so each p sits at its floor
— here that means the *most extreme outcome available*, and it clears
α = 0.05 comfortably. **All four B11 predictions held**, including the
discipline one: B10's primary endpoint is byte-identical at +0.0008,
p = 0.6289, because the control is not in that comparison.

**So §2c's conclusion stands on a premise that is now measured rather than
assumed:** against an adversary costing −0.0665 accuracy — established, not
directional — the choice of schedule still changes nothing measurable.

---

## 3c-bis. (NOT A TASK — method notes.) How the sign_flip arm was unblocked

**Why it was first.** Item 3b established that ALIE is too weak for
*exposure* to cost measurable accuracy.
*(Superseded 2026-12-27: this paragraph went on to say "every scheduling
comparison in the campaign **is** therefore anchored to an adversary with
no demonstrated cost", in the present tense. That is no longer true and is
contradicted by this file's own items at lines 206-210 and 265-267. ALIE's
total damage is **established** -- −0.0116 over the whole run, exact
p = 0.0020 against a floor of 0.0020, 10 of 10 seeds, since the control
reached 10 seeds on 2026-12-24. What item 3b showed is narrower: the extra
exposure backoff creates costs nothing measurable, which is a statement
about the exposure difference, not about the attack.)*
`sign_flip` loses **−0.0656** with an interval excluding zero — an attack
where "caught sooner" could actually mean something.

**UNBLOCKED 2026-12-22. All three changes have landed** — the arm can now be
queued. What was wrong, and what was done:

1. **`run_long500_all.sh` hardcoded the attack type.** Now
   `ATTACK_TYPES="${ATTACK_TYPES:-alie}"`, with an early guard that rejects an
   unknown name *before* the preflight rather than after a cell has consumed a
   slot, and that exports `LONG500_ATK` so the matched-rate lookup knows which
   arm it is building. The underlying tool was always ready
   (`pilot_skip_comparison.py:1097`).
2. **`analyse_long500.py` did not extract the attack type**, so it was not in
   `group()`'s key. It is now field 11, and the matched-cost search
   (`back_rate`, `same`, `pool`) also requires it — otherwise a sign_flip
   uniform cell could still be paired against an ALIE backoff cell at matched
   cost and the difference reported as a scheduling effect.
3. **`verify_claims.py:load()` did not extract it either.** It does now, and
   **all ten** filter constants pin `atk="alie"`.

**The fix was made once, not three times.** The canonical definition lives in
the new `experiments/cell_identity.py` and all three scripts import it;
`src/tests/test_attack_type_plumbing.py` asserts they import the *same
function object*, so they cannot drift apart again. That is the point — this
was the **thirteenth** instance of one bug shape (floor, theta_low, noise,
rescale, detector, recall, byz, refall each did it), and every previous fix
added another copy.

**One subtlety the shared definition gets right.** The no-attack control
carries `attack_types: ["null_space"]` — the CLI default — while having zero
attackers. Keyed raw, a control queued beside an ALIE sweep would be a
different arm from one queued beside a sign_flip sweep, although the two runs
are physically identical. `attack_tag()` collapses both to `"none"` whenever
`byzantine_fraction` is 0.

**The guard worked.** Adding field 11 to `group()` immediately failed four
tests in `test_control_never_pools.py`, including
`test_fixture_covers_every_field_group_reads` — one loud failure in one file
instead of three opaque `KeyError`s surfacing later in the analysis scripts.

**Verified unchanged on existing data**, which is the point of a key that only
splits what is genuinely different: `verify_claims.py` 26/26,
`analyse_long500.py` reproduces every figure exactly (0.2135 vs 0.2194 at
2.8%, 21 vs 10 never caught, z = −1.721; 0.1984 vs 0.2087 at 5.2%, 2 vs 0,
z = +3.453), full suite 517 passed with no new failures.

**Step-by-step, with the pre-registered decision rule:**
`docs/RUNBOOK_SIGNFLIP.md`. The short version:

**Pass 1 — backoff cells (~3.4 h).** No `MATCH_P`: `BACKOFF_ONLY=1` takes its
own branch at `run_long500_all.sh:475` and exits before the refusal at 486.

```
ATTACK_TYPES=sign_flip PLAIN_ONLY=1 BACKOFF_ONLY=1 \
  BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="1 2 3" HOURS=5 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
```

**Pass 2 — read the realised cost, then match it (~3.4 h).**

```
LONG500_THETA_LOW=0.0 LONG500_NOISE=0.0 LONG500_RESCALE=0.5,20.0 \
LONG500_DETECTOR=bvd LONG500_DET_RECALL=1.0 LONG500_BYZ=0.2 \
LONG500_REFALL=0 LONG500_ATK=sign_flip \
  .venv/bin/python3 experiments/long500_gate.py --rates     # take the s=1.0 row
```

then the same command as pass 1 with `BACKOFF_ONLY` dropped and
`MATCH_P=<that rate>`.

**Why two passes, and not one.** `PLAIN_ONLY=1` refuses to start unless
`MATCH_P` is pinned (line 486), because adding backoff seeds moves a
recomputed rate, which changes the uniform tag, which stops
`--skip-completed` recognising finished uniform cells — that forked the arm
once and wasted 3 cells. A **new** arm has no backoff cost to match yet, so
there is nothing honest to pin on pass 1. **Do not reuse the ALIE arm's
0.213**: a different attack changes the trust trajectory, so the cost, so the
arms would not be cost-matched and the comparison would be void.

**The filter recipe above is verified**: swapping `LONG500_ATK=alie` into it
prints `1.0 0.2135` over 10 seeds, the committed rung-1b cost, and the
sign_flip version prints nothing until pass 1 lands — so no ALIE cell leaks
in.

**Decision rule, fixed before the data** (full version in the runbook): at 3
seeds the exact-test floor is **0.250**, so nothing here can be significant
and nothing should be reported as such. Extend to 10 seeds only if **all
three** seeds point the same way on the primary endpoint; and check the
attainable floor first, because if never-caught is 0 in both arms at every
seed the endpoint is degenerate and more seeds will never help — exactly what
happened at recall 0.3 (B8a).

**Cost.** Backoff + matched uniform, seeds 1–3 to start:
6 cells ≈ **6.7 h** at the measured 4,008–4,067 s per 500-round cell
(`results/long500/campaign.log`). Extend to 10 seeds only if the 3-seed
direction holds — the exact test cannot clear 0.250 at n = 3.

---

## 4. The stealth–damage frontier over ALIE dose z

> **Partly answered 2026-12-27, extended to 10 seeds 2026-12-28, for the
> DETECTOR half.** The z = 10 arm (`ai-100`) now has all 10 seeds. Both
> detectors improve sharply: at gap 1, KeTS d goes **0.5423 → 0.7745** and
> BVD on the same cells **0.5151 → 0.6672**; L2's class separation goes
> **+0.09 → +1.08** sd (11.8×). At 10 seeds the lead is testable and
> significant: **+0.1390, 10/10, p = 0.0020** at a floor of 0.0020. So the
> detector axis of this frontier is measured at two points. **The damage
> axis is not** — nobody has measured what ALIE at z = 10 costs in
> accuracy, which is the other half of a stealth–damage plot.
>
> *Correction:* this entry previously quoted **0.8199 / 0.6704** and
> "3 seeds … floor 0.2500". Those were the 3-seed figures; the 10-seed
> arm gives 0.7745 / 0.6672. The 3-seed numbers were never wrong, but they
> are superseded, and quoting them now would understate the sample and
> overstate the AUC.

Damage is now **established** at 500 rounds (−0.0174 at the final round,
−0.0116 over the whole run, exact p = 0.0020 at a floor of 0.0020, 10 of 10
seeds — was "3/3 seeds" until the control reached 10 on 2026-12-24) but the
arm runs
at z = 1, where AUC is 0.5151. At z = 10 AUC is 0.9881 — trivially
detectable. The useful experiment plots damage against AUC over
z ∈ {1, 3, 5, 10} plus sign_flip, then runs the scheduler at the dose where
damage is significant **and** AUC is intermediate. Without that, every
scheduling result sits at one corner of the trade-off the attack was designed
to exploit.

---

## 5. Decide whether the hybrid architecture is worth building

> **ANSWERED 2026-12-29, and the answer changed from the 2026-12-28 one.**
> The short version: **do not build the hybrid.** The gap it was meant to
> cover was an implementation defect in BVD, and fixing that is strictly
> cheaper and strictly better than adding a second detector.
>
> (a) At the campaign dose a second, orthogonal detector does NOT help:
> KeTS leads BVD by +0.0342 AUC, exact p = 0.0703 against a floor of
> 0.0020 — a genuine null, so the item was always inert *there*.
>
> (b) At z = 10, KeTS led by **+0.1390, 10/10 seeds, p = 0.0020**, and that
> lead was concentrated in small-cohort rounds. On 2026-12-28 this item
> concluded that a hybrid was therefore worth building **only** to cover
> rounds where the cohort is too small for a spatial detector — most
> rounds, since 92.9% of 5,000 scheduled rounds have fewer than 5 verified
> clients and 39.1% fewer than 2.
>
> (c) **That conclusion is now withdrawn.** The small-cohort weakness was
> not a property of spatial detection; it was BVD estimating its centre
> from the verified cohort only. `bvd_reference_all_sampled` widens it to
> every returned client — updates the server already holds, so this costs
> projections, not trust. Repaired BVD scores **0.9108** at cohort ≥ 1
> against 0.6458 published (**+0.2650, 10/10, p = 0.0020**), and **beats**
> KeTS at every stratum (0 of 10 seeds favour KeTS). A cohort-10 placebo,
> where the flag cannot act, gives **+0.0026**, and the gain decays
> monotonically from +0.3816 at cohort 1 — so it is the reference set, not
> a run-to-run difference. Details: `FINAL_POSITION.md` §4.4.
>
> **So the hybrid solves a problem that no longer exists.** One detector,
> correctly configured, covers the small-cohort rounds the hybrid was for.
>
> **What would revive this item**, and neither is speculative: (i) the
> repair lets *unverified* clients shape the centre, attackers included —
> sound at 20% Byzantine, **untested above it**; if it breaks at higher
> Byzantine fractions, the small-cohort gap returns and so does the hybrid.
> (ii) KeTS's **absolute** quality in small-cohort rounds is still
> unmeasured; it is now the weaker detector everywhere measured, so a
> hybrid would be adding the worse signal.

Free statistical score on every sampled client; expensive proofs allocated by
that score. It is the only framing where rationing has economic force —
`THREAT_MODEL.md` concedes that under server-side detection "there is little
cost to ration". But it is **inert at the measured score quality**: with real
BVD driving the schedule, attackers receive **19.5%** of the budget —
marginally *below* their 20% population share, i.e. no targeting at all. The measured requirement is already in hand
(0.1954 / 0.3445 / 0.4571 / 0.5878 at recall 0.155 / 0.3 / 0.5 / 0.9), so this
is a design decision, not an experiment.

---

## 6. Resolve the z = 1 repair arm — **CLOSED 2027-01-01**

**Answer: the repair changes nothing at the campaign dose.**

Both arms re-run from scratch at 10 seeds under determinism-fixed code
(`results/z1_repair_20261231T090919Z`, `results/z1_published_20261231T090919Z`),
differing by exactly one flag (verified: 2 config keys differ, that flag and
`output_dir`).

| contrast | mean | seeds | exact p | floor |
|---|---|---|---|---|
| **budget-matched** (equal verified cohort — the only confound-free one) | **−0.0013** | 5/10 | **0.9238** | 0.0020 |
| matched client-rounds | −0.0042 | 3/10 | 0.7051 | 0.0020 |
| pooled | +0.0092 | 4/10 | 0.5195 | 0.0020 |
| dead ties dropped | +0.0025 | 6/10 | 0.8105 | 0.0020 |

Repaired arm's own AUC **0.5080**, 95% CI **[0.4766, 0.5395]**; published
**0.4989**, CI **[0.4828, 0.5150]** — both whole-pool, so their difference
is the pooled row (+0.0092), not the budget-matched −0.0013 above. Neither is distinguishable from
chance; the repaired interval also reaches 0.5395, so this is not "both on
chance".

Seeds 8, 9, 10 all score below 0.5 repaired (0.4839, 0.4618, 0.4644). The
mean falls toward zero as seeds are added — the pattern of a true zero with
seed 1 as an outlier.

**Why**, measured: no single recorded per-client signal separates attackers
within a round above **0.5692** at z=1, against 0.9396 at z=10. The repair
captured ~33% of a 0.0526 headroom. See `NEXT_DETECTOR.md` §2.1.

**Asking for seeds 11–20 is withdrawn.** At the measured sd the n=10 MDE is
0.0396 and the observed effect is −0.0013; more seeds of this arm answer
nothing. `NEXT_DETECTOR.md` §10 is the successor question.

## 7. Runs are not reproducible — **CLOSED for the measured path, 2026-12-31**

**Fixed. Two runs of the same seed are now bit-identical.**

`results/det_probe_g` vs `results/det_probe_h` — same sha, same seed, same
PYTHONHASHSEED, two genuinely separate simulations (0 of 50 Flower cids
shared, wall clock 4035.5 vs 4055.3 s, all 500 round times differ):

- AUC all **0.6101497504159734** in both; 791 rows both, shared 791,
  Jaccard **1.0000**
- sampled cohort identical **500/500** rounds; verified set identical
  **500/500**
- per-client detector values identical **500/500** rounds
- `server_losses` max |delta| over all 501 entries **0.000e+00**
- whole document, cid-normalised, hashes to one md5

**Five causes were found and fixed, all the same bug class — a decision
seeded from Flower's cid, which comes from `os.urandom` every run:**

1. cohort sampling (fixed earlier)
2. the verification roll `_csprng_roll` — 25,000/25,000 client-rounds
   differed between two runs; now 0/25,000
3. the synthetic detector's verdicts (159 of 1,095 result files affected)
4. `RandomSkipStrategy`'s Bernoulli draw order — the baseline arm
5. the Phase-2 tie-break (`tiered` policy only)

Plus client-side training was unseeded in Ray workers, and `aggregate_fit`
summed over a **set of cids**, so float addition order varied.

**What "closed" does and does not mean.** The evidence is **one probe
pair** on **one config** (refall=True, seed 1). It does not establish
determinism for the published arm (every probe ever run is refall=True),
for other seeds, or for other attacks. And `det_probe_h` records
`git_dirty_code: true` against `det_probe_g`'s `false` — the flag was
itself broken at the time (item below), and code identity rests instead on
`git diff` over the shas being empty outside `results/`.

**Two sites remain OPEN** in `docs/REPRODUCIBILITY_REGISTER.md`:
`promoted_weights` (built from a raw set of cids; `sum_p_i` divides every
coordinate of the aggregate, and the promoted order differs between G and H
in **492 of 500 rounds** — exhaustive enumeration of one round's weights
gave 1 distinct sum, but that assumed `num_examples`, so it is a what-if,
not a measurement) and `FedAvgStrategy.aggregate_fit`.

So: the determinism defect that blocked item 6 is fixed and demonstrated.
Determinism in general is not proven.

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
