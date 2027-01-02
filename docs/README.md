# Start here

**As of 2026-12-25.** Seventeen documents, ~5,800 lines. This page says what is
claimed today and which file to open. It exists because an examiner should
find the headline in under a minute, and before this page they could not.

> **Defending or assessing the work?** **`docs/FINAL_POSITION.md`** is the
> page to read: what is claimed, what is not, and how strong each claim
> is — graded ESTABLISHED / MEASURED / UNTESTABLE, with the open items and
> the questions an examiner will press on.
>
> **New to the project, or to federated learning?** Read
> **`docs/HEADLINE.md`** first. It builds the whole finding from nothing,
> assumes no background, and names the script behind every number. This page
> assumes you already know the setting.
>
> **Thinking about what comes next?** `docs/KETS_EXTENSION.md` reads a
> closely related 2025 paper (KeTS) against this campaign's result and sets
> out five extensions in priority order.
>
> **Two experiments are queued and unrun** (as of 2026-12-29):
> **on-off adversaries** (`TODO.md` item 3, code landed, never run) and the
> **damage axis** of the stealth-damage frontier (item 4). Neither blocks
> the thesis as written.
>
> The third, `bvd_reference_all_sampled`, **was run on 2026-12-29 and it
> overturned `FINAL_POSITION.md` §4.3**: giving BVD a reference centre
> drawn from every returned client lifts its small-cohort AUC from 0.6458
> to **0.9108** (10/10 seeds, p = 0.0020) and reverses the ordering against
> the temporal detector. See §4.4 and figure 7.
> `docs/RUNBOOK_SIGNFLIP.md` is kept as the worked example of how an arm was
> run and checked.
>
> **Want the findings as pictures?** `docs/FIGURES.md` indexes seven figures
> in `results/_figures/`, one per finding, regenerated from the raw runs by
> `experiments/make_figures.py` with 19 anchors so they cannot drift from
> the tables.

---

## What the thesis claims today

**Trust-adaptive verification scheduling (`backoff`) does not beat a
cost-matched fixed rate at our real detector — and at ten seeds the evidence
is close to significant but does not clear the bar we registered in advance.**

| | backoff | fixed rate |
|---|---|---|
| attackers caught in 500 rounds | 79 / 100 | **90 / 100** |
| **never caught** | **21** | **10** |
| hazard per appearance at risk | 0.0235 | 0.0370 |
| verification cost (matched to 2.8%) | 0.2135 | 0.2194 |

Three tests on the registered primary endpoint (never-caught, paired on the
ten seeds): exact sign-flip **p = 0.0156**, Fisher **p = 0.0494**, log-rank
**p = 0.085** (descriptive only — the survival curves cross).

**Why it still does not count as a positive result.** Our own pre-registered
criteria, fixed before the seeds existed, require (a) Holm correction across
the registered family, which takes 0.0156 to **0.0625** (amended family of 4; see `PREREGISTRATION.md` B5a), and (b) the same
direction on **two adjacent detector qualities**.

Clause (b) was tested at recall 0.3 and came back **untestable rather than
unmet** (10 seeds, landed 2026-12-22): at that recall 98 of 100 and 100 of
100 attackers are caught, so 8 of 10 seeds tie exactly on the primary
endpoint and the smallest p the registered test can return is **0.5000** —
which is what it returns. More seeds cannot fix a tie. `PREREGISTRATION.md`
Part B and `DETECTOR_LIMITS.md` §2a.

**One thing did change at 10 seeds.** At the seed level there is now a
significant win for backoff at recall 0.3 — but on the *secondary*
endpoint's speed component (RMTTD timing **−8.27** appearances) and on a
**non-primary** endpoint (caught within 4 appearances, exact p = 0.0059)
that the preregistration declined as primary precisely because it rewards
front-loading. The mechanism, measured: **backoff trades tail coverage for
speed.** That is a finding about the detector, not a positive result for the
schedule.

**Why backoff loses.** We cannot measure any information in the detector.
AUC **0.5151** pooled over the published campaign and **0.5220** at full
verification, where nothing is rationed; separately, with the reference-set
defect repaired and both arms re-run at 10 seeds, **0.5080**, 95% CI
**[0.4766, 0.5395]** (mean of per-seed AUCs), against a published arm of
**0.4989**, CI [0.4828, 0.5150] on the same ten seeds. The 0.5151 and the
0.5080 are different populations *and* different estimators, so the pair is
not a before/after; the repair's measured effect is the paired contrast,
**−0.0013, 5/10, p = 0.9238**, floor 0.0020 — which is *budget-matched*,
while the two arm means above are *whole-pool*, so 0.5080 − 0.4989 is the
`whole` contrast (+0.0092), not this one. The minimum detectable effect at
n = 10 is 0.0396, above the ~0.0173 the repair captured, so this is "no
effect found", not "no effect".
What is measured directly is that the schedule does not steer: attackers
receive **19.5%** of the verification budget against a 20% population base
rate.

The limit is the signal rather than the wiring. Of every per-client
scalar the pipeline logs, scored as its own detector within a round, the
best deployable one separates attackers at **AUC 0.5496** at this dose
against **0.9396** at ten times the dose — both 10 seeds
(`experiments/verify_signal_ceiling.py`, ALL ANCHORS REPRODUCED, 16
tests). "Deployable" excludes `num_examples`, which scores 0.9572
identically at both doses because it names the attacker partitions rather
than measuring behaviour. See `docs/NEXT_DETECTOR.md` §2.1.

**Does the attack matter? Yes, and it is established.** Against a no-attack
control differing in exactly one setting: whole run 1-500 **−0.0116**; mean of last 20 rounds **−0.0171** (95% CI [−0.0207, −0.0135]); final round **−0.0174** (95% CI [−0.0200, −0.0148]) — each at exact **p = 0.0020** against a floor of 0.0020, with **10 of 10 seeds** agreeing. Each p sits
exactly at its attainable floor — the most extreme outcome the test can
return — so the test could have failed to detect this and did not. **Always
say which window**; the three differ by a factor of 1.5. At 40 rounds it was
indistinguishable from zero, which is why earlier versions of these
documents said the attack did no measurable damage.
*(Updated 2026-12-27: this paragraph previously gave −0.0171 with CI
[−0.0268, −0.0074] at 3 seeds and said the magnitude was not established.
The control reached 10 seeds on 2026-12-24.)*

**And that caps the whole method's case.** Backoff demonstrably leaves
attackers unflagged for longer — **+444.4 attacker-rounds** per seed against
the real detector, exact p = 0.0391 — but the accuracy cost of that exposure
is **+0.0001, in the wrong direction** for a damage story (p = 0.8379).
**Exposure and damage are decoupled**, because the entire ALIE attack is
worth ~1.2 accuracy points and the schedule's share of that is below seed
noise. `DETECTOR_LIMITS.md` §2b.

**The obvious objection has now been tested at 10 seeds, and it does not
rescue the method.** "That only shows ALIE is too weak" — so an attack with
a real cost was run. `sign_flip` costs **−0.0665** against the same control,
**5.7×** ALIE's −0.0116 — both now **established**, exact p = 0.0020 with all
ten seeds agreeing. Against it, the registered primary endpoint
(paired accuracy, whole run) returns **+0.0008, exact p = 0.6289** with an
attainable floor of **0.0020**. The floor is what makes this different from
every other null here: the test **could** have found an effect and did not,
so this is a **genuine negative result**, the campaign's first on this
question. Every secondary agrees — exposure +4.0 appearances (p = 0.85),
RMTTD +0.89 (p = 0.71), log-rank z = −0.737 (p = 0.46). All five predictions
registered before the seeds existed held. `DETECTOR_LIMITS.md` §2c,
`PREREGISTRATION.md` B10, `TODO.md` 3c.

---

## Which file to open

| you want | read |
|---|---|
| the measured results and their limits | **`DETECTOR_LIMITS.md`** |
| the analytical layer — cost/delay derivation, on-off pricing, the "a schedule cannot exceed its detector" corollary, the detector sweep | **`ONE_PAGER.md`** |
| the registered plan, every correction, and the audit trail | **`PREREGISTRATION.md`** |
| what is still open and the commands to run it | **`TODO.md`** |
| the threat model and the two cost instantiations | `THREAT_MODEL.md` |
| derivations and proofs | `ANALYSIS.md` |
| the working discipline these documents are held to | `SESSION_RULES.md` |
| how ESP projection works | `ESP_TUTORIAL.md` |
| the next campaign's design | `P2_CAMPAIGN.md` — **contains 40-round figures asserted as current** |
| parameter meanings and defaults | `PARAMETERS.md` |
| the narrative, if you have lost the thread | `RECAP.md` — **partly superseded, see its banner** |

---

## How to check any number here

Every figure on this page is printed by one of these, each of which exits
non-zero if a value drifts:

```
python3 experiments/verify_claims.py                      # 26 anchors
python3 experiments/verify_information_bound.py           # d, f, KL, delta
python3 experiments/verify_targeting_decomposition.py     # targeting split, exact tests
python3 experiments/verify_detector_cohort.py             # cohort sizes, AUC by cohort
python3 -I experiments/verify_auc.py                      # the dose-response curve
python3 -I experiments/verify_attack_damage.py            # accuracy damage
python3 experiments/analyse_long500.py                    # the paired comparisons
```

All seven are green as of this revision. If one is red, **the documents are
wrong until it is explained** — that is the rule, not a figure of speech:
twice in this project a document was stale while the anchors were green, and
once two anchors disagreed with each other about the same number.

---

## What a reader should be sceptical about

Stated here rather than buried, because a reviewer will find them anyway.

- **Nothing is significant after the registered correction.** The direction
  is consistent across ten seeds; the bar is not cleared.
- **Two of the four detector qualities cannot ever move the primary
  endpoint** — recall 0.5 and 0.9 have never-caught differences of
  identically [0, 0, 0].
- **The synthetic detector reads ground truth.** Every result from recall
  0.3 / 0.5 / 0.9 measures the scheduler under a chosen detector strength,
  not a defence.
- **The attack is a weakened ALIE** — non-colluding, using each attacker's
  own variance, at z = 1. A crude sign-flip does about 5× the damage.
- **Attackers attack from round 0 in every run.** The threat model names the
  attacker's choice of start time as decisive; it is untested.
- **79.1% of all detector flags land on honest clients** (1,221 honest vs 323 attacker flags at n = 10).
- **The detector has a defect we found, fixed and validated as a correctness
  repair only** — at a verified cohort of 1 it scored clients against
  themselves, 12.77% of all checks, structurally unflaggable. Repairing it
  did not improve discrimination, and the main campaign still runs without
  the repair so that all ten seeds share one detector.
