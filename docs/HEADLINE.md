# The headline, explained from scratch

**What this page is.** One finding, built up from nothing. If you have never
heard of federated learning, start at §1 and keep going; you should be able
to explain the result to someone else by the end. If you only want the
finding, read §6 and the box in §8.

**Every number here is reproducible.** Each one names the script that prints
it. Nothing on this page is an estimate.

---

## 1. The setting, in plain words

Imagine a hospital network training one shared AI model. Fifty hospitals each
hold patient data they are not allowed to share. So instead of pooling the
data, they pool the *learning*: each hospital trains on its own data, sends
the server a summary of what it learned (an "update"), and the server
averages the updates into one improved model. Then it does that again. And
again — 500 times in our experiments. This is **federated learning**.

The server's problem is that it never sees anyone's data. It only sees
updates. So if one hospital sends a *poisoned* update — deliberately
crafted to damage the model — the server has no obvious way to tell.

**The jargon, five words each.**
- **Client** — one participant (here, one hospital).
- **Round** — one cycle of train-send-average.
- **Cohort** — the clients sampled this round. Ours is 10 of 50.
- **Appearance** — one round in which a given client was sampled.
- **Byzantine client / attacker** — a client sending poisoned updates.

---

## 2. Verification, and why you cannot do it for free

The defence is **verification**: the server re-computes a client's update
itself and checks whether the submitted one matches. Verification works, but
it is expensive — it is the server doing the client's work again.

So the server cannot verify everyone, every round. It has a **budget**: some
fraction of client-rounds it can afford to check. In our campaign that
fraction is about **21%** (`verify_claims.py`, "rung 1b uniform cost"
= 0.2194).

The question this thesis asks is: **given that you can only check one client
in five, which ones should you check?**

---

## 3. The two candidate answers

**Answer A — the fixed rate ("uniform").** Pick at random. Every client,
every round, has the same chance of being checked. Simple, and it has no
blind spots by construction.

**Answer B — trust-adaptive backoff ("backoff").** Check clients you trust
less, more often. A client that passes a check earns a longer gap before its
next one. Formally the chance of being checked is

```
p(verify) = max(q, p_min, (j + 1)^(-s))
```

where `j` is the **clean streak** — how many checks it has passed in a row.
The longer your clean record, the less often you are checked. This is the
intuition behind "earn trust, get inspected less", and it is how real
auditing works: tax authorities and food inspectors both do it.

**The claim under test:** for the *same* 21% budget, does B catch attackers
better than A?

Both arms are **cost-matched** (within 2.8%) and **seed-paired** — the same
random seeds run through both arms, so we compare like with like. Why that
matters is §5.

---

## 4. "Better" has two meanings, and that turns out to be the whole story

This is the part that took the campaign a long time to see clearly. There are
two different ways a defence can fail, and they are not the same thing:

1. **Coverage failure** — an attacker is **never caught at all**, across the
   entire 500 rounds. It poisons the model from start to finish.
2. **Speed failure** — an attacker *is* caught, but slowly. It did damage in
   the meantime.

A schedule can be excellent at one and bad at the other. So "which schedule
is better?" has no answer until you say *which failure you care about*.

Our pre-registered plan (`PREREGISTRATION.md` B2) chose **coverage** as the
**primary** endpoint — the fraction of attackers never caught — and said so
*before* the data existed. The reason it gives is worth repeating: an
attacker that is never caught is a defence failure no matter how fast you
catch the others. Speed is the **secondary** endpoint (B3), measured as
average appearances until an attacker is caught.

> **Why pre-registration matters, in one sentence.** If you choose your
> endpoint *after* seeing the data, you will choose the one that looks best,
> and your p-value means nothing. Earlier in this project exactly that
> happened: eight tests were run across two endpoints and four detectors, the
> best was reported as "the only significant result", and an exact test later
> returned p = 0.125. `PREREGISTRATION.md` Part A records it.

---

## 5. One statistical idea you need: what counts as one experiment

Each experimental cell has **10 attacker clients** and is run with **10
random seeds**. It is tempting to say "that's 100 attackers, a nice big
sample". It is not.

Within one seed, the 10 attackers share the same model, the same data split,
the same everything. They are not independent — if that run happens to be an
easy one, all 10 look easy together. **The thing that was independently
randomised is the seed.** So the sample size is **10, not 100**. Treating it
as 100 is called **pseudo-replication**, and it makes p-values look far
better than they are.

So every headline test here is **paired across the 10 seeds**: for each seed,
backoff's result minus uniform's result, then test whether those 10
differences lean one way. Attacker-level numbers are reported as
*descriptive only* and never as the headline.

**The test itself** is an **exact sign-flip permutation test**
(`PREREGISTRATION.md` B4): flip the signs of the 10 differences in all
2¹⁰ = 1,024 possible ways and ask how often you get something as extreme as
what you saw. No bell curve assumed — with 10 points you cannot check that
assumption anyway.

---

## 6. The finding

Here is the whole result in one table. **Positive means backoff is worse.**
The "coverage" and "speed" columns are the two components of the speed
endpoint, split exactly as the pre-registered plan requires (B3), so they add
to the total.

| detector quality | coverage (cure) | speed (timing) | total | exact p |
|---|---|---|---|---|
| **real detector** (AUC ≈ 0.52) | **+11.00** | −1.90 | **+9.10** | 0.0312 |
| synthetic, recall 0.3 | +2.00 | **−8.27** | **−6.27** | 0.0469 |
| synthetic, recall 0.5 | 0.00 | −2.60 | −2.60 | 0.2500 |
| synthetic, recall 0.9 | 0.00 | +0.23 | +0.23 | 0.7500 |

Units are **appearances**. Source:
`python3 experiments/verify_targeting_decomposition.py`, section 6. The same
table as a picture is **figure 1** in `docs/FIGURES.md`; figure 2 shows why
the detection curves make "which arm is ahead" a question with no single
answer.

Read the two middle columns and the pattern falls out:

**Backoff is consistently faster, and consistently worse at coverage.**
The speed column is negative (backoff faster) at three of the four detector
qualities. The coverage column is positive (backoff worse) wherever it is
non-zero at all. Backoff is not better or worse — **it is making a trade.**

> ### The headline
>
> **Trust-adaptive backoff trades tail coverage for detection speed.**
> It catches most attackers sooner, and in exchange it lets some attackers
> escape entirely. Whether that is a good trade is decided by the detector,
> not by the schedule.

---

## 7. Why the trade happens — the mechanism

Backoff concentrates checks on clients that look suspicious. That has two
consequences, and they pull in opposite directions.

**The good one.** If the detector can sort suspicious from innocent at all,
concentrating checks on the suspicious finds attackers sooner. That is the
negative speed column.

**The bad one.** Concentrating checks *somewhere* means withdrawing them
from somewhere else. A client with a long clean streak is checked rarely. So
an attacker that never trips the detector gets *quieter and quieter* on the
schedule: it passes a check, earns a longer gap, passes again, earns a longer
gap. It slides down the backoff curve and can run to the end of the
experiment unexamined. Under a fixed rate that cannot happen — a 21% chance
every round, forever, catches you eventually.

**That is the trade, and it is structural.** Backoff's speed and backoff's
blind spot are the same mechanism seen from two sides.

**So what does the detector decide?** It decides *how big the blind spot is*:

- **Weak detector** (our real one): attackers routinely look innocent, so
  many of them slide. **21 of 100 never caught** under backoff against **10
  of 100** under a fixed rate. The coverage cost (+11.00) swamps the speed
  gain (−1.90), and backoff loses.
- **Decent detector** (recall 0.3): attackers rarely look innocent for long,
  so almost nothing slides — **2 of 100** versus **0 of 100**. The coverage
  cost nearly vanishes (+2.00) and the speed gain (−8.27) is what is left.
  Backoff wins, and wins big.
- **Strong detector** (recall 0.5, 0.9): everything is caught in both arms,
  so coverage is exactly 0.00 and backoff's speed is **free**. By recall 0.9
  even that is gone — everything is caught almost immediately either way, and
  there is nothing left to win.

All figures: `verify_targeting_decomposition.py` §6 and
`analyse_long500.py`.

---

## 8. The sting in the tail

Read §7 again and notice which detector sits in which row.

The detectors where backoff wins are **synthetic**. They are a coin weighted
on the *right answer*: an attacking client is flagged with probability
`synthetic_detector_recall`, an honest one with `synthetic_detector_fpr`
(`tavs_esp_strategy.py:2030`, `synthetic_detect`; documented at lines
414–424). They exist to answer "what would a schedule do if the detector were
good?" The source comment is blunt about their status — *"THESE ARE
EXPERIMENTAL CONTROLS AND NOT DEPLOYABLE. They read whether a client actually
attacked, which no real server knows."*

The one real detector we have — block-variance detection on ESP-projected
updates — scores **AUC 0.5151** pooled and **0.5220** even at full
verification, where every client is checked and nothing is rationed at all
(`verify_detector_cohort.py`). An AUC of 0.5 is a coin flip; 1.0 is perfect.
**We cannot tell ours apart from a coin flip.**

*That wording is deliberate (2027-01-01).* A reviewer's obvious objection was
that the detector only looked useless because it was mis-configured — it
compared each client against others *verified* that round, and under
rationing there are often none. That objection was correct about the wiring,
so the defect was fixed and **both arms were re-run from scratch at 10 seeds**
under determinism-fixed code. The repaired detector scores **0.5080**, 95% CI
**[0.4766, 0.5395]**, and the confound-free paired contrast is **−0.0013,
5 of 10 seeds, p = 0.9238** against an attainable floor of 0.0020 — so the
test *could* have come back significant at ten seeds and did not. That is a
floor on the smallest reachable p-value, not a statement about power: the
minimum detectable effect at n = 10 is **0.0396**. That is *below* the
0.0526 headroom §2.1 puts on this dose, so had the repair delivered its
full headroom this test would have found it; it is *above* the ~0.0173 the
repair actually captured, so against the effect really on the table the
test is underpowered. Read it as "no effect worth acting on", not "no
effect". The interval contains 0.5, but it also
reaches 0.5395, which would be a usable detector. So the honest claim is
"**not distinguishable from chance at this dose**", not "it is at chance".
Reproduce with
`python3 -I experiments/verify_detector_cohort.py --arm-contrast results/z1_repair_20261231T090919Z results/z1_published_20261231T090919Z` (both arms' intervals and all four contrast metrics; pinned by `src/tests/test_arm_contrast_anchors.py`).

**It is not that the detector cannot see this attack in principle.** The same
detector reaches **AUC 0.9881** against a 10× stronger version of the same
perturbation (`verify_auc.py`, dose curve 0.5555 → 0.8486 → 0.9881 at
z = 1 → 5 → 10). At the dose we actually run, the attack simply sits below
the natural variation between honest hospitals. The detector is not blind to
the *shape* of the attack; it is swamped by noise at this *amplitude*.

> ### What the headline means in practice
>
> **The schedule is not the bottleneck. The detector is.**
>
> A verification schedule can only concentrate checks on the clients a
> detector points at. If we cannot tell where the detector points — AUC
> 0.5151 pooled over the published campaign, 0.5080 CI [0.4766, 0.5395]
> for the repaired arm over 10 seeds (different populations and different
> estimators; not a before/after pair) — then we have no measured reason
> to expect concentrating to beat spreading out, and concentrating carries
> a cost that spreading does not: it creates a blind spot. At the top of
> the interval, 0.5395, concentrating could still win; we cannot rule that
> out at this sample size. What we measured directly is the outcome, not
> the mechanism: **scheduling did not beat the cost-matched fixed rate**,
> and attackers drew **0.1954** of the verification budget against a 0.20
> base rate (`verify_targeting_decomposition.py`) — the steering the
> argument needs does not show up.
>
> A working note also suggests the limit is the signal rather than the
> wiring: no recorded per-client signal it scored separated attackers
> within a round above **AUC 0.5692** at this dose, against **0.9396** at
> ten times the dose (7 seeds, against the 10-seed figures above). Those
> four numbers come from a session scratchpad, not from committed code, so
> treat them as a lead, not a result, until the scorer is ported. See
> `NEXT_DETECTOR.md` §2.1.
>
> That is why the one result in this campaign that is both pre-registered and
> significant goes **against** the method: on the real detector, backoff
> leaves **21 of 100** attackers never caught against a fixed rate's **10**
> (exact p = 0.0156, `verify_targeting_decomposition.py` §5).

---

## 9. What this does *not* establish — read before citing

Being straight about the limits is part of the result.

1. **This is not a registered positive result for backoff**, and nobody
   should cite it as one. The recall-0.3 win is on the *secondary* endpoint
   and on a *non-primary* one (see 2); the registered primary endpoint is the
   one backoff loses. `PREREGISTRATION.md` B8a.
2. **The "caught within 4 appearances" result is biased toward backoff.** At
   recall 0.3 it is significant (exact p = 0.0059) — but that endpoint
   rewards a schedule for checking early, and checking early is precisely
   what backoff does. The pre-registered plan declined it as primary for this
   exact reason (B2). It is reported because it is real, not because it
   decides anything.
3. **The two-adjacent-qualities test could not be run.** The plan required
   the primary endpoint to point the same way at two neighbouring detector
   qualities. It cannot be checked: at recall 0.3 almost everything is caught
   in both arms (98/100 and 100/100), so **8 of 10 seeds tie exactly**, and
   with 2 informative seeds the smallest p the test can return is **0.5000** —
   which is what it returned. At recall 0.5 and 0.9 the never-caught count is
   **0.0 in both arms at every seed**, so no number of seeds can ever produce
   a difference. The clause is **untestable**, not failed. `PREREGISTRATION.md`
   B8a.
4. **No multiplicity correction is claimable.** The pre-registered Holm
   family is under-specified; the adjusted p for the main result runs from
   0.0156 (family of 1) to 0.1250 (family of 8) and the registered text does
   not settle which. `PREREGISTRATION.md` B5a sets out the arithmetic rather
   than picking the flattering end.
5. **The attack costs about 1.2 to 1.7 accuracy points, and that caps what
   any of this can show.** Against a no-attack control differing in exactly
   one setting: whole run 1-500 **−0.0116**; mean of last 20 rounds **−0.0171** (95% CI [−0.0207, −0.0135]); final round **−0.0174** (95% CI [−0.0200, −0.0148]) — each at exact **p = 0.0020** against a floor of 0.0020, with **10 of 10 seeds** agreeing. **Say which window you mean** — they differ
   by a factor of 1.5 and all three are correct.
   `verify_attack_damage.py`, `verify_damage_before_detection.py` block 5.
   *(Updated 2026-12-27: this item previously gave −0.0171 with 95% CI
   [−0.0268, −0.0074] and said "the exact test returns 0.250, the floor at
   3 seeds, so the magnitude is not established". The no-attack control
   reached 10 seeds on 2026-12-24, so the magnitude IS now established.)*

   This is not a side note. §7's mechanism says backoff leaves attackers
   unflagged for longer, and that is **measured**: against the real detector
   backoff carries **+444.4 attacker-rounds** more unflagged exposure per
   seed (exact p = 0.0391). But the accuracy cost of that exposure is
   **+0.0001 in the wrong direction** (p = 0.8379) — because the whole attack
   is only worth 1.2 accuracy points, so a 27% slice of the exposure predicts
   ~0.003 even under a linear damage model, which is under the seed noise.
   **Exposure and damage are decoupled at this attack strength.** So "backoff
   is more dangerous" is not established, and cannot be established with this
   attack however many seeds are added. `DETECTOR_LIMITS.md` §2b.

   **The obvious reply — "ALIE is just too weak" — was tested, and it does
   not rescue the method.** `sign_flip` costs **−0.0665** against the same
   control, **5.7×** ALIE's −0.0116 — both established at exact p = 0.0020
   with all ten seeds agreeing. Against that adversary, at **10 seeds**,
   the two schedules differ by **+0.0008** in accuracy (exact p = 0.6289) and
   the log-rank is **z = −0.737, p = 0.461**. The attainable floor there is
   **0.0020**, so unlike every other null in this campaign the test *could*
   have found an effect and did not — a genuine negative result rather than
   an uninformative one. `DETECTOR_LIMITS.md` §2c.
6. **Measured versus inferred.** The decomposition in §6 is *measured*. The
   mechanism in §7 is *consistent with* it, and the front-loading effect is
   separately measured (`verify_targeting_decomposition.py` §3) — but it is
   not proved to be the only cause. What has **not** been ruled out: part of
   recall 0.3's speed advantage may be the same front-loading artefact that
   inflates the endpoint in point 2.
7. **Non-adaptive adversary.** The attacker here does not react to being
   scheduled. A real one would learn the backoff rule and ride it
   deliberately — which, given §7, is the obvious attack. `THREAT_MODEL.md`.

---

## 10. How to check any of this yourself

```bash
python3 experiments/verify_claims.py                      # 26 anchored claims
python3 experiments/verify_targeting_decomposition.py     # §§5-6, 20 anchors
python3 experiments/analyse_long500.py                    # the raw comparison
python3 -I experiments/verify_auc.py                      # detector dose curve
python3 -I experiments/verify_detector_cohort.py          # pooled AUC
python3 -I experiments/verify_attack_damage.py            # attack damage
python3 -I experiments/verify_damage_before_detection.py  # exposure vs damage
```

Each exits non-zero if any anchored number has moved. If a figure on this
page disagrees with a script, **the script is right** — open an issue
against this page.

**Further reading, in order:** `README.md` (what is claimed today) →
`DETECTOR_LIMITS.md` (the full results, and §9's seventeen corrections) →
`ONE_PAGER.md` (the analytical layer) → `PREREGISTRATION.md` (the plan and
its amendments) → `THREAT_MODEL.md` (what the attacker is assumed to do).
