# Demo script — 10 minutes, with the figures and what to say

**What this is.** Everything you need to present, in the order you present
it. Each section has the picture, what it shows, the one sentence to say
out loud, and the command to run if asked to prove it.

**Before you start:** `cd` to the repo root. Every command below finishes
in under 30 seconds (measured: 19 s, 16 s, 25 s).

---

## 0. The setting — say this first, in 30 seconds

Fifty clients train a shared model together. Some of them cheat: they send
poisoned updates to damage the model. The server cannot afford to check
everyone every round, so it **rations** its checks.

Two ways to spot a cheat:

| | how it works | what it needs |
|---|---|---|
| **BVD** (*spatial*) | compare you to **the other clients checked this round** — are you the odd one out? | other clients to have been checked |
| **KeTS** (*temporal*) | compare you to **your own previous update** — did you suddenly change? | nothing but your own past |

**Jargon, defined once:** **AUC** = the chance the detector ranks a cheater
above an honest client. **0.5 is a coin flip; 1.0 is perfect.** Every
number in this talk is an AUC unless it says otherwise.

---

## 1. The original question, and the original answer

> *"Does checking clients cleverly beat checking them at a fixed rate?"*

**Answer: no.** The thesis built a trust-adaptive schedule that checks
suspicious clients more often, and it did **not** beat a plain fixed rate
at matched cost.

![Figure 1](../results/_figures/fig1_mechanism_rmttd_decomposition.png)

**How to read it.** Time-to-detection split into two parts: *coverage*
(did we ever catch them) and *timing* (how fast). The bar flips sign
between a real detector and a better one — so the schedule's value depends
entirely on the detector it is scheduling.

**Say:** *"The schedule is not the bottleneck. The detector is."*

---

## 2. Why the detector is the bottleneck

![Figure 5](../results/_figures/fig5_detector_is_the_bottleneck.png)

**How to read it.** Left: turn the attack up tenfold and the detector sees
it fine (AUC 0.9881) — so it is **not blind** to this attack's shape.
Right: at the dose we actually run, it sits near chance (0.5151) **even
when every client is verified**. So the problem is not rationing.

**Say:** *"A schedule can only concentrate checks where the detector
points. If the detector points nowhere, no schedule helps."*

> **⚠ Know this before you say it.** The 0.5151 is the detector **as we
> published it** — and §4 of this talk shows that configuration was
> starving itself. At the campaign dose we have run the repair on only
> **3 of 10 seeds**: they give **0.5960**, higher on all three, but the
> exact test cannot return anything below **0.2500** at 3 seeds, so it is
> a measurement and not a result.
>
> **If asked "is your headline still true?":** *"The first half yes —
> scheduling doesn't beat a fixed rate, that's measured directly. The
> second half is weaker than it was: 0.5960 is still near chance so the
> conclusion probably survives, but it's now a statement about one
> configuration, not about the setup. The remaining seven seeds settle
> it — about eight hours."* Saying this yourself is far better than
> being caught by it.

---

## 3. The twist — and this is where the story gets interesting

We added a **second, independent detector** (KeTS, the temporal one) to
test whether the ceiling was really about detection or just about *our*
detector.

At ten times the attack dose, both detectors work — and the temporal one
looked **better**:

| | AUC |
|---|---|
| KeTS (temporal) | **0.7849** |
| BVD (spatial) | **0.6458** |

10 of 10 runs agreed, p = 0.0020. We were one step from writing
*"temporal beats spatial"*.

**Say:** *"At this point we had a clean result. It was wrong."*

---

## 4. The real cause: we had crippled our own detector

BVD compares you to **the other clients verified that round**. When
verification is rationed, there is often only **one** client verified —
and then there are no "others". The score comes out as **zero by
arithmetic**, for everyone, whatever they sent.

That is not "the detector is weak". That is **the detector was given
nobody to look at**.

**The fix, in one sentence:** compare against **everyone who reported in
that round**, not just the verified ones. The server already holds all
those updates — it simply was not using them to work out what *normal*
looks like. Only verified clients are still scored and flagged; the only
thing that changes is *who the comparison is against*.

![Figure 7](../results/_figures/fig7_cohort_explains_the_lead.png)

**How to read the LEFT panel.** Three lines, as the x-axis keeps only
rounds with more and more verified clients:

- **orange, bottom** — BVD as published: terrible when it has few peers
  (0.6458), recovering as it gets more.
- **blue, middle** — KeTS: **flat**. It never needed peers.
- **green, top** — BVD repaired: **0.9108**, flat and high everywhere.

**The ordering reverses.** Repaired BVD beats KeTS at every stratum, with
**0 of 10 runs** favouring KeTS. And KeTS barely moved (0.7849 → 0.7893),
so the reversal is entirely BVD's.

---

## 5. Why it is not a fluke — lead with this, it is your strongest point

The two experiments are **separate 500-round simulations**. Plenty differs
between them. So how do we know the improvement is the comparison group
and not just luck?

**We found a case where the change cannot possibly matter.** In rounds
where **all 10 clients were verified**, "the verified clients" and
"everyone who reported" are *the same ten people*. The setting changes
nothing at all. That is a **placebo** — a test you expect to come back
empty.

**It came back empty: +0.0026.**

**How to read the RIGHT panel of figure 7.** The gain from the repair, by
exactly how many clients were verified that round:

| clients verified | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| gain | **+0.3816** | +0.2727 | +0.2814 | +0.2177 | +0.2018 | +0.1425 | +0.1307 | +0.0838 | +0.0305 | **+0.0026** |

Biggest where BVD had no peers. **Zero where it had all of them.** That is
the shape a "starved comparison group" explanation *predicts*. A lucky
difference between two runs has no reason to produce it.

**Say:** *"The effect vanishes exactly where our explanation says it must.
That is the test that convinced us."*

---

## 6. The honest caveats — say these before you are asked

Volunteering these is worth more than any extra result.

1. **The headline overstates the practical gain.** +0.2650 is the pooled
   AUC change, but most checks land on attackers **already caught**.
   Counting only checks that could actually *cause* a catch, the gain is
   **+0.1244** (still 10 of 10 runs, p = 0.0020). Quote +0.1244 when you
   say "better at catching attackers".
2. **Attackers now help define "normal".** Unverified clients shape the
   comparison group, so cheaters are in it. With 2 cheaters in 10 the
   median ignores them. **Above 20% this is untested** — and it is the
   obvious next experiment.
3. **The flag changes three things, not one:** the width of the comparison
   group, *and* it switches leave-one-out on, *and* it rebases the scale
   from 1–4 clients to 10. "The comparison group was starved" is the most
   natural reading, not an isolated one.
4. **We chose the stratification after seeing the data.** The
   pre-registration (`PREREGISTRATION.md` Part B12) registers a different
   split. The placebo is what rescues this, because it could have failed.

---

## 7. Live proof — run these if challenged

Each takes seconds. This is the part most students cannot do.

```bash
python3.13 -I experiments/verify_claims.py
# -> all 26 claims reproduce from the raw runs.            (19 s)

python3.13 -I experiments/verify_kets_detector.py --dose 10 --refall
# -> the full table, the placebo, and: ALL CHECKS PASSED   (16 s)

python3.13 experiments/make_figures.py
# -> ALL FIGURE INPUTS MATCH THE COMMITTED NUMBERS         (25 s)
```

**Say:** *"Every figure in this talk regenerates from the raw runs with 19
anchor checks. If a number in my slides disagreed with the data, the build
would fail."*

---

## 8. Questions you will be asked

**"Isn't that just two different runs?"**
The placebo at cohort 10, where the change cannot act, measures +0.0026.
And holding the mix of cohort sizes fixed, the gain is still **+0.2386**,
10 of 10 runs.

**"How much does this help in practice?"**
**+0.1244** on the checks that can cause a detection — not the +0.2650
headline. (Volunteer this; don't wait to be caught by it.)

**"Could attackers exploit the wider comparison group?"**
In principle yes — they are in it now. Sound at 20% Byzantine because the
median absorbs them; untested above that. That is the next run.

**"Does it help the model, not just detection?"**
Yes: whole-run accuracy **+0.0225**, 10 of 10 runs, p = 0.0020.

**"Is your headline claim still true after the repair?"**
First half yes, directly measured. Second half: 0.5151 is the published
configuration; the repaired one gives **0.5960** on 3 of 10 seeds
(untestable at 3 seeds, floor 0.2500). Still near chance, so the
conclusion probably holds — but it is now **supported, not established**,
until the other 7 seeds run.

**"What is the contribution, in one sentence?"**
*"We showed the ceiling on a verification schedule is the detector, then
found and fixed a defect in our own detector that reversed our earlier
conclusion."*

---

## 9. If you have 60 seconds, say only this

> We asked whether scheduling checks cleverly beats checking at a fixed
> rate. It doesn't — the limit is the detector, not the schedule. Testing
> that claim with a second detector, we found our spatial detector was
> being starved: it compared each client only against others verified that
> round, and when checks are rationed there often are none, so its score
> was zero by arithmetic. Widening the comparison to every client who
> reported in took it from 0.6458 to 0.9108 and reversed our conclusion. A
> placebo — rounds where the change cannot act — confirms it: the effect
> is +0.0026 there, and largest exactly where the starvation was worst.

---

*Numbers in this document come from `experiments/verify_kets_detector.py
--dose 10 --refall`, `experiments/verify_claims.py` and
`experiments/make_figures.py`, all run on 2026-12-29. Full detail and the
statistical caveats are in `FINAL_POSITION.md` §4.3–4.4.*
