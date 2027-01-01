# The maths of this thesis, explained from scratch

**Who this is for.** Anyone who has to read `FINAL_POSITION.md` or
`DETECTOR_LIMITS.md` and does not want to take the arithmetic on trust. No
maths beyond percentages and averages is assumed. Every number here is
either printed by a script in this repo — §9 tells you which — or is
arithmetic worked out in full on this page so you can redo it.

**How to read it.** The sections build on each other. Each introduces one
idea, gives it a plain-English meaning, attaches the real number from our
runs, and then names the trap that idea sets. If you only read one section,
read **§4** — the attainable floor. It is the idea the whole campaign turns
on, and it is the one that is most often got wrong.

---

## 1. The setting: a school that can only mark ten homeworks

Fifty pupils. Each round, every pupil does a piece of work and hands it in.
You have time to **mark only ten**. Some pupils cheat.

Three separate things are going on, and almost every confusion in this
field comes from mixing them up:

| | the question it answers | in our system |
|---|---|---|
| **the schedule** | *who do I mark?* | TAVS backoff, vs a fixed random rate |
| **the detector** | *can I spot cheating in work I marked?* | BVD |
| **the damage** | *does the cheating actually hurt?* | accuracy loss vs a no-attack control |

**The thesis is about the schedule.** The detector and the damage are the
conditions under which the schedule is tested. If the detector cannot spot
cheating, no marking rota can save you — and that turns out to be the whole
story.

**Jargon, once:**
- **round** — one training cycle. We run **500**.
- **client** — a pupil. We have **50**; **10** are sampled each round.
- **seed** — one complete repeat of the whole 500-round experiment with
  different randomness. We run **10**. Seeds are the unit we do statistics on.
- **cohort** — the 10 clients sampled in a given round.
- **ALIE** — the attack. Stands for "A Little Is Enough".
- **registered** — written down in `PREREGISTRATION.md` **before** the data
  existed. This matters: if you choose which measurement to report *after*
  seeing the numbers, you will find something by luck. A registered result
  is one you committed to in advance.
- **synthetic detector** — a stand-in used in some arms that flags
  attackers with a fixed probability **by reading the right answer**. It is
  not a defence; it exists to vary detector quality so the *schedule* can be
  tested against good and bad detectors.

---

## 2. The detector, and the three ways to say how good it is

### 2.1 The two rates it runs at

Over the whole campaign the detector was asked to judge **10,674**
client-rounds. Split by what the client actually was:

| | checks | flags raised | rate |
|---|---|---|---|
| actual attackers | 2,086 | 323 | **15.48%** (`d`, "recall") |
| honest clients | 8,588 | 1,221 | **14.22%** (`f`, "false-positive rate") |

**Read those two numbers slowly.** The detector flags an attacker 15.48% of
the time and an innocent client 14.22% of the time. Those are *almost the
same*. It is not that the detector is silent — it raises plenty of flags.
It is that its flags barely know who they are pointing at.

**The consequence, and it is the most quotable fact in the thesis:**
of all 1,544 flags it raised, **1,221 landed on honest clients — 79.1%**.

**One structural flaw worth knowing about.** BVD judges a client by
comparing it to the *other* clients checked that round. In **1,363** of
those 10,674 checks (**12.77%**) it was the only client checked — there was
nobody to compare against, so its score came out exactly 0.0 and it could
not have been flagged whatever it sent. **100%** of cohort-1 rounds scored
exactly zero. Those rounds are dead weight dragging the averages down. Drop
them and the two rates become **17.69%** and **16.31%** — both higher, but
the *ratio* barely moves (1.084 against 1.089), so the conclusion is
unchanged. Remember this; it comes back in §7.

### 2.2 What one flag is worth

Before you check anyone, 20% of clients are attackers (10 of 50). Suppose
the detector flags someone. How much should that change your mind?

**Work it out with 1,000 clients** — no formula needed. 200 are attackers,
800 are honest.

- The detector flags 15.48% of the attackers: **31** clients.
- It flags 14.22% of the honest ones: **114** clients.
- So **145** get flagged, and **31** of them are really attackers.
- 31 ÷ 145 = **21.4%**.

Before the check you would have said 20%. One flag bought you **1.4
percentage points**.

Now the other direction. If a check comes back clean: 169 of the attackers
and 686 of the honest clients pass, so 169 ÷ 855 = **19.76%**. A clean
check barely clears anyone either.

> **before a flag: 20.0% → after a flag: 21.4%; after a clean check: 19.76%**

That is the entire information content of one check. **The scheduler has
almost nothing to steer by**, and that is not an opinion — it is the
arithmetic of those two rates.

**The trap.** Those are the figures for the *clean* cells. On the cells
with 40% label noise the same flag moves 20% → **34.1%** — the flag there
is **1.90×** more diagnostic (its likelihood ratio is 2.07 against 1.09
here). So "a flag is worth almost nothing" is true of one configuration,
not of the detector in general. **Always say which cells.**

*(A second measure, the "information per check", is 14.74× larger on the
noisy cells. That is a different quantity from the flag's strength — don't
attach 14.74× to the flag, as an earlier version of this page did.)*

### 2.3 AUC: one number for the whole detector

**AUC** answers: *pick one attacker and one honest client at random; how
often does the detector score the attacker as more suspicious?* (If they
tie, it counts as half.)

- 0.50 = a coin flip.
- 1.00 = perfect.
- **Ours is 0.5151**, and we cannot tell it apart from a coin flip. Even
  where nothing is rationed and every client is checked, it is **0.5220**.

*Say it that way round.* With the reference-set defect repaired and both
arms re-run at 10 seeds the repaired arm is **0.5080, 95% CI [0.4766,
0.5395]** — that interval contains 0.5, but it also reaches 0.5395, which
would be a usable detector. "We cannot distinguish it from chance" is what
the data supports; "it *is* chance" claims more than we measured.

**One honest caveat you should repeat:** the score only exists where a
client was actually **checked**. So this is not "how well BVD separates
attackers" in general — it is "how well it separates them among the
client-rounds it looked at". It is also counted per client-round, not per
client, so a client sampled often contributes more than one that is not.

### 2.4 "So the detector is broken?" — no, it is *swamped*

Turn the attack's volume up and the same detector finds it easily:

| attack strength | AUC |
|---|---|
| z = 1 (what we run) | 0.5555 |
| z = 5 | 0.8486 |
| z = 10 | **0.9881** |

A detector measuring the *wrong thing* could not climb to 0.988 just by
scaling the same perturbation. So the attack at z = 1 is plausibly just
smaller than the ordinary differences between honest clients.

**That used to be the end of the story, and it was an inference. It no
longer is — we ran it.** A 500-round arm at z = 10 now exists, on the
campaign's own settings:

| measured on the 500-round z = 10 arm, 10 seeds | AUC |
|---|---|
| BVD, all scored rows (pooled) | **0.6672** |
| BVD, rounds where ≥ 5 clients were checked (mean of per-seed AUCs) | **0.8016** |
| KeTS d, the temporal signal (pooled, gap 1) | **0.7745** |

**So it is measured now, not inferred: louder attack, better detection.**

*(Two different bases, deliberately labelled. "Pooled" ranks every scored
client-round together; "mean of per-seed AUCs" scores each of the 10 runs
and averages. The project tests per seed — pooling across runs treats 500
rounds of one run as 500 independent observations, which they are not — so
the per-seed figure is the one any significance claim uses. The two differ:
pooled BVD is 0.6672, the per-seed mean at cohort ≥ 1 is 0.6458.)*

*(Superseded figures: this table read 0.6704 / 0.7898 / 0.8199 when the arm
had 3 seeds. Same experiment, more seeds.)*

**But do not read 0.988 off the table above and expect it.** The 40-round
curve and the 500-round arm are different experiments — they differ in at
least five settings: 40 rounds vs 500, **40% label noise vs none**,
`theta_low` 0.3 vs 0.0, a rescale ceiling of 1.5 vs 20, and — the big one —
the 40-round run **mixes all three doses in a single run**, cycling
z = 1, 5, 10 across its attackers.

That last difference probably matters most, and the reason is worth
understanding: BVD judges a client against *the median of the others*. In
the 40-round run a z = 10 attacker stands out among mostly-quiet
attackers. In our arm **every** attacker is at z = 10, so they drag the
median toward themselves and look less anomalous. A loud attack can
partly hide itself by being common. *(That is the natural reading of the
gap, not a measured cause — we have not run the experiment that isolates
it.)*

**Trap:** don't quote 0.5555 as "the campaign's AUC" (it is 0.5151), and
don't quote 0.9881 as what BVD does at z = 10 in this campaign (it is
0.6672 pooled, or 0.8016 per seed once the rounds where BVD had fewer than
5 peers are excluded — see §2.1; those rows are *starved*, and only the
cohort-1 ones are broken by arithmetic).

---

## 3. The schedule: what backoff is, and why anyone wants it

### 3.1 The rule

Each client carries a **clean streak** — how many checks it has passed. The
chance of checking it on a given appearance is:

> **p = (streak + 1) ^ (−s)**, with `s = 1` in our runs

The minus sign in the exponent just means "one divided by". At `s = 1` it
is literally *one divided by (streak + 1)*:

| clean streak | chance of being checked |
|---|---|
| 0 (new) | 1 in 1 — certain |
| 1 | 1 in 2 |
| 9 | 1 in 10 |
| 19 | 1 in 20 |

Back to the school: a pupil who has passed nine spot-checks gets marked on
one appearance in ten. Prove yourself trustworthy and you get checked less.
Intuitive, and it is what every reputation system does.

### 3.2 Why it is attractive: the cost saving

This is the half most explanations leave out, and without it the thesis
has no antagonist. Checking a client on every appearance costs one check
per appearance. Under backoff the total grows far more slowly — roughly
like the square root of the number of appearances.

Over a 500-round run a client is sampled into the cohort about **100**
times (that is arithmetic: 500 rounds × 10 of 50 clients). Under this
schedule it is actually **checked 21.3 times** — that figure is *measured*,
10,674 checks across 500 client-cells. So backoff does about a fifth of the
verification work.

**But here is the catch, and §§5–6 depend on it.** The comparison in this
thesis is **not** backoff against checking everyone. It is backoff against
a fixed random rate **cost-matched** to it — tuned to spend the *same*
budget (0.2135 against 0.2194, matched to within 2.8%). Both arms do about
21% of the checking.

> **Cost-matching** means the two schedules are given the same amount of
> work, so any difference between them is about *where* they look, not *how
> much*. Without it, "backoff caught fewer attackers" could just mean
> "backoff checked less", which would prove nothing.

So the fifth-of-the-work saving is the reason anyone wants backoff, but it
is **not what is being traded** in the comparisons below — both arms
already spend it.

**Three cautions the analysis states about itself:**

- The square-root law is an **approximation**, not a theorem with error
  bounds.
- The real formula has a floor and two forced-check gates
  (`max(audit_floor_q, p_min, …)`, plus mandatory checks for new or
  distrusted clients), so the clean formula above is the *model*, not the
  deployed system. **How much do the gates cost?** Simulating the clean
  model over 100 appearances gives **13.50** checks; the deployed schedule
  actually does **21.3**. So the real system checks **1.58×** what the
  tidy formula predicts.
- **The streak only advances when you actually check and find nothing.** A
  skipped appearance freezes it. So it means "clean *checks* passed", not
  "rounds behaved".

---

## 4. The one idea you must not get wrong: the attainable floor

### 4.1 How we test whether a difference is real

We run the whole school year 10 times (10 seeds). Each run gives one
**paired** difference: *backoff minus fixed-rate*.

> **Paired** means both schedules were run on the **same** seed — same
> randomness, same data split, same attacker assignment. So a difference
> between them cannot be the luck of the draw; the draw was identical.

> **Why the seed, and not the attacker?** There are 100 attacker records
> (10 attackers × 10 seeds), and it is tempting to treat those as 100
> independent results. They are not: each seed draws its randomness once,
> so the 10 attackers inside a seed share it. Counting them as independent
> makes any p-value look better than it should. The seed is the honest
> unit, and that is a recorded correction in this project, not a style
> preference.

If the schedule did nothing, each difference would be as likely to come out
**+** as **−** — a coin flip.

So: list **all 2¹⁰ = 1,024** ways those ten signs could have landed, count
how many are at least as lopsided as what we actually saw, and that
fraction is the **p-value**. Nothing is assumed about bell curves; it just
counts. This is the **exact sign-flip test**.

> **What a p-value is, and is not.** It is the chance of seeing a result
> this lopsided **if the schedule did nothing**. It is **not** the chance
> that the schedule does nothing. People mix these up constantly.

### 4.2 The floor: the smallest p the test *can* produce

Here is the part that catches people. A seed whose difference is exactly
**zero** carries no information — it points neither way. Call the rest
**informative**. Then:

> **the smallest p this test can ever return is 2 ÷ 2^(informative seeds)**

| informative seeds | smallest possible p |
|---|---|
| 2 | **0.5000** |
| 3 | **0.2500** |
| 5 | 0.0625 |
| 7 | **0.0156** |
| 10 | **0.0020** |

**Look at the top rows.** With 3 informative seeds, the best possible
p-value is 0.250. It can *never* be below 0.05 — not if the effect is
enormous, not ever. So "not significant at 3 seeds" tells you **nothing
about whether an effect exists**. The test was too small to answer.

The documents call this **UNTESTABLE**, and insist it is *not* a null
result. Four of this campaign's apparent nulls were untestable, and one
published conclusion was wrong for missing exactly this.

### 4.3 Two real worked examples

**Example A — our main result.** Never-caught attackers, backoff minus
fixed rate, the ten seeds gave:

```
[0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0, 0.1, 0.1, 0.1]
```

Three zeros → 3 ties → **7 informative seeds**. All seven are positive.
Floor = 2 ÷ 2⁷ = 2 ÷ 128 = **0.0156**. Observed **p = 0.0156**.

The p-value sits *exactly on its floor*. That is not weak evidence — it is
**the most extreme outcome this test can produce**. Every informative seed
agreed.

**Example B — the same endpoint, a better detector.** At recall 0.3:

```
[0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

Eight zeros → only **2 informative seeds** → floor = 2 ÷ 2² = **0.5000**,
and observed p = 0.5000. A beginner reads "p = 0.5, no effect". The truth
is **the test could not have returned anything else**. Once a detector
catches nearly everyone, "never caught" stops varying, and no number of
seeds creates variance that is not there.

### 4.4 Why not just use the usual t-test?

We report both, but the exact test decides. A t-test assumes the
differences follow a bell curve; with 10 seeds you cannot check that. The
sign-flip test assumes only that a no-effect world is equally likely to
produce + as −. Fewer assumptions, so fewer ways to be wrong.

---

## 5. The findings, one at a time

### 5.1 The attack really does cost accuracy — established

Against a no-attack control differing in **exactly one** setting:

| what is measured | n | cost | exact p | floor |
|---|---|---|---|---|
| ALIE, whole run | 10 | **−0.0116** | 0.0020 | 0.0020 |
| sign_flip, backoff | 10 | **−0.0665** | 0.0020 | 0.0020 |
| sign_flip, fixed rate | 10 | **−0.0673** | 0.0020 | 0.0020 |

All ten seeds agree in every row, and every p is at its floor. A crude
sign-flip does **5.7×** the damage of the sophisticated attack.

**Trap:** the same ALIE comparison over the *final round alone* is
**−0.0174** and over the *last 20 rounds* **−0.0171**. All three are
correct. **A damage figure without its window is not checkable.**

### 5.2 Backoff loses the main registered test

**21 vs 10 of 100** attackers never caught — backoff is worse. Exact
**p = 0.0156** at a floor of 0.0156 (Example A above). This is the
campaign's one clean registered result, and **it goes against the method
being proposed.**

### 5.3 Backoff exposes attackers for longer — but it costs nothing

Backoff leaves attackers unflagged for **+444.4 attacker-rounds** more
(p = 0.0391). You would expect that to show up as damage. It does not —
and §5.1 just told you to demand the window, so here are all three:

| window | accuracy difference | exact p |
|---|---|---|
| exposure window, rounds 1–426 | **+0.0001** | 0.8379 |
| whole run, 1–500 | −0.0000 | 0.9609 |
| last 20 rounds | **−0.0017** | 0.1094 |

The first two are flat and the first points the *wrong way* for a damage
story. The third is the only one pointing the way a damage story predicts,
and it does not reach significance either. Report all three; quoting only
the one that suits your argument is the failure mode this project keeps
correcting.

**This is a real null**, not an untestable one: the floor is far below
0.05, so the test *could* have found something and did not. Compare with
§4.3 Example B to see the difference between "no effect found" and "no
answer possible".

### 5.4 One win for backoff — on an endpoint that was declined in advance

Against a good detector (recall 0.3), "attackers caught within 4
appearances" favours backoff: the ten seeds gave
`[2, 2, 7, -1, 1, 3, 4, 2, 2, 2]`, mean +2.40, exact **p = 0.0059**. That
is a real seed-level win and it is reported because it is real.

**It decides nothing, and the reason is worth understanding.** That
endpoint rewards catching people *early*, and catching people early is
exactly what backoff does — it checks new clients hardest. Measuring a
method with a ruler shaped like the method is not evidence. This is
precisely why `PREREGISTRATION.md` **declined this endpoint as primary
before the data existed**, and why §1's note on "registered" matters: had
nobody written that down in advance, this is the number that would have
been reported as the headline.

### 5.5 Against a damaging attack, the schedule changes nothing

sign_flip, cost-matched, whole run 1–500: accuracy difference **+0.0008**,
exact **p = 0.6289**, floor 0.0020. Another genuine negative. Every secondary
measure agrees.

---

## 6. Two decompositions, and why splitting matters

### 6.1 Speed versus coverage

"Average time to catch an attacker" (capped at 100 appearances, so
never-caught attackers enter at 100) sounds like one thing. It is two, and
the rule is to always report both:

- **cure** = coverage — *how many you catch at all*
- **timing** = speed — *how fast you catch the ones you do*

| detector | cure | timing | total | exact p |
|---|---|---|---|---|
| real BVD | **+11.00** | −1.90 | **+9.10** | 0.0312 |
| recall 0.3 | +2.00 | **−8.27** | **−6.27** | 0.0469 |

(Positive = backoff took longer = backoff worse.)

**The mechanism in one line: backoff trades coverage for speed.** It is
always slightly faster and always worse at catching everyone. Detector
quality just decides which effect dominates. The sign of the total flips,
but it is **one mechanism, not a contradiction**.

**Trap, and it is easy to fall into:** the **cure** figure (+11.00) *is*
§5.2's never-caught result, multiplied by 100. It is not independent
evidence. The **total** (+9.10, p = 0.0312) is cure plus timing, so it is
not a second confirmation of p = 0.0156 either — it contains it. And
**timing is defined as whatever is left over** once cure is subtracted: a
residual, not a separate measurement.

### 6.2 The targeting trend that turned out to be an artefact

As the detector improved, attackers took a bigger share of the checking
budget: 0.1954 → 0.3445 → 0.4571 → 0.5878. That looks like targeting
working.

Split each figure at the moment the attacker was **first flagged**:

| detector | at-risk (before first flag) | post-flag | total |
|---|---|---|---|
| real BVD | **0.0564** | 0.1390 | 0.1954 |
| recall 0.3 | **0.0291** | 0.3154 | 0.3445 |
| recall 0.5 | **0.0147** | 0.4425 | 0.4571 |
| recall 0.9 | **0.0082** | 0.5795 | 0.5878 |

*(All four rows, deliberately. A table in `DETECTOR_LIMITS.md` once omitted
the recall-0.5 row and had to be retracted for it — leaving a row out of a
table is how a trend gets manufactured.)*

**Only checks before the first flag can cause that first detection.** That
share *falls* as the detector improves. The rise is the system
re-checking attackers it has **already caught** — 91.5% of the recall-0.3
figure is post-flag. The trend is a consequence of detecting well, not
evidence of it. **Withdrawn.**

---

## 7. The second detector — and why it did not rescue anything

BVD is **spatial**: *are you unlike your neighbours this round?* KeTS is
**temporal**: *are you unlike your own last update?* Genuinely different
questions, so worth testing on the same runs.

Scored on the same client-rounds, 10 seeds:

| signal | AUC advantage over BVD | seeds favouring | exact p | floor | status |
|---|---|---|---|---|---|
| KeTS d (the paper's own) | +0.0342 | 8 of 10 | 0.0703 | 0.0020 | the registered choice |
| cosine | +0.0450 | 8 of 10 | 0.0879 | 0.0020 | **exploratory** |
| L2 | +0.0341 | 8 of 10 | 0.0723 | 0.0020 | **exploratory** |

**Nothing clears 0.05 against a floor of 0.0020 — a genuine null.** There
is a consistent lean toward KeTS, worth recording, but it is a lean.

**Two things that stop even the lean from meaning much.**

*First*, only one of those three rows was chosen in advance. The
registration fixed *which observations* to use but never named a score, so
cosine and L2 are **exploratory** — picking the best of three after seeing
them is how people find effects that are not there. (Even taken at face
value, correcting cosine's 0.0879 for having tried three scores would not
clear 0.05 either.)

*Second, and this one cuts harder:* remember the cohort-1 hole from §2.1.
BVD's 0.5151 is dragged down by those structurally unflaggable rows.
Compared only on rounds where at least 5 clients were checked, **BVD scores
0.5576** — *above* KeTS d, and level with cosine. So the lean may simply be
an artefact of comparing KeTS at its best against BVD including its broken
rows. The scoring script prints this warning itself.

**Why it fails, measured.** The gap between attackers and honest clients,
in units of the ordinary spread:

| signal | attacker mean | honest mean | gap in standard deviations |
|---|---|---|---|
| cosine | 0.998461 | 0.998508 | **−0.13** |
| L2 | 1.061528 | 1.044366 | **+0.09** |

Both point the *right way* — attackers are slightly less self-consistent —
but one-tenth of a standard deviation is nothing. For context, an AUC of
0.56 needs about 0.21.

**And here is the deeper reason.** ALIE is defined as
`update − z × (the client's own per-coordinate standard deviation)`. At
z = 1 the poison is **exactly one unit of "normal wobble for me"**. KeTS
asks "is this unusual for you?" and the attack is built to answer "no". It
is not merely quiet — it is **camouflaged against this specific test**.

### Turning the volume up proves the signal is really there

If that explanation is right, a louder attack should become visible to the
temporal test too. It does. A second arm at **z = 10** — the poison ten
times the client's own wobble — gives:

| | AUC at z = 1 | AUC at z = 10 |
|---|---|---|
| KeTS d | 0.5423 | **0.7745** |
| L2 | 0.5422 | **0.7746** |
| cosine | 0.5597 | 0.6258 |
| BVD, same cells | 0.5151 | **0.6672** |

The class separation tells the same story: L2 goes from **+0.09** to
**+1.08** standard deviations, a **11.8×** increase.

**So the null in the table above is about amplitude, not about the idea.**
The temporal question is a sensible one to ask; at the dose this campaign
runs, the answer is buried in noise.

This arm has all **10 seeds**, so the lead *is* testable: **+0.1390 AUC,
10 of 10 seeds, exact p = 0.0020 against a floor of 0.0020**, on the
pre-registered score. (The exploratory cosine fails outright: p = 0.9629,
5 of 10. Picking the best of three afterwards would not be a result.)

### Then the lead turned out not to be about KeTS at all

Here is the part worth reading slowly, because the obvious reading is the
wrong one.

BVD compares a client to the **middle of the other verified clients**. If
only one client was verified that round, there are no others — so BVD's
score is **0 for everyone, by arithmetic, no matter what they sent**. KeTS
needs no peers at all: it compares you to your own past. So before
concluding "temporal beats spatial", you must ask: *was the win just the
rounds where BVD had nobody to compare against?*

Split the same rows by how many clients were actually verified:

| clients verified | KeTS | BVD | gap | seeds agreeing | exact p |
|---|---|---|---|---|---|
| ≥ 1 | 0.7849 | 0.6458 | **+0.1391** | 10/10 | 0.0020 |
| ≥ 2 | 0.7846 | 0.6609 | +0.1236 | 10/10 | 0.0020 |
| ≥ 3 | 0.7927 | 0.6907 | +0.1020 | 9/10 | 0.0039 |
| ≥ 5 | 0.8063 | 0.8016 | **+0.0047** | 6/10 | 0.8027 |

**Look down the two detector columns, not the gap.** KeTS barely moves:
0.7849 → 0.8063. BVD climbs: 0.6458 → 0.8016. Tested within each seed
rather than eyeballed from the means, KeTS changes **+0.0214 (6/10,
p = 0.3223)** — a real null, since the floor is 0.0020 — and BVD changes
**+0.1558 (10/10, p = 0.0020)**.

In plain words: **the gap was never KeTS getting better. It was BVD being
crippled when it had nobody to compare you against.** Give BVD five peers
and the two detectors are indistinguishable.

Why that is still worth something: under a rationing schedule, small
cohorts are the normal case, not the exception. Over 5,000 scheduled rounds,
**92.9%** had fewer than 5 verified clients and **39.1%** fewer than 2.

### Then we fixed BVD, and the whole thing turned around

Everything above says BVD loses because it has nobody to compare you to.
That suggests an obvious thing to try: **stop restricting the comparison
group to the clients we verified**. The server already holds an update
from *every* client who reported in that round — it just wasn't using
them to work out what "normal" looks like. Only verified clients still get
scored and flagged; the change is purely *who the comparison is against*.

We ran it. 10 seeds, everything else identical. The result is not a small
improvement:

| clients verified | KeTS | BVD before | BVD after | gain |
|---|---|---|---|---|
| ≥ 1 | 0.7849 | 0.6458 | **0.9108** | **+0.2650** |
| ≥ 5 | 0.8063 | 0.8016 | 0.9345 | +0.1329 |

All 10 seeds improve, every stratum (p = 0.0020). And **BVD now beats
KeTS** everywhere — 0 of 10 seeds favour KeTS. KeTS itself hardly moved
(0.7849 → 0.7893), so the reversal is entirely BVD's.

**How do we know it's the comparison group and not just luck?** This is
the bit worth understanding, because the two runs are separate 500-round
simulations and lots of things differ between them.

The trick is to find a case where the change *cannot possibly* matter, and
check that nothing happens there. That case exists: **rounds where all 10
clients were verified.** Then "the verified clients" and "everyone who
reported" are the same ten people, so the flag changes literally nothing.
This is called a **placebo** — a test you expect to come back empty.

It comes back empty: **+0.0026**. And in between, the gain slides smoothly
with how many peers BVD had:

| clients verified | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| gain | +0.3816 | +0.2727 | +0.2814 | +0.2177 | +0.2018 | +0.1425 | +0.1307 | +0.0838 | +0.0305 | **+0.0026** |

Biggest where BVD had no peers, zero where it had all of them. That is the
shape a "starved comparison group" explanation predicts, and a lucky
difference between two runs has no reason to produce it.

**One honest deflation.** +0.2650 is the headline, but most scored
attacker rows are checks on attackers *already caught*. Only checks before
an attacker is first flagged can actually cause a detection, and on those
the gain is **+0.1244** (still 10 of 10 seeds, p = 0.0020). Quote that one
when you mean "better at catching attackers".

**Three corrections to what this tutorial said before.** It said KeTS
"scores where BVD *structurally cannot*" — wrong: BVD scores there fine
once given a comparison group. It then said BVD "degrades as its reference
set is starved" — right about the old configuration, wrong as a statement
about spatial detection. And the claim that the z = 1 arm's sign flipped in
support of this is **withdrawn**: that test had **6.8% power**, so it could
not have shown anything.

**What is still not settled.** The repair lets *unverified* clients shape
the comparison group — attackers included. With 2 attackers in 10, the
median ignores them. Above that, nobody has tested it.

A second thing the data showed: honest clients' consecutive updates are
**99.85%** parallel. Everyone is descending the same hill, so the whole
range available to tell anyone apart is about 0.0015 wide.

---

## 8. What the thesis does *not* claim

Worth knowing, because the headline sentence is stronger than the evidence.

1. **No impossibility result.** An information-theoretic bound was tried
   and **withdrawn** — it was an upper bound, and it *permitted* more
   targeting than was ever observed.
2. **"The ceiling on any verification schedule is the detector"** — the
   supported version drops "any". What is genuinely shown: swap the
   detector and the direction of the result turns, while everything else
   stays fixed. "Any", "strictly" and "ceiling" are rhetoric.
   *(Note: `FINAL_POSITION.md` §1 still states the claim with "any" and
   "strictly". This page is deliberately stricter than that sentence.)*
3. **No registered positive result for backoff.** The one seed-level win
   (§5.4) is on an endpoint declined as primary in advance, for a stated
   reason.
4. **No general law that schedules never matter.** §5.5 is one attack, one
   detector, non-adaptive, attacking from round 0.
5. **No multiplicity-adjusted significance.** Run several tests and one
   will look good by luck. The correction for that is not claimable here
   because nobody pinned down how many tests are in the family; the
   arithmetic runs 0.0156 to 0.1250 and both ends are published.
6. **The synthetic detectors are not defences.** They read the right
   answer. They measure the *scheduler*, not a detection method.
7. **No adaptive adversary was run.** Everything attacks from round 0,
   which is the case most favourable to backoff.

---

## 9. Check any of it yourself

```bash
python3 experiments/verify_claims.py                      # 26 anchored claims
python3 experiments/verify_information_bound.py           # §2.1, §2.2
python3 -I experiments/verify_detector_cohort.py          # §2.3  AUC 0.5151
python3 -I experiments/verify_auc.py                      # §2.4  dose curve
python3 experiments/verify_targeting_decomposition.py     # §4.3, §5.2, §6
python3 -I experiments/verify_damage_before_detection.py  # §5.1, §5.3
python3 -I experiments/verify_kets_detector.py            # §7
python3 experiments/analysis_validate.py                  # §3  the schedule maths
```

Each exits non-zero if any number has moved. That is the point: nothing in
this tutorial is a figure someone typed in and nobody re-checked.

**Where the prose lives:** `FINAL_POSITION.md` is the page to defend.
`DETECTOR_LIMITS.md` is the full working, including **23 recorded
corrections** — read it as the audit trail, not as the current position.
`HEADLINE.md` explains the result without the statistics.
