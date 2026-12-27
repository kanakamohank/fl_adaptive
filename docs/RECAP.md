# Where the project stands, and the maths behind it

> ## ⚠ Last revised 2026-12-13. Parts of this are superseded.
>
> Read `docs/DETECTOR_LIMITS.md` (current results),
> `docs/PREREGISTRATION.md` (the registered plan and all corrections) and
> `docs/TODO.md` (what is open) for the state as of **2026-12-21**. This
> file is kept for the narrative and the derivations, not as a results
> record.
>
> **What has changed since this was written, in one table:**
>
> | this file says | current |
> |---|---|
> | backoff "loses in all 48 cells" (§5a-old) | at n = 10 on the headline pair: never-caught 21 vs 10 of 100, hazard 0.6358×, exact p = 0.0156 unadjusted, **0.0625** after the amended Holm correction (`PREREGISTRATION.md` B5a) |
> | "3.3× better against immediate defection", crossover ~50 (§5a-old) | its own banner 70 lines earlier already says **2.7× and t ≈ 80**; `ONE_PAGER.md` says 8–50 at fpr 0.107. **Three inconsistent crossovers, two of them inside this file.** None is current |
> | BVD recall **14.2%**, skip 47.5% vs 47.4% (§5) | **0.1548** recall / **0.1422** FPR on the 500-round cells at n = 10. The 14.2% figure is from the **40-round** arm and was withdrawn |
> | no no-attack baseline | one exists at **10 seeds**: ALIE costs **−0.0116** over the whole run, **−0.0171** as the 20-round mean (CI [−0.0207, −0.0135]) and **−0.0174** at the final round (CI [−0.0200, −0.0148]), each at exact **p = 0.0020** against a floor of 0.0020, 10 of 10 seeds. *(Was −0.0171, CI [−0.0268, −0.0074], 3/3 seeds until the control reached 10 seeds on 2026-12-24.)* |
>
> The §5a-old block below is retained deliberately — it is the superseded
> analysis the banner inside it corrects — but **do not quote from it.**

Written to be read start to finish by someone who has lost the thread.
Every number is from a run in `results/` or from arithmetic you can redo;
the source is named next to each one.

---

## 1. The problem, in one paragraph

Many clients train on their own data and send the server an update. Some
clients are **noisy** (their labels are wrong) and some are **attackers**
(they send a deliberately corrupted update). The server would like to check
every client every round, but checking is expensive. So we check *some*
clients and wave the rest through. The whole project is about **who to check,
and how to check them cheaply**.

Three moving parts:

| part | question it answers | where |
|---|---|---|
| **Scheduler** | who gets checked this round? | `algo1_tavs_scheduler.py` |
| **ESP** | how do we shrink a million-number update to compare it? | `algo2_esp_projection.py` |
| **BVD** | is this update too far from the others? | `algo3_bvd_aggregation.py` |

---

## 2. What changed: tiers → backoff

**The old scheme (tiered).** Three tiers by trust score. Tier 1 (low trust)
always checked, Tier 3 (high trust + a clean streak) usually skipped with a
small random "decoy" check, Tier 2 in between decided by a weight budget.

**The problem with it.** The surprise-check dice roll lived *inside* the
Tier 3 branch. Tier 2 — **62.8% of client-rounds** — was never subject to a
surprise check at all (comment, `algo1_tavs_scheduler.py:_schedule_backoff`).
A whole tier could be skipped with no chance of a hidden audit.

**The new scheme (backoff).** One rule for everyone:

```
p(verify) = max(p_min, k^(-s)),    k = clean_streak + 1
```

`clean_streak` is how many consecutive checks the client has passed. Current
settings: `s = 1.0`, `p_min = 0.05`.

Read it in plain words: **the longer you behave, the less often you are
checked — but never less than 5% of the time.**

```
 streak   k   p(verify)   avg rounds between checks
      0    1     1.000        1.0      <- brand new: always checked
      1    2     0.500        2.0
      2    3     0.333        3.0
      4    5     0.200        5.0
      9   10     0.100       10.0
     19   20     0.050       20.0      <- floor reached
     99  100     0.050       20.0      <- floor holds
```

Two things survived from the old scheme, deliberately:

* **Bootstrap gate** — a client never verified before is *always* verified.
  Stops someone making a fresh identity and being trusted on no evidence.
* **`theta_low` floor** — trust below 0.3 is always verified, whatever the
  streak. The streak forgets a bad history after a few clean checks; trust
  does not.

### 2.1 Why `s` must not exceed 1 — the actual maths

This is the one piece of real mathematics in the scheduler, and it is worth
understanding because it is the guarantee the design rests on.

A client that behaves forever has streak `k = 1, 2, 3, …`. The expected
number of times it is *ever* checked is the sum of its per-round
probabilities:

```
E[total checks] = sum over k of k^(-s)
```

This is the **p-series**. It diverges for `s ≤ 1` and converges for `s > 1`.
Computed (`k = 1 … 10^6`):

| `s` | sum | meaning |
|---|---|---|
| 0.5 | 1998.5 and growing | checked often forever |
| **1.0** | **14.4 and growing** | **checked infinitely often — our setting** |
| 2.0 | 1.64 (→ π²/6) | **only ~1.6 checks ever, then free forever** |

So **for the schedule `p = k^(-s)` with no floor**, `s = 2` means a patient
liar behaves well a few times and is then never meaningfully checked again —
under two expected checks, ever. At `s ≤ 1` the sum diverges, the client is
checked infinitely often, and the probability of eventually being caught goes
to 1. That is the stated reason the code refuses `s > 1`
(`algo1_tavs_scheduler.py:208`).

### ⚠ But the implemented system has a floor, and the floor dissolves that argument

**This is the most important correction in this document.** The code does not
implement `k^(-s)`; it implements `max(p_min, k^(-s))` with `p_min = 0.05`.
Once `k^(-s) < p_min`, i.e. `k > p_min^(-1/s)`, the `max` returns `p_min` and
**the schedule is constant from there on**. A constant positive probability
summed over infinitely many rounds diverges — *for any `s` whatsoever*.
Computed:

| `s` | floor binds at | expected checks by T=1000 | lifetime checks |
|---|---|---|---|
| 0.5 | k > 400 | 68.6 | infinite |
| **1.0** | k > 20 | 52.6 | infinite |
| 2.0 | k > 4.5 | 51.2 | **infinite** |
| 5.0 | k > 1.8 | 51.0 | **infinite** |

So with `p_min = 0.05`, **`s = 5` is just as "almost surely detecting" as
`s = 1`**. The asymptotic guarantee comes entirely from the floor; `s`
contributes nothing to it. The `s ≤ 1` constraint and the `p_min` floor
**cannot both be load-bearing**, and a reviewer who checks the `max` sees this
immediately.

What `s` actually controls is the **finite-horizon** cost. Expected checks in
a 40-round run of continuous clean behaviour:

| `s` | checks in 40 rounds | as a share of rounds |
|---|---|---|
| 0.5 | 11.3 | 28% |
| 1.0 | 4.6 | 11% |
| 2.0 | 3.2 | 8% |

**Two honest ways out, and they are different papers.**

* **Drop `p_min`.** Then `s ≤ 1` genuinely is the boundary: diverges and
  catches almost surely, versus converges and a patient adversary escapes
  with positive probability. The cost is giving up the engineering guarantee
  that no client is ever fully unwatched.
* **Keep `p_min` and change the claim.** Stop claiming asymptotic detection —
  it is trivial. Claim **finite-horizon cost and detection delay**:
  cumulative checks `O(T^(1-s))` until the floor binds, versus `O(T)` for
  uniform sampling, and how long an adversary can profit before being caught
  as a function of `s`. This is what the mechanism actually does.

Asserting both at once is not defensible.

### DECISION: keep `p_min`, re-base on finite horizon

**Corrected 2026-12-12.** An earlier version of this section gave delays of
176.5 / 407.9 / 754.0 / 2992.5 rounds. Those were computed under a model in
which `k` increases every round, and truncated at T = 200,000. **The code
does not work that way.** `clean_streaks` is updated only inside
`if was_verified:` (`algo1_tavs_scheduler.py:489-492`), so between checks the
streak is **frozen**, `p` is constant, and the time to the next check is
Geometric(`p`). The corrected figures, at s = 1.0:

| `k0` | `p` | mean delay (no floor) | median delay (no floor) | with `p_min`=0.05 (mean / median) |
|---|---|---|---|---|
| 20 | 0.0500 | 20 | 14 | 20 / 14 |
| 50 | 0.0200 | 50 | 35 | 20 / 14 |
| 100 | 0.0100 | 100 | 69 | 20 / 14 |
| 500 | 0.0020 | 500 | 347 | **20 / 14** |

Prefer the **median**, which is horizon-free; the mean of a geometric is fine
here but the earlier truncated-sum mean was not.

**The conclusion survives, the numbers did not.** Without the floor the delay
grows without bound in `k0` (linearly, not faster); with the floor it is
pinned at 20 rounds mean / 14 median whatever the history. "Caught almost
surely" remains true and practically vacuous.

**Cost of the floor is zero on our horizon, not 7%.** Simulated under the
code's own dynamics (200,000 trials, honest client, 40 appearance-rounds):
**8.31** expected checks at `p_min = 0.05` and **8.31** at `p_min = 0.0` —
identical, because the floor is never reached. The earlier "4.60 vs 4.28"
came from the same wrong every-round model.

So the thesis claims **finite-horizon cost and detection delay**, which is
also what our experiments can measure. An asymptotic claim is untestable at
T = 40 anyway.

Separately: the floor *replaces* the old staleness caps —
`s_max_appearances` / `s_max_rounds` have **no effect** under backoff, and the
constructor warns if you set them (`:227-242`).

### 2.2 The part that was not obvious: what resets the streak

```python
if is_outlier or behavior_score <= self.streak_score_cutoff:
    self.clean_streaks[client_id] = 0
else:
    self.clean_streaks[client_id] += 1
```
(`algo1_tavs_scheduler.py:490-492`)

**`is_outlier` is BVD's verdict.** So the scheduler's skip decision is driven
by the detector. Remember this line — section 5 is entirely about it.

Also: under backoff **every** check is a hidden check. `_schedule_backoff`
puts each verified client into both `V` and `D`, so the client is told
"promoted" while actually being verified. That is what catches an attacker
that stands down when it thinks it is being watched.

---

## 3. What we settled about ESP (and why it is a negative result)

ESP multiplies each update by a random matrix to shrink it. Full detail and
reproduction steps are in `docs/ESP_TUTORIAL.md`; the short version:

* **The matrix is always ~16× the size of the model**, at any scale. It does
  not amortise. So the "this scales to LLMs" claim was wrong for the dense
  version.
* **Count-Sketch fixes the cost** — same accuracy, 0 MiB of matrix, because
  it computes the projection from a formula instead of storing a table. It is
  a *cost* fix, not an *accuracy* fix.
* **Fine-grained detection after ESP is impossible, not merely expensive.**
  The projection injects cosine noise ~405× larger than the label-noise
  signal we wanted to detect; recovering it would need `k ≈ 2.4 million`
  dimensions *per block*, larger than most blocks.
* **ESP runs server-side** on updates the server already received in full
  (`tavs_esp_strategy.py:1075`), so it saves no bandwidth and buys no privacy.

Conclusion that holds: **ESP is a low-pass filter on anomalies.** It passes
gross deviations (sign flips, scaled updates) and erases subtle ones. Label
noise is subtle. Hence the two-path proposal: detect noise on the full update,
keep ESP for gradient attacks.

---

## 4. The experiments, and why each was needed

All arms: 50 clients, 10 per round, 40 rounds, CIFAR-10N "worst" labels,
40% noisy clients, Dirichlet α=1, 10 seeds. Late accuracy = mean of the last
10 rounds.

| # | arm | why it was needed | directory |
|---|---|---|---|
| 1 | clean, no attack | nothing to measure impact against | `clean_a10_twagg` |
| 2 | `sign_flip`, naive | a gross attack that clipping cannot cap | `atk_sign_flip_a10_twagg` |
| 3 | `sign_flip`, evasion on | does the hidden-check mechanism work? | `atk_signflip_adaptive_a10_twagg` |
| 4 | `alie` v1 | meant to be the stealth attack — **was buggy** | `atk_alie_a10_twagg` |
| 5 | `alie` v2 | the fixed stealth attack, z ∈ {1,5,10} | `atk_alie_v2_a10_twagg` |

**Before these, there was a hole.** The earlier `null_space` arm executed
**zero** attacks — `learn_static_projection()` is called nowhere, so the
attackers silently degraded to honest clients. "Defended" and "never
attempted" look identical in the results. Every arm since logs
`attack_execution`, and the rule is: **check `executed > 0` before reading
any number.**

### Results

**Impact of attack** (vs the clean baseline, paired by seed, `tavs_skip`):

| arm | Δ late accuracy | t(9) | seeds worse |
|---|---|---|---|
| placebo (`null_space`, 0 attacks) | +0.0001 | 0.05 | 4/10 |
| `alie` v2 (mixed z) | −0.0185 | −3.45 | 8/10 |
| `alie` v1 (buggy) | −0.0255 | −7.12 | 10/10 |
| `sign_flip` (evasion on) | −0.0561 | −13.19 | 10/10 |

The placebo matters: adding 10 attackers also *removes* 10 honest clients, so
some of the drop could be lost data rather than poison. The placebo has the
same population and attacks nothing, and shows +0.0001 — so the drop is the
attack.

**Cost of skipping** (`tavs_skip` − `full_verify`, paired):

| arm | Δ | t(9) | significant at 0.05? |
|---|---|---|---|
| `sign_flip` | −0.0071 | −1.91 | no |
| `alie` v2 | −0.0128 | −2.47 | **yes** |

**Hidden checks work.** In the evasion-on arm the attacker stands down
whenever told "verified". Of its 516 verified rounds, **359 (69.6%) were
hidden checks** it attacked during. 516 − 359 = 157 = exactly the evasion
count. The mechanism is doing its job.

---

## 5. The finding that matters most, and whether the system is "wrong"

**`alie` v2, detection by attack strength:**

| z | perturbation / ‖update‖ | recall, full_verify | attacker skip rate |
|---|---|---|---|
| 1 | 0.17 | **14.2%** | **47.5%** |
| 5 | 0.85 | 68.4% | 33.2% |
| 10 | 1.74 | 100.0% | 3.9% |

Honest clients' skip rate, same runs: **47.4%** (all 4000 client-rounds
accounted for).

So at z=1 the attacker is skipped **47.5%** of the time and an honest client
**47.4%** — a 0.1-point gap. The stealthy attacker earns the same verification
holiday as an honest client.

### Is the system wrong?

**No — and this is worth being precise about, because it is a thesis result
rather than a bug.**

Follow the chain:

1. `p(verify)` depends on `clean_streak` (section 2).
2. `clean_streak` resets only when `is_outlier` fires, i.e. when **BVD** sees
   something (section 2.2).
3. At z=1, BVD sees 14.2% of attacks even when checking every single client.
4. Therefore the attacker's streak grows almost like an honest client's, and
   it is skipped almost as often.

Step 3 is the detector's limitation. Steps 1–2 then **faithfully transmit**
that limitation into the schedule. Nothing misbehaves. The honest statement
is:

> A scheduler that earns trust from observed behaviour inherits the blind
> spots of whatever does the observing. Backoff is not uniquely at fault —
> **any** "behave well, get checked less" rule has this property.

That is a real and publishable point, and it is stronger than a tuning claim,
because no choice of `s` or `p_min` removes it. Lowering `p_min` shortens the
holiday but does not make the attacker *distinguishable* from an honest
client; it just checks everybody more, which is the cost we were trying to
avoid.

### How we see it — the diagnostic

The measurement that exposes it is **skip-rate parity**: attacker skip rate
versus honest skip rate, **stratified by attack strength**. Aggregate numbers
hide it completely — pooled over z ∈ {1,5,10} the attacker skip rate looks
selective, because z=10 drags the average down to 3.9%.

Important caveat: this metric needs **ground truth** (who is really an
attacker), so it is an *evaluation* metric. A deployed server cannot compute
it. That is a limitation to state, not to hide.

---

## 5a. Backoff is PRICED, not refuted (corrected 2026-12-13)

> **CORRECTION.** The first version of this section claimed backoff "loses
> in all 48 cells" by up to 2.87x. That headline was an artifact of three
> choices that all pushed the same way: `p_min` forced to 0 (the system
> runs 0.05), misses assumed independent, and defect time pinned to the
> cost-matching horizon. Corrected, measured against the real schedule:
>
> * the loss factor converges to exactly **(1+s)** -- at T=20,000, d=0.5:
>   1.250 / 1.500 / 1.754 / 2.015 for s = 0.25 / 0.5 / 0.75 / 1.0. The
>   reviewer's "products tie at T/d with s cancelling" was right in
>   scaling; the residue is a bounded constant <= 2.
> * **at the configured `p_min = 0.05` the loss largely disappears**: at
>   s=1.0 the ratio falls 2.22 -> **1.38** (T=500) and 2.13 -> **1.09**
>   (T=2000), effectively a tie.
> * under **fully correlated misses** -- the right caricature of a
>   deterministic detector against a fixed strategy -- the ratio is (1+s)
>   for every d (1.99 at d = 0.9, 0.5, 0.211 and 0.142 alike), so the
>   "penalty grows as d falls" pattern is an independence artifact and is
>   **withdrawn**.
> * the fixed rate is a **member of the same family** (`p_min = p` with
>   large `s`), so this is not one mechanism beating another; it is that
>   the family's optimum against a late defector sits at its boundary.
> * the "3.3x better against immediate defection" is **2.7x** once the
>   fixed-rate arm keeps the bootstrap gate the code gives it, and the
>   crossover is **t ~ 80**, not ~50.
>
> The honest statement is that the mechanism costs a bounded factor and is
> hereby priced -- not that it is refuted. The tables below are retained
> for the record and are all at `p_min = 0`.

## 5a-old (retained, p_min = 0 throughout): backoff vs a fixed rate

**Measured 2026-12-13** with `experiments/invariant_test.py`, which takes
its probabilities from the real `TavsScheduler.backoff_probability` and its
delays from P0.1's exact formula. This supersedes the framing in the rest
of this document.

### The test

An **on-off adversary** behaves honestly for `T` appearance-rounds, then
defects. This is the textbook security adversary and the one backoff is
worst against, because the attacker arrives at its defection with a long
clean streak it earned on purpose. Compare backoff against a fixed rate
**matched on cost**, which is the only comparison that means anything.

### The result

Cost x worst-case delay, `d = 0.211` (our own detector's measured recall
under backoff), T = 500 appearance-rounds:

| s | backoff cost | backoff delay | product | matched p | fixed delay | product | ratio |
|---|---|---|---|---|---|---|---|
| 0.25 | 172.05 | 17.28 | 2973 | 0.3441 | 13.77 | 2370 | **1.25** |
| 0.50 | 82.07 | 44.13 | 3622 | 0.1641 | 28.87 | 2370 | **1.53** |
| 0.75 | 47.50 | 91.38 | 4340 | 0.0950 | 49.89 | 2370 | **1.83** |
| 1.00 | 31.12 | 169.38 | 5272 | 0.0622 | 76.13 | 2370 | **2.22** |

**[SUPERSEDED — see the banner at the top of this file]** Backoff loses in all 48 cells tested (s in {0.25, 0.5, 0.75, 1.0} x
T in {100, 500, 2000} x d in {0.9, 0.5, 0.211, 0.142}). Three patterns,
all monotone:

* **The ratio grows with `s`** — 1.25 to 2.22. Backing off harder is
  strictly worse on worst-case delay at equal cost.
* **The ratio grows as `d` falls** — at `d = 0.142` and `s = 1.0` it
  reaches **2.87**. A weak detector, which is ours, makes backoff worse.
* **It never dips below 1.25.**

This is **worse than the reviewer who raised it predicted.** He argued the
products tie at `T/d` with `s` cancelling. They do not tie: our own exact
`E_j = sum_i (1-d)^i (j+i+1)^s` includes the streak *continuing to grow
while checks miss*, which his sketch flagged but did not quantify. Our own
formula is what makes backoff lose.

### The q floor does not rescue it

At `d = 0.211`, `T = 500`, for the same worst-case delay cap:

| q | backoff cost | backoff delay | fixed rate for the same cap | its cost | cheaper |
|---|---|---|---|---|---|
| 0.05 | 34.50 | 94.79 | 0.0500 | 25.00 | fixed |
| 0.10 | 54.50 | 47.39 | 0.1000 | 50.00 | fixed |
| 0.20 | 102.00 | 23.70 | 0.2000 | 100.00 | fixed |

The floor caps delay at `1/(qd)`, but backoff then pays `V + qT` where a
fixed rate pays `qT`. **Backoff costs strictly more for equal worst-case
protection.** P4 is a bound, not an advantage.

### Where backoff does win, and it is narrow

Delay by defection time, `d = 0.211`, `s = 1.0`, matched cost at T=500
(fixed `p = 0.0622`):

| defect at appearance | 0 | 10 | 25 | **50** | 100 | 250 | 500 |
|---|---|---|---|---|---|---|---|
| backoff / fixed delay | **0.30** | 0.54 | 0.73 | **0.92** | 1.17 | 1.66 | 2.22 |

**[SUPERSEDED — this file's own banner above says 2.7x and t ~ 80]**
Backoff is 3.3x better against an attacker that defects immediately,
and the crossover is at roughly **50 appearance-rounds**. So the claim
backoff can support is conditional on a prior over attack-start time that
puts most of its mass before ~10% of the horizon. That prior is now a
*required* part of the thesis, not an afterthought.

### What this means for the thesis

The honest headline changes from "how fast may verification back off" to:

> **Trust-adaptive backoff does not improve the cost/worst-case-delay
> trade-off over a fixed rate, and degrades it monotonically in `s`. It
> helps only against adversaries that defect early.**

That is a publishable negative result, it answers the title question
directly, and it is supported by our own validated analysis rather than
contradicted by it.

Reproduce: `python3 experiments/invariant_test.py`

---

## 6. Suggested fixes, strongest first

### Withdrawn: the cohort mean-shift detector

An earlier version of this section ranked "compare each client's per-tensor
mean against the cohort" first, on the grounds that ~58% of ALIE's
perturbation energy is in the uniform direction. **That recommendation was
wrong and has been tested and dropped.** Three reasons, in order of severity:

1. **The stated mechanism was false.** A uniform shift of size `m` over `d`
   coordinates contributes `m²·d` to the squared distance, so a distance
   statistic does *not* ignore it. BVD misses z=1 because the perturbation is
   **small** (0.17 of the update norm), not because it points somewhere
   distance cannot see. The DC fraction was never evidence for the fix.
   (For the record, the fraction itself was also misquoted: the real
   per-round distribution over all 1596 armed rounds is **0.364–0.696**
   (p5 0.515, median 0.595, mean 0.591). The earlier "0.577–0.601" were the
   six per-cell *means* presented as if they were bounds.)
2. **It does not work at z=1, measured.** Using the real client classes on
   real CIFAR-10 with 12 honest clients on disjoint shards, the attacker's
   z-score under the honest null:

   | z | distance statistic | cohort mean-shift |
   |---|---|---|
   | 1 | +0.15 | **+0.32** |
   | 5 | +5.72 | +15.61 |
   | 10 | +25.92 | +36.15 |

   At z=1 — the only point where stealth matters — +0.32 standard deviations
   is not detection. The control explains why: the attacker's *unpoisoned*
   delta scores **−1.04** on the same statistic, so **between-client
   variation is ~3× the attack's effect**. Honest clients do not have
   independent zero-mean per-coordinate deviations; they all descend the same
   loss, so each carries a large client-specific mean. The `√d` averaging
   argument fails on that.
3. **It is evaded by one line.** `d ± z·σ` with a random sign per coordinate
   keeps the magnitude and the "inside the variance envelope" property while
   driving the DC fraction to ~0.

Reproduce:
`python3 experiments/probe_meanshift.py 1.0` (also 5.0, 10.0).

### 1. A per-client temporal baseline — what the data actually points to

**Today every detector signal is cohort-relative.** BVD measures each client's
distance to the **leave-one-out median of the other verified clients this
round** (`algo3_bvd_aggregation.py:82-86`), normalised by `sigma_sq`, the EMA
of the **cohort's** median distance (`:196-200`). There is no per-client
history anywhere in the statistic — the EMA is per *block*, across rounds, not
per client.

The probe above says the signal exists but is buried in *between-client*
variation: the attack moved the mean statistic by **+1.36 sd relative to that
client's own unpoisoned baseline** (−1.04 → +0.32), while moving distance by
**−0.08 sd**. So compare a client against **its own history across rounds**
rather than against this round's cohort. Two advantages over the withdrawn
idea:

* it removes the client-specific background that swamped the cohort version;
* it is **not** defeated by sign randomisation, because a sign-randomised
  perturbation still inflates that client's own round-to-round variance.

This needs per-client update statistics retained across rounds, which the
server does not currently keep. It is the highest-value next experiment, and
unlike the withdrawn one it is a hypothesis with a measurement behind it, not
a mechanism story.

### 2. Give the schedule a component the detector cannot influence

`p(verify)` is a function of `clean_streak` alone, so a blind detector means a
blind schedule. Add an unconditional audit probability `q`:

```
p(verify) = max(q, p_min, k^(-s))
```

With `q = 0.1` every client is checked on average every 10 rounds **whatever
its history**. This is the only item on the list that holds regardless of what
the detector can see. Honest trade-off: it **bounds damage, it does not
identify the attacker** — a guarantee, not a detection. Note also that it is
mathematically the same object as `p_min`, so §2.1's warning applies: raising
the floor improves finite-horizon exposure, and says nothing new
asymptotically.

### 3. Re-wire the hard staleness cap

`is_stale()` already implements a deterministic cap (appearances since last
check, and rounds since last check), but **the backoff path never calls it**
(`:227-242`). Wiring it in converts a probabilistic worst case into a
deterministic one. This matters because 20 rounds at `p_min = 0.05` is an
*average* and the tail is geometric: on a 40-round horizon a client can go
unchecked far longer than 20 rounds by chance.

### 4. Do not expect clipping to help, and say so in the paper

`clip_promoted_updates` is on (factor 2.0) and bounds a skipped client's
deviation. But a stealth attack is *small* by construction — at z=1 the
perturbation is 0.17 of the update norm, far inside the clip radius.
**Clipping is structurally useless against ALIE.** It earns its place against
`sign_flip` and `scaling`, not this.

### 5. Reset the streak on either of two independent signals

The reset is driven by `is_outlier` and `behavior_score` alone. If fix 1
yields a second statistic with a different blind spot, reset on *either*. Two
weak detectors with uncorrelated blind spots beat one stronger detector whose
blind spot the attacker can aim at.

---

## 7. What is still open

* **No external baseline.** Krum, trimmed-mean, FedCorr are not implemented,
  so we cannot say our scheduler beats the standard ones.
* **One dataset.** Only CIFAR-10N. CIFAR-100 is listed in `TODO.md`.
* **Scale.** 50 clients, a 1.1M-parameter CNN, 40 rounds. The literature uses
  ~100 clients and ResNet-18 for 100+ rounds.
* **Per-z impact is not separated.** In the v2 arm the three intensities cycle
  across attackers *within* each run, so the −0.0185 belongs to the mixed
  adversary. A dedicated z=1 arm is needed for a clean stealth impact number.
* **`alpha_sigma = 0.9` control leg did not reproduce** an earlier sweep (skip
  46.8% vs 44.1%). Library versions were ruled out as a large effect (5 of 7
  shared seeds are bit-identical across torch 2.6 and 2.13), so the cause is
  unknown.
* **No attack-success metric.** `attack_success_rates` is hardcoded empty
  (`end_to_end_pipeline.py:881`), so we measure accuracy damage only, never
  targeted success.

---

## 7a. Prior art: the mechanism is not new, the decay rate is

From the structured novelty search (artifact "TAVS Novelty Search", runs
2026-12-05/06/07; 863 unique records screened on title and abstract). Read
that record before writing related work — this is only the conclusion.

**Trust-dependent verification rate is published, in FL, at least six times.**
It is not an open gap:

* **zkVFL** (Liu et al., *IEEE IoT-J* 13(4):7206–7216, 2026) is the same
  control loop: a per-client ZKP sampling probability, **lowered when that
  client's proof verifies**, sustained when it does not, to cut verification
  cost. Its decay is geometric (`P ← βP`).
* **Pro-ZkFL** (IEEE EIECC 2025) draws the audit subset by VRF from
  "historical reputation scores" — accumulated history, stated in the
  abstract. Arguably the closer comparator.
* **VFL-TS** (Dib, Zenodo 2026) and **ZKP-DTN** (IEEE VTC 2026-Fall) both
  adapt per-client verification effort; VFL-TS at a *fixed* 20% budget, so
  trust decides allocation and total effort never falls.
* **Pan & Tang** (arXiv 2603.18538) draw the audit set per client from a UCB
  over EWMA trust — but at `r_A` = 0.8–0.9 coverage, and their exploration
  term *raises* attention on neglected nodes, the opposite operation.
* **HiAudit-FL / TrustFed** (arXiv 2312.04597, Dec 2023) learns an audit
  schedule, and **stops auditing once confident**.

Outside FL the loop is older than the field: inspection games have
reset-on-failure monitoring since **Landsberger & Meilijson 1982**, and
spot-checking mechanism design formalises exactly the fixed-rate comparator.

**What the search did not find, measured rather than asserted:** across 863
abstracts, no paper discusses the *rate* at which checking may be relaxed —
`harmonic` 2 hits (both junk), `sublinear` 3 (all about communication),
`backoff` 2 (neither in FL verification). So the defensible claim is **not**
"trust-adaptive verification is novel". It is narrower:

> Decaying the per-client rate while keeping cumulative cost sublinear —
> `O(T^(1-s))` against the `O(T)` every fixed-rate scheme pays — and
> characterising how fast you may back off before detectability is lost.

**This collides directly with §2.1.** The cost–safety framing was built on
"zkVFL's geometric decay converges, ours diverges". With a floor on either
side *both* diverge, and that distinction collapses. So the §2.1 decision —
drop `p_min`, or re-base the claim on finite-horizon cost and detection delay
— is also the decision about what the paper's contribution is. They are the
same choice.

**Also required:** `k^(-s)` is the contention-resolution literature's
backoff schedule (Håstad, Leighton & Rogoff). Not a novelty threat — different
problem — but claim the lineage rather than let a reviewer find it.

### Resolved: *Spot-Checking is All You Need* does NOT pre-empt us

Read in full (Yang, Ge, Lv, Li, Sui, Qiu, Zhou & Yin; VeriFL; SSRN
10.2139/ssrn.7602431, 23 pp.). It was the main pre-emption risk. It is not
one, and it helps us in three ways.

**It samples a different axis.** VeriFL spot-checks `k` **SGD steps inside
one client's local training** (E = 150 steps), hypergeometrically, and proves

```
P_detect ≥ 1 − (1 − m/E)^k − d/|F_p| − ε_kzg      (their Eq. 32)
```

for an adversary corrupting `m` of `E` steps. That is *within-client,
within-round*. Our `k` is a **clean streak across rounds**, and our axis is
*which clients* to check. Different granularity, different variable.

**Their rate is static, and they say so.** Table 1 fixes a sampling ratio α
∈ {5, 10, 20, 50, 100}%. No trust, no history, no decay. Their own Future
Work section names the gap for us: *"transforming the sampling probability
from a static hyperparameter into a game-theoretic adaptive variable holds
promise."* **Cite that sentence** — it is a current, peer-submitted statement
that adaptive sampling is open.

**Their Table 1 is the template for ours.** It is a cost–detection frontier:

| policy | α | ADR | prover time |
|---|---|---|---|
| Full verification | 100% | 100% | 450 s |
| Moderate | 20% | >99.9% | 90 s |
| Light | 10% | 99.5% | 45 s |
| Sparse | 5% | 94.2% | 24 s |

Build the same table with a *decaying* α and it is directly comparable. This
is further support for the finite-horizon framing chosen in §2.1.

**The division of labour it clarifies — important for the thesis.** VeriFL
verifies *computational integrity*: did you actually run SGD as claimed. That
catches free-riding and any post-hoc update tampering, **ALIE included**,
because a perturbed update no longer matches the committed hash chain. What
it **cannot** catch is a client that honestly runs SGD on bad data — label
noise and data poisoning are invisible to it by construction, since the
computation is correct. That is exactly our noisy-client setting. So the
honest positioning is *complementary*, not competing: crypto for "did you
compute it right", statistics for "is the data you computed from honest".
State that rather than claiming to beat them on ADR, which we would lose.

**Still unverified:** whether zkVFL has a `p_min` floor. Less critical now
that §2.1 no longer rests on the convergent-versus-divergent distinction.

---

## 8. Reproducing the numbers here

```bash
# backoff probability table and the p-series sums (pure arithmetic)
python3 -c "
s,pmin=1.0,0.05
for st in (0,1,2,4,9,19,99):
    k=st+1; p=max(pmin,k**-s); print(st,k,round(p,3),round(1/p,1))
for ss in (0.5,1.0,2.0):
    print(ss, round(sum(k**-ss for k in range(1,10**6)),2))"

# per-intensity recall, skip parity and guard metrics for the alie v2 arm
# (reads attack_execution, oracle_signal_history, byzantine_detection_history,
#  round_assignments from every pipeline_results.json in the directory)
ls results/atk_alie_v2_a10_twagg/r40/*/skip00/

# ESP allocation and memory table
#   see docs/ESP_TUTORIAL.md section 9
```
