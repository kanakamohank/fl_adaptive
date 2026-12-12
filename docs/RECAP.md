# Where the project stands, and the maths behind it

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

So at `s = 2` a patient liar behaves well a few times, accumulates a streak,
and is then *never meaningfully checked again* — total expected checks over an
infinite horizon is under two. At `s ≤ 1` the sum diverges, so the client is
checked infinitely often and the probability of eventually being caught goes
to 1. **That is why the code refuses `s > 1`** (`algo1_tavs_scheduler.py:208`).

`p_min = 0.05` is a second, cruder safety net: it caps the gap at `1/0.05 =
20` rounds regardless of the formula. Note this *replaces* the old staleness
caps — `s_max_appearances` / `s_max_rounds` have **no effect** under backoff,
and the constructor warns if you set them (`:227-242`).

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

## 6. Suggested fixes, strongest first

**1. Add a detector for the one-sided offset — the measurement already says
this should work.** ALIE's perturbation is `−z·σ` with `σ ≥ 0`, so it is
one-sided: it shifts each tensor's *mean*. We measured that
**`alie_dc_energy_fraction_mean` = 0.577–0.601** across every cell of the v2
arm — i.e. **~58% of the perturbation's energy lies along the uniform (DC)
direction**. BVD measures distance, which is dominated by the other 42%. A
statistic as simple as *per-tensor mean of the update, compared across
clients* targets the 58% directly. It is cheap, server-side, needs no ESP, and
is independent of the distance statistic. This is the highest-value next
experiment.

**2. Give the schedule a floor that the detector cannot influence.** Today
`p(verify)` is a function of `clean_streak` alone, so a blind detector means a
blind schedule. Add an unconditional audit probability `q`:

```
p(verify) = max(q, p_min, k^(-s))
```

With `q = 0.1` every client is checked on average every 10 rounds **whatever
its history**, which bounds exposure by construction rather than by trusting
the detector. Note the honest trade-off: this *bounds the damage* but still
does not *identify* the attacker. It is a guarantee, not a detection.

**3. Re-introduce a hard staleness cap under backoff.** `is_stale()` exists
and implements exactly this (cap on appearances since last check, and on
rounds since last check), but **the backoff path never calls it** — the
constructor warns that `s_max_appearances` / `s_max_rounds` do nothing
(`:227-242`). Wiring it in gives a deterministic worst case instead of a
probabilistic one: 20 rounds at `p_min = 0.05` is an *average*, and the tail
is long. On a 40-round horizon that matters.

**4. Do not expect clipping to help here, and say so.** `clip_promoted_updates`
is on (factor 2.0) and bounds a skipped client's deviation. But a stealth
attack is *small* by construction — at z=1 the perturbation is 0.17 of the
update norm, far inside the clip radius. **Clipping is structurally useless
against ALIE.** It earns its place against `sign_flip` and `scaling`, not
this.

**5. Stop relying on one signal to reset the streak.** The reset is driven by
`is_outlier` and `behavior_score`. If fix 1 produces a second, independent
statistic, reset on *either*. Two weak detectors with uncorrelated blind spots
beat one stronger detector with a blind spot the attacker can aim at.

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
