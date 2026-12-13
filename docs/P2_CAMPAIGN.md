# P2: the cost–delay frontier campaign

The thesis's central experiment. One sweep, one code version, producing the
figure the contribution rests on: **verification cost against detection
delay, as the decay exponent `s` varies**, with the fixed-rate baseline
every prior FL scheme uses as the thing to beat.

Read `docs/ANALYSIS.md` first — P0 predicts what this measures.

---

## 1. The design decision that had to be made first

`s` only bites once a client has accumulated a clean streak, and a streak
only grows when the client is **sampled**. So the experiment's resolving
power depends on **appearances per client**, not on rounds.

Measured from the real `backoff_probability` (20,000 trials per cell,
`p_min = 0` so only `s` acts) — expected verifications per client:

| appearances | s=0.25 | s=0.50 | s=0.75 | s=1.00 | spread |
|---|---|---|---|---|---|
| **8** | 5.99 | 4.78 | 3.99 | 3.42 | **2.57** |
| 16 | 10.63 | 7.82 | 6.15 | 5.05 | 5.58 |
| 24 | 14.80 | 10.39 | 7.89 | 6.31 | 8.50 |
| 40 | 22.47 | 14.81 | 10.75 | 8.31 | 14.16 |

**Our existing design gives ~8 appearances per client** (50 clients, 10 per
round, 40 rounds). At 8 appearances the whole range of `s` separates by
**2.57 verifications**, a 1.75× ratio. That is a frontier squeezed into
almost no space, and it is why the earlier arms could not distinguish
schedules.

**Fix: shrink the population, not the budget.** Compute per round is set by
the *cohort* (10 clients train), not the population. So:

**CORRECTED 2026-12-13.** An earlier version of this section chose
20 clients / 10 per round, reasoning that compute depends on the cohort
rather than the population. That is wrong: there is no per-client data
cap, so **fewer clients means more data each** and the cost per round
rises. Measured rate 2.0M sample-epochs per 4.26 min:

| design | samples/client | appearances/client | est. min/run |
|---|---|---|---|
| current: 50 clients, 10/round, 40 rounds | 1000 | ~8 | 4.26 (measured) |
| **chosen: 50 clients, 10/round, 500 rounds** | 1000 | **100** | **~53** |
| 20 clients, 10/round, 500 rounds | 2500 | 250 | ~133 |
| 50 clients, 25/round, 500 rounds | 1000 | 250 | ~133 |

100 appearances per client is well past where `s` separates (the table
above shows the spread already at 14.16 by 40 appearances), and it keeps
the 50-client population, so results stay comparable with everything
already on disk. The 20-client variant costs 2.5x more for resolving
power we do not need.

Minutes/run is **inferred** by scaling the measured 4.26 min at 400
client-trainings; it is not itself measured. Confirm with one run before
launching the rest.

## 2. Fixed conditions, and why

| setting | value | reason |
|---|---|---|
| attack | `alie`, z=1 | the stealth case; the only one where the detector is weak enough for delay to be interesting |
| evasion | **`--no-adaptive-evasion`** | an attacker that stands down is not attacking, so `d` never applies and the sweep would measure evasion instead of the dial |
| `p_min` | **0.0** | inert at any horizon we can run (binds at streak ≥ 20); sweeping it would duplicate cells. Keep the floor as analysis only |
| `byzantine_fraction` | 0.2 | 4 of 20 clients |
| dataset | CIFAR-10N worst, 40% noisy | unchanged, so results connect to everything already measured |
| seeds | 1–10 primary, 1–5 controls | paired comparisons need shared seeds |

`s = 0` is **not** runnable (the constructor rejects it); the fixed-rate
baseline is `--verification-policy uniform` instead.

## 3. The grid

**A. Frontier (primary).** `s ∈ {0.25, 0.5, 0.75, 1.0}` × 10 seeds = **40 runs**
→ the main curve.

**B. Fixed-rate baseline at matched cost.** `--verification-policy uniform`
at `p ∈ {0.10, 0.15, 0.25, 0.40}` × 10 seeds = **40 runs**. Those `p` values
bracket arm A's realised rates, so each A point can be compared against a
baseline of the same cost. Run **with** `--uniform-apply-trust-floor` as
well on the two central cells (**10 runs**), because without the floor the
baseline lets a punished client escape re-verification ~90% of the time and
flatters us — report both.

**C. Detector strength as a controlled variable.** `s ∈ {0.5, 1.0}` ×
`--detector synthetic --detector-recall {0.3, 0.7}` × 5 seeds = **20 runs**.
This is what answers "your result is just a weak detector", and it is the
only arm where `d` is **known**, so it is also the only place P0's delay
formula can be validated against the pipeline.

**D. Audit floor.** `s = 1.0` × `--audit-floor-q {0.1, 0.2}` × 5 seeds =
**10 runs**. Pre-registered success criterion: *attacker skip rate must fall
materially below the honest rate* (currently 47.5% vs 47.4%), and the cost
increase must sit on arm A's frontier.

**E. Robust aggregators.** `--robust-aggregator {krum, trimmed_mean}` at
`s = 1.0` × 5 seeds = **10 runs**. Answers "could you skip verification and
just aggregate robustly?" Krum gets the expected attacker count, not the
true one — under-provisioned in ~32% of rounds; say so.

**Total: 130 runs ≈ 14 hours** at the inferred 6.4 min/run.

## 4. What comes out

1. **The frontier figure**: cost (verifications per client) on one axis,
   detection delay (appearance-rounds, censored, with the censoring rate)
   on the other; arm A as a curve, arm B as the baseline, arms D and E as
   points.
2. **P0 validated end to end** from arm C, where `d` is known.
3. **The skip-parity result** restated with arm D showing whether the floor
   bounds it.
4. **An honest cost comparison** against Krum and trimmed-mean.

## 5. Before launching

- [ ] one 60-round run to replace the inferred 6.4 min with a measured one
- [ ] confirm attacks execute (`attack_execution.executed > 0`) in that run
- [ ] confirm `detection_delay.attackers_at_risk > 0` and the censoring rate
      is below ~0.9, or the delay axis will be almost entirely censored
- [ ] `--skip-completed` throughout, since container restarts have killed
      every long run so far

## 6. Reporting rules fixed in advance

- Delay is quoted in **appearance-rounds and communication rounds** (one
  appearance ≈ 2 communication rounds at 10-of-20), never one as the other.
- Every delay mean carries its **censoring rate**; prefer the
  exposure-weighted hazard where censoring exceeds ~30%.
- Arm C is **not a defence result** — it reads ground truth.
- No cell is compared across code versions.
