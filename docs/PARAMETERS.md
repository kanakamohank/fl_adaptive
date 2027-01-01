# TAVS-ESP control parameters — what each one does and why it exists

**Status: current as of 2026-11-30.** Every value and every measured figure
here was read from the code or from `results/stale_a10_sa40_sr40` (10 seeds,
40 rounds, 10 clients per round = 4000 client-rounds, full population, no
sampling). Where a number is quoted, the source is named.

This file supersedes the parameter descriptions in
`docs/knowledge_articles/system_architecture.md`, which is from 2026-10-08
and is wrong in three places (it says trust decays on promotion, it says the
CSPRNG is ChaCha20, and it says Tier 2 alternates verify/promote). None of
those are true of the current code.

---

## How a single round works

```
  sample a cohort
        |
        v
  [1] has this client ever been verified?   no  -> VERIFY
        |
        v
  [2] is its trust below theta_low?         yes -> VERIFY
        |
        v
  [3] is it stale (caps)?                   yes -> VERIFY
        |
        v
  [4] high trust AND long clean streak?     yes -> Tier 3, may skip
        |                                           (p_decoy: secretly verify anyway)
        v
  [5] everything else                        -> Tier 2, may skip
        |
        v
  [6] WEIGHT BUDGET: while unverified clients hold more than
      gamma_budget of the aggregate weight, demote the lowest-trust
      one back to VERIFY. <-- this is what actually decides the skip rate
        |
        v
  verified clients:  ESP projection -> BVD detection -> trust update
  skipped clients:   magnitude clipping (inert), cosine gate (off)
```

**Where each stage sends clients**, per 10-client cohort, measured over the
full 4000 client-rounds (`experiments/analysis/oracle/staleness.py`, 40/40
arm):

| stage | client-rounds | share |
|---|---|---|
| [1] never verified -> verify | 50.0 | 12.5% |
| [2] Tier 1, trust below theta_low | 10.7 | 2.7% |
| [3] stale -> verify | 0.0 (caps lifted in this arm) | — |
| [4] Tier 3, promoted | 74.8 | 18.7% |
| [4] Tier 3, drawn as decoy | 13.3 | 3.3% |
| [5] Tier 2, tentatively promoted | 251.2 | 62.8% |
| **[6] demoted by the weight budget** | **200.4** | **50.1%** |
| = actually skipped | 125.6 | 31.4% |

Parts reconcile: 50.0 + 10.7 + 13.3 + 200.4 + 125.6 = 400.0.

**The single most important fact in this file:** stage [6] rejects 200.4
client-rounds; stage [2] rejects 10.7. The weight budget, not trust, is what
holds the skip rate at 31.4%.

---

## The 14 parameters

### A. Verification schedule — who gets checked

| parameter | default | what it does |
|---|---|---|
| `bootstrap_verify_new_clients` | `True` | A client that has never been verified is always verified. Exists so a brand-new identity cannot be promoted on no evidence — the anti-Sybil bootstrap. Accounts for 50 of 400 client-rounds (every client's first appearance). |
| `theta_low` | `0.3` | Trust below this means always verify (Tier 1). Exists as the floor for clients behaving badly. **Measured impact: 10.7 of 400 client-rounds.** |
| `theta_high` | `0.7` | Trust at or above this (plus a clean streak) means Tier 3. Exists as an *absolute* standard so a client cannot erase a bad history with a few good checks. Measured effect: delays a reformed client by about 2 extra checks. |
| `k_trust` | `3` | Consecutive clean verifications needed to enter Tier 3. Exists so one lucky check is not enough. |
| `streak_score_cutoff` | `0.8` | A behaviour score at or below this resets the streak to 0. Exists because the detector's own verdict is not enough on its own — a client just past the anomaly threshold still scores 0.9. **Fires on 19.9% of all verifications.** Was a hardcoded literal until 2026-11-19. |
| `s_max_appearances` | `4` | Force re-verification after this many sampled-but-skipped rounds. Exists to stop a client coasting on old trust. **Measured impact: none.** Lifting both caps to 40/40 changed the skip rate by +0.0 points (95% CI ±0.4), n=10 seeds. |
| `s_max_rounds` | `10` | Same, but wall-clock rounds rather than appearances. Two caps because a rarely-sampled client trips this one long before it accumulates appearances. **Measured impact: none** (same experiment). |
| `p_decoy` | `0.15` | Probability a Tier-3 client is verified anyway while being *told* it was skipped. Exists for deterrence: a client cannot know it is unobserved. **Covers Tier 3 only — 18.7% of client-rounds. The other 62.8% (Tier 2) get no decoy at all.** |

### B. Trust memory — how a score becomes a reputation

| parameter | default | what it does |
|---|---|---|
| `alpha_trust` | `0.7` | EMA momentum: `trust = 0.7*trust + 0.3*score`. Exists so one bad round does not destroy a good client, and one good round does not redeem a bad one. At this value a perfect client needs 3 clean checks to pass `theta_high`. |
| `initial_trust` | `0.25` | Trust for a client never seen before. Deliberately **below** `theta_low = 0.3`, so every fresh client lands in Tier 1. This is load-bearing, not an arbitrary value. |
| `tau_ramp` | `5.0` | Caps effective trust at `1 - exp(-(r - join)/5)`. Exists so a new identity cannot buy influence quickly however well it behaves — anti-Sybil. Binds for about the first 6 rounds after joining. |
| `decay_trust_on_promotion` | `False` | When `True`, being skipped decayed trust. **Off, and should stay off:** with it on the EMA converged to the verification rate instead of the behaviour score, pinning trust near 0.3 and making `theta_high = 0.7` unreachable at any round count. Kept only for before/after comparison. |

### C. Trust signal — what one check actually measures

| parameter | default | what it does |
|---|---|---|
| `trust_signal` | `pretrain_loss_var` | Which measurement becomes the behaviour score. The current choice is the variance of per-sample losses from one no-grad forward pass on the incoming global weights, before any local training. A client with wrong labels has some samples with high loss and some with low, so its variance is high. **This overrides BVD's score for the trust update; BVD still runs for the inlier/outlier verdict.** |
| `pretrain_loss_var_rescale_lo` / `_hi` | `0.6` / `1.5` | Maps raw variance to a score in [0,1], inverted: at or below `lo` scores 1.0, at or above `hi` scores 0.0. Exists because the raw variance has no natural scale. **Near-optimal as set** — see the note on `t*` below. |

**`rescale` and `streak_score_cutoff` are one knob, not two.** With a linear
rescale, `score > cutoff` is exactly `raw < t*` where

```
t* = rescale_lo + (1 - streak_score_cutoff) * (hi - lo)   = 0.780 today
```

Measured over all 2716 verifications, `raw < 0.780` keeps 91.2% of clean
client-rounds against 62.8% of noisy ones: **+28.4 points of separation**,
against a best-achievable +31.9 at `t* = 0.60`. The shipped pair was *not*
chosen by searching against labels, and sits within 3.5 points of the
label-optimal value. Sweep `t*`, not either side alone.

### D. Aggregate weight and the budget

| parameter | default | what it does |
|---|---|---|
| `c_lambda` | `8.0` | Steepness of trust to voting weight: `p_i = sigmoid(8*(trust - 0.5))`, range 0.018 to 0.982. Exists to make the weighting near-binary around trust 0.5. |
| **`gamma_budget`** | **`0.35`** | Max share of aggregate weight that unverified clients may hold: `gamma = sum(p_i) / (\|V\| + sum(p_i))`. Exists to bound how much influence unchecked clients have. **This is the binding limiter on the skip rate.** Pre-demotion demand is 0.815 against the 0.35 cap, and it demotes 200.4 of 400 client-rounds. |

**`gamma_budget` imposes a hard ceiling on skipping**, independent of cohort
size:

```
max skip share = gamma / ((1 - gamma) * p_i + gamma)
```

At the measured mean `p_i = 0.774` that is **41.0%**. The system achieves
31.4%, about 78% of what the budget permits. Note the direction, which is
counterintuitive: a *higher* average trust gives a *lower* ceiling, because
each promoted client consumes more of the budget.

### E. Detection and projection

| parameter | default | what it does |
|---|---|---|
| `detection_threshold` | `5.0` | BVD's z-score bar. A verified client whose most-deviant block exceeds this is flagged an outlier, excluded from aggregation, and has its streak reset. Fires on **13.6% of verified client-rounds** (370 of 2716). |
| `target_k` | `150` | Projection dimension budget shared across blocks. Exists to make detection cheap: each block is projected to `k_m` dimensions before distances are computed. At 150 the matrices total 0.07 GB for the CNN and 0.72 GB for ResNet-18. *(The dataclass default is 2048; the runs set 150 explicitly.)* |

---

## Measured: do the defences actually work on this data?

The dataset is **CIFAR-10N "worst"** — real human annotation errors, about
40% of clients noisy. That is *label noise*, not Byzantine behaviour. The
difference matters, because the defences were built for the latter.

AUROC of each signal at separating a noisy client from a clean one. 0.5 is a
coin flip, 1.0 is perfect. Full population, all 10 seeds:

| signal | AUROC | n | reading |
|---|---|---|---|
| `pretrain_loss_var`, single check | **0.682** | 2716 | modest but real |
| `pretrain_loss_var`, median per client | **0.801** | 500 | the EMA is what makes it work |
| BVD max-z | **0.373** | 2716 | **below 0.5 — inverted** |
| deviation at the most-anomalous block | **0.498** | 2716 | no information we can measure |

And how often each defence on a *skipped* client actually fires, over all
1284 promoted client-rounds:

| defence | fired | |
|---|---|---|
| `clip_promoted_updates` (magnitude) | **1 of 1284** (0.08%) | effectively inert |
| `cosine_filter_promoted` (direction) | **0** | the gate is switched off |

**What this shows (measured):** a noisy client's update is not unusual in
magnitude (0.498) and not unusual in block deviation (0.373, inverted). It is
only distinguishable by the loss pattern on its own data.

**What this suggests (inference, not proven here):** BVD, magnitude clipping
and the cosine gate are all consensus-deviation defences. A client doing
honest gradient descent on wrong labels produces a perfectly normal-looking
update, so there is nothing for them to catch. They were not misconfigured;
they are aimed at a different threat.

This has **not** been tested under an attacker in the regime that matters.
Over all 801 `pipeline_results.json` under `results/`: 674 runs have label
noise only, **6 have a Byzantine attacker only** (`clip_factor_sweep` and
`verification_strategy_comparison`, at byzantine_fraction 0.15 and 0.25,
20 rounds, layerwise + distributed attacks, and **no label noise**), 121
have neither, and **0 combine label noise with an attacker**. Parts sum to
801. So the idle-defence reading is untested against an adversary who is
actively trying to look normal.

*(An earlier version of this file said "byzantine_fraction is 0.0 in every
run on disk". That was wrong — 6 runs have an attacker. The claim that
matters, and that is true, is that no run combines noise with an attacker.)*

---

## Parameters NOT in the 14, and why

| parameter | status |
|---|---|
| `trust_weight_strength`, `trust_weight_floor`, `promoted_weight_floor` | Sweep instruments for the trust-weighting negative result, not system settings. See `findings/negative_result_trust_weighting.md`. |
| `promoted_clip_factor` (2.0) | Its mechanism fires 1 time in 1284. Calibrated to be inert without an attacker, by design. |
| `promoted_cosine_min` (0.0) | Its gate is off. |
| `model_type`, `projection_type` | Architecture choices, not control knobs. |

---

## Open questions

1. **Does `gamma_budget` need to exist?** Sweep 0.35 / 0.55 / 0.75 / 1.0
   **with a Byzantine arm** — 1.0 is the same as removing it. Without an
   attacker the sweep only shows that checking less saves more, which is
   trivially true.

   **But note what the budget is already measurably doing, beyond bounding
   influence: it is what makes verification SELECTIVE.** Replaying both
   phases over the full 4000 client-rounds and labelling each by ground
   truth:

   | | skipped | verified | gap |
   |---|---|---|---|
   | with the budget (0.35) | 1256 rounds, **30.3% noisy** | 2744 rounds, **44.0% noisy** | **+13.7 pts** |
   | without it (gamma = 1.0) | 3260 rounds, 39.6% noisy | 740 rounds, 40.1% noisy | **+0.5 pts** |

   Base rate is 39.7%. With the budget, the clients that get checked are
   enriched for noisy ones and the clients that skip are enriched for clean
   ones. Without it, both sides sit at the base rate: **checking becomes
   uncorrelated with who is actually noisy.**

   The reason is structural. Phase 1 uses trust only at `theta_low`, which
   routes 107 of 4000 client-rounds. Everything else is tentatively
   promoted. It is Phase 2 — demoting in ascending trust order until the
   budget is met — that actually converts the trust score into a
   verification decision. Remove it and the trust score stops driving
   routing almost entirely.

   This does not settle whether the budget should stay: a cheaper mechanism
   could do the same selection. It does mean "remove gamma_budget" is not a
   free simplification, and the sweep has to measure selectivity, not just
   accuracy and skip rate.
2. **Does BVD earn its place?** AUROC 0.373 on this data, yet it still gates
   aggregation and resets streaks. Test removing it (`enable_outlier_detection
   = False`) against keeping it, with and without an attacker.
3. **Tier 2 has no decoy coverage.** 62.8% of client-rounds are skipped with
   no possibility of a surprise check. If the deterrence argument matters,
   the roll has to cover both tiers.

---

## Reproducing every number here

```bash
python3 experiments/analysis/oracle/staleness.py     # stage table, gamma, ceiling
python3 experiments/analysis/oracle/plot_cost.py     # cost figures
```

The AUROC and firing-rate figures are computed directly from
`results/stale_a10_sa40_sr40/**/pipeline_results.json`, reading
`final_trust_state.oracle_signal_history` (the signal),
`scheduling_history[].det_per_client` (BVD), and `noisy_client_config_ids`
with `cid_to_client_config_id` (ground truth). Coverage was checked:
`det_per_client` holds exactly 2716 entries against 2716 verified
client-rounds, with 0 disagreements across all 400 round records.
