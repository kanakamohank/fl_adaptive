# TAVS-ESP task list

Maintained as decisions are made. Each item says what it is, why it exists,
and what evidence it rests on. Numbers here are measured; where something is
a hypothesis it says so.

Status: `[ ]` open, `[~]` in progress, `[x]` done, `[!]` blocked.

---

## DECISIONS TAKEN (2026-12-12) — read before planning any run

Full reasoning in `docs/RECAP.md` §2.1 and §7a.

### D1. Keep `p_min`. Claim finite-horizon cost and detection delay, not asymptotic detection.

The code implements `p(verify) = max(p_min, k^(-s))`. Once
`k > p_min^(-1/s)` the schedule is **constant**, so `Σ p(verify)` diverges
**for any `s`** — expected lifetime checks are infinite at `s=1` *and* at
`s=5`. The `s ≤ 1` condition and the floor cannot both be load-bearing, and
a reviewer who checks the `max` sees it in one paragraph.

**We keep the floor**, because dropping it makes the real property worse.

**Numbers corrected 2026-12-12.** The first version of this table (176.5 /
754.0 / 2992.5) assumed `k` increases every round and truncated the sum at
T = 200,000. The code freezes the streak between checks — `clean_streaks` is
updated only inside `if was_verified:` (`algo1_tavs_scheduler.py:489-492`) —
so `p` is constant between checks and the delay is Geometric(`p`):

| `k0` | mean delay, no floor | median, no floor | with `p_min`=0.05 (mean / median) |
|---|---|---|---|
| 20 | 20 | 14 | 20 / 14 |
| 100 | 100 | 69 | 20 / 14 |
| 500 | 500 | 347 | **20 / 14** |

The conclusion survives: without the floor the delay grows without bound in
`k0` (linearly); with it, 20 rounds mean / 14 median whatever the history.
**But the floor costs nothing on our horizon, not 7%** — simulated under the
code's own dynamics (200k trials, honest client, 40 appearance-rounds):
**8.31** expected checks at `p_min = 0.05` and **8.31** at `p_min = 0.0`,
identical, because the floor is never reached. Prefer the **median**, which
is horizon-free.

**Consequence:** stop writing the Borel–Cantelli / p-series divergence
argument as the safety claim. The claim is now cost `O(T^(1-s))` until the
floor binds, versus `O(T)` uniform, priced against detection delay.

#### ⚠ `p_min` has NEVER bound in any experiment we have run

Measured over the 10 `tavs_skip` runs of `atk_alie_v2_a10_twagg`, all 500
client-instances: appearances per client over 40 rounds are **min 1, median
8, max 17, mean 8.0**, and **0.0% of clients appear 20 or more times**.
Since `clean_streak ≤ appearances` and `p_min = 0.05` only starts to bind at
`k ≥ 20`, the floor is **inert in every run on disk**.

Two consequences, both affecting the plan:

* **`s` is the only active parameter in our regime** (at `k ≤ 17` the
  `k^(-s)` term is what the `max` returns), so the `s` sweep in P2 is
  meaningful exactly as designed.
* **The `p_min` arm of P2 is not testable at 40 rounds × 10-of-50.** To
  observe the floor at all, a client must reach streak 20, which needs a
  longer horizon, a smaller pool, or higher participation. Either run a
  dedicated long-horizon configuration or state plainly that the floor's
  effect is analytical only. Do not report a `p_min` comparison from runs
  where the parameter cannot fire.

### D2. Position against VeriFL as complementary, never on detection rate.

*Spot-Checking is All You Need* (Yang et al., SSRN 10.2139/ssrn.7602431,
read in full) does **not** pre-empt us:

- It samples `k` **SGD steps inside one client's round** (E=150),
  hypergeometric, `P_detect ≥ 1 − (1−m/E)^k − d/|F_p| − ε` (Eq. 32). Ours is
  a clean streak **across rounds** over *which clients* to check.
- Its ratio α is a **static hyperparameter**. Its Future Work says
  *"transforming the sampling probability from a static hyperparameter into a
  game-theoretic adaptive variable holds promise."* **Cite that sentence.**
- Its Table 1 (α / ADR / prover time: 100%/100%/450s · 20%/>99.9%/90s ·
  10%/99.5%/45s · 5%/94.2%/24s) is a cost–detection frontier and is the
  template for ours with a *decaying* α.

**The division of labour, which must be stated explicitly in the thesis:**
VeriFL verifies *computational integrity*, so it catches free-riding and any
post-hoc update tampering — **ALIE included**, since a perturbed update
breaks the committed hash chain. It **cannot** catch a client honestly
running SGD on bad data: label noise and data poisoning are invisible to it
by construction. That is our setting. Do **not** compete on ADR — 99.5% at
10% sampling beats our 14.2% recall at full verification and we would lose
that comparison.

### D3. Prior art: "trust-adaptive verification" is not the claim.

Six FL papers already do trust-dependent verification rate (zkVFL, Pro-ZkFL,
VFL-TS, ZKP-DTN, Pan & Tang, HiAudit-FL), and the mechanism exists outside FL
back to 1982. Across 863 screened abstracts, **no paper analyses the decay
rate**. The claim is the rate, not the adaptivity.

---

## PATH FORWARD — ordered, with the reasoning

The thesis is about the **scheduler**, not the detector. Every detector result
so far is a characterisation or a negative result (ESP cannot recover fine
signal; BVD gets 14.2% recall on stealth ALIE at full verification). Those are
worth reporting, but they are not a contribution. The scheduler finding **is**,
and it generalises: *a rule that earns trust from observed behaviour inherits
its observer's blind spots* holds for any detector, which is why it survives
BVD being weak.

### Sequencing: group the CODE, then run ONE compute campaign

Not one item at a time. P1, P3, P4 and P5 are all **code** that must land
*before* the big sweep, because P2 is ~11 h and re-running it after each
code change multiplies that. P2 and P6 are **compute**. So:

```
code wave   P1 (done) -> P3 detector knob -> P4 q-floor -> P5 baselines
analysis    P0 (done), P0b (done), and the conditional theorem from
            RECAP/one-pager Result 2 -- no compute, do while code lands
compute     P2 ONE campaign with every factor in it, then P6
```

One combined sweep (s × detector strength × policy × baseline) costs far
less than four sequential ones and keeps every cell on the same code
version, which this project has already been bitten by.

- [x] **P1. Detection-delay instrument. DONE.**
  `TavsEspStrategy._detection_delay` + `detection_delay_summary()`,
  surfaced as `PipelineResults.detection_delay`. Measures BOTH clocks per
  attacker — communication rounds and appearance-rounds — because
  conflating them understates exposure ~5x at 10-of-50. Censoring is
  explicit: a client that attacked and was never flagged has no delay, is
  counted in `censored`/`censoring_rate`, and the means are named
  `*_detected_only` so they cannot be read as population means.
  13/13 tests in `src/tests/test_detection_delay.py`. Verified end to end
  on a 10-round run: 9 attackers at risk, 2 detected, **7 censored
  (77.8%)** — which is exactly why the censoring rate must travel with
  the mean.

- [ ] ~~P1. Build the detection-delay instrument. Nothing measures it today.~~
  `grep` over `src/` and `experiments/` finds no `detection_delay`,
  `rounds_to_detect` or equivalent. D1 commits us to claiming cost against
  detection delay, and we currently cannot measure the second axis. Define it
  as **rounds from a client's first executed attack to its first
  `is_outlier`**, logged per attacker, censored if never detected (report the
  censoring rate — a mean over detected-only is a biased number). Small code
  change, tests, then it is available to every arm already on disk via re-run.
  **Blocking for P2.**

- [ ] **P0. ANALYSIS BEFORE COMPUTE — the missing substance.** A renewal /
  Markov analysis of the real schedule: the streak is a Markov chain on `k`
  with check probability `p(k) = max(p_min, k^(-s))`, advancing on a clean
  check and resetting with the detector's per-check detection probability
  `d`. Derive expected cumulative checks and expected/median detection delay
  as functions of `s`, `p_min`, `d`. One page, no compute. **An MSc by
  research needs something derived, not only swept; P1–P6 as first written
  was six experiments and zero analysis.** It also validates P1's instrument
  before 11 h of runs — had this existed it would have caught the wrong
  delay table above.

- [ ] **P0b. Detectability floor (converts the weakness into a result).**
  ALIE perturbs by `z·σ` with `σ` the honest per-coordinate spread, so the
  attack is *defined* as a controlled statistical distance from the honest
  distribution. A two-point (Le Cam / Neyman–Pearson) bound then caps the
  power of **any** test at `α + TV(honest, attacked)`, giving a
  **detector-independent** detectability ceiling as a function of `z`. Our
  measured recalls (14.2% / 68.4% / 100% at z = 1/5/10) become an empirical
  power curve under it, and skip-rate parity follows as a corollary. No new
  runs. **Two honesty requirements:** the bound assumes a per-coordinate
  honest-deviation model that our own probe shows is violated (the
  attacker's unpoisoned delta scores −1.04 sd; between-client variation ≈3×
  the attack effect) — state assumption and violation side by side; and
  whether TV is estimable at d ≈ 1.1M is open, so the safe version is a
  Gaussian two-point bound with the measured `σ`.

- [ ] **P2. The frontier sweep — this is the thesis's central experiment.**
  **Fix two things before running.** (a) `s = 0.0` is REJECTED by the
  constructor (`algo1_tavs_scheduler.py:208-214`), so the in-sweep
  fixed-rate baseline cannot run as specified — get it from `p_min = 1.0`
  style constant-rate configs or add an explicit uniform policy. (b) The
  `p_min` axis is inert at 40 rounds × 10-of-50 (see above), so either
  lengthen the horizon / raise participation until `k` reaches ~40, or drop
  `p_min` from the sweep and claim `s` alone. Also delete the convergence
  justification in that error message — D1 retired it.
  Sweep `s ∈ {0.25, 0.5, 0.75, 1.0}` and `p_min ∈ {0.0, 0.05, 0.2}` and
  plot **verification cost against detection delay**, the same shape as
  VeriFL's Table 1 but with a decaying rate. `s=0` is the fixed-rate
  comparator every prior FL paper uses, so it is the baseline *inside* our own
  sweep. ~10 seeds x 15 cells = 150 runs at 4.26 min = ~11 h, or far less on a
  GPU-free Mac in parallel.

- [x] **P3. Detector quality is now a controlled variable. DONE.**
  `detector_mode` on TavsEspConfig: `bvd` (default, unchanged), `synthetic`
  (flags an attacking client with probability `--detector-recall`, a
  non-attacking one with `--detector-fpr`), `oracle` (pinned perfect).
  Draws are CSPRNG-derived from master_key/round/cid, so runs reproduce and
  the verdict does not depend on client iteration order. Ground truth is
  "executed an attack THIS round", not "is configured as an attacker", so a
  client that stood down under evasion counts as a negative.
  SAFETY: these read ground truth and are NOT deployable. Runs are tagged
  `det-<mode>-r<NNN>-f<NNN>` so they cannot satisfy `--skip-completed` for a
  bvd cell or be mixed into a table, and every round logs a warning saying
  the result is not a defence result.
  14/14 tests in `src/tests/test_detector_mode.py`. End to end at 20 rounds:
  oracle 10/10 detected, hazard 1.00, delay 1.0 appearance-round;
  synthetic recall 0.3 / fpr 0.05 gives 6/10 detected, 40% censored,
  hazard 0.24.
  This is what lets P2 validate P0's delay formula against the pipeline at
  a KNOWN d, instead of only against simulation.

- [ ] ~~P3. Make detector quality a controlled variable, not a liability.~~
  Run P2 at three detector strengths: an **oracle detector** (ground truth,
  perfect), **BVD as-is**, and a **deliberately degraded** detector. This
  decouples the scheduler result from BVD's weakness and directly answers the
  reviewer question "your conclusions just reflect a bad detector". It also
  quantifies the §5 coupling: how much does the frontier move as detector
  recall moves? Needs a `--detector oracle|bvd|degraded` option in the real
  code (never a hand-made copy).

- [x] **P4. Detector-independent audit floor `q`. IMPLEMENTED (not yet swept).**
  `p(verify) = max(q, p_min, k^(-s))`, `--audit-floor-q`, default 0.0 so
  every existing run is byte-identical. Applies under `backoff_key="trust"`
  too. Runs tagged `qNNN`.
  What it does: bounds expected exposure at `1/q` for ANY history —
  measured in test, 1000 appearance-rounds at streak 999 without it, 10
  with `q=0.1`.
  What it does NOT do, and is tested so the thesis cannot overclaim: it
  does not separate attackers from honest clients. Two clients on the same
  streak get the same probability whatever their true nature, so skip
  parity is **bounded, not removed**.
  11/11 tests in `src/tests/test_audit_floor.py`. End to end at q=0.3 the
  run is tagged `q030` and the value is stored in the saved config.
  STILL OPEN: the sweep that prices q on the P2 frontier, and the
  pre-registered success criterion (attacker skip at z=1 must fall
  materially below the honest rate).

- [ ] ~~P4. Fix the skip-parity vulnerability and show the frontier shift.~~
  Add the detector-independent floor `p(verify) = max(q, p_min, k^(-s))` and
  re-run P2's best cell. Success criterion stated in advance: attacker skip
  rate at z=1 must fall materially below the honest rate (currently 47.5% vs
  47.4%), and the cost increase must be priced on the P2 frontier.

- [x] **P5. Baselines implemented. DONE (not yet swept).**
  Three comparators, all tagged so they cannot share a directory:
  * **Fixed-rate verification**, `--verification-policy uniform
    --uniform-verify-p P`, tagged `unifNNN`. This is the comparator every
    prior FL scheme is (OPFL 1-10%, Nautilus 5%, VFL-TS 20%, Yang et al.'s
    static alpha). It exists as its own policy because `backoff_s=0` is
    rejected by the constructor, so until now the baseline the thesis
    prices against could not be run in its own code. It keeps the
    bootstrap gate and marks verified clients as decoys exactly as backoff
    does, so the two arms differ ONLY in the rate.
  * **Krum** (Blanchard et al. 2017) and **trimmed-mean** (Yin et al.
    2018), `--robust-aggregator krum|trimmed_mean`, tagged `agg-*`. Both
    see every update, verified or not, because that is what those
    algorithms are. Both return None rather than silently degrading to a
    mean when their preconditions fail (Krum needs n >= f+3), so a broken
    baseline cannot masquerade as a weak one.
  **Correction (review):** Krum is given the EXPECTED cohort count
  (`byzantine_fraction x cohort`), **not** the true per-round count. At
  population 50 / fraction 0.2 / cohort 10 over 10,000 draws, f is always
  2 while the realised count ranges 0-7 and **exceeds f in 31.6% of
  rounds**. So it is the standard "defender knows the rate" assumption,
  not an oracle, and Krum is under-provisioned about a third of the time.
  Do not describe it as generous.
  Krum also now warns when run outside its guarantee regime (needs
  `n >= 2f+3`, not just the `n >= f+3` the score needs), and
  `--krum-multi-k` exposes multi-Krum, which was implemented but
  unreachable — every run until now was single-Krum, the weaker variant.
  **The uniform baseline does NOT differ from backoff only in the rate.**
  Backoff applies a `theta_low` trust floor and pure fixed-rate does not.
  Measured: a client whose trust collapsed to 0.0 with a 50-round clean
  streak is verified in 1.000 of rounds under backoff and 0.094 under
  uniform at p=0.10 — it escapes re-verification ~90% of the time under
  the baseline and never under ours, which inflates our detection-delay
  advantage by a mechanism that is not the decay curve.
  `--uniform-apply-trust-floor` turns the floor on for the paired
  comparison that isolates the curve; it is OFF by default because the
  published comparators are pure fixed-rate. **Report both.**
  17/17 tests in `src/tests/test_p5_baselines.py`. End to end at 10
  rounds all three run and tag correctly.
  STILL OPEN: the matched-cost comparison itself, which is P2's job.

- [ ] ~~P5. External baselines, matched on cost.~~ Krum and trimmed-mean are
  the comparators VeriFL itself used, so using them makes us directly
  comparable to a current paper. Add **fixed-rate sampling at matched
  verification budget** as the comparator the novelty survey says every prior
  FL scheme is (OPFL p∈{0.01,0.05,0.10}, Nautilus 5%, VFL-TS 20%). Without
  this the cost axis has nothing to beat.

- [ ] **P6. Generalisation, last.** CIFAR-100 as a second dataset, then scale
  (100 clients / ResNet-18 / 100+ rounds). Do these only once P2–P5 have
  settled what the claim is — scaling an unsettled claim wastes the compute.

**Deliberately NOT doing:** chasing a better detector. The cohort mean-shift
idea was tested and withdrawn (§6 of RECAP); a per-client temporal baseline is
promising but it is a *second* paper, not this one. If detector work happens
at all it should be P3's degraded/oracle knob, which serves the scheduler
claim.

---

## Publication-ready (thesis cannot be submitted without these)

- [x] **Attacker arm run** (`results/atk_a10_twagg`, 10 seeds x
  {tavs_skip, full_verify}, 20% Byzantine, `null_space`, `alpha_sigma=0.9`).
  Ground truth is sound in all 20 runs: 10 attackers, 20 noisy, **overlap 0**.
  Findings:
  - **BVD finally points the right way** -- AUROC vs attackers **0.615**
    (full_verify) / **0.619** (tavs_skip), above 0.5 for the first time. It is
    a Byzantine detector, measured as such. But it is WEAK: the flag at
    `tau_z=5` gives precision 26.2% against a 20.0% base rate, and recall
    19.5%.
  - **`update_norm` beats BVD at BVD's own job**: **0.738 / 0.740**,
    server-side, no projection needed.
  - The noise signals are **inverted on attackers** (`pretrain_loss_var`
    0.290, `cosine_vs_simple_mean` 0.266), confirming the two threats are
    genuinely different signals.
  - [x] **SECURITY DEFECT, measured -- now fixed.** Attackers end with **HIGHER trust than
    honest clients: 0.7859 vs 0.7083, gap +0.0776** (100 attacker-instances,
    400 honest, 10 seeds). Cause: `trust_signal=pretrain_loss_var` overrides
    BVD's score (`tavs_esp_strategy.py:1133-1160`) and attackers have LOWER
    loss variance, so the pipeline rewards them. They are not yet skipped
    more (44.4% vs honest 43.7%) only because BVD's binary `is_outlier` flag
    survives the override and still resets their streaks. This is the
    override-precedence inversion already listed below, now with a number
    attached. FIXED: a BVD-flagged client now keeps the detector's own score
    and no trust_signal branch may raise it (`detector_verdict_is_final`,
    default True; `--allow-signal-to-override-detector` restores the old
    behaviour and tags its own results directory). This CHANGES results for
    every run on disk, since BVD fires on 17.6% of verifications.
  - [ ] **NO ATTACK EVER RAN.** `NullSpaceAttacker` needs a STATIC
    projection matrix to compute a null space, supplied by
    `learn_static_projection()`. That method is called nowhere in the
    pipeline -- only in `src/tests/test_no_silent_fabrication.py`. The
    attacker's own code says an unarmed attacker "degrades to an ordinary
    honest client" and sets `attack_executed: False`. So all 10 attackers in
    every seed trained honestly, which is why the accuracy delta is -0.0021.
    Raising `attack_intensity` cannot help: intensity scales a poison vector
    that is never generated.
    This also invalidates the attacker AUROCs. Attackers were the only
    clients with CLEAN labels (noise goes only to honest clients, 20 of 40),
    so every signal was really ranking clean-vs-noisy. Against CLEAN honest
    clients only: `update_norm` 0.738 -> **0.584**, `bvd_max_z` 0.615 ->
    **0.564/0.542**, `pretrain_loss_var` 0.290 -> **0.474** (chance).
    Nothing detected an attack because none happened.
  - [ ] Next attack arm: use `--attack-types layerwise`, which arms itself at
    construction (`target_layers=["fc1"]` resolves against `cifar_cnn`), or
    add a projection-independent attack (sign-flip / scaling / additive
    Gaussian). Do NOT evaluate TAVS-ESP against `null_space`: ESP's
    ephemeral R_t makes that attack unarmable BY DESIGN, so "defended" and
    "never attempted" are indistinguishable in the results.
  - [x] **`attack_execution` is now logged, always on.** Two holes, both
    fixed: `_prepare_fit_metrics` built a FRESH dict so the attacker's
    `attack_executed` was stored in `training_history` and dropped before
    the reply left the client; and nothing on the server accumulated it.
    `PipelineResults.attack_execution` now carries executed / unarmed /
    evaded counts with reasons, and the strategy logs a warning naming the
    run "behaviourally a NO-ATTACK run" when attackers are configured and
    none executes. Validated on live 6-round runs:
    - `null_space` -> `executed 0`, reasons `{no_projection_matrix: 1,
      evaded_believing_it_was_verified: 2}` — the unarmed finding confirmed
      by a run, not only by reading code.
    - `layerwise` -> `executed 1`, `evaded 2`. It DOES arm and attack.
  - [ ] **Evasion will suppress most attacks.** `adaptive_evasion` defaults
    True, so an attacker stands down whenever the server tells it
    "verified". At the measured 44.8% skip rate an attacker attacks on
    roughly 45% of its client-rounds, and in the smoke runs it evaded 2 of 3.
    Decide deliberately whether the headline attacker arm runs with evasion
    on (realistic adaptive adversary, weaker measured impact) or off (upper
    bound on attack strength). Report which.
  - Skipping still costs nothing under attack: tavs_skip vs full_verify is
    +0.0068 / +0.0065 / +0.0018 / +0.0014 across the four endpoints, none
    significant (|t| <= 1.75, t_crit 2.262, 9 dof).

- [ ] **At least one external baseline.** Every comparison on disk is
  internal: `tavs_skip` (304 runs), `random_skip` (208), `full_verify` (194).
  FedCorr, FedNoRo, FNBench and FedGR appear only as 14 citations in code
  comments — none is implemented. So the defensible claim today is "skipping
  costs nothing versus verifying everything", not "we beat X".
  Cheapest credible pair:
  - [ ] **Krum or trimmed-mean** — the standard Byzantine baseline.
    `src/core/verification.py` already has a geometric median, so this is the
    closer of the two.
  - [ ] **FedCorr** — the standard label-noise baseline.

- [ ] **Second dataset, to show the detector choice generalises.** Everything
  is CIFAR-10N today. Add a second noise type — symmetric or pair-flip on
  CIFAR-100 (`--dataset cifar100` exists; `--label-noise-type` already offers
  the alternatives). Without this, "cosine and loss-variance beat BVD" is a
  statement about one label set.

- [ ] **Scale to the literature's setting.** We run 50 clients / 40 rounds.
  FedCorr and FNBench report 100 clients, ResNet-18, 100+ rounds. ResNet-18
  is wired (`--model-type resnet18`, 11,173,962 params, GroupNorm), so this
  is compute, not code.

- [x] **Settled: BVD is unsuited to this data, not merely mis-calibrated.**
  Ran `results/bvdcal_a10_twagg`, 15 runs, `alpha_sigma in {0.0, 0.5, 0.9}`
  x 5 seeds, nothing else changed. The warm-up transient is REAL and
  reproduced: at 0.9 the outlier rate spikes to 39.9% in rounds 6-10 and
  decays to 6.2% by rounds 31-40. But removing it does not rescue BVD -- it
  makes it worse. Per-client `bvd_max_z` AUROC 0.352 (0.9) -> 0.290 (0.5)
  -> 0.263 (0.0); paired 0.0 vs 0.9 is -0.089, t = -3.21, significant at 4
  dof. **All 15 runs are inverted**, max AUROC 0.435. Late accuracy is
  unaffected (0.3620 / 0.3632 / 0.3631), so `alpha_sigma` is not
  load-bearing for the model.
  CAVEAT: this container runs torch 2.6.0 / flwr 1.45.0, and the 0.9
  control does not exactly reproduce `sweep_a10_twagg` on the same seeds
  (skip 46.8% vs 44.1%, AUROC 0.352 vs 0.334). Code is a no-op for this
  config, so the gap is environmental. The WITHIN-sweep comparison is sound
  -- all three legs ran in the same container -- but these numbers are not
  interchangeable with numbers from another machine.
  - [ ] Runs should record library versions, so this gap is detectable
    rather than inferred.

- [ ] **Decide the two-path architecture, then write it up.** Noise detection
  on the full update the server already holds; ESP+BVD only on the
  gradient-attack path. Both emit a `[0,1]` score into the existing
  `trust_signal` interface. Reviewer's amendments, accepted:
  - [ ] Label the noise path explicitly non-adversarial.
  - [ ] Invert the override precedence. Today `trust_signal` replaces
    `behavior_scores` for every verified client
    (`tavs_esp_strategy.py:1133-1160`), so a forgeable client-reported
    statistic can overrule the Byzantine detector — and under backoff trust
    drives `clean_streak`, which sets the client's own verification
    probability. The Byzantine verdict must override, not be overridden.

---

## Next run plan: the attacker evaluation

Agreed after the Step-3 design review. Measured cost on this container
(4 CPUs, no GPU): **4.26 min per run** (mean over the 15 calibration runs,
min 4.13, max 4.33) and **1.01 MiB** of results per run.

### Arm A -- headline, NAIVE adversary (`--no-adaptive-evasion`)

Reported as "20% Byzantine, non-adaptive adversary". Two attacks, two arms,
10 seeds = 40 runs, ~2.8 h, ~40 MiB.

- [ ] `--attack-types sign_flip --attack-intensities 1.0` ->
  `results/atk_signflip_a10_twagg`
  Headline because clipping cannot cap it: `clip_promoted_to_consensus`
  pins the deviation from the verified centre and PRESERVES DIRECTION, and
  a reversed update has the honest norm so it is never clipped at all
  (`num_clipped=0`, measured).
- [ ] `--attack-types alie --attack-intensities 1.0` ->
  `results/atk_alie_a10_twagg`
  BVD's statistic is `dist / sigma_sq`, so an in-variance perturbation is
  what it is weakest against by construction. NOTE this is the
  non-colluding variant -- read it as a lower bound.

Both arms: `--arms tavs_skip,full_verify --seeds 1..10 --num-clients 50
--clients-per-round 10 --rounds 40 --local-epochs 5 --alpha-sigma 0.9
--byzantine-fraction 0.2 --log-oracle-signals --skip-completed`, with the
same data/trust settings as `sweep_a10_twagg`.

### Arm B -- ADAPTIVE adversary (evasion on, the default)

Same two attacks, run separately, another 40 runs (~2.8 h).

- [ ] `sign_flip`, evasion on -> `results/atk_signflip_adaptive_a10_twagg`
- [ ] `alie`, evasion on -> `results/atk_alie_adaptive_a10_twagg`

**Report its own effective fraction, never the nominal 20%.** Hypergeometric
on 50 clients / 10 attackers / cohort 10 gives **E[attackers per round] =
2.0**; at the measured 44.8% skip rate only the skipped ones attack, so
**~0.90 attacking attackers per round = 9.0% effective**, and roughly 39%
of rounds have no attacking attacker at all.

**NEVER mix Arm A and Arm B in one table.** They are different threat
models with different effective fractions.

### Before reading any of it

- [ ] Check `attack_execution.executed > 0` in a result file. That field
  exists because the last attacker arm ran no attack at all.
- [ ] None of these are comparable to `results/atk_a10_twagg` (no attack
  executed) or to any pre-`d78407d` run (override precedence changed).
- [ ] Container restarts kill a run in flight -- three happened during the
  session that produced this plan. `--skip-completed` resumes and loses at
  most the current run (~4 min), so chunk the job and relaunch.

### Ablation, not a robustness result

- [ ] `scaling` with a fixed high lambda, run with and WITHOUT
  `clip_promoted_updates`, to show clipping is load-bearing. A lambda sweep
  is near-worthless: post-clip updates saturate (4.4% apart at lambda 5 vs
  20, 0.3% at 100 vs 1000).

### Deferred

- [ ] Faithful colluding ALIE / IPM need a server-side hook handing
  attackers the cohort per-coordinate mean and sd. Ray isolates the client
  processes, so attackers cannot share state on their own.
- [ ] `gaussian` as one row, lowest priority. Weakest baseline; its value
  is separating "detects structure" from "detects magnitude".
- [ ] No attack-success metric exists: `attack_success_rates` is hardcoded
  empty (`end_to_end_pipeline.py:881`) and there is no trigger or target
  label anywhere in `src/`. So `layerwise` is NOT a backdoor -- it is
  additive noise on `fc1` -- and no targeted claim is measurable. Clean
  accuracy degradation is the right metric for all of Arm A and B.

## Correctness / known defects

- [ ] **`policy_replay.py` does not pass `is_outlier`.** It omits BVD's
  outlier flag, which resets the clean streak
  (`tavs_esp_strategy.py:1208`). Without it the harness reports 53.0% skip;
  with it, it reproduces the logged 44.8% exactly. Every replay-derived
  figure (steady state 52.3%, selectivity +12.4 -> +3.9 pts, budget-off
  85.2%) overstates skipping. Run-measured headline numbers (44.8% vs 32.1%,
  accuracy +0.0045) come from the runs themselves and are unaffected.
  Fix: derive `is_outlier` from logged `bvd_max_z` vs `detection_threshold`,
  pin the 44.8% reproduction in the self-test, re-run the comparison table.

- [ ] **`sigma_sq` is stateful across rounds and schedule-dependent.** It is
  seeded from the first cohort BVD sees and updated by EMA
  (`algo3_bvd_aggregation.py:100-104`, `:216`), so a policy that verifies
  different clients produces a different `sigma_sq` trajectory and therefore
  different outlier flags. Every tiered-vs-backoff comparison is confounded
  by this, and it is documented nowhere. Decide whether to document it as a
  limitation or reset `sigma_sq` per policy.

- [ ] **Re-tune `backoff_p_min` / `backoff_s` if BVD's influence is removed.**
  `is_outlier` currently supplies the only force re-checking anyone mid-run.
  Removing it moves skip 44.8% -> 53.0% with `backoff_p_min = 0.05` as the
  sole remaining floor. Change both in one pass or verification silently
  drops 8 points.

- [ ] **`target_k` is inert below the floor.** `_allocate_k_m` floors every
  block at `k_min_per_block=16`, then `target_k = max(target_k, M*16)`.
  `pilot_skip_comparison.py` hardcodes `target_k=150`, which is below the
  floor for both models (160 for `cifar_cnn`'s 10 blocks, 992 for
  `resnet18`'s 62), so it has never had an effect. Now documented in place.
  Decide: expose it as a CLI flag, or remove the literal and set
  `k_min_per_block` instead, which is the knob that actually binds.

---

## Done

- [x] **Byzantine ground-truth logging** (`aa38c46`). Three
  `PipelineResults` fields populated from `cfg.client_type`. Also fixed: the
  noisy-client draw sampled the whole pool, putting a mean of 4.0 of 10
  attackers into the noisy set as well (at least one overlap in 99.7% of
  seeds). Now drawn from the honest pool only; honest-only runs bit-identical.
- [x] **Directional `auroc()` helper** (`b17e712`). `mann_whitney_u` returns
  `U_min`, which is direction-free and cannot tell a working detector from an
  inverted one.
- [x] **Removed the stale attacker results.** `results/verification_strategy_comparison/`
  and `results/clip_factor_sweep/` (46 tracked files) held the only 6 runs with
  `byzantine_fraction > 0`, all of them without a `cid_to_client_config_id`, so
  nothing in them was analysable under attack. No code, doc or test read those
  paths; the generating scripts (`experiments/verification_strategy_comparison.py`,
  `experiments/clip_factor_sweep.py`) are untouched, and `results/clip_factor_sweep_v2/`
  is unaffected. Recoverable from git history. 793 pipeline_results.json remain, 0 with
  `byzantine_fraction > 0`. (The 047d025 commit message says 765; the real
  count is 793 -- I wrote the figure before re-querying.)
- [x] **ESP tutorial** at `docs/ESP_TUTORIAL.md` — random projection from
  first principles, the memory/MAC table derived line by line, why
  `target_k` is inert, what Count-Sketch changes, the fidelity limit, and
  reading list.
- [x] **Count-Sketch projection path**, behind `--projection-type`. Matrix-free:
  0 MiB instead of 70 MiB (`cifar_cnn`) / 682 MiB (`resnet18`) at `k_m=16`.
  A cost change, NOT a fidelity one — distortion is set by `k_m`, not by the
  projection family (measured equal at matched `k_m`).

---

## Measured reference (so nothing gets re-derived from memory)

Per-client detrended AUROC, noisy vs clean, `sweep_a10_twagg` Dirichlet
alpha=1, 10 seeds (IID, 5 seeds, in brackets):

| signal | AUROC | server-computable? |
|---|---|---|
| `loss_epoch_last` | 0.986 | no, client report |
| `pretrain_loss_var` | 0.916 [1.000] | no, client report |
| `cosine_vs_simple_mean` | 0.819 [0.996] | yes |
| `update_norm` (flipped) | 0.833 [1.000] | yes |
| `bvd_max_z` | 0.327 [0.484, direction inconsistent] | yes |

Backoff decision branches, 4000 client-rounds: bootstrap 12.5%, `theta_low`
2.4%, roll-verified 40.3%, roll-skipped 44.8%.

ESP at `k_m=16` injects cosine error sd 0.0774 (`cifar_cnn`). The cosine
signal's own per-round gap is +0.00017 against a within-round sd of 0.00019,
so a post-ESP cosine detector is impossible at any affordable `k`.

## 8. `master_key` must become a real per-run secret (opened 2026-12-30)

The verification roll is `sha256(master_key + partition_id + round)`. Until
2026-12-30 the second input was the Flower cid, which the client is never
sent, so the roll was unpredictable to it regardless of `master_key`. The
cid was also regenerated every run, which made the whole schedule
non-reproducible — the defect that forced the change.

Now the client is handed its partition-id directly
(`end_to_end_pipeline.py:705`), so the roll is computable by anyone who
knows `master_key`. It is the fixed literal `b'default_key'`
(`tavs_esp_strategy.py:77`), never overridden in `experiments/` or the
configs (checked: `grep -rn master_key experiments/ run_experiments.py`
finds only a docstring).

**Measured impact: none.** All attack code in this repo is ours and none of
it reads `master_key`. No result changes.

**What it blocks:** the write-up cannot claim the decoy roll is
unpredictable to the client under TSA Assumption 1. Either make
`master_key` a per-run secret not derivable from the client's own state, or
state the assumption as "the server holds a secret the client does not",
and say that the shipped default does not meet it.


## 9. FedAvgStrategy aggregates in Ray's arrival order (opened 2026-12-31)

`src/server/fedavg_strategy.py:154` folds `results` in whatever order Ray
delivers them. Same defect as site 6 in
docs/REPRODUCIBILITY_REGISTER.md, which was measured to grow a 1.2e-08
round-1 difference into 21 of 500 rounds with a different verified set.

Unlike the TAVS strategy it has NO partition map (grep for
`_cid_to_partition` in that file: 0 hits), so `_stable_id` has nothing to
resolve against. Fixing it means plumbing the partition map in first, or
having the client echo its partition-id in `fit_res.metrics`.

**Scope, measured (two claims corrected 2026-12-31).** It is INSTANTIATED
only in `experiments/baseline_fedavg.py:129` and
`experiments/empirical_timing_validation.py:241`. It is also IMPORTED by
`src/evaluation/comprehensive_evaluator.py:17` but never constructed there
(`grep -c 'FedAvgStrategy(' ` -> 0), so "reachable only from" was wrong as
written; "instantiated only in" is the accurate claim.

`ls results/*fedavg* results/*baseline*` does NOT find nothing -- it
returns `results/centralized_baseline`. That directory is written by
`experiments/centralized_baseline.py`, which does not use
`FedAvgStrategy`, so the conclusion stands: no stored result is affected
today. But the step I cited as evidence does not support it, and a cited
step that fails is the same defect as a wrong number.

**What it blocks:** any FedAvg baseline number. Fix it before running that
baseline, not after.
