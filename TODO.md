# TAVS-ESP task list

Maintained as decisions are made. Each item says what it is, why it exists,
and what evidence it rests on. Numbers here are measured; where something is
a hypothesis it says so.

Status: `[ ]` open, `[~]` in progress, `[x]` done, `[!]` blocked.

---

## Publication-ready (thesis cannot be submitted without these)

- [ ] **Run the attacker arm.** 6 of 811 `pipeline_results.json` have
  `byzantine_fraction > 0`, and all 6 have an empty `cid_to_client_config_id`,
  so no true positive has ever been computable under attack. Ground-truth
  logging landed in `aa38c46`. This is the single highest-value run: every
  claim about ESP+BVD and about Byzantine robustness currently rests on
  nothing measured.
  Command: see `docs/PARAMETERS.md` / the attacker-arm command in the session
  notes (`--byzantine-fraction 0.2 --attack-types null_space`, arms
  `tavs_skip,full_verify`).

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

- [ ] **Settle whether BVD is unsuited to the data or merely mis-calibrated.**
  Blocks the thesis claim about BVD either way. `alpha_sigma=0.9` has a
  documented 66.7% false-positive rate during the warm-up ramp
  (`algo3_bvd_aggregation.py:206-215`), justified on a 100-round horizon —
  but every run on disk is 40 rounds, so the transient covers roughly rounds
  6-20. Re-run ONE existing honest-only config with
  `alpha_sigma in {0.0, 0.5, 0.9}`, nothing else changed, and recompute
  `bvd_max_z` AUROC and outlier rate per round band.
  - [x] `alpha_sigma` is now settable end to end: `TavsEspConfig.alpha_sigma`,
    forwarded to `BlockVarianceDetector`, exposed as `--alpha-sigma`, and
    tagged `asNNN` in the results directory when non-default. It was
    hardcoded in the detector's signature and never forwarded, so it could
    not be swept at all.
  Run this BEFORE the attacker arm: if `alpha_sigma=0.0` restores BVD, the
  attacker arm would otherwise measure a detector we would not ship.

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
