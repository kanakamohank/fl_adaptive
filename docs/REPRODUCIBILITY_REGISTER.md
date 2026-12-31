# Reproducibility register

Every source of randomness in `src/`, what it is keyed on, and whether that
key is the same in two runs of the same config.

**This file is enforced.** `src/tests/test_reproducibility_register.py`
greps `src/` for every seeding call and fails if a site is not listed here.
A new `torch.manual_seed`, `random.Random(...)`, `np.random.seed`,
`hashlib.sha256(...)` used as a seed, or bare `torch.randn` in a training
or decision path **cannot be added without appearing in this table**. That
is the point: the same defect has now been found three times, and reading
the code did not catch any of them — a run-pair comparison did.

## Why this file exists

| # | Site | Found | Keyed on | Consequence |
|---|---|---|---|---|
| 1 | cohort sampling | before this session | cid → **fixed** to partition-id | different clients sampled per run |
| 2 | verification roll (`_csprng_roll`) | 2026-12-30 | cid → **fixed** to partition-id | 25,000/25,000 client-rounds differed; verified set agreed on 71/500 rounds |
| 3 | synthetic detector verdicts | 2026-12-30 | cid → **fixed** to partition-id | 159 of 1,095 result files affected |
| 4 | `RandomSkipStrategy` draw order | 2026-12-30 | `sorted(cid)` → **fixed** to `_stable_id` | the baseline arm skipped different clients each re-run |
| 5 | Phase-2 tie-break | 2026-12-30 | `str(cid)` → **fixed** to `_stable` | `tiered` policy only; no campaign arm reaches it |
| 6 | aggregation summation order | 2026-12-31 | set-of-cids order → **fixed** to `_stable_order` at the dict construction (`tavs_esp_strategy.py` ~1757) | float addition is not associative; 1.2e-08 in round-1 loss grew into 21/500 rounds with a different verified set. **Ordering `aggregate_fit`'s `results` list was NOT enough** -- the set is downstream of it and the aggregate came out byte-identical; measured 2.98e-08 across 107,359/150,000 coordinates between two cid namespaces |
| 7 | `promoted_weights` built from the raw set `P_ids` | 2026-12-31 | set-of-cids order | **OPEN.** `tavs_esp_strategy.py:1855,1876` iterate `P_ids` (a cid-set intersection); `algo3_bvd_aggregation.py:671` then does `sum_p_i = sum(promoted_weights.values())`, and `Z_r = sum_v_i + sum_p_i` divides EVERY coordinate of the aggregate. `verified_weights` is safe (built from `verified_updates.keys()`, already ordered). Exposure measured: 492/500 rounds have >=3 promoted clients and the logged promoted order differs between probes G and H in 492/500 rounds. It did not bite in G/H -- exhaustive enumeration of all 40,320 permutations of round 21's weights gave 1 distinct sum -- but that reconstruction had to assume `num_examples`, which is not logged, so it is a what-if, not a measurement. |
| 8 | `FedAvgStrategy.aggregate_fit` | 2026-12-31 | Ray arrival order | **OPEN.** `src/server/fedavg_strategy.py:154` folds `results` unordered. It has NO partition map (0 references), so the fix needs that plumbing first. Scope: `experiments/baseline_fedavg.py` and `empirical_timing_validation.py` only — no campaign arm, and **no results on disk** from either. Must be fixed before any FedAvg baseline number is reported. |

Sites 4 and 5 were found by *enumerating the class* after site 2 was fixed,
not by reading the diff. Site 4 was in this register's own first draft as
safe. That is the case for rule 4 in `docs/SESSION_RULES.md`: the sweep
finds what review does not.

### Known gap, not a defect: the roll is now predictable to the client

Keying on the partition-id moved the roll's second input from something
the client cannot see (the cid is never sent to it) to something it is
handed directly. Unpredictability now rests entirely on `master_key`,
which is the fixed literal `b'default_key'` and is never overridden. No
measured result is affected — the attack code is ours — but the TSA
Assumption 1 claim needs `master_key` to be a real per-run secret before
it can be made in the write-up. Recorded in TODO.md.

All three are the same bug: **a decision seeded from Flower's cid**, which
Flower draws from `os.urandom` for every `run_simulation()` call
(`in_memory_linkstate.py:185` → `supercore/corestate/utils.py:47`). Not
from the run seed. Not from `PYTHONHASHSEED`.

**The rule that follows:** anything seeded from a client identity goes
through `TavsEspStrategy._stable_id()`, never through the raw cid.

## The register

Legend for **Run-invariant**: `yes` = two runs of the same config give the
same stream. `by-order` = the stream is shared but consumed in a
deterministic order, so each consumer still gets the same value.
`N/A` = not in a measurement path (synthetic benchmark or offline tool).

### Decision paths — these change what the experiment measures

Line numbers are checked by the register test (within ±12 lines), so an
edit that moves a call without updating this table fails the suite. They
churn: this table was corrected twice on 2026-12-31 alone, because adding
`_stable_order` shifted every site below it. Refresh them with
`grep -n "random\.Random(\|hashlib\.sha256(" src/tavs_v2/tavs_esp_strategy.py`
rather than guessing the offset.

| Site | Keyed on | Run-invariant |
|---|---|---|
| `tavs_esp_strategy.py:1023` `random.Random(f"{sampling_seed}_{round}")` | run seed + round; draws over `sorted(partition_ids)` | yes |
| `tavs_esp_strategy.py:1074` same, legacy fallback | run seed + round; draws over `sorted(cids)` | **no** — mock managers only; `_sample_cohort` raises rather than reaching it under deterministic sampling |
| `algo1_tavs_scheduler.py:383` `_csprng_roll` | `master_key` + `_stable_id` + round | yes (raises if the identity is unresolvable under strict mode) |
| `tavs_esp_strategy.py:2304` synthetic detector | `master_key` + round + `_stable_id` | yes |
| `tavs_esp_strategy.py:2530` `_skip_rng = random.Random(skip_seed)` | `skip_seed`; consumed in `_stable_id` order | by-order — **corrected**: the first draft of this row said "by-order" on the belief that `client_ids` was in partition order. It was `sorted(cids)`, i.e. per-run-random. Fixed to sort by `_stable_id`; see the comment at the call site |
| `algo1_tavs_scheduler.py:546` Phase-2 tie-break `sorted(P, key=(trust, id))` | trust, then `_stable` | yes — was `str(cid)`. Reachable only under `verification_policy="tiered"`; `backoff` and `uniform` return before Phase 2, so no campaign arm was affected |
| `end_to_end_pipeline.py:398-400` driver seeding | run seed | yes — but driver-only; it does NOT reach Ray worker processes, which is why `tavs_flower_client.py` seeds again |
| `end_to_end_pipeline.py:473,493` byzantine/noisy pool picks | run seed | yes |
| `end_to_end_pipeline.py:593` data split rng | `seed * 10 + 7` | yes |
| `end_to_end_pipeline.py:718-719` DataLoader generator | `seed * 100003 + partition_id`, `num_workers=0` | yes — but rebuilt per round, so batch order repeats each round (pre-existing, not a cross-run issue) |
| `config_manager.py:69-77` global seeding helper | its `seed` argument | yes |
| `data_utils.py:147` IID splits | `seed` argument | yes |
| `data_utils.py:173` Dirichlet splits | `seed` argument | yes |
| `data_utils.py:442` label-noise index choice | `seed` argument | yes |
| `algo2_esp_projection.py:103` `_get_secondary_seed` | `master_key` + round + block name | yes — no client identity involved |
| `algo2_esp_projection.py:118,191,193` ESP generators | the seed above | yes |
| `tavs_flower_client.py:285-287` local training seed | run seed + partition-id + round, bit-packed | yes |
| `projection_independent.py:133` attacker generator | `hash(client_id) ^ run_seed` | **no** — `hash(str(cid))` still varies per run. Only `gaussian` draws from it (`:253`); `alie` and `sign_flip` draw nothing, so no campaign arm is affected today. **Open — see TODO.** |
| `layerwise_attacks.py:66` backdoor pattern | global stream, drawn in `__init__` | **no** — runs before any client seeding. Only reachable with `--attack-types layerwise`, which no campaign arm uses. **Open — see TODO.** |
| `null_space_attack.py:218` attack coefficient | global stream | yes, since the client seeding fix — the client's stream is now seeded before `fit()` |

### Not in a measurement path

| Site | Why it is out of scope |
|---|---|
| `comprehensive_evaluator.py:45-46,126,305-309,399-415` | synthetic benchmark, seeds explicitly at entry; does not feed any campaign result |
| `scalability.py:131,218,279` | timing benchmark only |
| `utils_lab.py:98` `default_rng(seed)` | offline LoRA-factorisation note; no campaign result reads it |
| `layerwise_attacks.py:309` | `randn_like` in an attack no campaign arm uses |
| `null_space_attack.py:312-359` | self-test block, not the attack path |

## How to add a randomness site

1. Key it on `_stable_id(cid)`, never the raw cid, if a client is involved.
2. Add a row here with what it is keyed on and whether it is run-invariant.
3. If it is **not** run-invariant, add a TODO item saying which arms it
   touches. "No arm uses it today" is an acceptable answer; "I did not
   check" is not.
4. Run `src/tests/test_reproducibility_register.py`.

## How to verify a claim of reproducibility

Do not read the code. Run the pair:

```bash
./experiments/run_overnight.sh --probe-only
```

It runs two identical single-seed runs and compares them. Reading the code
missed this bug three times; the pair caught it the first time it was run.
