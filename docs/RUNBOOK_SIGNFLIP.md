# Runbook: the sign_flip arm, start to finish

> ## Seeds 1–3 are DONE (2026-12-23). To extend to 10, use this section and skip the rest.
>
> **Result so far:** sign_flip costs **−0.0709** accuracy against the control
> (5.8× ALIE), and the two schedules still differ by only **−0.0028**
> (exact p = 0.7500) with a dead-tie log-rank (z = −0.012, p = 0.990). Every
> test sits at the n = 3 floor of 0.250, so nothing is decided.
> `DETECTOR_LIMITS.md` §2c. The plan for this extension — including which
> endpoint is primary and what would falsify the current conclusion — is
> **`PREREGISTRATION.md` Part B10**. Read it before you start, not after.
>
> **Cost:** 14 cells, **~15.7 h** at the measured 4,008–4,067 s per cell.
>
> ### Step A — preflight the pinned rate (10 seconds, do not skip)
>
> ```bash
> python3 experiments/preflight_match_p.py 0.2985 sign_flip
> ```
>
> **Must print `OK` and exit 0.** It checks that `0.2985` still names the
> `unif0298` directory holding seeds 1–3, so `--skip-completed` will
> recognise them. The arithmetic is on a knife edge: `0.2985 × 1000` is
> exactly **298.5**, and Python rounds halves to **even**, giving 298.
> **`0.2986` would tag `unif0299`, fork the arm, and waste the run** — which
> is not hypothetical, it is what happened to the ALIE arm when a recomputed
> rate moved 0.2178 → 0.2130 and three cells were lost.
>
> ### Step B — the backoff seeds (~7.8 h)
>
> ```bash
> nohup bash -c '
> ATTACK_TYPES=sign_flip PLAIN_ONLY=1 BACKOFF_ONLY=1 \
>   BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
>   PLAIN_SEEDS="4 5 6 7 8 9 10" HOURS=10 PY=.venv/bin/python3 \
>   bash experiments/run_long500_all.sh
> echo "===== sign_flip backoff 4-10 finished, exit=$? ====="
> ' > signflip_backoff_10.out 2>&1 &
> ```
>
> ### Step C — the matched uniform seeds (~7.8 h)
>
> **`MATCH_P` is mandatory here and must be exactly `0.2985`.** Without it the
> stage recomputes the rate from all ten backoff cells, which will move it off
> 0.2985 and fork the arm.
>
> ```bash
> nohup bash -c '
> ATTACK_TYPES=sign_flip PLAIN_ONLY=1 MATCH_P=0.2985 \
>   BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
>   PLAIN_SEEDS="4 5 6 7 8 9 10" HOURS=10 PY=.venv/bin/python3 \
>   bash experiments/run_long500_all.sh
> echo "===== sign_flip uniform 4-10 finished, exit=$? ====="
> ' > signflip_uniform_10.out 2>&1 &
> ```
>
> ### Step D — check, then analyse
>
> ```bash
> python3 experiments/preflight_match_p.py 0.2985 sign_flip   # still ONE tag
> python3 experiments/long500_gate.py                         # PASS everywhere
> python3 experiments/verify_claims.py                        # must stay 26/26
> python3 experiments/analyse_long500.py | grep -A9 sign_flip
> python3 -I experiments/verify_damage_before_detection.py
> python3 experiments/verify_targeting_decomposition.py
> python3.13 experiments/make_figures.py
> ```
>
> **Two things must hold or something is wrong:** `verify_claims` stays at
> **26/26** (no ALIE claim may move), and the preflight still reports exactly
> **one** uniform tag for sign_flip. A second tag means the arm forked and the
> seeds are not comparable.
>
> **Then apply B10 as written** — primary endpoint first, floors computed
> before any null is read, and the 0.0071 practical threshold applied
> whatever the p-value says.

---

**What this is for.** `TODO.md` item 3c: an attack arm that demonstrably
hurts. Run it on the machine with the GPU/MPS, not in a cloud session.

**Why it is worth 6.7 hours.** Every scheduling comparison in the campaign is
anchored to ALIE, and `verify_damage_before_detection.py` showed ALIE is too
weak for the schedule to matter: backoff carries **+444 attacker-rounds** more
unflagged exposure and that costs **+0.0001** accuracy (p = 0.84). sign_flip
loses **−0.0656** with an interval excluding zero. This is the arm where
"caught sooner" could actually mean something.

**Total: 6 cells, ~6.7 h**, from the measured 4,008–4,067 s per 500-round cell
in `results/long500/campaign.log`. It is **two passes**, and the reason is in
step 3 — do not try to do it in one.

---

## Step 0 — Before you start (5 minutes, do not skip)

```bash
cd ~/path/to/fl_adaptive
git checkout claude/test-coverage-v1-v2-mapping-1gnxo7
git pull
.venv/bin/python3 -m pytest src/tests/test_attack_type_plumbing.py -q
```

Expect **22 passed**. These are the tests that prove a sign_flip cell will not
be pooled into the ALIE arm. If any fails, stop — the run would be wasted.

Then confirm the tool will accept the attack name *before* committing 3.4
hours to it:

```bash
ATTACK_TYPES=sign_flip bash -n experiments/run_long500_all.sh && echo "syntax OK"
```

---

## Step 1 — Pass one: the backoff cells (~3.4 h)

```bash
nohup bash -c '
ATTACK_TYPES=sign_flip PLAIN_ONLY=1 BACKOFF_ONLY=1 \
  BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="1 2 3" HOURS=5 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
echo "===== sign_flip BACKOFF pass finished, exit=$? ====="
' > signflip_backoff.out 2>&1 &
```

**Why `BACKOFF_ONLY=1`, and why no `MATCH_P`.** `PLAIN_ONLY` normally refuses
to start without `MATCH_P` pinned, because adding backoff seeds moves a
recomputed matched rate, which changes the uniform directory's tag, which
stops `--skip-completed` recognising finished uniform cells — that forked the
arm once before and wasted 3 cells. `BACKOFF_ONLY=1` takes its own branch at
`run_long500_all.sh:475` and exits before that refusal at line 486, because
with no uniform stage there is no rate to recompute. **A brand-new arm has no
backoff cost to match yet**, so there is nothing you could honestly pin on
pass one.

**Watch it with:**

```bash
tail -f signflip_backoff.out
```

**Success looks like:** `----- BACKOFF_ONLY COMPLETE: every seed written -----`
and exit 0. Anything else means a cell failed or the budget ran out — count
the seeds on disk before going on.

**The directory it should create** (one per seed, under `skip00/`):

```
results/long500/r500/split-dirichlet_a1_N50_C10_clean_trust-pretrain-loss-var_
pv-rescale-05-200_ep5_oracle_alpha70_twagg_pol-backoff_bs100_bpm005_byz020_
atk-sign_flip_tlow000_naive/
```

Note `atk-sign_flip`, not `atk-alie`. If you see `atk-alie`, the override did
not take and the run has written into the existing arm — stop and say so.

---

## Step 2 — Read the realised cost (1 minute)

```bash
LONG500_THETA_LOW=0.0 LONG500_NOISE=0.0 LONG500_RESCALE=0.5,20.0 \
LONG500_DETECTOR=bvd LONG500_DET_RECALL=1.0 LONG500_BYZ=0.2 \
LONG500_REFALL=0 LONG500_ATK=sign_flip \
  .venv/bin/python3 experiments/long500_gate.py --rates
```

It prints one line per `s`. You want the `1.0` row — that number is the
backoff arm's realised verification cost.

**Check the recipe first.** Swap `LONG500_ATK=sign_flip` for
`LONG500_ATK=alie` and the same command must print **`1.0 0.2135`** over
**10 seeds** — the committed rung-1b cost. (Verified 2026-12-22.) If it does,
the filter set is right and the sign_flip number can be trusted. Before
step 1 runs, the sign_flip version correctly prints **nothing**, which is how
you know no ALIE cell is leaking in.

**Also read the spread line on stderr.** If the three seeds' rates span more
than about 0.02, say so before pinning a mean — the ALIE arm's spread over 10
seeds is 0.0222, so a much wider one at 3 seeds is worth a look.

---

## Step 3 — Pass two: the matched uniform cells (~3.4 h)

Put the number from step 2 into `MATCH_P`. **It is `0.1984` below only as a
placeholder — replace it with what step 2 actually printed.**

```bash
nohup bash -c '
ATTACK_TYPES=sign_flip PLAIN_ONLY=1 MATCH_P=<<<RATE FROM STEP 2>>> \
  BYZ=0.2 NOISE=0.0 RESCALE=0.5,20.0 \
  PLAIN_SEEDS="1 2 3" HOURS=5 PY=.venv/bin/python3 \
  bash experiments/run_long500_all.sh
echo "===== sign_flip MATCHED pass finished, exit=$? ====="
' > signflip_matched.out 2>&1 &
```

**Do not reuse the ALIE arm's 0.213.** A different attack changes the trust
trajectory, which changes how often the schedule verifies, which changes the
cost. Pinning ALIE's rate would mean the two arms are not cost-matched and the
whole comparison is void.

The backoff cells from step 1 are skipped by `--skip-completed`, so this pass
runs only the three uniform cells.

---

## Step 4 — Analyse (5 minutes)

```bash
.venv/bin/python3 experiments/long500_gate.py                 # PASS on every cell
.venv/bin/python3 experiments/verify_claims.py                # must stay 26/26
.venv/bin/python3 experiments/analyse_long500.py
.venv/bin/python3 -I experiments/verify_damage_before_detection.py
```

**`verify_claims.py` must still say 26/26.** All ten of its filters pin
`atk="alie"`, so a sign_flip cell must not move any existing claim. If a claim
moves, the isolation is broken — that is the bug this whole change existed to
prevent, and it matters more than the new result.

In `analyse_long500.py` look for a paired block tagged `atk-sign_flip`, with
its own cost match. It must be **separate** from the ALIE block, not merged
into it.

---

## Step 5 — The decision rule, fixed BEFORE you look

Write this down now, because this project has been burnt by choosing an
endpoint after seeing the data (`PREREGISTRATION.md` Part A: eight post-hoc
tests, best one reported, exact test later returned p = 0.125).

**At 3 seeds, no p-value can clear 0.05.** The exact sign-flip floor is
2/2³ = **0.250**. So pass one and two cannot produce a significant result, and
nothing here should be reported as one. What 3 seeds *can* do is answer a
prior question:

| question | endpoint | what decides it |
|---|---|---|
| **Does sign_flip actually hurt?** | accuracy vs the no-attack control | needs a sign_flip **control** arm (byz=0), which this runbook does **not** queue |
| **Does exposure cost accuracy here?** | `verify_damage_before_detection.py` blocks 1–4 | load difference non-trivial **and** accuracy difference larger than the ~0.002 seed noise |
| **Is it worth 10 seeds?** | direction of the primary endpoint (never-caught) across all 3 seeds | 3 of 3 in the same direction → extend; otherwise stop |

**Extend to 10 seeds only if all three seeds point the same way.** That is 14
more cells, ~15.7 h. At 10 seeds the floor drops to 0.002 and a real result
becomes possible.

**And check the floor before reading any null**, per `SESSION_RULES.md`
Part 4a: if the never-caught counts are 0 in both arms at every seed (as they
are at recall 0.5 and 0.9), the primary endpoint is **degenerate** and more
seeds will never help — exactly what happened to recall 0.3
(`PREREGISTRATION.md` B8a).

---

## What this runbook does not do

- **No no-attack control for sign_flip.** Without one you cannot say how much
  sign_flip costs in *absolute* terms, only which schedule is worse under it.
  That is 3 more cells (~3.4 h) with `CLEAN_CONTROL=1 BYZ=0`, and it is
  probably the most valuable third pass.
- **No 10-seed extension.** Deliberately — decide that on the 3-seed
  direction, per step 5.
- **It does not touch the ALIE arms.** If any ALIE number moves, something is
  wrong; see step 4.
