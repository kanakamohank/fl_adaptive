# Runbook: the sign_flip arm, start to finish

> ## NEXT UP — extend the NO-ATTACK CONTROL to 10 seeds (7 cells, ~7.8 h)
>
> **Why.** The attacked arms are at 10 seeds; the control is at 3. A paired
> comparison can only use the seeds both sides share, so **every damage
> figure is still a 3-seed number at its 0.250 floor** — including the
> **−0.0709** that the whole sign_flip argument rests on. This run decides
> the *premise* of §2c.
>
> **It cannot change the schedule result.** B10's primary endpoint is backoff
> vs fixed rate, both already at 10, and the control is not in that
> comparison. Plan and predictions: `PREREGISTRATION.md` **Part B11**.
>
> ### Step A — preflight
>
> ```bash
> python3 experiments/preflight_match_p.py --control
> ```
>
> Must show **one** control directory holding seeds `[1, 2, 3]` and list
> `[4, 5, 6, 7, 8, 9, 10]` as missing. More than one directory means the
> controls differ in noise, rescale or theta_low and are not one arm.
>
> ### Step B — the run (~7.8 h)
>
> **`BYZ=0` is mandatory.** `CLEAN_CONTROL=1` refuses to start with a
> positive `BYZ`, so a typo stops the run rather than quietly producing an
> attacked arm under a control name. No `MATCH_P` here: the control is
> backoff-only, with no matched comparator to name.
>
> ```bash
> nohup bash -c '
> CLEAN_CONTROL=1 BYZ=0 \
>   NOISE=0.0 RESCALE=0.5,20.0 \
>   PLAIN_SEEDS="4 5 6 7 8 9 10" HOURS=10 PY=.venv/bin/python3 \
>   bash experiments/run_long500_all.sh
> echo "===== control 4-10 finished, exit=$? ====="
> ' > control_10.out 2>&1 &
> ```
>
> Expect `----- control COMPLETE: every seed written -----` and exit 0. The
> gate is skipped for this arm **by design** — a control has no attackers,
> so "attacks executed > 0" would fail on a correct run.
>
> **The cells must land here**, the same directory as seeds 1–3 (no `byz` or
> `atk` segment, because the tag code adds those only when attackers exist):
>
> ```
> ..._pv-rescale-05-200_ep5_oracle_alpha70_twagg_pol-backoff_bs100_bpm005_tlow000/
> ```
>
> ### Step C — check, then analyse
>
> ```bash
> python3 experiments/preflight_match_p.py --control   # still ONE dir, now 10 seeds
> python3 experiments/verify_claims.py                 # must stay 26/26
> python3 -I experiments/verify_attack_damage.py
> python3 -I experiments/verify_damage_before_detection.py
> ```
>
> Then apply **B11** as written: the damage figures are the primary endpoint,
> the floor is computed before any null is read, and §2c's schedule
> conclusion is **not** revisited — nothing in this run bears on it.

---

> ## The sign_flip arm is COMPLETE at 10 seeds (2026-12-24). Nothing below needs running.
>
> **Result.** sign_flip costs **−0.0709** accuracy against the control
> (5.8× ALIE). The registered primary endpoint — paired accuracy, whole
> run — returns **+0.0008, exact p = 0.6289** against an attainable floor of
> **0.0020**: the test could have found an effect and did not, so this is a
> **genuine negative result**, not an uninformative one. All five registered
> predictions held. `DETECTOR_LIMITS.md` §2c, `PREREGISTRATION.md`
> B10-RESULT.
>
> The commands below are kept as the worked example of the two-pass
> sequence, and because the same shape applies to any future attack arm.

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
