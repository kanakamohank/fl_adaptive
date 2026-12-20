# Does trust-adaptive verification beat a fixed rate?

### Measured: at our detector, no detectable difference. At a stronger detector, yes. But the attack we measured it against does no measurable damage, so none of it is a security result yet.

**Rewritten 2026-12-20**, after an expert review panel (ML systems,
security, adversarial) dismantled the previous version. What that version
claimed — an information-theoretic impossibility result — **does not hold**,
and §9 records exactly what was wrong. This version contains only claims a
committed script reproduces.

Companion pages: `docs/THREAT_MODEL.md` (the setting), `docs/ANALYSIS.md`
(the maths), `docs/ONE_PAGER.md` (the scheduling result in full).

**Terms, five words each.** *Appearance*: a round where a client is sampled.
*Check*: a round where the server verified that client. *Recall (d)*: chance
of flagging a faulty client, given a check. *FPR (f)*: chance of flagging an
honest client. *Hazard ratio*: relative rate of getting caught. *Censored*:
an attacker never caught at all.

---

## 1. The one-paragraph answer

We built a scheduler that checks trusted clients less often (`backoff`) and
asked whether it catches attackers faster than checking everyone at a fixed
rate, for the same budget. **At our real detector it does not — and the
difference is not statistically significant either way.** At a synthetic
detector with recall 0.5 it clearly does. The reason is detector quality:
targeting only pays when a flag actually tells you something. **But we then
measured whether the attack hurts the model, and could not distinguish its
damage from zero.** So the honest state of the work is: a measured map of
when scheduling helps, and a missing security premise underneath it.

---

## 2. What was measured, in one table

All rows from `python3 experiments/analyse_long500.py`, cost-matched,
paired on seeds, log-rank censoring-aware.

| detector | cost (backoff vs fixed) | matched to | never caught | hazard | log-rank p |
|---|---|---|---|---|---|
| **real BVD** | 0.2130 vs 0.2177 | 2.2% | **14 vs 6** of 70 | **0.65×** | **0.194** |
| real BVD (3 seeds) | 0.2178 vs 0.2274 | 4.4% | 6 vs 3 of 30 | 0.71× | 0.380 |
| **synthetic, recall 0.5** | 0.2317 vs 0.2392 | 3.2% | **0 vs 0** of 30 | **1.93×** | **0.008** |
| synthetic, recall 0.9 | 0.3155 vs 0.3205 | 1.6% | 0 vs 0 of 30 | 0.89× | 0.456 |

Read it as three regimes:

- **Weak detector (real BVD):** backoff is *worse*, leaving 14 attackers
  uncaught against 6 — but **p = 0.194**, so this is a direction, not a
  result. Do not call it a negative finding.
- **Middling detector (recall 0.5):** backoff is **better**, and this is the
  campaign's only statistically significant detection result.
- **Strong detector (recall 0.9):** everything is caught in both arms. The
  comparison saturates and means nothing.

**The crucial caveat, and it is not small.** The synthetic detector flags
clients by a coin weighted on **ground truth**
(`tavs_esp_strategy.py:2002`). The code's own comment says these runs
measure *the scheduler under a chosen detector strength and are NOT a
defence result*. The significant row is a controlled experiment, not a
deployable system.

---

## 3. Why detector quality is the hinge

Targeting requires that a flag carry information. We measured how much
(`python3 experiments/verify_information_bound.py`):

| cells | d | f | log-likelihood ratio of one flag | KL per check |
|---|---|---|---|---|
| clean (noise 0.0) | 0.1629 | 0.1387 | +0.1609 nats | 0.002342 |
| **40% label noise** | **0.0437** | **0.0211** | **+0.7279 nats** | **0.009469** |

Denominators: 1,492 attacker checks and 5,964 honest checks on the clean
cells; 1,809 and 9,578 on the noisy ones. Both rows are printed by
`verify_information_bound.py` (blocks 1 and 5) and anchored there.

**The flag is more informative where the thesis actually lives.** The old
version of this page quoted the clean row alone, which understated the
statistic on the configuration it was describing by a factor of 4.

In plain words: **on the clean cells a flag moves your belief that a client
is an attacker from 20.0% to 22.7%.** That is a weak statistic, and it is
why the scheduler has nothing to steer by. The measured attacker share of
the verification budget is **20.0%** — exactly the population base rate, no
targeting at all — rising to **45.7%** at recall 0.5 and **58.8%** at recall
0.9 (`verify_claims.py`, 19/19 reproduce).

**What this does *not* establish.** The previous version of this page turned
the KL into a Pinsker bound and claimed no schedule could ever target. That
inference was wrong twice over, and §9 gives the arithmetic. The honest
statement is descriptive: *at this operating point the flag is a weak
statistic, and the measured targeting is at the base rate.* It is not a
statement about all possible policies. `verify_information_bound.py`
block 6 now prints what the bound actually permits, so the mistake
cannot be made again from this data.

---

## 4. Why the detector is weak here: signal-to-noise, not mis-measurement

`python3 -I experiments/verify_auc.py` — same detector, same honest pool
(n = 4,885), only the perturbation amplitude changes:

| ALIE dose | n | AUC |
|---|---|---|
| z = 1 | 482 | **0.5555** (near chance) |
| z = 5 | 422 | **0.8486** (clearly separable) |
| z = 10 | 449 | **0.9881** (almost perfect) |

**A detector that measured the wrong quantity could not reach 0.988 by
scaling the same perturbation.** At z = 1 the perturbation is ~17.5% of the
update norm, which sits under the honest heterogeneity floor from Dirichlet
α = 1 partitioning plus 40% label noise. BVD is not blind to ALIE's
structure; it is blind to *small* ALIE.

For the record, what BVD actually computes
(`algo3_bvd_aggregation.py:60-103`): per block, the **squared L2 distance to
a leave-one-out median of the other verified clients**, on **ESP-projected**
blocks, divided by an EMA of the cohort median distance, then **max over
blocks**. Not a per-coordinate statistic. And ALIE's σ̂ here is the
attacker's **own within-client** mini-batch spread
(`projection_independent.py:257-290`), so the attack cannot shape BVD's
denominator.

---

## 5. The finding that undercuts everything above

Every result so far measures whether the defence can **see** the attack.
None measured whether the attack **hurts**. It does not, measurably.

`python3 -I experiments/verify_attack_damage.py` — final clean accuracy,
seed-paired against the no-attack control, 10 matched seeds:

| arm | Δ accuracy | 95% CI | seeds worse |
|---|---|---|---|
| **ALIE** | **−0.0126** | **[−0.0301, +0.0048]** (includes zero) | 7/10 |
| sign_flip | −0.0656 | [−0.0920, −0.0392] (excludes zero) | 10/10 |

**A crude sign-flip does 5.2× the damage of the sophisticated attack the
whole thesis is built around.** ALIE's damage is not distinguishable from
zero at n = 10.

*"The detector cannot see it"* is not a security claim until *"it"* is shown
to cost something. Coverage: these are R100 / noiseC40 cells. **There is no
no-attack baseline in the 500-round campaign at all**, so the matching
measurement does not exist — and that gap is itself the finding.

Two more measured facts that belong next to it:

- **77.3% of all flags land on honest clients** in the clean cells (827
  honest vs 243 attacker), and 71.9% in the noisy cells (202 vs 79). The
  defence down-weights roughly three honest clients per attacker.
- **The noisy-honest cohort is flagged least**, not most — attacker 0.0437,
  clean-honest 0.0337, **noisy-honest 0.0125**. This **falsified** the
  prediction that flag-driven resets would re-target the noisy group.
  Measured fact; the cause is not established.

---

## 6. Honest negative and limiting findings

Collected here rather than scattered, because each one constrains what the
thesis may claim.

1. **The headline comparison is underpowered.** p = 0.194 at 7 seeds. The
   effect size that a 15-seed campaign was sized for came from an inflated
   4-seed estimate.
2. **The real-BVD operating point was measured on cells with zero noisy
   clients**, while the configuration the thesis describes has 40%. Both
   rows are now in §3; they differ by 4× in KL.
3. **δ on `max_z` is post-selection.** The score is recorded almost only
   where the client was already verified — 7,620 of 35,000 scored records
   (21.8%), of which 7,456 are verified. Any separation computed from it is
   conditioned on the scheduler's own choices.
4. **The accuracy difference between arms is below the noise floor** —
   −0.0020 against a 0.0034 repeat-run floor.
5. **Cells span two machines and library versions** (31 cells on one, 25
   pre-provenance). Any comparison across them carries that as a confound.
6. **The cheap detector has nothing to ration and the expensive one was
   never run.** Scheduling only has economic force under client-paid
   proof-of-training (~450 s per proof). Every measurement here is
   server-side statistical detection, where verification is nearly free.

---

## 7. What would actually settle this

In order. Each is cheap relative to what it decides.

1. **A no-attack baseline for the 500-round campaign**, plus seed-paired
   accuracy for every attack arm on the cells the comparisons use. Without
   it there is no security premise. ~1 day.
2. **At least one attack arm that demonstrably hurts** (sign_flip already
   does: −0.0656, CI excludes zero). Re-run the backoff-vs-fixed comparison
   against it. If scheduling matters, it matters against an attack with a
   cost.
3. **Damage before detection** — accuracy lost per attacker before its first
   flag. This is the quantity a verification schedule actually trades
   against, and nothing in the repo measures it.
4. **Recompute the headline on the 40%-noise cells** so §2 and §5 describe
   one system.
5. **More seeds on the real-BVD pair**, sized from the *measured* effect,
   not an early one.

**Deliberately not next: the spectral/correlation detector.** It was the
previous version's recommendation. It is withdrawn — see §9, item 3.

---

## 8. Reproducing every number here

All commands from the repository root. Each script prints its own
denominators and exits non-zero if an anchor stops reproducing.

| § | Numbers | Command |
|---|---|---|
| 2 | cost, censoring, hazard, log-rank p | `python3 experiments/analyse_long500.py` |
| 2, 3 | 19 headline anchors incl. targeting | `python3 experiments/verify_claims.py` |
| 3, 5, 6 | d, f, LLR, KL, flag rates, coverage | `python3 experiments/verify_information_bound.py` |
| 4 | the dose-response curve | `python3 -I experiments/verify_auc.py` |
| 5 | accuracy damage with CIs | `python3 -I experiments/verify_attack_damage.py` |

**Measured vs inferred.** Measured, and printed by the script named on its
row: every number in §§2–5 and §6 **except the four listed next**.

**Quoted here but printed by no script** — each is traceable but none is
reproduced by a command above, which by §9's own rule means it is not yet a
result:

| number | § | where it comes from |
|---|---|---|
| ~17.5% of the update norm | 4 | median `alie_perturbation_ratio` 0.1748, from `verify_dc.py` on a *different* result set (the 40-round ALIE runs) |
| 0.0034 repeat-run noise floor | 6.4 | an earlier control re-run (0.7866 vs 0.7898); the −0.0020 it is compared against *is* printed |
| ~450 s per proof | 6.6 | `docs/THREAT_MODEL.md`, from the zkFL literature, not from our runs |
| 40.4–66.2% permitted share | 9.1 | **now printed** by `verify_information_bound.py` §6, with the derivation stated |

**Inferred, not measured:** the signal-to-noise reading in §4 (the dose
curve is measured; "below the heterogeneity floor" is the best available
interpretation, not a proof), the cause of the clean-vs-noisy flag gap in
§5, and the d_eff figures in §9.3 (see the caveat there).

---

## 9. Corrections — what the previous version got wrong

Every item was verified against our own code or data before being accepted.

1. **"No verification schedule can beat random allocation."** Withdrawn. The
   argument put a Pinsker bound on the flag sequence and read it as
   prohibitive. Two independent errors: (a) Pinsker gives an **upper** bound
   on total variation, and TV ≤ 0.342 *permits* an attacker budget share of
   40.4–66.2% against a 20.0% base rate — **more** than the 45.7% the page
   attributed to its own "phase transition", so the bound never bound at
   20%; (b) the KL is between two Bernoulli **flag** distributions, so it
   constrains only policies that read the flag bit, not ones reading the
   continuous score — which is exactly the direction the same page called
   open. "20.0% is the information floor" is false; the measurement and the
   bound were two unconnected facts.
2. **"The bound is tight."** On the configuration the thesis is actually
   about (40% label noise) the KL is **4.04× larger** and Pinsker at 100
   checks gives 0.688 — vacuous. The tight-looking number came from the
   no-noise cells only.
3. **"A cross-client correlation detector is the open direction."**
   Withdrawn. The accumulation gain was claimed as √20 ≈ 4.5× from ~20
   co-sampled rounds per client pair. But BVD only ever sees **verified**
   clients (`tavs_esp_strategy.py:1185-1193`: `V_ids = returned - P_ids`,
   and projections are built only for `V_ids`). At our measured cost of
   0.2130 a pair is co-**verified** 500 × (10/50)² × 0.213² ≈ **0.91**
   times. The gain is ~0.95×, so the requirement it was meant to relax
   rises from d_eff ≳ 1,300 to **≳ 30,900**. **Caveat on those three
   figures:** they all rest on a 28,000 per-round d_eff threshold that came
   from an uncommitted synthetic sweep, against a d_eff that was never
   measured. The arithmetic is right (28,000/0.91 ≈ 30,900, on the same law
   that gives 28,000/4.5² ≈ 1,300) but the base is not a measured number,
   so read this item as "the gain evaporates", which **is** measured, not
   as a threshold.
4. **"BVD measures exactly the quantity ALIE controls."** False on the code
   twice (see §4), and falsified outright by the dose-response curve.
   Replaced with the signal-to-noise account.
5. **The Gur-Ari citation was used backwards.** It was cited as a prior
   against the correlation idea. The paper finds the top subspace holds most
   of the gradient norm and is explicitly silent on the bulk — which is a
   prior that consensus deflation *works*.
6. **Four numbers quoted before a script existed.** δ 0.0771 → **0.0811**;
   "~1,549 appearances" → **~1,192**, and on the correct post-selection
   basis the shortfall is **55×**, not 12×; KL multiples 355×/1015× were
   right to within rounding -- the script prints **354x** and **1014x** --
   but their basis (f = 0.05) was unstated; flag rates
   .0425/.0349/.0118 → **.0437/.0337/.0125**.
7. **Pinsker's *j* was read against appearances, not checks.** KL is per
   check; a client gets ~21 checks here, not 100.
8. **`analyse_long500.py` had a grouping bug** (the **fourth** documented
   key addition in that file, after policy/floor, tlow+noise, and rescale) — its cell key omitted the
   detector, so synthetic-detector cells pooled into the real-BVD arm and it
   printed 16-of-150 and p = 0.134 where `verify_claims` printed 14-of-70.
   Caught because two of our own scripts disagreed. This was the **fifth**
   grouping bug of the same shape.

**The practice lesson, now standing.** A number quoted in conversation but
not backed by a committed script is not a result. Six of the eight
corrections above exist only because the script came after the claim. The
seventh and eighth exist because two scripts disagreed and the disagreement
was treated as a stop sign rather than rounded over.

---

## 10. What the thesis can honestly claim today

- A **measured map** of when trust-adaptive scheduling beats a fixed rate as
  a function of detector quality: three regimes, cost-matched, seed-paired,
  with one significant result (p = 0.008) and the ground-truth caveat
  stated. **The sign change is bracketed, not located.** There is no
  significant row below recall 0.5, and the recall-0.3 cell was run for
  backoff only -- it has no uniform partner, so no pair exists inside the
  bracket. Saying the sign "changes between 0.16 and 0.5" would contradict
  this page's own §2.
- A **measured dose-response curve** showing detectability of a
  variance-envelope attack is a signal-to-noise question, not a structural
  blind spot.
- A **set of negative and falsified findings** (§§5–6) that are honest and
  reproducible, including one that undercuts the project's own premise.

What it **cannot** claim: any impossibility or information-theoretic
ceiling; any security consequence, until §7 item 1 exists; or that the
detector contribution works against an adaptive adversary.
