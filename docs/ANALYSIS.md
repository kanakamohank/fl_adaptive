# P0 and P0b: the analysis behind the schedule

Two derivations, both checked against the real code. `experiments/
analysis_validate.py` reproduces every number here; it takes its
probabilities from `TavsScheduler.backoff_probability` rather than
re-implementing the formula.

---

## P0. A renewal analysis of the backoff schedule

### The chain

A client is described by one number, its clean streak `j`. In one
**appearance-round** (a round in which it is sampled):

* it is verified with probability `p_j = max(p_min, (j+1)^(-s))`;
* if verified, the detector flags it with probability `d`, which resets the
  streak; otherwise the streak advances to `j+1`;
* if **not** verified the streak is **frozen** — `clean_streaks` is updated
  only inside `if was_verified:` (`algo1_tavs_scheduler.py:489-492`).

That last point is the whole reason this is simple: between checks nothing
changes, so the wait for the next check is Geometric(`p_j`).

### P0.1 Detection delay — exact

Let `E_j` be the expected number of appearance-rounds until the first flag,
starting from streak `j`:

```
E_j = 1 + p_j (1-d) E_{j+1} + (1-p_j) E_j
```

The `(1-p_j) E_j` term is the frozen case. Rearranging kills it:

```
p_j E_j = 1 + p_j (1-d) E_{j+1}
E_j     = 1/p_j + (1-d) E_{j+1}
```

Unrolling gives a closed form:

```
E_j  =  SUM over i >= 0  of  (1-d)^i / p_(j+i)
     =  SUM over i >= 0  of  (1-d)^i * min( 1/p_min , (j+i+1)^s )
```

It converges for any `d > 0` and diverges at `d = 0`, which is right: a
client the detector never flags is never caught.

**Validated** (40,000 trials -- `run_p0`'s default in
`experiments/analysis_validate.py:133`; an earlier version of this line said
20,000, which was wrong -- simulation driving the real
`backoff_probability`, horizon 4000, censoring 0.0% in every cell):

*Note on `d` = 0.142 in the table below:* it is the z = 1 recall of the
**full-verification** arm in the 40-round `atk_alie_v2_a10_twagg` runs, used
here as a plausible detector strength for validating the closed form — the
validation is of the *formula*, not of that operating point. The current
measured operating point on the 500-round cells at n = 10 is **d = 0.1548,
f = 0.1422** (`experiments/verify_information_bound.py` block 1). Nothing in
this section depends on which value is used.

| s | p_min | d | closed form | simulated |
|---|---|---|---|---|
| 0.50 | 0.00 | 0.142 | 17.00 | 16.76 |
| 0.50 | 0.00 | 0.684 | 1.72 | 1.72 |
| 1.00 | 0.00 | 0.142 | 49.59 | 49.60 |
| 1.00 | 0.05 | 0.142 | 47.28 | 47.43 |
| 1.00 | 0.00 | 0.684 | 2.14 | 2.14 |

`d = 0.142` and `0.684` are BVD's measured recalls on ALIE at z=1 and z=5
(`results/atk_alie_v2_a10_twagg`, full_verify arm), so these are the delays
our own detector actually produces: **~50 rounds at z=1, ~2 rounds at z=5**.

### P0.1a Convergence, stated and proved

P0.1 asserted convergence in one line. Written out, because the unrolling
step needs it and the reset version in P0.4 needs it again.

**Claim.** For `d ∈ (0, 1]`, `E_j = Σᵢ₌₀^∞ (1−d)ⁱ / p(j+i)` converges, and
the unrolled series is the expected hitting time. At `d = 0` it diverges.

**Proof.** Two cases, by whether the floor is active.

*Case `p_min > 0`.* Every term obeys `1/p(k) ≤ 1/p_min`, so

&nbsp;&nbsp;&nbsp;&nbsp;`E_j ≤ (1/p_min) Σᵢ (1−d)ⁱ = 1/(d·p_min) < ∞.`

Geometric domination. The bound is uniform in `j`, which is used below.

*Case `p_min = 0`.* Then `p(k) = (k+1)^(−s)` exactly, so the terms are
`(1−d)ⁱ (j+i+1)^s`. The ratio of successive terms is
`(1−d)·((j+i+2)/(j+i+1))^s → (1−d) < 1`, so the ratio test gives
convergence for every `s ≥ 0` and `d > 0`. Polynomial growth loses to
geometric decay.

*Case `d = 0`.* Every term is `1/p(j+i) ≥ 1` and the sum diverges. Correct:
a client the detector never flags is never caught. `delay_backoff` returns
`inf` for this case explicitly rather than looping.

**Why the unrolling is legitimate.** The recurrence `E_j = 1/p(j) + (1−d)
E_{j+1}` iterated `n` times leaves a remainder `(1−d)ⁿ E_{j+n}`. With
`p_min > 0`, `E_{j+n} ≤ 1/(d·p_min)` is bounded, so the remainder vanishes
geometrically. With `p_min = 0`, `E_{j+n}` grows only polynomially in `n`
(it is dominated by `Σᵢ (1−d)ⁱ (j+n+i+1)^s`), which `(1−d)ⁿ` beats. In both
cases the remainder tends to 0, so the series is the minimal non-negative
solution — the standard characterisation of expected hitting times for an
absorbing chain. That is a textbook result, not a contribution; the point
of writing it down is that P0.4 changes the chain and the same check has
to be redone.

### P0.4 The chain with streak resets — the one we actually run

P0.1 assumes the streak only ever advances. The scheduler resets it
whenever the detector fires or the behaviour score falls below the cutoff
(`algo1_tavs_scheduler.py:489`). That is a different chain, not a
perturbation: at the measured reset rate the expected delay roughly halves.

Let `r = P(reset | checked, not detected)`. From streak `j`, wait
Geometric(`p(j)`) for the next check, then absorb with probability `d`,
drop to streak 0 with probability `(1−d)r`, or advance with probability
`(1−d)(1−r)`:

```
E_j = 1/p(j) + (1-d) [ (1-r) E_{j+1} + r E_0 ]
```

Write `b = (1−d)(1−r)` and treat `c = (1−d) r E_0` as a constant. Then
`E_j = 1/p(j) + b E_{j+1} + c`, and unrolling from `j = 0`:

```
E_0 = SUM_i b^i ( 1/p(i) + c )  =  S + c/(1-b),   S = SUM_i b^i / p(i)
```

Substituting `c = (1−d) r E_0` and solving:

```
E_0 [ 1 - (1-d) r / (1-b) ] = S
```

The bracket simplifies exactly, because

```
(1-b) - (1-d) r = 1 - (1-d)(1-r) - (1-d) r = 1 - (1-d) = d
```

giving the closed form

```
E_0 = S * (1-b) / d,    b = (1-d)(1-r)
```

At `r = 0` this is `b = 1−d` and `(1−b)/d = 1`, recovering P0.1 exactly.

**Convergence.** `b = (1−d)(1−r) ≤ 1−d < 1` for `d > 0`, so both cases of
P0.1a apply verbatim with `(1−d)` replaced by `b`. Resets make `b` smaller,
so the series converges *faster* and `E_0` is *smaller*: keeping the streak
low keeps checks frequent. That is the opposite of the intuition that a
reset is a setback, which is why it is a test
(`src/tests/test_delay_with_resets.py::test_resets_shorten_the_expected_delay`).

**From any streak, not only 0.** An earlier version of this section claimed
the `E_0` term made a non-zero start intractable. It does not: `E_0` is the
only unknown and is solved above, so `c = (1−d) r E_0` is a constant and the
same unrolling gives

```
E_j = SUM_i b^i / p(j+i) + c/(1-b)
```

verified against simulation at `j` = 2, 3, 5, 10 (within 0.4%). This matters
because an **on-off adversary defects at a non-zero streak**, which is the
case the threat model cares about most, and the earlier refusal made exactly
that case uncomputable.

**Resets shorten the delay — proved, not just observed.** Writing
`P(I = i) = (1−b) bⁱ`, the solution is

```
E_0 = E[ 1/p(I) ] / d,    I ~ Geometric(continuation b)
```

since `E_0 = (1−b) Σᵢ bⁱ/p(i) / d`. More resets mean smaller `b`, so `I` is
stochastically smaller; `1/p` is non-decreasing, so `E[1/p(I)]` falls and
with it `E_0`. The sanity check falls out: with `p` constant, `E[1/p(I)] =
1/p` regardless of `I`, so `E_0 = 1/(pd)` and `r` drops out entirely — the
`r`-dependence comes **only** from `p` varying.

**A closed identity that pins the implementation.** At `s = 1` with no
floor, `E_0 = Σᵢ (1−d)ⁱ (i+1) = 1/d²` exactly — 49.59 at `d` = 0.142, which
is the P0.1 table's **`s = 1.00` row** (an earlier version of this line said
"first row"; the first row is `s = 0.50`, which is 17.00).

**Validated** against Monte Carlo of the same chain, four settings plus the
`r = 0` reduction, agreeing within 1.4%
(`src/tests/test_delay_with_resets.py`, 5 tests).

### P0.5 Which `r` goes where — the asymmetry that decides the sign

`r` is not one number. The **honest** clients' reset rate sets the arm's
**cost**: their false positives knock streaks down, so the schedule spends
more than the reset-free law predicts. The **attacker's** reset rate sets
the **delay** in P0.4 — and before its first flag an attacker is by
definition unflagged, so in these runs its measured score-based reset rate
is **0.000**. It slides down the backoff curve unimpeded.

Using the honest `r` on both sides predicts backoff *wins*; using the
asymmetric pair predicts it loses, which is what the runs show. This is the
mechanism behind Result 4b and it is the step that was wrong in two earlier
versions of the analysis.

### P0.6 What is NOT established

Stated so the thesis does not imply more than it has.

* **No variance or tail bound.** Everything above is an expectation. There
  is no concentration result for the hitting time, which is exactly why the
  empirical comparison needs many seeds rather than being settled on paper.
* **The cost law `T^(1/(1+s))` is an approximation, not a theorem with
  error bounds.** It comes from an integral approximation to `Σ (n+1)^s`.
  With false positives included, the fitted exponents run near 1.0, so the
  asymptotic regime is not reached at the horizons we run.
* **`r` is treated as constant.** In the runs it depends on the detector's
  behaviour, which drifts as the model trains; P0.4 assumes a fixed rate.
* **Convergence of the P0.4 solve is proved, uniqueness is inherited.**
  The minimal-non-negative-solution argument carries over, but it is cited,
  not reproved for the reset chain.
* **`E_j` is in APPEARANCE-rounds, not calendar rounds.** A client is
  sampled with probability `q = m/N = 0.2`, so a calendar-time statement
  needs a further factor of `1/q` (**5x**). Comparing `E_j` to any
  calendar-time quantity without that factor is a 5x error.
* **The modelled `p_j` is not the deployed check probability.**
  `backoff_probability` returns `max(audit_floor_q, p_min, (j+1)^(-s))` --
  the `audit_floor_q` floor does not appear in the formula above -- and
  `_schedule_backoff` force-verifies when effective trust is below
  `theta_low` and at the bootstrap gate, which makes the first ~2
  appearances after a client joins deterministic checks. What P0.1 validates
  is the **recursion**, not the deployed schedule.
* **The simulated column is Monte Carlo and carries no error bar.** Across
  seeds it moves (16.54 / 17.07 / 17.24 at s = 0.5; 48.60 / 50.81 / 50.66 at
  s = 1 at 8,000 trials/seed). A printed agreement like "49.59 vs 49.60" is
  coincidence at that precision, not evidence of three-figure accuracy. The
  **closed form** is exact and stable; only the simulated column moves.
* **P0.5's attacker reset rate `r = 0.000` is the least evidenced step.**
  Resets have two triggers -- a flag, *or* a score below the cutoff
  (`algo1_tavs_scheduler.py:489`). "Before its first flag an attacker is by
  definition unflagged" covers only the first trigger; it does not establish
  that the score-based rate is zero. No script and no denominator are cited
  for the 0.000, and a zero-event estimate needs a rule-of-three bound
  (<= 3/n). This is the step the analysis has already had wrong twice.
* **The flag-based Pinsker bound does not bound score-based rules.** It
  constrains rules that see only the binary flag; the transcript also carries
  `bvd_max_z`, and by data processing flag-KL <= score-KL. See
  `DETECTOR_LIMITS.md` corrections 6 and 7, and the withdrawal note in
  `RELATED_WORK.md`.

### P0.2 Cost — a sandwich, not a closed form

Reaching the n-th check takes `SUM_{j<n} 1/p_j` appearance-rounds in
expectation (independent geometrics, one per streak level). Inverting that
sum gives a count, but **the inverse of a mean is not the mean of the count**
(Jensen), so the inversion is biased low. With `p_min = 0` and
`p_j = (j+1)^(-s)`, `SUM_{j<n}(j+1)^s ≈ n^(1+s)/(1+s)`, giving the asymptote

```
N(T)  ~  ( (1+s) T )^( 1/(1+s) )
```

The two together bracket the truth, verified in **all 12 cells** tested:

| T | s | inversion | simulated E[N] | asymptote |
|---|---|---|---|---|
| 40 | 0.25 | 22.00 | 22.47 | 22.87 |
| 40 | 0.50 | 14.00 | 14.81 | 15.33 |
| 40 | 1.00 | 8.00 | 8.31 | 8.94 |
| 200 | 0.25 | 82.00 | 82.37 | 82.86 |
| 200 | 0.50 | 44.00 | 44.26 | 44.81 |
| 200 | 1.00 | 19.00 | 19.32 | 20.00 |

**The cost law in one line:** verification cost grows as `T^(1/(1+s))` —
`O(T)` at `s = 0` (uniform sampling, what every prior FL scheme does) and
`O(√T)` at `s = 1`.

> **Correction.** Earlier notes said the cost was `O(T^(1-s))`. That came
> from a model where the streak advances every round. Under the code's own
> semantics it is `O(T^(1/(1+s)))`. At `s = 1` the old form gives `O(1)` —
> a bounded number of checks forever — and the right one gives `O(√T)`,
> which is unbounded. The two disagree qualitatively, so this matters.

### P0.3 What the analysis says about `p_min`

`p_min` enters only through `min(1/p_min, ·)`. It changes nothing until the
streak reaches `p_min^(-1/s)` — streak 20 at `s=1, p_min=0.05`. Measured
over **all** backoff runs in `results/`, the largest number of verifications
any client receives in any run is **17**, and `p(verify)` at streak 17 is
**0.0556**, above the floor. So:

```
checks in 40 appearance-rounds, p_min = 0.00 : 8.000
checks in 40 appearance-rounds, p_min = 0.05 : 8.000
```

**The floor is inert in every experiment we have.** Any `p_min` comparison
must come from a longer horizon or higher participation, or not be made.

---

## P0b. The detectability ceiling — and why there is no theorem here

### The idea

ALIE submits `delta − z·sigma`, where `sigma` is the client's own
per-coordinate update spread. Model the honest cohort per coordinate as
`N(mu_j, tau_j²)` with `tau_j` the **between-client** standard deviation.
The attacked client is the same law shifted by `−z·sigma_j`. For two
Gaussians differing only in mean, the most powerful test at level `alpha`
has power

```
power  =  Phi( Delta(z) − z_(1−alpha) ),    Delta(z) = z · || sigma / tau ||₂
```

and no test beats it **for a KNOWN alternative direction**. That is the
wrong benchmark here: the attack direction is not known to the detector, so
the right comparison is a chi-squared-type test needing
`Delta >= (2d)^(1/4) ~ 38` at d = 1.1M. Our measured `Delta ~ 157` clears
that too, so the conclusion survives -- but it must be argued that way, not
via Neyman-Pearson. If `Delta` were small, that would be a
detector-independent ceiling, and BVD's 14.2% recall would stop being a
weakness and become a law.

### What the data says

Measured on 12 honest CIFAR-10 clients on disjoint shards, built with the
real `HonestClient` / `ALIEAttacker`, at `alpha = 0.11` (the measured honest
false-positive rate in the v2 arm):

| z | Delta(z) | power ceiling | measured recall |
|---|---|---|---|
| 1 | 157.4 | 1.0000 | 0.142 |
| 5 | 786.8 | 1.0000 | 0.684 |
| 10 | 1573.5 | 1.0000 | 1.000 |

**The ceiling is 1.0 everywhere. It is not binding.**

### The conclusion, which is the opposite of the hypothesis

An optimal test over all 1,115,836 coordinates would catch this attack
essentially always, even at z=1. **ALIE's stealth in our system is not
information-theoretic** — the signal is in the update. BVD misses it because
its statistic compresses the entire update into **one number per client**:
the max over blocks of `dist/sigma_sq` (`algo3_bvd_aggregation.py:147-152`).
Almost all of the available signal is discarded before the threshold is
applied.

So **do not write a detectability-floor theorem.** The honest claim is:

> The scheduler inherits a **design** limit of the detector, not a
> fundamental one. A statistic that pooled evidence across coordinates
> could lift it.

This strengthens the per-client temporal baseline idea (RECAP §6.1) — there
is signal to find — and it weakens any suggestion that stealth is
unavoidable.

### Estimation caveat, stated not hidden

With 12 clients, `tau_j` has 11 degrees of freedom over 1.1M coordinates and
**many are exactly zero**: 1,115,836 of 1,147,466 coordinates have `tau > 0`,
and the raw `||sigma/tau||₂` came out `inf`. An earlier run with a `1e-12`
mask produced a meaningless `Delta = 4739`. The table above trims ratios at
the 99th percentile (cut 0.485); the per-coordinate median is **0.112**.

The conclusion does not depend on the trim, which is the point worth
checking: even the median alone gives `Delta ≈ 0.112 × √(1.1M) ≈ 118 ≫ 1.23`.
A sharper estimate needs far more honest clients, and the independent-
coordinate assumption is itself violated — 9.0% of between-client variance
is carried by a shared per-tensor mean.

---

## Reproducing

```bash
python3 experiments/analysis_validate.py              # P0, ~1 min
python3 experiments/analysis_validate.py --with-p0b   # adds P0b, ~10 min
```
