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

**Validated** (20,000 trials, simulation driving the real
`backoff_probability`, horizon 4000, censoring 0.0% in every cell):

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
