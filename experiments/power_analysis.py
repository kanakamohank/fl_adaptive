#!/usr/bin/env python3
r"""How many seeds does a paired comparison need, and how well do a few
seeds pin down the spread?

WHY THIS EXISTS. `docs/TODO.md` once quoted "minimum detectable effect at
80% power, n = 10 = 0.0545" with no code behind it. That text was retired
on 2027-01-01 when the arm was re-run, so the anchor below is kept as a
FROZEN historical check: sd 0.0547 at n=10 must still give 0.0545,
because that is what the retired analysis reported. Do not look for it in
TODO.md -- it is not there any more. A number that lives
only in prose cannot be rechecked when the inputs change, and the inputs
are about to change: run-to-run noise went from 0.0539 to 0.0000, so the
sd of 0.0547 that produced that MDE has to be re-measured.

scipy is not installed in this environment (it is why 12 tests cannot
run), so the two quantile functions are implemented here from the
standard series. `src/tests/test_power_analysis.py` reproduces the known
0.0545 from sd = 0.0547, n = 10 before anything else is trusted.

    python3 experiments/power_analysis.py                  # the table
    python3 experiments/power_analysis.py --sd 0.0547 --n 10
"""
from __future__ import annotations

import argparse
import math

# ---------------------------------------------------------------------
# Quantiles, without scipy. Both are standard; both are checked against
# published table values in the tests.
# ---------------------------------------------------------------------


def _gammainc_p(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x). Series + continued
    fraction, the usual split at x < a+1 for convergence."""
    if x <= 0:
        return 0.0
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        n = a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    # Continued fraction for Q(a, x) = 1 - P(a, x), modified Lentz.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return 1.0 - q


def chi2_cdf(x: float, df: int) -> float:
    return _gammainc_p(df / 2.0, x / 2.0)


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(x: float, df: int) -> float:
    half = 0.5 * _betai(df / 2.0, 0.5, df / (df + x * x))
    return 1.0 - half if x > 0 else half


def _invert(cdf, p: float, lo: float, hi: float) -> float:
    """Bisection. Deliberately simple: these are called a handful of
    times, so clarity beats Newton."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_ppf(p: float, df: int) -> float:
    return _invert(lambda v: chi2_cdf(v, df), p, 1e-12, 1e4)


def t_ppf(p: float, df: int) -> float:
    return _invert(lambda v: t_cdf(v, df), p, -1e3, 1e3)


# ---------------------------------------------------------------------
# What the project actually asks.
# ---------------------------------------------------------------------


def paired_mde(sd: float, n: int, power: float = 0.80,
               alpha: float = 0.05) -> float:
    """Smallest paired difference detectable at `power`, two-sided.

    The normal-approximation form, which is what reproduces the 0.0545
    already in docs/TODO.md from sd = 0.0547 at n = 10:
        MDE = (t_{1-alpha/2, n-1} + t_{power, n-1}) * sd / sqrt(n)
    """
    if n < 2:
        raise ValueError(f"need at least 2 pairs, got {n}")
    df = n - 1
    return (t_ppf(1 - alpha / 2, df) + t_ppf(power, df)) * sd / math.sqrt(n)


def sigma_ci(sd: float, n: int, conf: float = 0.95):
    """(low, high) for the TRUE sd given a measured `sd` from n values.

    This is the question "will 2 seeds do?" really asks. The interval is
    the chi-square one: sd * sqrt(df / chi2_{1-a/2}) .. sd * sqrt(df / chi2_{a/2}).
    """
    if n < 2:
        raise ValueError(f"need at least 2 values, got {n}")
    df = n - 1
    a = 1.0 - conf
    return (sd * math.sqrt(df / chi2_ppf(1 - a / 2, df)),
            sd * math.sqrt(df / chi2_ppf(a / 2, df)))


def seeds_needed(sd: float, effect: float, power: float = 0.80,
                 alpha: float = 0.05, cap: int = 2000):
    """Smallest n whose MDE is at or below `effect`. None past `cap`."""
    for n in range(2, cap + 1):
        if paired_mde(sd, n, power, alpha) <= effect:
            return n
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sd", type=float, default=0.0547,
                    help="sd of the paired per-seed differences. The "
                         "default 0.0547 is the RETIRED pre-fix value, kept "
                         "so the anchor check still runs. The current "
                         "measured value is 0.0398 (budget-matched, n=10, "
                         "verify_detector_cohort.arm_contrast).")
    ap.add_argument("--n", type=int, default=10,
                    help="number of seed pairs it was measured from")
    ap.add_argument("--effect", type=float, default=0.0142,
                    help="the effect under test. 0.0142 is the RETIRED "
                         "pre-fix estimate; the current measured effect is "
                         "-0.0013 (budget-matched, n=10).")
    ap.add_argument("--minutes-per-cell", type=float, default=68.2,
                    help="measured wall clock per cell "
                         "(total_time_seconds, median 67.5 over 152 cells)")
    a = ap.parse_args()

    print("ANCHOR (frozen historical check: the retired pre-fix analysis)")
    print("   sd=%.4f n=%d  ->  MDE at 80%% power = %.4f  (expected 0.0545)"
          % (a.sd, a.n, paired_mde(a.sd, a.n)))
    need = paired_mde(a.sd, a.n)
    print("   %s\n" % ("OK" if abs(need - 0.0545) < 5e-4 else "MISMATCH"))

    print("TO DETECT %.4f AT 80%% POWER you need sd at or below %.4f"
          % (a.effect, a.effect / (paired_mde(1.0, a.n))))
    print("   (at n=%d; the current belief is sd=%.4f, i.e. %.1fx too big)\n"
          % (a.n, a.sd, a.sd / (a.effect / paired_mde(1.0, a.n))))

    print("HOW WELL A FEW SEEDS PIN DOWN THE TRUE SD")
    print("   %-6s %-4s %-26s %s" % ("seeds", "df", "95% CI for true sd",
                                     "hours (2 arms)"))
    for n in (2, 3, 4, 5, 10):
        lo, hi = sigma_ci(1.0, n)
        print("   %-6d %-4d %.2fx to %5.2fx the measured sd   %5.1f"
              % (n, n - 1, lo, hi, n * 2 * a.minutes_per_cell / 60))
    print()
    print("Read the CI column as: measure sd = s from n seeds, and the TRUE")
    print("sd could be anywhere in that range. At n=2 the upper end is ~32x,")
    print("so a small reading proves nothing. A LARGE reading still rules")
    print("the effect out, which is why 2 seeds is a screen, not a verdict.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
