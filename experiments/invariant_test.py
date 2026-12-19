r"""Does backoff beat a fixed rate at matched cost? (the reviewer's point 2)

THE CLAIM UNDER TEST
A reviewer argued that for an on-off adversary -- behave honestly until
appearance T, then defect -- backoff buys nothing over a fixed rate:

    backoff:     cost ~ T^(1/(1+s)),  delay ~ T^(s/(1+s))/d   =>  product ~ T/d
    fixed rate:  cost ~ pT,           delay ~ 1/(pd)          =>  product ~ T/d

with `s` cancelling. If that holds, the thesis's headline mechanism does
not improve the worst case, and the honest result is a negative one.

This script tests it numerically against the REAL schedule -- probabilities
come from TavsScheduler.backoff_probability, and the delay uses the exact
renewal formula validated in docs/ANALYSIS.md P0.1, not the asymptote. It
compares at MATCHED COST, which is the only comparison that means anything.

Run:  python3 experiments/invariant_test.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402

_CACHE = {}


def p_backoff(streak, s, p_min, q=0.0):
    """p(verify) from the real scheduler at this clean streak."""
    key = (streak, s, p_min, q)
    if key not in _CACHE:
        sch = TavsScheduler(
            gamma_budget=0.35, theta_low=0.3, theta_high=0.7, alpha_trust=0.7,
            tau_ramp=5.0, k_trust=3, verification_policy="backoff",
            backoff_s=s, backoff_p_min=p_min, backoff_key="streak",
            audit_floor_q=q)
        sch.clean_streaks["c"] = streak
        _CACHE[key] = sch.backoff_probability("c")
    return _CACHE[key]


def honest_cost(s, p_min, T, q=0.0):
    r"""Expected checks an honest client pays over T appearance-rounds.

    Exact under the code's semantics: the streak advances only on a check,
    so reaching the n-th check takes sum_{j<n} 1/p_j appearances. Returns
    the fractional crossing point rather than the integer count, so the
    cost axis is continuous enough to match a fixed rate against.
    """
    cum, n = 0.0, 0
    while True:
        step = 1.0 / p_backoff(n, s, p_min, q)
        if cum + step > T:
            return n + (T - cum) / step
        cum += step
        n += 1


def delay_backoff(streak, s, p_min, d, q=0.0, tol=1e-12, cap=5_000_000):
    r"""E[appearance-rounds to detection] from this streak, per P0.1.

        E_j = sum_i (1-d)^i / p(j+i)

    Note this ALREADY includes the reviewer's "the streak keeps growing
    while checks miss" effect: p(j+i) decays as i grows. Our own exact
    formula therefore makes backoff look worse than his sketch, not better.
    """
    if d <= 0.0:
        return float("inf")
    total, w = 0.0, 1.0
    for i in range(cap):
        total += w / p_backoff(streak + i, s, p_min, q)
        w *= (1.0 - d)
        if w < tol:
            break
    return total


def delay_with_resets(streak, s, p_min, d, r, q=0.0, tol=1e-14, cap=5_000_000):
    r"""E[appearance-rounds to first detection] when the streak can RESET.

    delay_backoff assumes the streak only ever advances, which is the chain
    with no false positives. The real scheduler resets it whenever the
    detector fires or the behaviour score falls below the cutoff
    (algo1_tavs_scheduler.py:489). With r = P(reset | checked, not
    detected), the recurrence from streak j is

        E_j = 1/p(j) + (1-d)[(1-r) E_{j+1} + r E_0]

    i.e. wait Geometric(p(j)) for the check, then either absorb with
    probability d, drop back to streak 0 with probability (1-d)r, or
    advance with probability (1-d)(1-r). Writing b = (1-d)(1-r) and
    unrolling gives E_0 = S + (1-d) r E_0 / (1-b) with S = sum_i b^i / p(i),
    and since (1-b) - (1-d)r = d exactly,

        E_0 = S * (1-b) / d

    At r = 0 this reduces to delay_backoff, as it must.

    WHICH r TO USE. The honest-client reset rate sets the arm's COST; the
    ATTACKER's reset rate sets this delay, and the two differ. Before its
    first flag an attacker is by definition unflagged, so in these runs its
    measured score-based reset rate is 0.000 -- it slides down the backoff
    curve unimpeded while honest false positives inflate the budget. Using
    the honest r here is the error that made an earlier comparison predict
    backoff would win when it loses.

    Only implemented from streak 0 for r > 0: the E_0 term couples every
    state, so a non-zero starting streak needs the full linear solve.
    """
    if d <= 0.0:
        return float("inf")
    if r <= 0.0:
        return delay_backoff(streak, s, p_min, d, q=q, tol=tol, cap=cap)
    b = (1.0 - d) * (1.0 - r)

    def _series(j0):
        total, w = 0.0, 1.0
        for i in range(cap):
            total += w / p_backoff(j0 + i, s, p_min, q)
            w *= b
            if w < tol:
                break
        return total

    e0 = _series(0) * (1.0 - b) / d
    if streak == 0:
        return e0
    # Any streak, not just 0. Once E_0 is known, c = (1-d) r E_0 is a
    # constant, so the same unrolling applies from j:
    #     E_j = sum_i b^i / p(j+i) + c/(1-b)
    # An earlier version raised NotImplementedError here, on the view that
    # the E_0 term made a non-zero start intractable. It does not: E_0 is
    # the only unknown and it is already solved. This matters because an
    # on-off adversary defects at a NON-ZERO streak, which is the case the
    # threat model cares about most.
    return _series(streak) + (1.0 - d) * r * e0 / (1.0 - b)


def match_fixed_rate(cost, T):
    """The fixed rate p whose expected cost over T equals `cost`."""
    return min(1.0, max(1e-9, cost / T))


def main():
    print("=" * 78)
    print("COST x WORST-CASE DELAY, backoff vs matched-cost fixed rate")
    print("on-off adversary: behaves honestly for T appearances, then defects")
    print("probabilities from the real TavsScheduler; delay from P0.1 exact")
    print("=" * 78)

    for d in (0.9, 0.5, 0.211, 0.142):
        print(f"\n--- detector per-check detection probability d = {d} ---")
        print("  T      s   backoff cost  backoff delay   product |"
              "  matched p   fixed delay   product |  ratio")
        for T in (100, 500, 2000):
            for s in (0.25, 0.5, 0.75, 1.0):
                c_b = honest_cost(s, 0.0, T)
                # at defect time the attacker's streak is its clean-check
                # count, which is exactly the honest cost it has accrued
                streak = int(round(c_b))
                dl_b = delay_backoff(streak, s, 0.0, d)
                prod_b = c_b * dl_b

                p = match_fixed_rate(c_b, T)
                dl_f = 1.0 / (p * d)
                prod_f = c_b * dl_f          # same cost by construction

                ratio = prod_b / prod_f
                flag = ""
                if ratio < 0.95:
                    flag = "  <- backoff WINS"
                elif ratio > 1.05:
                    flag = "  <- backoff LOSES"
                print("  %4d  %.2f   %10.2f   %12.2f  %8.0f |"
                      "  %8.4f   %11.2f  %8.0f |  %5.2f%s"
                      % (T, s, c_b, dl_b, prod_b, p, dl_f, prod_f, ratio, flag))

    print("\n" + "=" * 78)
    print("THE SAME TEST WITH THE P4 AUDIT FLOOR q")
    print("q caps worst-case delay at 1/(q*d). Does it make backoff win?")
    print("=" * 78)
    d, T = 0.211, 500
    print(f"  d = {d}, T = {T} appearance-rounds")
    print("     q      backoff cost  backoff delay |  fixed p for the SAME"
          " delay cap   its cost |  cheaper?")
    for q in (0.05, 0.1, 0.2):
        c_b = honest_cost(1.0, 0.0, T, q=q)
        streak = int(round(c_b))
        dl_b = delay_backoff(streak, 1.0, 0.0, d, q=q)
        # a fixed rate achieving the same delay needs p = 1/(delay*d)
        p_eq = 1.0 / (dl_b * d)
        c_f = p_eq * T
        print("  %5.2f   %11.2f   %12.2f |  %22.4f  %9.2f |  %s"
              % (q, c_b, dl_b, p_eq, c_f,
                 "fixed" if c_f < c_b else "backoff"))

    print("\n" + "=" * 78)
    print("WHERE BACKOFF ACTUALLY WINS: the attacker that defects EARLY")
    print("delay when the attacker defects at appearance t, d = 0.211,")
    print("backoff s=1.0 vs the fixed rate matched on cost at T=500")
    print("=" * 78)
    d, T, s = 0.211, 500, 1.0
    c_b = honest_cost(s, 0.0, T)
    p = match_fixed_rate(c_b, T)
    print("  matched cost %.2f checks -> fixed rate p = %.4f" % (c_b, p))
    print("  defect at t   streak   backoff delay   fixed delay   backoff/fixed")
    for t in (0, 1, 2, 5, 10, 25, 50, 100, 250, 500):
        streak = int(round(honest_cost(s, 0.0, t))) if t else 0
        dl_b = delay_backoff(streak, s, 0.0, d)
        dl_f = 1.0 / (p * d)
        print("  %11d   %6d   %13.2f   %11.2f   %13.2f"
              % (t, streak, dl_b, dl_f, dl_b / dl_f))




# ---------------------------------------------------------------------
# Corrections required by review: the configured floor, and the honest
# false-positive rate that resets clean streaks.
# ---------------------------------------------------------------------
def honest_phase(s, p_min, T, fpr, q=0.0, trials=20000, seed=0):
    r"""Simulate T appearance-rounds of an honest (or not-yet-defecting) client.

    Returns (mean checks paid, mean streak at the end).

    WHY THIS IS NOT THE CLOSED FORM. honest_cost() advances the streak on
    every check. The real scheduler resets it whenever the detector fires
    (algo1_tavs_scheduler.py:489), and the detector fires on honest clients
    at the measured false-positive rate of 0.107. With resets the chain has
    no simple inversion, so it is simulated -- still driving the real
    backoff_probability, never a reimplementation of it.

    The attacker in the on-off model is honest during this phase, so it
    suffers the same false positives. That matters: it arrives at its
    defection with a SHORTER streak than the no-FP model assumes, which is
    the opposite of the "long streak earned on purpose" story.
    """
    import random
    rnd = random.Random(seed)
    tot_c = tot_j = 0
    for _ in range(trials):
        j = c = 0
        for _t in range(T):
            if rnd.random() < p_backoff(j, s, p_min, q):
                c += 1
                j = 0 if rnd.random() < fpr else j + 1
        tot_c += c
        tot_j += j
    return tot_c / trials, tot_j / trials


def report_corrected():
    print("\n" + "=" * 78)
    print("CORRECTED GRID: configured p_min, and the honest false-positive rate")
    print("fpr = 0.107 is the measured honest flag rate (344/3202, v2 arm)")
    print("=" * 78)
    d = 0.211
    for T in (500, 2000):
        print(f"\n  T = {T} appearance-rounds, d = {d}")
        print("    s   p_min    fpr |   cost  streak  delay |  fixed p  delay | ratio")
        for s in (0.5, 1.0):
            for p_min in (0.0, 0.05):
                for fpr in (0.0, 0.107):
                    if fpr == 0.0:
                        c = honest_cost(s, p_min, T)
                        j = int(round(c))
                    else:
                        c, jf = honest_phase(s, p_min, T, fpr)
                        j = int(round(jf))
                    dl = delay_backoff(j, s, p_min, d)
                    p = match_fixed_rate(c, T)
                    dl_f = 1.0 / (p * d)
                    print("  %.2f    %.2f  %.3f | %6.2f  %6d %6.2f |  %7.4f %6.2f | %5.2f"
                          % (s, p_min, fpr, c, j, dl, p, dl_f, dl / dl_f))

    print("\n" + "=" * 78)
    print("DOES THE COST LAW T^(1/(1+s)) SURVIVE A NON-ZERO FALSE-POSITIVE RATE?")
    print("=" * 78)
    print("    s    fpr      T=250    T=500   T=1000   T=2000 | growth exponent")
    import math
    for s in (0.5, 1.0):
        for fpr in (0.0, 0.107):
            cs = []
            for T in (250, 500, 1000, 2000):
                if fpr == 0.0:
                    cs.append(honest_cost(s, 0.05, T))
                else:
                    cs.append(honest_phase(s, 0.05, T, fpr, trials=4000)[0])
            # fitted exponent from the endpoints
            expo = math.log(cs[-1] / cs[0]) / math.log(2000 / 250)
            print("  %.2f  %.3f   %8.2f %8.2f %8.2f %8.2f |  %.3f  (no-FP law: %.3f)"
                  % (s, fpr, *cs, expo, 1.0 / (1.0 + s)))


if __name__ == "__main__":
    main()
    report_corrected()


# ---------------------------------------------------------------------
# Review items 3 and 4: the correlated-misses band, and defect time as a
# free axis reported as a minimax AND under named priors.
# ---------------------------------------------------------------------
def delay_correlated(streak, s, p_min, q=0.0):
    r"""Delay under FULLY correlated misses, conditional on detectability.

    The independent model assumes each check is a fresh coin. A
    deterministic detector facing a fixed attack strategy is the opposite:
    if it cannot see this attacker it never can. The right caricature is
    that the client is detectable with probability d once and for all.

    Conditional on being detectable, the FIRST check catches it, so the
    delay is 1/p(streak) and does not depend on d at all. Conditional on
    being undetectable the delay is infinite under every policy, so the
    comparison is only meaningful conditional on detection -- and the d
    terms cancel from the ratio.

    The truth lies between this and delay_backoff(); report the band.
    """
    return 1.0 / p_backoff(streak, s, p_min, q)


def streak_at(s, p_min, t, fpr, q=0.0):
    """Expected clean streak after t honest appearance-rounds."""
    if t <= 0:
        return 0
    if fpr <= 0.0:
        return int(round(honest_cost(s, p_min, t, q)))
    return int(round(honest_phase(s, p_min, t, fpr, q, trials=4000)[1]))


def sweep_defect_time(s=1.0, p_min=0.05, fpr=0.107, d=0.211, T=500,
                      grid=(0, 5, 10, 25, 50, 100, 200, 350, 500)):
    r"""Ratio vs a matched-cost fixed rate, as a function of defect time.

    Cost is what an HONEST client costs over the whole horizon T -- that is
    what the defender pays, and it does not depend on when the attacker
    chooses to defect. The attacker then picks t. So this is a game: the
    defender picks s, the attacker picks t.
    """
    if fpr > 0.0:
        cost, _ = honest_phase(s, p_min, T, fpr)
    else:
        cost = honest_cost(s, p_min, T)
    p = match_fixed_rate(cost, T)
    rows = []
    for t in grid:
        j = streak_at(s, p_min, t, fpr)
        ind = delay_backoff(j, s, p_min, d) / (1.0 / (p * d))
        cor = delay_correlated(j, s, p_min) / (1.0 / p)
        rows.append((t, j, ind, cor))
    return cost, p, rows


def report_band_and_sweep():
    print("\n" + "=" * 78)
    print("REVIEW ITEM 3+4: correlated-misses BAND, defect time as a free axis")
    print("=" * 78)
    print("Cost is the honest client's cost over the whole horizon, so it does")
    print("not depend on when the attacker defects. The attacker then picks t.")

    for fpr in (0.0, 0.107):
        for s in (0.5, 1.0):
            cost, p, rows = sweep_defect_time(s=s, fpr=fpr)
            print(f"\n  s={s}  p_min=0.05  fpr={fpr}  d=0.211  T=500"
                  f"   | honest cost {cost:.2f} -> matched fixed p={p:.4f}")
            print("    defect t  streak |  ratio (independent)  ratio (correlated)"
                  "  |  BAND")
            for t, j, ind, cor in rows:
                lo, hi = min(ind, cor), max(ind, cor)
                mark = "backoff wins" if hi < 1.0 else (
                    "backoff loses" if lo > 1.0 else "straddles 1.0")
                print("    %8d  %6d |  %18.2f  %18.2f  |  %.2f-%.2f  %s"
                      % (t, j, ind, cor, lo, hi, mark))

            # minimax: the attacker picks the worst t for the defender
            worst_ind = max(r[2] for r in rows)
            worst_cor = max(r[3] for r in rows)
            print("    MINIMAX (attacker picks worst t): independent %.2f,"
                  "  correlated %.2f" % (worst_ind, worst_cor))

            # expectation under named priors over defect time
            import math
            for name, w in (
                ("immediate (t=0)", lambda t: 1.0 if t == 0 else 0.0),
                ("uniform over [0,T]", lambda t: 1.0),
                ("geometric, mean 50", lambda t: math.exp(-t / 50.0)),
                ("geometric, mean 200", lambda t: math.exp(-t / 200.0)),
            ):
                ws = [w(r[0]) for r in rows]
                tot = sum(ws)
                if tot <= 0:
                    continue
                ei = sum(wi * r[2] for wi, r in zip(ws, rows)) / tot
                ec = sum(wi * r[3] for wi, r in zip(ws, rows)) / tot
                print("    E[ratio | %-20s] independent %.2f,  correlated %.2f"
                      % (name, ei, ec))
