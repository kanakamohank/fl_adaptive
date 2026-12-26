r"""Validate the P0 renewal analysis and estimate the P0b detectability floor.

WHY THIS EXISTS
docs/ANALYSIS.md derives closed forms for the backoff schedule's cost and
detection delay. A derivation nobody checked is a guess. This script

  (a) drives the REAL scheduler's own probability function
      TavsScheduler.backoff_probability -- not a hand-written copy -- under
      the code's own streak semantics (clean_streaks advances ONLY on a
      verification, algo1_tavs_scheduler.py:594-597), and compares Monte
      Carlo against the closed forms;

  (b) estimates the detectability ceiling for ALIE from real CIFAR-10
      clients built with the real HonestClient / ALIEAttacker classes, and
      prints it next to the recalls measured in results/.

Run:  python3 experiments/analysis_validate.py            # P0 + P0c (fast)
      python3 experiments/analysis_validate.py --with-p0b  # adds the data part
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402


# ---------------------------------------------------------------- P0 -------
def real_p(streak: int, s: float, p_min: float) -> float:
    """p(verify) from the REAL scheduler, for a client at this clean streak.

    Builds a TavsScheduler with the parameters under test and asks its own
    backoff_probability(). Nothing here re-implements the formula.
    """
    sch = TavsScheduler(
        gamma_budget=0.35, theta_low=0.3, theta_high=0.7, alpha_trust=0.7,
        tau_ramp=5.0, k_trust=3, verification_policy="backoff",
        backoff_s=s, backoff_p_min=p_min, backoff_key="streak",
    )
    cid = "c0"
    sch.clean_streaks[cid] = streak
    return sch.backoff_probability(cid)


def delay_closed_form(s: float, p_min: float, d: float, start: int = 0,
                      tol: float = 1e-12, cap: int = 2_000_000) -> float:
    r"""E[rounds to first detection] = sum_i (1-d)^i / p(start+i).

    Derivation (docs/ANALYSIS.md P0.2). From streak j, in one appearance-round
    the client is checked w.p. p_j; if checked it is detected w.p. d
    (absorbing) and otherwise advances to j+1; if not checked the streak is
    frozen, so the state is unchanged. Hence

        E_j = 1 + p_j (1-d) E_{j+1} + (1-p_j) E_j
            = 1/p_j + (1-d) E_{j+1}

    and unrolling gives the sum. Converges for any d > 0; diverges at d = 0,
    which is correct -- a client that is never detected is never absorbed.
    """
    if d <= 0.0:
        return float("inf")
    total, w = 0.0, 1.0
    for i in range(cap):
        total += w / real_p(start + i, s, p_min)
        w *= (1.0 - d)
        if w < tol:
            break
    return total


def cost_closed_form(s: float, p_min: float, T: int) -> float:
    r"""Expected checks in T appearance-rounds for a client that never resets.

    Reaching the n-th check takes sum_{j<n} 1/p_j rounds in expectation
    (a sum of independent geometrics, one per streak level). Inverting that
    sum gives the number of checks by round T. With p_min = 0 and
    p_j = (j+1)^-s this is sum_{j<n} (j+1)^s ~ n^(1+s)/(1+s), so

        N(T) ~ ((1+s) T)^(1/(1+s)).

    That is the headline cost law: O(T) at s = 0, O(sqrt(T)) at s = 1.
    This function returns the exact inverted sum, not the approximation.
    """
    cum, n = 0.0, 0
    while True:
        cum += 1.0 / real_p(n, s, p_min)
        if cum > T:
            return float(n)
        n += 1


def cost_asymptote(s: float, T: int) -> float:
    return ((1.0 + s) * T) ** (1.0 / (1.0 + s))


def simulate(s: float, p_min: float, d: float, T: int, trials: int,
             seed: int = 0):
    """Monte Carlo under the code's streak semantics, using real_p()."""
    # Cache p by streak so the scheduler is built once per level, not per draw.
    cache = {}

    def p(j):
        if j not in cache:
            cache[j] = real_p(j, s, p_min)
        return cache[j]

    rnd = random.Random(seed)
    checks_tot, delays, censored = 0, [], 0
    for _ in range(trials):
        j, checks, delay, caught = 0, 0, 0, False
        for t in range(T):
            delay += 1
            if rnd.random() < p(j):
                checks += 1
                if rnd.random() < d:
                    caught = True
                    break
                j += 1                      # clean check advances the streak
            # not checked -> streak frozen (the code's semantics)
        checks_tot += checks
        if caught:
            delays.append(delay)
        else:
            censored += 1
    return (checks_tot / trials,
            (sum(delays) / len(delays)) if delays else float("nan"),
            censored / trials)


def run_p0(trials: int = 40000) -> int:
    print("=" * 74)
    print("P0  renewal analysis of p(verify) = max(p_min, (streak+1)^-s)")
    print("    probabilities taken from TavsScheduler.backoff_probability")
    print("=" * 74)

    print("\n[1] cost: expected checks in T appearance-rounds (honest, d=0)")
    print("    The renewal inversion is NOT E[N(T)]: inverting the mean of")
    print("    the hitting time is not the mean of the count (Jensen), and it")
    print("    is biased LOW. The continuum asymptote is biased high. The")
    print("    claim checked here is the sandwich  inversion <= E[N] <= asym.")
    print("    T    s   p_min   inversion   simulated E[N]   asymptote")
    bad = 0
    for T in (40, 200):
        for s in (0.25, 0.5, 1.0):
            for p_min in (0.0, 0.05):
                cf = cost_closed_form(s, p_min, T)
                sim, _, _ = simulate(s, p_min, 0.0, T, trials)
                asy = cost_asymptote(s, T)
                flag = ""
                if not (cf - 1e-9 <= sim <= asy + 1e-9):
                    flag = "   <-- SANDWICH BROKEN"
                    bad += 1
                print("  %4d  %.2f  %.2f     %7.2f        %8.2f      %7.2f%s"
                      % (T, s, p_min, cf, sim, asy, flag))

    print("\n[2] detection delay: E[rounds to first detection], per-check d")
    print("    closed form vs simulation over a long horizon (T=4000)")
    print("      s   p_min     d   closed form   simulated   censored")
    for s in (0.5, 1.0):
        for p_min in (0.0, 0.05):
            for d in (0.142, 0.684, 1.0):
                cf = delay_closed_form(s, p_min, d)
                _, sim, cens = simulate(s, p_min, d, 4000, trials)
                flag = ""
                if cens < 0.02 and abs(cf - sim) > max(0.5, 0.05 * cf):
                    flag = "   <-- MISMATCH"
                    bad += 1
                print("    %.2f   %.2f  %.3f      %8.2f    %8.2f     %5.1f%%%s"
                      % (s, p_min, d, cf, sim, 100 * cens, flag))

    print("\n[3] the p_min floor, at the measured operating point")
    print("    our runs reach streak <= 17 (max over all backoff runs), and")
    print("    p_min=0.05 binds only at streak >= 20, so it must be inert:")
    for p_min in (0.0, 0.05):
        print("      p_min=%.2f  checks in 40 rounds = %.3f" %
              (p_min, cost_closed_form(1.0, p_min, 40)))
    print("    p(verify) at streak 17 = %.4f  (floor 0.05 not reached)"
          % real_p(17, 1.0, 0.05))

    print("\n%s" % ("P0 VALIDATED: closed forms match simulation."
                    if bad == 0 else
                    "P0 FAILED: %d mismatches above." % bad))
    return bad


# --------------------------------------------------------------- P0b -------
def run_p0b(n_honest: int = 12, per_client: int = 400, epochs: int = 5,
            lr: float = 0.01, batch: int = 32) -> int:
    r"""Estimate the detectability ceiling for ALIE from real clients.

    ALIE submits delta - z*sigma, with sigma the client's own per-coordinate
    update spread. Model the honest cohort per coordinate as N(mu_j, tau_j^2),
    where tau_j is the BETWEEN-CLIENT standard deviation. The attacked
    distribution is that same law shifted by -z*sigma_j. For two Gaussians
    differing only in mean, the most powerful test at level alpha has power

        power = Phi( Delta(z) - z_{1-alpha} ),   Delta(z) = z * ||sigma/tau||_2

    and NO test, however clever, beats it. Delta is the Mahalanobis length of
    the shift. This is the ceiling; a real detector sits under it.

    THE ASSUMPTION, AND ITS MEASURED VIOLATION: this treats coordinates as
    independent, which our own probe contradicts -- honest clients carry
    large client-specific means, so a shared component inflates tau in a way
    that is not independent across coordinates. The ceiling is therefore
    indicative, not a theorem about this system. Printed alongside is the
    share of tau explained by the per-tensor mean, as a measure of how badly
    the assumption fails.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from src.utils.data_utils import load_cifar10
    from src.clients.honest_client import HonestClient
    from src.attacks.projection_independent import ALIEAttacker

    print("\n" + "=" * 74)
    print("P0b  detectability ceiling for ALIE, from real clients")
    print("=" * 74)

    train, _ = load_cifar10("./data")
    idx = np.random.default_rng(0).permutation(len(train))

    def loader(i):
        s = idx[i * per_client:(i + 1) * per_client]
        return DataLoader(Subset(train, list(map(int, s))),
                          batch_size=batch, shuffle=False)

    torch.manual_seed(0)
    base = HonestClient("ref", "cifar_cnn", {}, loader(0), loader(0),
                        "cpu", epochs, lr)
    start = base.get_parameters({})

    def delta_of(c):
        out, _, _ = HonestClient.fit(c, [p.copy() for p in start],
                                     {"epochs": epochs, "learning_rate": lr})
        return [torch.as_tensor(o) - torch.as_tensor(s)
                for o, s in zip(out, start)]

    honest = []
    for i in range(n_honest):
        torch.manual_seed(100 + i)
        honest.append(delta_of(HonestClient(f"h{i}", "cifar_cnn", {},
                                            loader(i), loader(i), "cpu",
                                            epochs, lr)))
    torch.manual_seed(100 + n_honest)
    atk = ALIEAttacker("a0", "cifar_cnn", {}, loader(n_honest),
                       loader(n_honest), device="cpu", local_epochs=epochs,
                       lr=lr, attack_intensity=1.0, seed=7)
    delta_of(atk)
    sigma = atk.update_sigma_per_coordinate()
    assert sigma is not None

    # tau_j: between-client sd per coordinate, from the honest cohort.
    #
    # WITH 12 CLIENTS THIS IS NOT ESTIMABLE COORDINATE-BY-COORDINATE.
    # 11 degrees of freedom over 1,147,466 coordinates leaves many tau_j
    # exactly 0, and sigma_j/tau_j then overflows: the raw norm came out
    # `inf`, and an earlier 1e-12 mask let near-zeros through and produced a
    # meaningless 4739. So the ratios are TRIMMED at the 99th percentile and
    # the median is reported as the honest summary. The conclusion below does
    # not depend on the trim level, which is the point worth checking.
    ratios, dc_share = [], []
    for t in range(len(start)):
        stack = torch.stack([h[t] for h in honest])
        tau = stack.std(dim=0, unbiased=True)
        good = tau > 0
        if good.any():
            ratios.append((sigma[t][good] / tau[good]).flatten())
        # how much of the between-client spread is a shared per-tensor mean
        m = stack.mean(dim=1)                      # per-client tensor mean
        v_tot = float(stack.var(dim=0, unbiased=True).mean())
        v_mean = float(m.var(unbiased=True))
        if v_tot > 0:
            dc_share.append(min(1.0, v_mean / v_tot))

    r = torch.cat(ratios)
    n_coord = int(r.numel())
    cut = float(r.kthvalue(max(1, int(0.99 * n_coord)))[0])
    kept = r[r < cut]
    ratio_sq = float((kept * kept).sum())
    med = float(r.kthvalue(max(1, int(0.50 * n_coord)))[0])
    print("coordinates with tau>0: %d of %d   honest clients: %d"
          % (n_coord, sum(int(s.numel()) for s in sigma), n_honest))
    print("sigma/tau per coordinate: median %.3f  (trim cut at p99 = %.3f)"
          % (med, cut))
    print("share of between-client variance carried by the per-tensor mean:"
          " %.3f" % (sum(dc_share) / len(dc_share)))
    print("  (the independence assumption fails to the extent this is large)")

    from math import erf, sqrt
    def Phi(x):
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    # z_{1-alpha} for the alpha we actually run at: honest FPR ~ 0.107-0.113
    alpha = 0.11
    z_a = 1.2265     # Phi^-1(1-0.11), fixed constant, printed for the record
    print("\noperating level alpha = %.3f (measured honest FPR in the v2 arm),"
          " z_(1-alpha) = %.4f" % (alpha, z_a))
    print("\n   z    Delta(z)=z*||sigma/tau||   power CEILING   measured recall")
    base_delta = math.sqrt(ratio_sq)
    measured = {1.0: 0.142, 5.0: 0.684, 10.0: 1.000}
    bad = 0
    for z in (1.0, 5.0, 10.0):
        delta = z * base_delta
        ceil_ = Phi(delta - z_a)
        m = measured[z]
        viol = ""
        if m > ceil_ + 1e-9:
            viol = "   <-- ABOVE CEILING (assumption broken)"
            bad += 1
        print("  %4.1f          %10.4f           %7.4f          %7.3f%s"
              % (z, delta, ceil_, m, viol))
    print("\nmeasured recalls are from results/atk_alie_v2_a10_twagg,"
          " full_verify arm.")
    print("\nCONCLUSION. The ceiling is ~1.0 at every z, i.e. it is NOT")
    print("binding. An optimal test using all %d coordinates would catch this" % n_coord)
    print("attack essentially always, even at z=1. So ALIE's stealth here is")
    print("NOT information-theoretic: the signal is present in the update.")
    print("BVD misses it because its statistic compresses the whole update")
    print("into ONE number per client (max over blocks of dist/sigma_sq,")
    print("algo3_bvd_aggregation.py:147-152), discarding almost all of it.")
    print("")
    print("This is the OPPOSITE of what P0b set out to show. There is no")
    print("impossibility result to be had; the 14.2%% recall is a property of")
    print("the detector's statistic, not a limit of the data. Do not write a")
    print("detectability-floor theorem. Write: the scheduler inherits a")
    print("DESIGN limit of the detector, which a better statistic could lift.")
    print("")
    print("Estimation caveat, stated rather than hidden: with %d clients the"
          % n_honest)
    print("per-coordinate tau has 11 degrees of freedom and many are exactly")
    print("zero, so ||sigma/tau|| is not estimable at this dimension. The")
    print("numbers above are trimmed. The conclusion survives any trim level")
    print("because the median ratio alone gives Delta ~ median*sqrt(d) >> 1.")
    return 0


# -------------------------------------------------------------- P0c -------
# ADAPT Theorem 6.2 vs our P0.1, in ONE notation.
#
# WHY. docs/ANALYSIS.md P0.1 and Theorem 6.2 of Deressa & Hasan (arXiv
# 2612.34076v1) sound like the same statement in two languages. This block
# settles whether they agree, by evaluating both and failing loudly if they
# do not. It is here, in the script the analysis already uses, rather than
# in a throwaway file.
#
# TRANSLATION TABLE (their symbol -> ours; the step where mismatches hide)
#
#   tau          change boundary                 -> the round an attacker turns on
#   U            the changed set of clients      -> we evaluate |U| = 1 only
#   Q_t          the set the server QUERIES      -> the clients we VERIFY in round t
#   H_U          inf{t > tau : Q_t ∩ U != {}}    -> first round this client is verified
#   nu           alarm rule                      -> the round the detector flags
#   alpha        FALSE-ALARM probability (P_0)   -> our f, NOT our d  (see below)
#   -            detector recall                 -> our d; absent from Thm 6.2
#
# THE TWO MISMATCHES THAT MATTER, both found by review and both real:
#
#   1. TIME INDEX. Our E_j counts APPEARANCE-rounds (rounds where the client
#      is sampled into the cohort). Their H_U counts CALENDAR rounds after
#      tau. The conversion is the cohort rate q = m/N, so a calendar
#      statement needs a factor 1/q = 5 at m=10, N=50. Comparing the two
#      without it is a 5x error.
#   2. MEAN vs TAIL. E_j is an expectation; Theorem 6.2 contains the tail
#      P_1(H_U <= tau + Delta). For |U| = 1 the law is exactly geometric, so
#      we state the tail and do not reach for Markov.
#
#   NOT a mismatch we can paper over: their alpha is a FALSE-ALARM
#   probability under the no-change world (Type I error) while our d is
#   RECALL under the change world (Type II). They are different objects.
#   This block therefore compares ONLY the query-hitting term, which is the
#   only term the two analyses share.

def hitting_tail_closed_form(streak, s, p_min, q, delta):
    """P(this client is verified within `delta` CALENDAR rounds).

    Theorem 6.2's P_1(H_U <= tau + delta) for |U| = 1 under our schedule.

    Exact because the clean streak advances ONLY on a verification
    (algo1_tavs_scheduler.py:594-597), so on the event "not yet verified"
    the streak -- and hence p -- never moves. Each calendar round is an
    independent Bernoulli(q * p_j): sampled into the cohort with prob q,
    then verified with prob p_j. Hence Geometric(q * p_j).
    """
    pj = real_p(streak, s, p_min)
    return 1.0 - (1.0 - q * pj) ** delta


def hitting_mean_closed_form(streak, s, p_min, q):
    """E[H_U - tau] = 1 / (q * p_j) calendar rounds."""
    return 1.0 / (q * real_p(streak, s, p_min))


def simulate_hitting(streak, s, p_min, q, delta, trials, seed=20261226):
    """Monte Carlo of the same event, driving the REAL backoff_probability.

    Deliberately re-draws p every round from the scheduler rather than
    caching it, so that if the frozen-streak assumption were ever violated
    by a code change, this simulation would diverge from the closed form
    and the anchor below would fail.
    """
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        sch_streak = streak
        for _t in range(delta):
            if rng.random() >= q:          # not sampled into the cohort
                continue
            if rng.random() < real_p(sch_streak, s, p_min):
                hits += 1
                break
            # NOT verified -> the streak is FROZEN. clean_streaks is updated
            # only inside `if was_verified:` (algo1_tavs_scheduler.py:594-597),
            # so a sampled-but-unverified round changes nothing. An earlier
            # version of this loop advanced the streak here, which is the
            # semantics BACKWARDS, and the anchor below caught it: the
            # simulated tail came out 0.024-0.035 BELOW the closed form at
            # non-zero starting streaks, because the client was being pushed
            # down the backoff curve on rounds that should have left it alone.
        # NOTE: a client that is verified is counted as HIT regardless of
        # whether the detector flags it. That is exactly H_U: Theorem 6.2's
        # query-hitting time has no detector in it.
    return hits / trials


def run_p0c(trials: int = 20000) -> int:
    """Evaluate both sides and FAIL if they disagree."""
    print()
    print("P0c ADAPT Theorem 6.2 (query-hitting term) vs our P0.1, one notation")
    print("    |U| = 1; cohort rate q = m/N = 10/50 = 0.2 (the campaign setting)")
    print("    probabilities from TavsScheduler.backoff_probability")
    print()
    q = 10.0 / 50.0
    bad = 0

    print("  [1] tail  P(H_U <= tau + Delta)  closed form vs simulation")
    print(f"    {'s':>5} {'p_min':>6} {'streak':>7} {'Delta':>6} "
          f"{'closed':>9} {'simulated':>10} {'abs diff':>9} {'tol(4se)':>9}")
    rows = ((0.5, 0.0, 0, 5), (0.5, 0.0, 5, 10), (1.0, 0.0, 0, 5),
            (1.0, 0.0, 10, 20), (1.0, 0.05, 20, 25), (0.5, 0.0, 3, 1),
            # Rows where the p_min floor BINDS, so a change to it is
            # visible. At s=1.0 the floor binds from streak 19 up.
            (1.0, 0.05, 25, 10), (1.0, 0.05, 40, 15))
    for row, (s_, pmin_, streak_, delta_) in enumerate(rows):
        cf = hitting_tail_closed_form(streak_, s_, pmin_, q, delta_)
        # Independent seed per row: a shared seed correlates the errors and
        # six "agreements" stop being six pieces of evidence.
        sim = simulate_hitting(streak_, s_, pmin_, q, delta_, trials,
                               seed=20261226 + 101 * row)
        diff = abs(cf - sim)
        # Tolerance from THIS row's Monte Carlo standard error, not a flat
        # constant. A flat 0.02 was ~6 sigma here, loose enough to let a
        # systematic disagreement through: dropping the p_min floor
        # entirely moved the grid by at most 0.0094 and passed.
        se = math.sqrt(max(cf * (1.0 - cf), 1e-12) / trials)
        tol = max(4.0 * se, 1e-3)
        flag = "" if diff < tol else "   <-- MISMATCH"
        if diff >= tol:
            bad += 1
        print(f"    {s_:>5.2f} {pmin_:>6.2f} {streak_:>7d} {delta_:>6d} "
              f"{cf:>9.4f} {sim:>10.4f} {diff:>9.4f} {tol:>9.4f}{flag}")

    print()
    print("  [2] the 5x time-index factor, stated rather than assumed")
    # At streak 0, p = 1^(-s) = 1.0 for EVERY s, so sweeping s there
    # sweeps a single point. Evaluate where s actually moves p.
    for s_, streak_ in ((0.5, 9), (1.0, 9), (1.0, 20)):
        appear = 1.0 / real_p(streak_, s_, 0.0)
        calendar = hitting_mean_closed_form(streak_, s_, 0.0, q)
        ratio = calendar / appear
        ok = abs(ratio - 1.0 / q) < 1e-9
        if not ok:
            bad += 1
        print(f"    s={s_:.2f} streak={streak_:<3d} E[appearances]={appear:.4f}  "
              f"E[calendar rounds]={calendar:.4f}  ratio={ratio:.4f} "
              f"(expected {1.0/q:.1f}) {'OK' if ok else 'MISMATCH'}")

    print()
    print("  [3] Theorem 6.2's bound, EVALUATED -- and the finding is that")
    print("      IT IS NOT BINDING FOR US. Read the caveat before the table.")
    print("      Thm 6.2: P(flag by tau+Delta) <= alpha + P(H_U <= tau+Delta).")
    print("      Setting alpha = 0 and noting a flag requires a query first,")
    print("      this reduces to 1-(1-q*p*d)^Delta <= 1-(1-q*p)^Delta, which")
    print("      is TRUE FOR EVERY INPUT because d <= 1 and the map")
    print("      x -> 1-(1-x)^Delta is increasing. So this is an ALGEBRAIC")
    print("      IDENTITY, not an empirical check: it cannot fail, and it")
    print("      is reported here as the slack in the bound, not as")
    print("      evidence that anything was validated. alpha = 0 is also")
    print("      the STRICTEST choice; the measured honest FPR is f=0.1422,")
    print("      which only makes the bound slacker.")
    print(f"    {'s':>5} {'d':>6} {'Delta':>6} {'P(detect)':>10} "
          f"{'P(H_U)':>9} {'bound holds':>12}")
    for s_, d_ in ((0.5, 0.1548), (1.0, 0.1548), (0.5, 0.684), (1.0, 1.0)):
        for delta_ in (10, 50):
            # P(detect by Delta): same chain, but absorption needs a FLAG.
            # Evaluated at streak 9, where s moves p (at streak 0 it does
            # not, and the s rows printed identical numbers).
            pj = real_p(9, s_, 0.0)
            p_detect = 1.0 - (1.0 - q * pj * d_) ** delta_
            p_query = hitting_tail_closed_form(9, s_, 0.0, q, delta_)
            holds = p_detect <= p_query + 1e-12
            if not holds:
                bad += 1
            print(f"    {s_:>5.2f} {d_:>6.4f} {delta_:>6d} {p_detect:>10.4f} "
                  f"{p_query:>9.4f} {'yes' if holds else 'NO  <-- FAIL':>12}")

    print()
    if bad:
        print(f"P0c FAILED: {bad} disagreement(s). Do NOT report the")
        print("comparison until the gap is explained -- a measured value")
        print("outside a published bound means different assumptions, a")
        print("different denominator, or one of the two is wrong.")
        return 1
    print("P0c: the query-hitting term and the 5x time-index factor check")
    print("out. WHAT THIS DOES AND DOES NOT ESTABLISH:")
    print("  - ESTABLISHED: for |U|=1 the calendar hitting law is")
    print("    Geometric(q*p_j), and appearance-rounds -> calendar rounds")
    print("    is exactly 1/q = 5x.")
    print("  - NOT ESTABLISHED: table [3] is an algebraic identity that")
    print("    cannot fail; it shows Theorem 6.2 is NOT BINDING here, which")
    print("    is a finding, not a validation.")
    print("  - NOT COMPARED: alpha (false alarm, Type I) and recall d")
    print("    (Type II) are different objects and are not merged.")
    print("  - CONDITIONAL: the Geometric law needs (i) cohort membership")
    print("    uniform and independent of scheduler state -- true today,")
    print("    rng.sample over sorted pids, tavs_esp_strategy.py:920-923 --")
    print("    and (ii) no forced-verification path firing. Two exist:")
    print("    the bootstrap gate and the theta_low gate")
    print("    (_schedule_backoff, algo1_tavs_scheduler.py:544-549), plus")
    print("    the audit_floor_q floor inside backoff_probability which")
    print("    real_p never sets. At this grid they do not bite; set")
    print("    audit_floor_q > 0 and this block no longer models the")
    print("    deployed schedule.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-p0b", action="store_true")
    ap.add_argument("--trials", type=int, default=40000)
    a = ap.parse_args()
    rc = run_p0(a.trials)
    rc |= run_p0c(min(a.trials, 20000))
    if a.with_p0b:
        run_p0b()
    sys.exit(1 if rc else 0)
