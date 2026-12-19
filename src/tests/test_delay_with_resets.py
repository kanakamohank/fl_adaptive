"""The reset-augmented hitting time, checked against simulation.

delay_backoff assumes the clean streak never resets. The real scheduler
resets it on a detector hit or a low behaviour score, which is a different
chain, not a perturbation: at the measured honest reset rate the expected
time to detection roughly halves. These tests pin the closed form against
Monte Carlo of the same chain, and pin the r=0 reduction.
"""
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments"))

from invariant_test import delay_backoff, delay_with_resets, p_backoff  # noqa: E402


def simulate_from(j0, s, p_min, d, r, trials=60000, seed=1):
    """Monte Carlo from a given starting streak."""
    rng = random.Random(seed)
    total = 0
    for _ in range(trials):
        j, t = j0, 0
        while True:
            p = p_backoff(j, s, p_min)
            t += 1
            while rng.random() >= p:
                t += 1
            if rng.random() < d:
                break
            j = 0 if rng.random() < r else j + 1
        total += t
    return total / trials


def simulate(s, p_min, d, r, trials=40000, seed=0):
    """Monte Carlo of the chain the closed form claims to solve."""
    rng = random.Random(seed)
    total = 0
    for _ in range(trials):
        j, t = 0, 0
        while True:
            p = p_backoff(j, s, p_min)
            t += 1
            while rng.random() >= p:
                t += 1
            if rng.random() < d:
                break
            j = 0 if rng.random() < r else j + 1
        total += t
    return total / trials


def test_reduces_to_delay_backoff_at_zero_reset_rate():
    for s, d in ((1.0, 0.163), (0.5, 0.3), (0.25, 0.9)):
        a = delay_with_resets(0, s, 0.05, d, 0.0)
        b = delay_backoff(0, s, 0.05, d)
        assert abs(a - b) < 1e-9, f"r=0 must reduce to delay_backoff; {a} vs {b}"


def test_matches_simulation_across_reset_rates():
    for s, d, r in ((1.0, 0.163, 0.23), (1.0, 0.5, 0.10),
                    (0.5, 0.3, 0.40), (1.0, 0.9, 0.05)):
        closed = delay_with_resets(0, s, 0.05, d, r)
        mc = simulate(s, 0.05, d, r)
        assert abs(closed - mc) / closed < 0.05, (
            f"s={s} d={d} r={r}: closed {closed:.3f} vs simulated {mc:.3f}")


def test_resets_shorten_the_expected_delay():
    """Resets keep the streak low, so checks stay frequent and detection
    comes sooner. Stated as a test because the intuition runs the other
    way -- a reset sounds like a setback."""
    base = delay_with_resets(0, 1.0, 0.05, 0.163, 0.0)
    for r in (0.05, 0.12, 0.23, 0.5):
        got = delay_with_resets(0, 1.0, 0.05, 0.163, r)
        assert got < base, f"r={r} should shorten the delay; {got} vs {base}"
        base = got


def test_undetectable_attacker_never_detected():
    assert delay_with_resets(0, 1.0, 0.05, 0.0, 0.2) == float("inf")


def test_nonzero_start_matches_simulation():
    """E_j = sum_i b^i/p(j+i) + c/(1-b) with c = (1-d) r E_0.

    An earlier version refused a non-zero streak, on the view that the E_0
    term made it intractable. It does not -- E_0 is the only unknown and is
    already solved. This is the case the threat model cares about most,
    because an on-off adversary defects at a non-zero streak.
    """
    for j, s, d, r in ((3, 1.0, 0.163, 0.23), (5, 1.0, 0.5, 0.1),
                       (2, 0.5, 0.3, 0.4), (10, 1.0, 0.163, 0.15)):
        closed = delay_with_resets(j, s, 0.05, d, r)
        mc = simulate_from(j, s, 0.05, d, r)
        assert abs(closed - mc) / closed < 0.05, (
            f"j={j} s={s} d={d} r={r}: closed {closed:.3f} vs sim {mc:.3f}")


def test_delay_rises_with_the_starting_streak():
    """A client that has already banked a streak is checked less often, so
    it takes longer to catch once it defects. The on-off adversary's whole
    strategy."""
    prev = delay_with_resets(0, 1.0, 0.05, 0.163, 0.15)
    for j in (1, 3, 5, 10, 20):
        got = delay_with_resets(j, 1.0, 0.05, 0.163, 0.15)
        assert got > prev, f"streak {j} should be slower to catch"
        prev = got


def test_geometric_identity_for_the_reset_chain():
    """E_0 = E[1/p(I)]/d with I ~ Geometric(continuation b). Gives the
    monotonicity in r as a proof rather than a spot check: more resets mean
    smaller b, so I is stochastically smaller, and 1/p is increasing."""
    for s, d, r in ((1.0, 0.163, 0.23), (0.5, 0.3, 0.4), (1.0, 0.9, 0.05)):
        b = (1 - d) * (1 - r)
        exp, w = 0.0, 1.0
        for i in range(500000):
            exp += (1 - b) * w / p_backoff(i, s, 0.05)
            w *= b
            if w < 1e-15:
                break
        assert abs(exp / d - delay_with_resets(0, s, 0.05, d, r)) < 1e-9


def test_constant_rate_makes_the_reset_rate_irrelevant():
    """With p constant, E_0 = 1/(p*d) whatever r is -- the sanity check that
    the r-dependence comes entirely from p being non-constant.

    p is made constant with the FLOOR, not with s=0: the scheduler rejects
    s=0 outright, so a test written that way checks nothing real.
    """
    d = 0.163
    # Only p_min = 1.0 gives a genuinely constant rate. At p_min = 0.5 the
    # schedule is 1.0, 0.5, 0.5, ... because p(0) = max(p_min, 1) = 1
    # whatever the floor is, and that first free check shifts E_0 by exactly
    # one appearance -- which is how this test caught its own first draft.
    for r in (0.0, 0.2, 0.7):
        got = delay_with_resets(0, 1.0, 1.0, d, r)
        assert abs(got - 1.0 / d) < 1e-6, f"r={r}: {got:.4f} vs {1.0 / d:.4f}"

    # At p_min = 0.5 the rate is NOT constant (1.0 then 0.5), and there r
    # does matter: a reset returns the client to the free first check. So
    # the r-independence above is specifically a property of a constant
    # rate, not a general one -- which is the point being pinned.
    no_reset = delay_with_resets(0, 1.0, 0.5, d, 0.0)
    assert abs(no_reset - (1.0 / (0.5 * d) - 1.0)) < 1e-6, no_reset
    assert delay_with_resets(0, 1.0, 0.5, d, 0.3) < no_reset


def test_closed_form_equals_one_over_d_squared_at_s1_no_floor():
    """At s=1 with no floor the series collapses to 1/d^2 exactly. A hard
    identity to get accidentally right, so it pins the implementation."""
    for d in (0.142, 0.3, 0.684):
        assert abs(delay_with_resets(0, 1.0, 0.0, d, 0.0) - 1.0 / d**2) < 1e-6


def test_bound_from_the_convergence_proof_holds():
    """docs/ANALYSIS.md P0.1a bounds E_j by 1/(d*p_min) when the floor is
    active. Asserting a bound in prose and never checking it is how the
    earlier analysis errors happened, so it is checked here."""
    for s in (0.25, 0.5, 1.0):
        for p_min in (0.05, 0.1, 0.2):
            for d in (0.05, 0.163, 0.5, 0.9):
                got = delay_with_resets(0, s, p_min, d, 0.0)
                bound = 1.0 / (d * p_min)
                assert got <= bound + 1e-9, (
                    f"s={s} p_min={p_min} d={d}: {got:.3f} exceeds the "
                    f"proof's bound {bound:.3f}")


def test_reset_form_is_never_slower_than_the_no_reset_form():
    """P0.4: b = (1-d)(1-r) <= 1-d, so the reset series converges faster and
    E_0 is smaller. Checked across the grid rather than at one point."""
    for s in (0.25, 0.5, 1.0):
        for d in (0.1, 0.163, 0.5):
            base = delay_with_resets(0, s, 0.05, d, 0.0)
            for r in (0.01, 0.15, 0.5, 0.9):
                assert delay_with_resets(0, s, 0.05, d, r) <= base + 1e-9
