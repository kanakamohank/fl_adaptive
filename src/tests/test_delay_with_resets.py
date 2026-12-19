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


def test_nonzero_start_is_refused_rather_than_silently_wrong():
    """The E_0 term couples every state, so the unrolled form is only valid
    from streak 0. Returning a plausible wrong number would be worse."""
    try:
        delay_with_resets(3, 1.0, 0.05, 0.163, 0.2)
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError for streak != 0")
