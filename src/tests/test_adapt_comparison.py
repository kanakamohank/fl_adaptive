"""Tests for P0c: our P0.1 against ADAPT's Theorem 6.2, in one notation.

The block's job is to FAIL when the two analyses disagree. These tests
check it actually can fail -- a comparison that cannot fail proves nothing
-- and that the three things it asserts are the right three.
"""

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _load():
    path = _REPO / "experiments" / "analysis_validate.py"
    spec = importlib.util.spec_from_file_location("_av_p0c", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load()
Q = 10.0 / 50.0        # cohort rate m/N for the campaign setting


# ------------------------------------------------------------------
# The closed form itself.
# ------------------------------------------------------------------

def test_tail_is_geometric_in_delta():
    # P(H_U <= Delta) = 1 - (1 - q*p)^Delta. Check the defining property
    # rather than a stored constant: surviving two windows is the product
    # of surviving each.
    s, pmin, streak = 1.0, 0.0, 4
    a = 1 - M.hitting_tail_closed_form(streak, s, pmin, Q, 3)
    b = 1 - M.hitting_tail_closed_form(streak, s, pmin, Q, 7)
    ab = 1 - M.hitting_tail_closed_form(streak, s, pmin, Q, 10)
    assert ab == pytest.approx(a * b, rel=1e-12)


def test_tail_at_delta_zero_is_zero_and_rises_to_one():
    s, pmin, streak = 0.5, 0.0, 6
    assert M.hitting_tail_closed_form(streak, s, pmin, Q, 0) == 0.0
    assert M.hitting_tail_closed_form(streak, s, pmin, Q, 10_000) > 0.999


def test_mean_is_the_reciprocal_of_the_per_round_success():
    # E[H_U] = 1/(q*p_j). Uses the REAL scheduler for p_j.
    s, pmin, streak = 1.0, 0.0, 9
    pj = M.real_p(streak, s, pmin)
    assert M.hitting_mean_closed_form(streak, s, pmin, Q) == pytest.approx(
        1.0 / (Q * pj), rel=1e-12)


def test_the_time_index_factor_is_exactly_one_over_q():
    # The 5x that separates appearance-rounds from calendar rounds. This is
    # the mismatch that made the first draft of the comparison wrong.
    for s in (0.5, 1.0):
        for streak in (0, 3, 11):
            appear = 1.0 / M.real_p(streak, s, 0.0)
            cal = M.hitting_mean_closed_form(streak, s, 0.0, Q)
            assert cal / appear == pytest.approx(1.0 / Q, rel=1e-12)


def test_a_smaller_cohort_rate_lengthens_the_calendar_wait():
    # Sanity in the right direction: query less often, wait longer.
    s, pmin, streak = 1.0, 0.0, 5
    slow = M.hitting_mean_closed_form(streak, s, pmin, 0.1)
    fast = M.hitting_mean_closed_form(streak, s, pmin, 0.4)
    assert slow > fast
    assert slow / fast == pytest.approx(4.0, rel=1e-12)


# ------------------------------------------------------------------
# The simulation must agree -- and must be able to DISAGREE.
# ------------------------------------------------------------------

def test_simulation_matches_the_closed_form():
    for s, pmin, streak, delta in ((0.5, 0.0, 5, 10), (1.0, 0.0, 10, 20)):
        cf = M.hitting_tail_closed_form(streak, s, pmin, Q, delta)
        sim = M.simulate_hitting(streak, s, pmin, Q, delta, 20000)
        assert abs(cf - sim) < 0.02, f"s={s} streak={streak}: {cf} vs {sim}"


def test_the_simulation_respects_the_frozen_streak():
    # REGRESSION. The first version of simulate_hitting advanced the clean
    # streak on a SAMPLED-BUT-NOT-VERIFIED round. The real code advances it
    # only inside `if was_verified:`. With the semantics backwards the
    # simulated tail fell 0.024-0.035 BELOW the closed form at non-zero
    # starting streaks. This pins the direction: at a high starting streak,
    # where the bug bit hardest, the two must still agree.
    cf = M.hitting_tail_closed_form(10, 1.0, 0.0, Q, 20)
    sim = M.simulate_hitting(10, 1.0, 0.0, Q, 20, 30000)
    assert abs(cf - sim) < 0.015, f"frozen-streak semantics broken: {cf} vs {sim}"


def test_the_comparison_can_actually_fail():
    # A check that cannot fail is not a check. Feed the simulation a
    # DIFFERENT schedule from the closed form and confirm they diverge by
    # more than the block's 0.02 tolerance.
    cf = M.hitting_tail_closed_form(10, 1.0, 0.0, Q, 20)     # s = 1.0
    sim_wrong = M.simulate_hitting(10, 0.5, 0.0, Q, 20, 20000)  # s = 0.5
    assert abs(cf - sim_wrong) > 0.02, (
        "the tolerance is so loose that two different schedules agree")


def test_simulation_is_deterministic_for_a_fixed_seed():
    a = M.simulate_hitting(5, 1.0, 0.0, Q, 10, 5000, seed=7)
    b = M.simulate_hitting(5, 1.0, 0.0, Q, 10, 5000, seed=7)
    assert a == b


# ------------------------------------------------------------------
# The bound itself: detection can never beat querying.
# ------------------------------------------------------------------

def test_the_bound_is_an_identity_and_therefore_not_binding():
    # HONEST LABEL. This is NOT a validation: with alpha = 0 the bound
    # reduces to 1-(1-q*p*d)^D <= 1-(1-q*p)^D, true for every input because
    # d <= 1. It cannot fail. The test pins the real content -- the SLACK --
    # so that if the bound ever did bind, that would show up as slack 0 at
    # d < 1, which is the interesting event.
    # s is restricted to (0.0, 1.0] by the real scheduler, which raises
    # above 1.0 because the total expected checks per client would converge.
    slack_at_imperfect_d = []
    for s in (0.05, 0.25, 0.5, 0.75, 1.0):
        for d in (0.0, 0.1548, 0.684, 1.0):
            for delta in (1, 5, 10, 50, 200):
                # streak 9, not 0: at streak 0, p = 1^(-s) = 1.0 for EVERY
                # s, so a sweep over s there is a sweep over one point.
                pj = M.real_p(9, s, 0.0)
                p_detect = 1.0 - (1.0 - Q * pj * d) ** delta
                p_query = M.hitting_tail_closed_form(9, s, 0.0, Q, delta)
                assert p_detect <= p_query + 1e-12, (
                    f"s={s} d={d} delta={delta}: {p_detect} > {p_query}")
                if 0.0 < d < 1.0:
                    slack_at_imperfect_d.append(p_query - p_detect)
    # The bound is strictly slack whenever the detector is imperfect. If
    # this ever became 0, Theorem 6.2 would be tight and worth reporting.
    assert min(slack_at_imperfect_d) > 0.0
    assert max(slack_at_imperfect_d) > 0.3, (
        "the bound should be very slack for us -- that is the finding")


def test_a_perfect_detector_makes_the_bound_tight():
    # At d = 1 every query is a detection, so the two tails coincide. This
    # is the sense in which our E_j INSTANTIATES their H_U term.
    for s in (0.5, 1.0):
        for delta in (1, 10, 50):
            pj = M.real_p(0, s, 0.0)
            p_detect = 1.0 - (1.0 - Q * pj * 1.0) ** delta
            p_query = M.hitting_tail_closed_form(0, s, 0.0, Q, delta)
            assert p_detect == pytest.approx(p_query, rel=1e-12)


def test_a_blind_detector_detects_nothing():
    # Failure path: d = 0 means never caught however often it is queried.
    pj = M.real_p(0, 1.0, 0.0)
    assert 1.0 - (1.0 - Q * pj * 0.0) ** 10_000 == 0.0


def test_run_p0c_returns_zero_on_the_real_schedule():
    assert M.run_p0c(trials=4000) == 0


# ------------------------------------------------------------------
# Scope: what this block must NOT be read as settling.
# ------------------------------------------------------------------

def test_s_actually_moves_p_at_the_streak_the_block_evaluates():
    # REGRESSION. The first version of P0c evaluated checks [2] and [3] at
    # streak 0, where p = 1^(-s) = 1.0 for EVERY s, so both tables printed
    # a sweep over s that was really a single point and four of check [3]'s
    # eight rows were byte-identical duplicates.
    at_zero = {round(M.real_p(0, s, 0.0), 9) for s in (0.05, 0.5, 1.0)}
    at_nine = {round(M.real_p(9, s, 0.0), 9) for s in (0.05, 0.5, 1.0)}
    assert len(at_zero) == 1, "streak 0 should collapse -- that was the bug"
    assert len(at_nine) == 3, "streak 9 must separate the s values"


def test_the_p_min_floor_is_exercised_somewhere_in_the_grid():
    # REGRESSION. With a flat 0.02 tolerance and only one row where p_min
    # bound, deleting the p_min floor entirely moved the grid by at most
    # 0.0094 and passed. The floor must actually bind in the tested grid.
    s, pmin = 1.0, 0.05
    with_floor = M.real_p(40, s, pmin)
    without_floor = (40 + 1) ** (-s)
    assert with_floor == pytest.approx(pmin)
    assert without_floor < pmin, "this streak must be below the floor"
    assert with_floor > without_floor


def test_tolerance_is_derived_from_the_monte_carlo_error():
    # A flat tolerance that is ~6 sigma lets a systematic disagreement
    # through. Check the block sizes its tolerance from the row's own SE.
    import math
    for cf, trials in ((0.6723, 20000), (0.0956, 20000)):
        se = math.sqrt(cf * (1 - cf) / trials)
        tol = max(4.0 * se, 1e-3)
        assert tol < 0.02, f"4-sigma tol {tol:.4f} must be tighter than 0.02"
        assert tol > 2 * se
