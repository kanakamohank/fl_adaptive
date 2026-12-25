"""Tests for ADAPT's attack-activity schedules.

Covers: the historical default being unchanged, each of ADAPT's three
schedules matching its stated shape, the stated rounding rule, the
clipping report, and the failure paths (bad name, 0-based round, zero
rounds, empty pool, index out of range).
"""

import pytest

from src.attacks.attack_schedule import (
    DEFAULT_SCHEDULE,
    SCHEDULES,
    active_attacker_count,
    active_fraction,
    is_attacker_active,
    required_pool_fraction,
    schedule_profile,
    schedule_shortfall,
)


# --------------------------------------------------------------------
# The default must be the repo's historical behaviour, exactly.
# --------------------------------------------------------------------

def test_default_is_always():
    assert DEFAULT_SCHEDULE == "always"
    assert "always" in SCHEDULES


def test_always_activates_the_whole_pool_every_round():
    # 500 rounds, 10 attackers: every round, all ten.
    prof = schedule_profile("always", total_rounds=500, num_clients=50,
                            pool_size=10)
    assert len(prof) == 500
    assert min(prof) == 10 and max(prof) == 10


def test_always_ignores_num_clients():
    # The historical path must not depend on population size at all.
    assert active_attacker_count("always", 1, 500, 0, 10) == 10
    assert active_attacker_count("always", 500, 500, 99999, 10) == 10


def test_always_never_clips():
    rep = schedule_shortfall("always", total_rounds=500, num_clients=50,
                             pool_size=10)
    assert rep["clipped_rounds"] == []
    assert rep["is_clipped"] is False


# --------------------------------------------------------------------
# clean_surge: 0 -> 0.4 -> 0, boundaries T/3 and 2T/3.
# --------------------------------------------------------------------

def test_clean_surge_shape_at_t_300():
    T, N, pool = 300, 50, 20
    prof = schedule_profile("clean_surge", T, N, pool)
    # Rounds 1..100 quiet, 101..200 active, 201..300 quiet.
    assert set(prof[0:100]) == {0}
    assert set(prof[100:200]) == {20}   # 0.4 * 50 = 20
    assert set(prof[200:300]) == {0}


def test_clean_surge_peak_fraction_is_adapt_zero_point_four():
    assert active_fraction("clean_surge", 150, 300) == pytest.approx(0.4)
    assert required_pool_fraction("clean_surge") == pytest.approx(0.4)


def test_clean_surge_middle_block_absorbs_the_remainder():
    # T=10: boundaries floor(10/3)=3 and floor(20/3)=6 -> active 4,5,6.
    prof = schedule_profile("clean_surge", 10, 50, 20)
    assert [i + 1 for i, c in enumerate(prof) if c > 0] == [4, 5, 6]


# --------------------------------------------------------------------
# gradual_infiltration: 0.1 -> 0.5 linear.
# --------------------------------------------------------------------

def test_gradual_endpoints_are_adapt_values():
    assert active_fraction("gradual_infiltration", 1, 100) == pytest.approx(0.1)
    assert active_fraction("gradual_infiltration", 100, 100) == pytest.approx(0.5)


def test_gradual_is_monotone_non_decreasing():
    prof = schedule_profile("gradual_infiltration", 100, 50, 25)
    # COMPUTED, not eyeballed: every step is >= 0.
    diffs = [b - a for a, b in zip(prof, prof[1:])]
    assert min(diffs) >= 0, f"min step {min(diffs)}"
    assert prof[0] == 5 and prof[-1] == 25    # 0.1*50, 0.5*50


def test_gradual_single_round_run_uses_the_end_fraction():
    assert active_fraction("gradual_infiltration", 1, 1) == pytest.approx(0.5)


# --------------------------------------------------------------------
# multi_regime: four blocks at 0.10 / 0.30 / 0.50 / 0.20.
# --------------------------------------------------------------------

def test_multi_regime_reproduces_adapt_counts_at_n_100_t_100():
    # ADAPT states 10/30/50/20 active out of N=100 over four 25-round
    # blocks. Our fractions must reproduce those counts exactly.
    prof = schedule_profile("multi_regime", 100, 100, 50)
    assert set(prof[0:25]) == {10}
    assert set(prof[25:50]) == {30}
    assert set(prof[50:75]) == {50}
    assert set(prof[75:100]) == {20}


def test_multi_regime_blocks_are_as_equal_as_the_run_length_allows():
    # T=10 over four blocks -> 3/2/3/2, every regime present and no block
    # more than one round longer than another.
    prof = schedule_profile("multi_regime", 10, 100, 50)
    assert prof == [10, 10, 10, 30, 30, 50, 50, 50, 20, 20]


def test_every_multi_regime_block_runs_at_every_run_length():
    # REGRESSION. A fixed ceil(T/4) block length makes the LAST block the
    # short one and at T=9 it vanished entirely -- the 0.20 regime never
    # ran, so a short pilot silently never exercised the final phase.
    # COMPUTED over the whole range, not a sample.
    missing = []
    for T in range(4, 201):
        seen = set(schedule_profile("multi_regime", T, 100, 100))
        if seen != {10, 30, 50, 20}:
            missing.append((T, sorted(seen)))
    assert missing == [], f"regimes missing at: {missing[:5]}"


def test_multi_regime_block_lengths_never_differ_by_more_than_one():
    import itertools
    for T in (9, 50, 100, 300, 500):
        lens = [len(list(g)) for _, g in
                itertools.groupby(schedule_profile("multi_regime", T, 100, 100))]
        assert len(lens) == 4, f"T={T} gave {lens}"
        assert max(lens) - min(lens) <= 1, f"T={T} gave {lens}"


def test_multi_regime_peak_is_zero_point_five():
    assert required_pool_fraction("multi_regime") == pytest.approx(0.5)


# --------------------------------------------------------------------
# Rounding rule: half-up, stated, NOT Python's banker's rounding.
# --------------------------------------------------------------------

def test_half_up_holds_on_an_exact_float_tie():
    # REGRESSION. gradual_infiltration at T=100, N=99, r=10 is exactly
    # 27/2 = 13.5, so half-up must give 14. In float arithmetic
    # 0.1 + 0.4*(9/99) times 99 is 13.499999999999998, and int(x + 0.5)
    # returned 13 -- silently breaking the rule the module documents.
    from fractions import Fraction
    assert active_attacker_count("gradual_infiltration", 10, 100,
                                 num_clients=99, pool_size=99) == 14
    # And the whole grid agrees with exact rational arithmetic.
    from src.attacks.attack_schedule import _active_fraction_exact
    bad = []
    for sched in ("clean_surge", "gradual_infiltration", "multi_regime"):
        for T in (100, 300, 500, 101, 999):
            for N in (25, 45, 50, 99, 100):
                for r in range(1, T + 1, max(1, T // 37)):
                    exact = _active_fraction_exact(sched, r, T) * N
                    want = (2 * Fraction(exact).numerator
                            + Fraction(exact).denominator) // (
                                2 * Fraction(exact).denominator)
                    got = active_attacker_count(sched, r, T, N, N)
                    if got != want:
                        bad.append((sched, T, N, r, got, want))
    assert bad == [], f"half-up violated at: {bad[:5]}"


def test_fraction_to_count_is_half_up_not_bankers():
    # 0.1 * 5 = 0.5 -> half-up gives 1. round(0.5) would give 0.
    assert active_attacker_count("gradual_infiltration", 1, 100,
                                 num_clients=5, pool_size=5) == 1
    assert round(0.5) == 0, "guard: Python really is banker's rounding"


def test_fraction_to_count_half_up_at_one_point_five():
    # 0.3 * 5 = 1.5 -> 2. round(1.5) would give 2 as well, so pair it
    # with the 0.5 case above to pin the rule.
    assert active_attacker_count("multi_regime", 30, 100,
                                 num_clients=5, pool_size=5) == 2


# --------------------------------------------------------------------
# Clipping: a pool too small to serve the schedule must be REPORTED.
# --------------------------------------------------------------------

def test_shortfall_flags_a_pool_too_small_for_the_peak():
    # byzantine_fraction 0.2 at N=50 -> pool 10, but clean_surge peaks at
    # 0.4 * 50 = 20. The surge rounds are clipped.
    rep = schedule_shortfall("clean_surge", total_rounds=300,
                             num_clients=50, pool_size=10)
    assert rep["is_clipped"] is True
    assert rep["peak_requested_attackers"] == 20
    assert rep["pool_size"] == 10
    assert rep["clipped_rounds"][0] == 101
    assert rep["clipped_rounds"][-1] == 200
    assert len(rep["clipped_rounds"]) == 100
    assert rep["required_byzantine_fraction"] == pytest.approx(0.4)


def test_shortfall_is_clean_when_the_pool_is_big_enough():
    rep = schedule_shortfall("clean_surge", total_rounds=300,
                             num_clients=50, pool_size=20)
    assert rep["is_clipped"] is False
    assert rep["clipped_rounds"] == []


def test_count_is_capped_at_pool_size():
    assert active_attacker_count("clean_surge", 150, 300, 50, 3) == 3


# --------------------------------------------------------------------
# Per-attacker activity: deterministic prefix, no RNG.
# --------------------------------------------------------------------

def test_active_set_is_the_prefix_of_the_pool():
    # multi_regime block 1 at N=100, pool 50 -> 10 active -> indices 0..9.
    active = [i for i in range(50)
              if is_attacker_active(i, "multi_regime", 1, 100, 100, 50)]
    assert active == list(range(10))


def test_activity_is_deterministic_across_repeated_calls():
    first = [is_attacker_active(i, "gradual_infiltration", r, 100, 50, 25)
             for i in range(25) for r in (1, 50, 100)]
    second = [is_attacker_active(i, "gradual_infiltration", r, 100, 50, 25)
              for i in range(25) for r in (1, 50, 100)]
    assert first == second


def test_index_outside_the_pool_is_never_active():
    assert is_attacker_active(10, "always", 1, 500, 50, 10) is False


def test_rounds_past_the_configured_length_keep_the_last_regime():
    # An over-long run must not crash; it holds the final block.
    assert active_fraction("multi_regime", 500, 100) == pytest.approx(0.20)
    assert active_fraction("clean_surge", 999, 300) == pytest.approx(0.0)


# --------------------------------------------------------------------
# Failure paths.
# --------------------------------------------------------------------

def test_unknown_schedule_raises_and_names_the_known_ones():
    with pytest.raises(ValueError, match="Unknown attack schedule"):
        active_fraction("sneaky", 1, 100)
    with pytest.raises(ValueError, match="clean_surge"):
        required_pool_fraction("sneaky")


def test_zero_based_round_is_rejected():
    with pytest.raises(ValueError, match="1-based"):
        active_fraction("clean_surge", 0, 100)


def test_zero_total_rounds_is_rejected_for_a_real_schedule():
    with pytest.raises(ValueError, match="total_rounds"):
        active_fraction("clean_surge", 1, 0)


def test_always_tolerates_total_rounds_zero():
    # The historical path does not need the run length.
    assert active_attacker_count("always", 1, 0, 50, 10) == 10


def test_empty_pool_yields_no_attackers_and_no_crash():
    assert active_attacker_count("clean_surge", 150, 300, 50, 0) == 0
    assert is_attacker_active(0, "clean_surge", 150, 300, 50, 0) is False


def test_negative_inputs_are_rejected():
    with pytest.raises(ValueError, match="pool_size"):
        active_attacker_count("always", 1, 500, 50, -1)
    with pytest.raises(ValueError, match="num_clients"):
        active_attacker_count("clean_surge", 1, 500, -1, 10)
    with pytest.raises(ValueError, match="attacker_index"):
        is_attacker_active(-1, "always", 1, 500, 50, 10)


# --------------------------------------------------------------------
# Load: the schedule must cost nothing at scale.
# --------------------------------------------------------------------

def test_profile_scales_to_a_long_run_and_a_large_cohort():
    # 10_000 rounds x 1_000 attackers: pure arithmetic, no allocation per
    # client, so this must finish instantly.
    prof = schedule_profile("gradual_infiltration", 10_000, 10_000, 5_000)
    assert len(prof) == 10_000
    assert prof[0] == 1_000 and prof[-1] == 5_000
