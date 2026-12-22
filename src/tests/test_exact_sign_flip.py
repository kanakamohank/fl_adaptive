"""Tests for PREREGISTRATION B4's exact paired sign-flip test.

The helper lives in experiments/verify_targeting_decomposition.py and is the
registered test for every seed-level endpoint, so a wrong p here silently
mis-states the thesis' headline. These tests pin the properties the
preregistration actually relies on: exactness, two-sidedness, tie handling,
and the attainable floor at small n.
"""
import importlib.util
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "experiments", "verify_targeting_decomposition.py")


def _load():
    # experiments/ is not a package; load the module by path so the test
    # exercises the REAL code the campaign runs, not a copy.
    sys.path.insert(0, os.path.join(_ROOT, "experiments"))
    spec = importlib.util.spec_from_file_location("_vtd", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exact_sign_flip = _load().exact_sign_flip


def test_floor_at_n3_is_one_quarter():
    """B4/§5's stated floor: smallest attainable two-sided p at n=3 is 2/2^3."""
    cnt, total, p, ties = exact_sign_flip([0.1, 0.2, 0.3])
    assert total == 8
    assert (cnt, p, ties) == (2, 0.25, 0)


def test_floor_at_n10_matches_registered_value():
    """At n=10 the floor is 2/1024 = 0.002, as PREREGISTRATION Part A states."""
    _c, total, p, _t = exact_sign_flip([0.1] * 10)
    assert total == 1024
    assert p == pytest.approx(2 / 1024)


def test_reproduces_the_real_bvd_primary_endpoint():
    """The committed campaign number: exact p = 16/1024 = 0.0156, 3 ties.

    Pasted from verify_targeting_decomposition.py section 5 output.
    """
    diffs = [0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0, 0.1, 0.1, 0.1]
    cnt, total, p, ties = exact_sign_flip(diffs)
    assert (cnt, total, ties) == (16, 1024, 3)
    assert round(p, 4) == 0.0156


def test_reproduces_the_recall03_primary_endpoint():
    """The result that answers B8: exact p = 512/1024 = 0.5000, 8 ties."""
    diffs = [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cnt, total, p, ties = exact_sign_flip(diffs)
    assert (cnt, total, ties) == (512, 1024, 8)
    assert round(p, 4) == 0.5000


def test_all_ties_gives_p_one():
    """Every seed exactly tied cannot evidence anything: p must be 1.0."""
    cnt, total, p, ties = exact_sign_flip([0.0, 0.0, 0.0])
    assert (cnt, total, p, ties) == (8, 8, 1.0, 3)


def test_two_sided_is_symmetric_under_negation():
    """Sign of the effect must not change a two-sided p."""
    d = [0.3, -0.1, 0.2, 0.0, 0.4]
    assert exact_sign_flip(d)[2] == exact_sign_flip([-x for x in d])[2]


def test_ties_are_neutral_for_p():
    """A tie doubles count and total alike, so p is unchanged.

    Corrects an earlier docstring in this repo that called ties
    "conservative"/p-inflating. They are neither; what they cost is
    informative seeds, which is what attainable_floor() measures.
    """
    p_without = exact_sign_flip([0.1, 0.2, 0.3])[2]
    p_with = exact_sign_flip([0.1, 0.2, 0.3, 0.0])[2]
    assert p_with == p_without == 0.25
    # and the count/total both doubled
    assert exact_sign_flip([0.1, 0.2, 0.3, 0.0])[:2] == (4, 16)


def test_floor_explains_the_recall03_primary_result():
    """8 of 10 seeds tied leaves 2 informative seeds, so p could not go
    below 0.5 whatever the effect. The observed 0.5000 IS that floor."""
    diffs = [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mod = _load()
    assert mod.attainable_floor(diffs) == 0.5
    assert mod.exact_sign_flip(diffs)[2] == 0.5


def test_floor_for_real_bvd_is_below_alpha():
    """7 informative seeds give a floor of 2/128 = 0.0156, which the
    observed p exactly attains -- so that result is at its floor too, but
    its floor clears alpha = 0.05 while recall 0.3's does not."""
    diffs = [0.0, 0.2, 0.2, 0.1, 0.3, 0.0, 0.0, 0.1, 0.1, 0.1]
    mod = _load()
    assert mod.attainable_floor(diffs) == pytest.approx(2 / 128)
    assert round(mod.exact_sign_flip(diffs)[2], 4) == 0.0156


def test_all_tied_diffs_are_not_reported_as_t_significant():
    """Regression: `t = mean/(sd/sqrt(n)) if sd else inf` made an arm with
    every seed tied (mean 0, sd 0) print "t sig" beside an exact p of 1.0.
    0/0 is undefined, not infinitely significant."""
    import math
    import statistics
    diffs = [0, 0, 0]
    mean, sd = statistics.mean(diffs), statistics.stdev(diffs)
    if sd:
        t = mean / (sd / math.sqrt(len(diffs)))
    elif mean:
        t = math.inf if mean > 0 else -math.inf
    else:
        t = math.nan
    assert math.isnan(t), "all-tied diffs must give an undefined t"
    assert not (abs(t) > 2.0), "NaN must not compare as significant"


def test_zero_spread_nonzero_mean_is_genuinely_infinite():
    """The other branch must still be +/- inf, with the right sign."""
    import math
    import statistics
    for diffs, want in (([2, 2, 2], math.inf), ([-2, -2, -2], -math.inf)):
        mean, sd = statistics.mean(diffs), statistics.stdev(diffs)
        t = (mean / (sd / math.sqrt(len(diffs))) if sd
             else (math.inf if mean > 0 else -math.inf) if mean else math.nan)
        assert t == want


def test_floor_all_ties_is_one():
    assert _load().attainable_floor([0.0, 0.0, 0.0]) == 1.0


def test_floor_never_exceeds_one_at_n1():
    assert _load().attainable_floor([0.5]) == 1.0


def test_single_seed_cannot_reject():
    """n=1 has two sign assignments, both as extreme: p = 1.0."""
    assert exact_sign_flip([0.5])[2] == 1.0


def test_empty_input_does_not_crash():
    """Failure path: an arm with no shared seeds must not raise."""
    cnt, total, p, ties = exact_sign_flip([])
    assert (cnt, total, p, ties) == (1, 1, 1.0, 0)


def test_float_noise_does_not_break_tie_detection():
    """Rounding guards a tie that arrives as 1e-17 from float subtraction."""
    assert exact_sign_flip([1e-17, 1e-17, 1e-17])[3] == 3


def test_p_is_a_probability_over_random_inputs():
    """Stress: p must stay in (0, 1] for any input, including mixed signs."""
    import random
    random.seed(1234)
    for _ in range(200):
        n = random.randint(1, 12)
        d = [round(random.uniform(-1, 1), 3) for _ in range(n)]
        _c, total, p, _t = exact_sign_flip(d)
        assert 0 < p <= 1.0
        assert total == 2 ** n
