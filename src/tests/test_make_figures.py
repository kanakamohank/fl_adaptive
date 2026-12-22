"""Tests for the figure script's data helpers.

The figures are only as trustworthy as the numbers behind them, and two of
these helpers do censoring arithmetic that is easy to get silently wrong --
dropping a never-caught attacker from a denominator would make backoff look
better in exactly the figure that says it is worse.

The script's own ANCHORS block is the integration check (it re-derives 13
committed numbers and exits non-zero on drift); it is not run here because
it loads the whole campaign and takes minutes.
"""
import importlib.util
import os
import sys

import pytest

pytest.importorskip("matplotlib")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "experiments", "make_figures.py")


def _load():
    sys.path.insert(0, os.path.join(_ROOT, "experiments"))
    spec = importlib.util.spec_from_file_location("_mkfig", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def _doc(seed, clients):
    """clients: list of (flagged, delay_appearances)."""
    return {
        "config": {"seed": seed},
        "detection_delay": {
            "per_client": {
                "c%d" % i: {"flagged": f, "delay_appearances": d}
                for i, (f, d) in enumerate(clients)
            }
        },
    }


# ------------------------------------------------------- cumulative_caught

def test_censored_attackers_stay_in_the_denominator():
    """The figure claim depends on this: an arm that never catches an
    attacker must NOT be rewarded by dropping it from the base."""
    curve, n = MOD.cumulative_caught([_doc(1, [(True, 1), (False, None)])],
                                     kmax=5)
    assert n == 2
    assert curve[-1] == pytest.approx(0.5)


def test_curve_is_monotone_non_decreasing():
    docs = [_doc(1, [(True, 1), (True, 4), (True, 9), (False, None)])]
    curve, _n = MOD.cumulative_caught(docs, kmax=12)
    assert all(b >= a for a, b in zip(curve, curve[1:]))


def test_curve_reaches_one_when_everything_is_caught():
    curve, n = MOD.cumulative_caught([_doc(1, [(True, 1), (True, 2)])], kmax=5)
    assert n == 2 and curve[-1] == pytest.approx(1.0)


def test_curve_endpoint_equals_one_minus_never_caught():
    """The figure annotates never-caught counts off this curve, so the two
    must agree exactly."""
    docs = [_doc(1, [(True, 3)] + [(False, None)] * 3)]
    curve, n = MOD.cumulative_caught(docs, kmax=60)
    assert round((1 - curve[-1]) * n) == 3


def test_a_delay_beyond_kmax_is_not_counted_early():
    curve, _n = MOD.cumulative_caught([_doc(1, [(True, 50)])], kmax=10)
    assert curve[-1] == 0.0


def test_curve_pools_across_seeds():
    docs = [_doc(1, [(True, 1)]), _doc(2, [(False, None)])]
    curve, n = MOD.cumulative_caught(docs, kmax=5)
    assert n == 2 and curve[-1] == pytest.approx(0.5)


def test_flagged_without_a_delay_is_not_counted_as_caught_at_zero():
    """Failure path: it has no place on the time axis, so it must not
    appear at k = 1."""
    curve, n = MOD.cumulative_caught([_doc(1, [(True, None)])], kmax=5)
    assert n == 1 and curve[0] == 0.0


def test_empty_input_does_not_crash():
    curve, n = MOD.cumulative_caught([], kmax=4)
    assert n == 0 and curve == [0, 0, 0, 0]


# ------------------------------------------------------- never_and_delays

def test_never_fraction_and_sorted_delays():
    out = MOD.never_and_delays([_doc(7, [(True, 5), (True, 2), (False, None)])])
    never, delays, n = out[7]
    assert never == pytest.approx(1 / 3)
    assert delays == [2, 5]
    assert n == 3


def test_all_caught_gives_zero_never():
    assert MOD.never_and_delays([_doc(1, [(True, 1)])])[1][0] == 0.0


def test_none_caught_gives_one_never_and_no_delays():
    never, delays, n = MOD.never_and_delays([_doc(1, [(False, None)] * 4)])[1]
    assert (never, delays, n) == (1.0, [], 4)


def test_seed_zero_is_kept():
    """Shares _seed_of with the rest of the repo; 0 is falsy."""
    assert list(MOD.never_and_delays([_doc(0, [(True, 1)])])) == [0]


# ---------------------------------------------------------------- palette

def test_palette_slots_are_the_validated_ones():
    """These three hexes are the validated slots 1-3; the validator run
    recorded worst adjacent CVD dE 12.6 and normal-vision 28.1. Changing a
    hex here without re-running the validator is how a palette silently
    stops being colourblind-safe."""
    assert (MOD.S1, MOD.S2, MOD.S3) == ("#257de0", "#f47230", "#00b894")


def test_grid_is_never_dashed():
    """A dashed rule reads as a data series; the repo's figures use solid."""
    import matplotlib.pyplot as plt
    assert plt.rcParams["grid.linestyle"] == "-"
