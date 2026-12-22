"""Tests for the damage-before-detection measurement.

The load curve and the exposure accounting decide a headline quantity, so
the arithmetic is pinned here on hand-checkable inputs rather than trusted
on the real runs. The properties that matter:
  - a never-flagged attacker stays in the load for the whole run (dropping
    it would reward an arm for failing to catch);
  - the load window is half-open at the flag: an attacker flagged at round
    r contributes rounds first_attack..r-1, not r;
  - accuracy indexing treats server_accuracies[0] as pre-training.
"""
import importlib.util
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "experiments", "verify_damage_before_detection.py")


def _load():
    sys.path.insert(0, os.path.join(_ROOT, "experiments"))
    spec = importlib.util.spec_from_file_location("_dbd", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def _doc(seed, clients, acc=None, n=500):
    """clients: list of (first_attack_round, first_flag_round, exposure, flagged)."""
    return {
        "config": {"seed": seed},
        "server_accuracies": acc if acc is not None else [0.0] * (n + 1),
        "detection_delay": {
            "per_client": {
                "c%d" % i: {
                    "first_attack_round": fa,
                    "first_flag_round": ff,
                    "exposure_appearances": ex,
                    "flagged": fl,
                }
                for i, (fa, ff, ex, fl) in enumerate(clients)
            }
        },
    }


# ---------------------------------------------------------------- load curve

def test_never_flagged_attacker_loads_every_round_to_the_end():
    """The property the metric exists for: an uncaught attacker is exposure
    for the whole run, not zero."""
    c = MOD.load_curve(_doc(1, [(1, None, 0, False)]), n_rounds=10)
    assert c[1:] == [1] * 10


def test_flag_round_itself_is_not_counted():
    """An attacker flagged at round 5 was unflagged for rounds 1-4."""
    c = MOD.load_curve(_doc(1, [(1, 5, 0, True)]), n_rounds=10)
    assert c[1:5] == [1, 1, 1, 1]
    assert c[5:] == [0] * 6


def test_attack_start_is_respected():
    """Rounds before the attack began are not exposure."""
    c = MOD.load_curve(_doc(1, [(4, 6, 0, True)]), n_rounds=8)
    assert c[1:4] == [0, 0, 0]
    assert c[4:6] == [1, 1]
    assert c[6:] == [0, 0, 0]


def test_flag_on_the_first_attack_round_gives_zero_load():
    """Caught immediately = no unflagged exposure at all."""
    c = MOD.load_curve(_doc(1, [(3, 3, 0, True)]), n_rounds=5)
    assert sum(c) == 0


def test_load_sums_across_attackers():
    doc = _doc(1, [(1, 3, 0, True), (1, None, 0, False)])
    c = MOD.load_curve(doc, n_rounds=4)
    assert c[1:] == [2, 2, 1, 1]


def test_missing_first_attack_round_defaults_to_round_one():
    """Failure path: a run that did not record the attack start."""
    c = MOD.load_curve(_doc(1, [(None, 3, 0, True)]), n_rounds=4)
    assert c[1:3] == [1, 1]


def test_attack_round_zero_is_not_treated_as_missing():
    """Round 0 is falsy; `or 1` would silently rewrite it. Here it must be
    read as given and then clipped to the 1..n range."""
    c = MOD.load_curve(_doc(1, [(0, 3, 0, True)]), n_rounds=4)
    assert c[1:3] == [1, 1]
    assert c[3:] == [0, 0]


def test_flag_beyond_horizon_is_clipped():
    """A flag round past n_rounds must not index out of range."""
    c = MOD.load_curve(_doc(1, [(1, 900, 0, True)]), n_rounds=10)
    assert c[1:] == [1] * 10


def test_no_attackers_gives_a_flat_zero_curve():
    """Failure path: the no-attack control."""
    assert sum(MOD.load_curve(_doc(1, []), n_rounds=10)) == 0


def test_round_load_area_equals_curve_sum():
    """RECONCILE: the reported area must be the integral of the curve."""
    docs = [_doc(1, [(1, 5, 0, True), (2, None, 0, False)])]
    out = MOD.round_load_by_seed(docs, n_rounds=20)
    area, curve = out[1]
    assert area == sum(curve)


# ----------------------------------------------------------------- exposure

def test_exposure_sums_the_field_the_flag_rate_divides_by():
    docs = [_doc(1, [(1, 2, 7, True), (1, None, 13, False)])]
    exp, flg, n = MOD.exposure_by_seed(docs)[1]
    assert (exp, flg, n) == (20, 1, 2)


def test_exposure_counts_censored_attackers_too():
    """An arm that never catches must not be rewarded with less exposure."""
    docs = [_doc(1, [(1, None, 101, False)])]
    assert MOD.exposure_by_seed(docs)[1][0] == 101


# ----------------------------------------------------------------- accuracy

def test_accuracy_window_excludes_the_pretraining_entry():
    """server_accuracies[0] is pre-training and must never be averaged in."""
    acc = [99.0] + [1.0, 2.0, 3.0, 4.0]
    got = MOD.acc_window_by_seed([_doc(1, [], acc=acc, n=4)], 1, 4)
    assert got[1] == pytest.approx(2.5)


def test_accuracy_window_is_inclusive_at_both_ends():
    acc = [0.0, 1.0, 2.0, 3.0, 4.0]
    got = MOD.acc_window_by_seed([_doc(1, [], acc=acc, n=4)], 2, 3)
    assert got[1] == pytest.approx(2.5)


def test_accuracy_window_clips_to_available_rounds():
    """A window past the end of a short run must clip, not raise."""
    acc = [0.0, 1.0, 2.0]
    got = MOD.acc_window_by_seed([_doc(1, [], acc=acc, n=2)], 1, 500)
    assert got[1] == pytest.approx(1.5)


def test_accuracy_window_entirely_past_the_end_is_dropped():
    """Failure path: an empty window yields no entry rather than a crash."""
    acc = [0.0, 1.0]
    assert MOD.acc_window_by_seed([_doc(1, [], acc=acc, n=1)], 50, 60) == {}


def test_seed_zero_survives_here_too():
    """Same falsy-seed trap as elsewhere; this module shares _seed_of."""
    out = MOD.exposure_by_seed([_doc(0, [(1, 2, 5, True)])])
    assert list(out) == [0]


# -------------------------------------------------------------------- scale

def test_load_curve_scales_to_a_full_campaign_cell():
    """Stress: 10 attackers x 500 rounds x 10 seeds stays linear and exact."""
    docs = [_doc(s, [(1, None, 100, False)] * 10) for s in range(10)]
    out = MOD.round_load_by_seed(docs, n_rounds=500)
    assert len(out) == 10
    for s in range(10):
        assert out[s][0] == 10 * 500
