"""Tests for PREREGISTRATION B3's secondary endpoint (RMTTD at tau = 100).

B3 was a registered endpoint with NO committed implementation until now --
the figures quoted for it came from an ad-hoc calculation. These tests pin
the definition B3 actually states, so the number cannot drift again:
  - tau = 100 appearances, fixed;
  - never-caught attackers enter AT tau (not dropped, not zero);
  - a caught attacker enters at min(delay, tau);
  - the difference splits into cure = tau * d(never-caught rate), and
    timing = total - cure.
"""
import importlib.util
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "experiments", "verify_targeting_decomposition.py")


def _load():
    sys.path.insert(0, os.path.join(_ROOT, "experiments"))
    spec = importlib.util.spec_from_file_location("_vtd_rmttd", _SRC)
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


def test_never_caught_enters_at_tau():
    """The censoring rule B3 states: never-caught scores tau, not 0."""
    out = MOD.rmttd_by_seed([_doc(1, [(False, None), (False, None)])])
    assert out[1] == (100.0, 1.0)


def test_all_caught_immediately_scores_one():
    out = MOD.rmttd_by_seed([_doc(1, [(True, 1), (True, 1)])])
    assert out[1] == (1.0, 0.0)


def test_delay_is_clipped_at_tau():
    """A delay beyond tau must be restricted to tau, not counted in full."""
    out = MOD.rmttd_by_seed([_doc(1, [(True, 250)])])
    assert out[1][0] == 100.0


def test_mixed_cohort_averages_correctly():
    """Two caught at 1 and 3, one never caught: (1 + 3 + 100) / 3."""
    out = MOD.rmttd_by_seed([_doc(1, [(True, 1), (True, 3), (False, None)])])
    assert out[1][0] == pytest.approx(104 / 3)
    assert out[1][1] == pytest.approx(1 / 3)


def test_flagged_with_no_delay_is_censored_not_zero():
    """Failure path: a flagged client with no recorded delay must not be
    scored as 0 appearances, which would fabricate an instant detection."""
    out = MOD.rmttd_by_seed([_doc(1, [(True, None)])])
    assert out[1][0] == 100.0


def test_empty_cohort_is_skipped_not_a_crash():
    """Failure path: 'nobody has used it yet'."""
    assert MOD.rmttd_by_seed([_doc(1, [])]) == {}


def test_tau_is_explicit_and_settable():
    """Do not trust a default: tau must be a stated setting."""
    out = MOD.rmttd_by_seed([_doc(1, [(False, None)])], tau=8)
    assert out[1][0] == 8.0


def test_components_sum_to_the_total():
    """RECONCILE: parts must add to the whole, for every seed."""
    bk = {1: (40.0, 0.3), 2: (20.0, 0.1)}
    uk = {1: (30.0, 0.1), 2: (25.0, 0.1)}
    seeds, total, cure, timing = MOD.rmttd_components(bk, uk)
    assert seeds == [1, 2]
    for t, c, ti in zip(total, cure, timing):
        assert t == pytest.approx(c + ti)


def test_cure_is_tau_times_the_primary_endpoint_difference():
    """The identity B3 relies on when it calls RMTTD a restatement of B2."""
    bk = {1: (40.0, 0.3)}
    uk = {1: (30.0, 0.1)}
    _s, _t, cure, _ti = MOD.rmttd_components(bk, uk)
    assert cure[0] == pytest.approx(100 * (0.3 - 0.1))


def test_pure_cure_leaves_zero_timing():
    """If only the never-caught rate differs and all catches are identical,
    the timing component must be exactly 0."""
    b = MOD.rmttd_by_seed([_doc(1, [(True, 5), (False, None)])])
    u = MOD.rmttd_by_seed([_doc(1, [(True, 5), (True, 5)])])
    _s, total, cure, timing = MOD.rmttd_components(b, u)
    assert cure[0] == pytest.approx(100 * 0.5)
    assert timing[0] == pytest.approx(total[0] - cure[0])


def test_seed_zero_is_not_discarded():
    """Regression: `get("seed") or get("random_seed")` dropped seed 0,
    because 0 is falsy. Seed 0 must key as 0, not None."""
    out = MOD.rmttd_by_seed([_doc(0, [(True, 1)])])
    assert list(out) == [0]


def test_seed_zero_runs_do_not_collide():
    """The same bug collapsed every seed-0 run onto one key."""
    out = MOD.rmttd_by_seed([_doc(0, [(True, 1)]), _doc(1, [(True, 1)])])
    assert sorted(out) == [0, 1]


def test_only_shared_seeds_are_paired():
    """B1: every test is paired across seeds; unmatched seeds are dropped."""
    bk = {1: (10.0, 0.0), 2: (10.0, 0.0), 9: (10.0, 0.0)}
    uk = {1: (10.0, 0.0), 2: (10.0, 0.0)}
    seeds, _t, _c, _ti = MOD.rmttd_components(bk, uk)
    assert seeds == [1, 2]


def test_scales_to_a_large_cohort():
    """Stress: 500 clients x 50 seeds must stay linear and exact."""
    docs = [_doc(s, [(True, 1)] * 250 + [(False, None)] * 250)
            for s in range(50)]
    out = MOD.rmttd_by_seed(docs)
    assert len(out) == 50
    for s in range(50):
        assert out[s][0] == pytest.approx((250 * 1 + 250 * 100) / 500)
        assert out[s][1] == pytest.approx(0.5)
