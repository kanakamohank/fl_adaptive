"""Pins the measured facts behind PREREGISTRATION Part B12.

The KeTS run's analysis plan rests on two measured claims: that the
appearance gap is NOT confounded with being an attacker, and that the
gap == 1 stratum is large enough to match BVD's power. Both are measured
from cells already on disk, so both can be checked now -- and must be, or
the registered plan is just an assertion.
"""

import collections
import importlib.util
import statistics
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _vc():
    spec = importlib.util.spec_from_file_location(
        "_vc_gap", _REPO / "experiments" / "verify_claims.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _gaps():
    """Consecutive-appearance gaps over the published comparison cells."""
    VC = _vc()
    docs = VC.load(**VC.RUNG1B_B)
    if not docs:
        pytest.skip("comparison cells not present in this checkout")
    atk, hon, cohorts = [], [], []
    for d in docs:
        byz = {str(x) for x in (d.get("byzantine_client_config_ids") or [])}
        c2c = {str(k): str(v)
               for k, v in (d.get("cid_to_client_config_id") or {}).items()}
        last = {}
        for rnd_s, cats in (d.get("round_assignments") or {}).items():
            rnd = int(rnd_s)
            ids = set()
            for _cat, lst in cats.items():
                if isinstance(lst, list):
                    ids.update(str(x) for x in lst)
            cohorts.append(len(ids))
            for cid in ids:
                is_atk = c2c.get(cid, "") in byz
                if cid in last:
                    (atk if is_atk else hon).append(rnd - last[cid])
                last[cid] = rnd
    return atk, hon, cohorts, len(docs)


def test_the_cohort_is_exactly_ten_every_round():
    # COMPUTED, not eyeballed: min and max, not a glance at a few rounds.
    _a, _h, cohorts, _n = _gaps()
    assert min(cohorts) == 10 and max(cohorts) == 10, (
        f"cohort varied: min {min(cohorts)} max {max(cohorts)}")


def test_the_gap_is_not_confounded_with_being_an_attacker():
    # The claim the whole analysis plan rests on. If the gap differed by
    # class, the AUC would be biased and stratification would be
    # mandatory rather than merely cleaner.
    atk, hon, _c, _n = _gaps()
    ma, mh = statistics.mean(atk), statistics.mean(hon)
    assert abs(ma - mh) < 0.15, f"attacker mean gap {ma:.3f} vs honest {mh:.3f}"
    sa = sum(1 for g in atk if g == 1) / len(atk)
    sh = sum(1 for g in hon if g == 1) / len(hon)
    assert abs(sa - sh) < 0.02, f"gap==1 share {sa:.4f} vs {sh:.4f}"


def test_the_gap_matches_the_cohort_rate():
    # Mean gap must be ~1/q = 1/0.2 = 5. If it is not, the cohort rate is
    # not what the runbook says and every yield number is wrong.
    atk, hon, _c, _n = _gaps()
    for label, g in (("attacker", atk), ("honest", hon)):
        m = statistics.mean(g)
        assert 4.5 < m < 5.5, f"{label} mean gap {m:.3f}, expected ~5"


def test_the_primary_stratum_is_power_matched_to_bvd():
    # Registered as B12-P2: 1,900-2,150 attacker observations at gap == 1.
    # BVD has 2,086 attacker checks over the same cells.
    atk, _h, _c, n = _gaps()
    if n < 10:
        pytest.skip(f"only {n} cells present; yields are stated for 10")
    a1 = sum(1 for g in atk if g == 1)
    assert 1900 <= a1 <= 2150, f"gap==1 attacker observations {a1}"
    assert a1 / 2086 > 0.9, f"only {a1/2086:.3f} of BVD's attacker count"


def test_parts_reconcile_to_the_total():
    # Guideline: parts must add up before any share is quoted.
    atk, hon, _c, n = _gaps()
    if n < 10:
        pytest.skip(f"only {n} cells present")
    assert len(atk) + len(hon) == 49500
    # 20% byzantine, so attacker gaps should be ~20% of the total.
    assert 0.19 < len(atk) / (len(atk) + len(hon)) < 0.21


def test_every_gap_is_at_least_one():
    # Failure path: a zero or negative gap would mean a client was
    # recorded twice in one round, which would silently corrupt the signal.
    atk, hon, _c, _n = _gaps()
    assert min(atk) >= 1 and min(hon) >= 1
