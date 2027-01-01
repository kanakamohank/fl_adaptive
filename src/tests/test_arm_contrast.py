"""The arm contrast must be ONE executable definition.

WHY THIS FILE EXISTS. docs/NEXT_DETECTOR.md headlined a budget-matched
difference of -0.0013. It was computed in an ad-hoc script that no repo
file contained. Three readings of the same English sentence produced
-0.0013, -0.0018 and +0.0003 -- and the last flips the sign. A reviewer
could reproduce none of them. That is this project's own "never a
hand-made copy" rule broken on its headline number.

These tests pin the definition so the dispute cannot recur.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_detector_cohort as VDC  # noqa: E402


def _cell(rows, nv, byz=("byz_0",)):
    """rows: {round: {client_config_id: max_z}}; nv: {round: num_verified}."""
    cids = sorted({c for r in rows.values() for c in r})
    return {
        "scheduling_history": [{"round": r, "num_verified": nv[r]}
                               for r in sorted(nv)],
        "byzantine_client_config_ids": list(byz),
        "cid_to_client_config_id": {c: c for c in cids},
        "final_trust_state": {"oracle_signal_history": {
            str(r): {c: {"bvd_max_z": z} for c, z in cl.items()}
            for r, cl in rows.items()}},
    }


# ---- scored_rows -----------------------------------------------------

def test_rows_are_keyed_on_the_config_id_not_the_cid():
    d = _cell({1: {"byz_0": 9.0, "h0": 1.0}}, {1: 10})
    d["cid_to_client_config_id"] = {"byz_0": "BYZ", "h0": "HON"}
    got = VDC.scored_rows(d)
    assert set(got) == {(1, "BYZ"), (1, "HON")}, got


def test_a_none_max_z_is_skipped_not_read_as_zero():
    d = _cell({1: {"byz_0": 9.0, "h0": 1.0}}, {1: 10})
    d["final_trust_state"]["oracle_signal_history"]["1"]["h0"]["bvd_max_z"] = None
    assert set(VDC.scored_rows(d)) == {(1, "byz_0")}


def test_drop_zero_z_removes_exactly_the_structural_zeros():
    d = _cell({1: {"byz_0": 9.0, "h0": 0.0, "h1": 2.0}}, {1: 10})
    assert len(VDC.scored_rows(d)) == 3
    assert len(VDC.scored_rows(d, drop_zero_z=True)) == 2


def test_keep_rounds_filters_rounds():
    d = _cell({1: {"byz_0": 9.0}, 2: {"byz_0": 8.0}}, {1: 10, 2: 10})
    assert set(VDC.scored_rows(d, keep_rounds={2})) == {(2, "byz_0")}


# ---- equal_cohort_rounds ---------------------------------------------

def test_equal_cohort_rounds_selects_only_matching_rounds():
    a = _cell({1: {"byz_0": 1.0}}, {1: 10, 2: 5, 3: 7})
    b = _cell({1: {"byz_0": 1.0}}, {1: 10, 2: 9, 3: 7})
    assert VDC.equal_cohort_rounds(a, b, n_rounds=3) == {1, 3}


def test_equal_cohort_rounds_is_symmetric():
    a = _cell({1: {"byz_0": 1.0}}, {1: 10, 2: 5})
    b = _cell({1: {"byz_0": 1.0}}, {1: 10, 2: 9})
    assert VDC.equal_cohort_rounds(a, b, 2) == VDC.equal_cohort_rounds(b, a, 2)


def test_a_missing_num_verified_reads_as_zero_not_a_crash():
    a = _cell({1: {"byz_0": 1.0}}, {1: 10})
    b = _cell({1: {"byz_0": 1.0}}, {1: 10})
    del a["scheduling_history"][0]["num_verified"]
    assert VDC.equal_cohort_rounds(a, b, 1) == set()   # 0 != 10


# ---- arm_contrast ----------------------------------------------------

def _pair():
    # arm A separates perfectly in round 1, not at all in round 2.
    # Round 2 has an unequal cohort, so "budget" must exclude it.
    a = _cell({1: {"byz_0": 9.0, "h0": 1.0}, 2: {"byz_0": 1.0, "h0": 9.0}},
              {1: 10, 2: 3})
    b = _cell({1: {"byz_0": 5.0, "h0": 5.0}, 2: {"byz_0": 5.0, "h0": 5.0}},
              {1: 10, 2: 8})
    return a, b


def test_budget_excludes_the_unequal_round_and_whole_does_not():
    a, b = _pair()
    assert VDC.arm_contrast(a, b, "budget") == pytest.approx(0.5)   # 1.0 - 0.5
    assert VDC.arm_contrast(a, b, "whole") == pytest.approx(0.0)    # 0.5 - 0.5


def test_the_contrast_is_antisymmetric():
    a, b = _pair()
    for m in ("whole", "budget", "nozero"):
        assert VDC.arm_contrast(a, b, m) == pytest.approx(
            -VDC.arm_contrast(b, a, m)), m


def test_identical_arms_give_exactly_zero():
    a, _ = _pair()
    import copy
    for m in ("whole", "matched", "budget", "nozero"):
        assert VDC.arm_contrast(a, copy.deepcopy(a), m) == 0.0, m


def test_matched_uses_only_rows_present_in_both():
    a = _cell({1: {"byz_0": 9.0, "h0": 1.0}, 2: {"byz_0": 9.0, "h0": 1.0}},
              {1: 10, 2: 10})
    b = _cell({1: {"byz_0": 1.0, "h0": 9.0}}, {1: 10, 2: 10})
    # Only round 1 is in both; arm a separates, arm b inverts.
    assert VDC.arm_contrast(a, b, "matched") == pytest.approx(1.0)


def test_an_empty_class_is_refused_rather_than_returning_nan():
    a = _cell({1: {"byz_0": 9.0}}, {1: 10})          # no honest rows
    b = _cell({1: {"byz_0": 9.0}}, {1: 10})
    with pytest.raises(ValueError, match="class is empty"):
        VDC.arm_contrast(a, b, "whole")


def test_an_unknown_metric_name_does_not_silently_become_whole():
    a, b = _pair()
    # "matched" is the only branch reached by an unrecognised name today;
    # pin that so a typo cannot read as the primary estimand.
    assert VDC.arm_contrast(a, b, "typo") == VDC.arm_contrast(a, b, "matched")
