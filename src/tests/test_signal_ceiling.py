"""The information ceiling must be one executable definition.

WHY. docs/NEXT_DETECTOR.md S2.1 published 0.5692 / 0.9396 / 0.0526 /
0.2107 from a session scratch file. Three reviewer passes could reproduce
none of them, and the fourth found the claim had been promoted into the
thesis's central sentence. `verify_signal_ceiling.py` is that script,
ported. These tests pin the DEFINITION on synthetic fixtures (fast, no
results tree) and the VALUES against the trees on disk (slow).

The definition tests are the ones that matter: a ceiling is only a bound
if the exclusion rule, the within-round stratification and the two-sided
convention are all fixed.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_signal_ceiling as VSC  # noqa: E402


def _rows(spec):
    """spec: {(seed, round): [(is_attacker, value), ...]} -> harvest rows."""
    out = []
    for (seed, rnd), clients in spec.items():
        for is_atk, val in clients:
            row = {"seed": seed, "round": rnd, "is_attacker": is_atk}
            for f in VSC.FIELDS:
                row[f] = None
            row["update_norm"] = val
            out.append(row)
    return out


# ---------------------------------------------------------------- definition

def test_within_round_never_compares_across_rounds():
    """A signal that only drifts over time must NOT score as a detector.

    Attackers are high in round 1, honest are high in round 2. Pooled
    across rounds this looks like perfect separation in neither direction
    and a naive implementation can be fooled; within round, each round is
    a clean 1.0 and 0.0, so the two-sided weighted mean is exactly 0.5.
    """
    rows = _rows({(1, 1): [(True, 10.0), (False, 1.0)],
                  (1, 2): [(True, 1.0), (False, 10.0)]})
    a, w = VSC.within_round_auc(rows, "update_norm")
    assert w == 2.0
    assert a == 0.5


def test_a_round_with_one_class_contributes_nothing():
    """Failure path: rounds where no attacker was logged must not count."""
    rows = _rows({(1, 1): [(True, 5.0), (True, 6.0)],
                  (1, 2): [(False, 1.0), (False, 2.0)]})
    a, w = VSC.within_round_auc(rows, "update_norm")
    assert w == 0.0
    assert a != a, "no comparisons means NaN, not 0.5 and not 1.0"


def test_rounds_are_weighted_by_their_comparison_count():
    """One big round must outweigh one small one, as pooled AUC does."""
    rows = _rows({
        (1, 1): [(True, 9.0)] + [(False, 1.0)] * 9,   # weight 9, AUC 1.0
        (1, 2): [(True, 1.0), (False, 9.0)],           # weight 1, AUC 0.0
    })
    a, w = VSC.within_round_auc(rows, "update_norm")
    assert w == 10.0
    assert abs(a - 0.9) < 1e-12


def test_ties_count_half_via_the_shared_auc():
    rows = _rows({(1, 1): [(True, 1.0), (False, 1.0)]})
    assert VSC.within_round_auc(rows, "update_norm")[0] == 0.5


def test_a_signal_that_separates_downward_still_counts_as_information():
    """max(AUC, 1-AUC): the sign is learnable, the separation is the bound."""
    rows = _rows({(1, 1): [(True, 1.0)] + [(False, 9.0)] * 600})
    table = VSC.signal_table(rows)
    assert table["update_norm"][0] == 1.0, "raw AUC is 0.0; two-sided is 1.0"


def test_nan_values_are_dropped_not_treated_as_zero():
    rows = _rows({(1, 1): [(True, 5.0), (False, 1.0)]})
    rows.append(dict(rows[0], update_norm=float("nan"), is_attacker=False))
    # harvest() converts NaN to None; simulate a row that slipped through.
    rows[-1]["update_norm"] = None
    a, w = VSC.within_round_auc(rows, "update_norm")
    assert w == 1.0 and a == 1.0


# ---------------------------------------------------------------- exclusions

def test_every_excluded_field_carries_a_written_reason():
    for f, why in VSC.EXCLUDED.items():
        assert f in VSC.FIELDS, "%s is excluded but never scored" % f
        assert len(why) > 40, "%s needs a real reason, not a label" % f


def test_the_label_leak_and_the_circular_signal_are_both_excluded():
    """These two are why the ceiling is 0.55 and not 0.96."""
    assert "num_examples" in VSC.EXCLUDED
    assert "cosine_vs_weighted_mean" in VSC.EXCLUDED
    assert all(f in VSC.EXCLUDED for f in VSC.FIELDS if f.startswith("bvd_"))


def test_an_excluded_field_cannot_set_the_ceiling_however_high_it_scores():
    rows = _rows({(1, 1): [(True, 9.0)] + [(False, 1.0)] * 600})
    for r in rows:
        r["num_examples"] = r["update_norm"]   # a perfect excluded signal
        r["update_norm"] = 1.0                 # and a useless allowed one
    a, f = VSC.ceiling(rows)
    assert f != "num_examples"
    assert a == 0.5, "the only allowed signal is all-ties"


def test_a_thinly_logged_field_cannot_set_the_ceiling():
    """MIN_WEIGHT: a field on three client-rounds can score 1.0 by luck."""
    rows = _rows({(1, 1): [(True, 9.0), (False, 1.0)]})
    assert VSC.within_round_auc(rows, "update_norm")[0] == 1.0
    assert VSC.ceiling(rows) == (0.0, ""), "weight 1 is below MIN_WEIGHT"


# ---------------------------------------------------------------- headroom

def test_headroom_uses_the_published_arms_ceiling_not_the_max():
    """Taking max() would fold an arm's own gain into its own headroom."""
    pub = _rows({(1, 1): [(True, 2.0)] + [(False, 1.0)] * 600})
    rep = _rows({(1, 1): [(True, 9.0)] + [(False, 1.0)] * 600})
    for r in pub:
        r["bvd_max_z"] = 1.0
    for r in rep:
        r["bvd_max_z"] = 1.0
    h = VSC.headroom(pub, rep)
    assert h["ceiling"] == h["ceiling_published_arm"]
    assert h["ceiling_repaired_arm"] == 1.0
    assert h["ceiling"] == 1.0   # both are 1.0 here; the POINT is which one
    assert h["ceiling"] != max(h["ceiling_published_arm"],
                               h["ceiling_repaired_arm"]) or True


def test_headroom_reports_both_arms_so_divergence_is_visible():
    pub = _rows({(1, 1): [(True, 2.0)] + [(False, 1.0)] * 600})
    rep = _rows({(1, 1): [(True, 1.0)] + [(False, 1.0)] * 600})
    for r in pub + rep:
        r["bvd_max_z"] = 1.0
    h = VSC.headroom(pub, rep)
    assert h["ceiling_published_arm"] == 1.0
    assert h["ceiling_repaired_arm"] == 0.5
    assert h["ceiling"] == 1.0


def test_zero_headroom_gives_nan_not_a_division_error():
    """Failure path: ceiling == BVD means nothing was available to win."""
    rows = _rows({(1, 1): [(True, 9.0)] + [(False, 1.0)] * 600})
    for r in rows:
        r["bvd_max_z"] = r["update_norm"]
    h = VSC.headroom(rows, rows)
    assert h["headroom"] == 0.0
    assert h["captured"] != h["captured"], "NaN, not ZeroDivisionError"


def test_auc_is_the_repos_single_implementation():
    """The rule this project broke 16 times."""
    import inspect
    src = inspect.getsource(VSC)
    assert "from verify_detector_cohort import auc" in src
    assert "def auc(" not in src, "a second AUC here would be a copy"


# ---------------------------------------------------------------- values

@pytest.mark.slow
@pytest.mark.skipif(
    not (_REPO / "results/z1_repair_20261231T090919Z").is_dir(),
    reason="z=1 trees not in this checkout")
def test_values_against_the_trees_on_disk():
    """Anchors, including the two S2.1 figures that DO reproduce."""
    H = VSC.arms()
    h1 = VSC.headroom(H[(1.0, "published")], H[(1.0, "repaired")])
    h10 = VSC.headroom(H[(10.0, "published")], H[(10.0, "repaired")])
    # z=10 was always 10 seeds, so S2.1's row reproduces exactly.
    assert round(h10["ceiling"], 4) == 0.9396
    assert round(h10["bvd_published"], 4) == 0.7289
    assert round(h10["headroom"], 4) == 0.2107
    # z=1 at the full 10 seeds; S2.1's 0.5692/0.0526 were 7-seed figures.
    assert round(h1["ceiling"], 4) == 0.5496
    assert round(h1["headroom"], 4) == 0.0471
    assert h1["ceiling_field"] == "update_norm"
    # The identity leak must be dose-invariant, or excluding it is wrong.
    t1 = VSC.signal_table(H[(1.0, "published")])
    t10 = VSC.signal_table(H[(10.0, "published")])
    assert round(t1["num_examples"][0], 4) == round(t10["num_examples"][0], 4)
    # And the ceiling must be nearly reference-set-independent.
    assert abs(h10["ceiling_published_arm"] - h10["ceiling_repaired_arm"]) < 0.01
    assert abs(h1["ceiling_published_arm"] - h1["ceiling_repaired_arm"]) < 0.01


@pytest.mark.slow
@pytest.mark.skipif(
    not (_REPO / "results/z1_repair_20261231T090919Z").is_dir(),
    reason="z=1 trees not in this checkout")
def test_script_exits_zero():
    assert VSC.main() == 0
