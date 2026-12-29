"""Tests for block [5d], the BVD reference-set repair.

The block is written BEFORE the arm it scores exists, so the failure path
-- "nobody has run this yet" -- is the live case and gets tested first.
Rendering an empty arm as a measured zero is the exact defect an external
review found in `_survives`; these exist so it cannot recur one block
below.
"""

import contextlib
import importlib.util
import io
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _load():
    import sys
    sys.path.insert(0, str(_REPO))
    sys.path.insert(0, str(_REPO / "experiments"))
    path = _REPO / "experiments" / "verify_kets_detector.py"
    spec = importlib.util.spec_from_file_location("_vkd", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


K = _load()


def _run(**kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = K.main(**kw)
    return rc, buf.getvalue()


# ------------------------------------------------------------------
# One implementation of the stratum table, not two.
# ------------------------------------------------------------------

def test_the_cohort_table_reproduces_the_published_figures():
    # REPRODUCE-FIRST. These 24 numbers were printed by the pre-refactor
    # [5c] loop. If the shared function does not return them exactly, the
    # refactor changed the measurement and no number below can be trusted.
    import verify_claims as VC
    docs = VC.load(**dict(K.KETS_CELLS, z=10.0))
    assert len(docs) == 10, f"expected the 10-seed z=10 arm, got {len(docs)}"
    t = K.cohort_table(docs)
    expect = {
        1: (0.7849, 0.6458, +0.1391, 10, 10, 0.0020, 2552),
        2: (0.7846, 0.6609, +0.1236, 10, 10, 0.0020, 2375),
        3: (0.7927, 0.6907, +0.1020, 9, 10, 0.0039, 1823),
        5: (0.8063, 0.8016, +0.0047, 6, 10, 0.8027, 647),
    }
    assert sorted(t) == sorted(expect)
    for mc, (ke, bv, df, fav, sd, p, rows) in expect.items():
        r = t[mc]
        assert round(r["kets"], 4) == ke, (mc, r["kets"])
        assert round(r["bvd"], 4) == bv, (mc, r["bvd"])
        assert round(r["diff"], 4) == df, (mc, r["diff"])
        assert r["favour"] == fav and r["seeds"] == sd, (mc, r)
        assert round(r["p"], 4) == p, (mc, r["p"])
        assert r["rows"] == rows, (mc, r["rows"])


def test_a_stratum_nobody_reached_is_absent_not_zero():
    # Absence of evidence must not be representable as a measured zero.
    import verify_claims as VC
    docs = VC.load(**dict(K.KETS_CELLS, z=10.0))
    t = K.cohort_table(docs, min_cohorts=(1, 99))
    assert 1 in t
    assert 99 not in t, "an unreachable stratum was reported as a result"


def test_the_table_returns_seed_ids_for_pairing():
    # Pairing by position instead of seed id would compare seed 4's narrow
    # AUC with seed 5's wide one and call the difference a result.
    import verify_claims as VC
    docs = VC.load(**dict(K.KETS_CELLS, z=10.0))
    t = K.cohort_table(docs)
    for mc, r in t.items():
        assert len(r["seed_ids"]) == r["seeds"] == len(r["bvd_list"]), (mc, r)
        assert len(set(r["seed_ids"])) == len(r["seed_ids"]), "duplicate seeds"


def test_an_empty_arm_is_not_scored_as_zero_rows():
    assert K.cohort_table([]) == {}


# ------------------------------------------------------------------
# The failure path, which is the CURRENT state of the tree.
# ------------------------------------------------------------------

def test_refall_says_not_run_yet_rather_than_rendering_a_verdict(monkeypatch):
    # The wide arm EXISTS now (run 2026-12-29), so the failure path can no
    # longer be reached from the real tree -- and it is the path that must
    # never regress, because rendering an absent arm as a measured zero is
    # the defect this block was written against. Serve an empty wide arm.
    real = K.VC.load
    monkeypatch.setattr(K.VC, "load",
                        lambda **kw: [] if kw.get("refall") else real(**kw))
    rc, out = _run(dose=10.0, refall=True)
    seg = out[out.index("[5d]"):out.index("[6]")]
    assert "NOT RUN YET" in seg, seg
    assert "0 cells" in seg
    assert "NOT evidence that the repair fails" in seg
    # No verdict may be printed from an arm that does not exist.
    assert "THE REPAIR WORKS" not in seg
    assert "DOES NOT RECOVER" not in seg
    # And it must say how to answer it.
    assert "preflight_kets.py --dose 10 --refall" in seg, seg
    assert rc == 0, "a missing optional arm must not fail the script"


def test_refall_is_off_by_default():
    # The block must not appear, and must not change any existing number,
    # when it was not asked for. Matched on the block HEADER, not on the
    # bare string "[5d]": [5c]'s prose now points the reader at block [5d],
    # and a substring test failed on that harmless sentence.
    _rc, out = _run(dose=10.0)
    assert "[5d] REPAIR" not in out
    assert "PLACEBO PASSES" not in out and "PLACEBO FAILS" not in out


def test_the_refall_block_does_not_disturb_5c():
    # [5c]'s four rows must be identical with and without --refall: the
    # new block reads the same table, it does not recompute it.
    _rc1, plain = _run(dose=10.0)
    _rc2, withr = _run(dose=10.0, refall=True)
    def _seg(o):
        return o[o.index("[5c]"):o.index("\n", o.index("IT CONVERGES"))]
    assert _seg(plain) == _seg(withr)
    assert "0.6458" in _seg(plain) and "0.8016" in _seg(plain)


# ------------------------------------------------------------------
# The SUCCESS path, driven by real measured tables.
#
# The wide-reference arm does not exist yet, so the branch that runs
# after an 11-hour job would otherwise never have executed. Both branches
# are driven here with real cohort_table output -- no fabricated AUCs.
# ------------------------------------------------------------------

def _real_table():
    import verify_claims as VC
    return K.cohort_table(VC.load(**dict(K.KETS_CELLS, z=10.0)))


def test_an_arm_compared_against_itself_reports_no_recovery():
    # Real data, zero difference by construction: the honest answer is
    # "does not recover", and every delta must be exactly 0.0000.
    t = _real_table()
    lines = K.repair_report(t, t, n_seeds=10)
    body = "\n".join(lines)
    # Every seed is tied, so the floor is 1.0000 and the test COULD NOT
    # have returned anything. The honest verdict is UNTESTABLE, not "no
    # recovery" -- a null from a test that cannot fail is not a finding.
    assert "UNTESTABLE" in body, body
    assert "NO IMPROVEMENT" not in body, body
    assert "IS HIGHER with a wide reference" not in body, body
    assert "+0.0000" in body or " 0.0000" in body, body
    assert "tied seed(s) carry no information" in body, body
    assert "could not have produced a significant result" in body, body


def test_a_genuinely_higher_wide_arm_reports_the_repair_works():
    # Stand-in built from REAL measurements, not invented numbers: BVD's
    # own cohort >= 5 figures play the part of a recovered arm against its
    # own cohort >= 1 figures. If widening the reference lifted BVD that
    # much, this is the text that must print.
    t = _real_table()
    wide = {1: dict(t[5], rows=t[5]["rows"])}
    narrow = {1: t[1]}
    lines = K.repair_report(narrow, wide, n_seeds=10)
    body = "\n".join(lines)
    # The two verdicts are if/elif arms of one branch, so asserting that
    # not both appear is a check that cannot fail. Assert the one that
    # must, and that the other must not.
    assert "IS HIGHER with a wide reference" in body, body
    assert "NO IMPROVEMENT" not in body, body
    assert "UNTESTABLE" not in body, body
    # And it must still name what this does NOT establish.
    assert "feedback loops" in body
    # The phrase wraps, so match within one line rather than across the
    # break: asserting the wrapped form fails on correct output.
    assert "sound under" in body
    assert "colluding cohort" in body


def test_the_verdict_needs_significance_not_just_a_positive_mean():
    # A positive but non-significant change must NOT read as a repair.
    # cohort >= 5 vs >= 3 is a real +0.11 that only 9 of 10 seeds share.
    t = _real_table()
    lines = K.repair_report({1: t[3]}, {1: t[5]}, n_seeds=10)
    body = "\n".join(lines)
    # Whatever it concludes, it must be driven by the printed p, not by
    # the sign of the mean alone.
    import re
    row = [l for l in lines if l.strip().startswith(">= 1")][0]
    p = float(re.findall(r"\s(\d\.\d{4})\s", row)[-1])
    if p < 0.05:
        assert "IS HIGHER with a wide reference" in body, (row, body)
    else:
        assert ("NO IMPROVEMENT" in body or "UNTESTABLE" in body), (row, body)


def test_pairing_uses_seed_ids_not_positions():
    # Drop seed 1 from the wide side. The remaining nine must still be
    # paired with THEIR OWN narrow values, not shifted by one.
    t = _real_table()
    w = dict(t[1])
    keep = [i for i, s in enumerate(w["seed_ids"]) if s != 1]
    w["seed_ids"] = [w["seed_ids"][i] for i in keep]
    w["bvd_list"] = [w["bvd_list"][i] for i in keep]
    lines = K.repair_report({1: t[1]}, {1: w}, n_seeds=9)
    row = [l for l in lines if l.strip().startswith(">= 1")][0]
    assert "9/9" in row or "0/9" in row, row
    # Same arm minus one seed: every pair is identical, so the change is 0.
    assert "+0.0000" in row or " 0.0000" in row, row


def test_too_few_shared_seeds_says_so_instead_of_testing():
    t = _real_table()
    w = dict(t[1])
    w["seed_ids"] = w["seed_ids"][:1]
    w["bvd_list"] = w["bvd_list"][:1]
    lines = K.repair_report({1: t[1]}, {1: w}, n_seeds=1)
    body = "\n".join(lines)
    assert "too few shared seeds (1) to pair" in body, body
    assert "NOT ANSWERED at cohort >= 1" in body, body


# ------------------------------------------------------------------
# The findings an expert review's mutation harness exposed: the verdict
# threshold, the direction guard, the floor's source and min_rows all
# survived mutation, because no test drove the cases that distinguish
# them.
# ------------------------------------------------------------------

def test_a_positive_change_that_cannot_reach_significance_is_untestable():
    # THE SEVERE ONE. With five shared seeds the floor is 0.0625, so no
    # data can reach p < 0.05. The old two-branch verdict printed "THE
    # REPAIR DOES NOT RECOVER" for a reproduced +0.1448 AUC on 5/5 seeds,
    # two lines under its own notice that the test was uninformative.
    t = _real_table()
    half = sorted(t[1]["seed_ids"])[:5]
    def _cut(row, lift=0.0):
        keep = [i for i, s in enumerate(row["seed_ids"]) if s in half]
        return dict(row,
                    seed_ids=[row["seed_ids"][i] for i in keep],
                    bvd_list=[row["bvd_list"][i] + lift for i in keep])
    lines = K.repair_report({1: _cut(t[1])}, {1: _cut(t[1], lift=0.1448)},
                            n_seeds=5)
    body = "\n".join(lines)
    row = [l for l in lines if l.strip().startswith(">= 1")][0]
    assert "+0.1448" in row, row
    assert "5/5" in row, row
    assert "UNTESTABLE" in body, body
    assert "NO IMPROVEMENT" not in body, body
    assert "IS HIGHER with a wide reference" not in body, body
    # It must still report the size, as a measurement.
    assert "+0.1448" in body and "reported as a" in body, body


def test_a_significant_change_in_the_WRONG_direction_is_not_a_repair():
    # The direction guard survived mutation because no test ever drove a
    # significant NEGATIVE change. A wide reference that makes BVD worse
    # must not read as a repair.
    t = _real_table()
    worse = dict(t[1], bvd_list=[v - 0.10 for v in t[1]["bvd_list"]])
    lines = K.repair_report({1: t[1]}, {1: worse}, n_seeds=10)
    body = "\n".join(lines)
    row = [l for l in lines if l.strip().startswith(">= 1")][0]
    assert "-0.1000" in row, row
    assert "0/10" in row, row
    assert "IS HIGHER with a wide reference" not in body, body
    assert "NO IMPROVEMENT" in body, body


def test_duplicate_seeds_are_refused_rather_than_silently_collapsed():
    # dict(zip(...)) keeps the LAST value for a repeated seed, so an arm
    # with a re-run seed reads a real +0.05 repair as p = 1.0000.
    t = _real_table()
    dup = dict(t[1],
               seed_ids=list(t[1]["seed_ids"]) + [t[1]["seed_ids"][0]],
               bvd_list=list(t[1]["bvd_list"]) + [0.99])
    lines = K.repair_report({1: t[1]}, {1: dup}, n_seeds=11)
    body = "\n".join(lines)
    assert "duplicate seed(s)" in body, body
    assert "Pairing is refused" in body, body
    # No verdict may be rendered from an arm that is not one experiment.
    assert "IS HIGHER" not in body and "NO IMPROVEMENT" not in body
    assert "UNTESTABLE" not in body


def test_a_class_pure_stratum_is_dropped_not_scored_as_nan():
    # auc() returns nan with no attackers above the threshold; nan then
    # drives exact_sign_flip to p = 0.0000, the most significant value
    # there is, from a seed that could not be scored.
    import verify_claims as VC
    docs = VC.load(**dict(K.KETS_CELLS, z=10.0))
    t = K.cohort_table(docs, min_cohorts=(8,), min_rows=1)
    if 8 in t:
        import math
        assert not math.isnan(t[8]["kets"]), t[8]
        assert not math.isnan(t[8]["bvd"]), t[8]
        assert not math.isnan(t[8]["diff"]), t[8]
        assert all(not math.isnan(x) for x in t[8]["bvd_list"])
        assert t[8]["seeds"] == len(t[8]["bvd_list"])


def test_the_sign_flip_test_refuses_nan_instead_of_returning_zero():
    from verify_targeting_decomposition import exact_sign_flip
    import pytest
    nan = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        exact_sign_flip([nan])
    with pytest.raises(ValueError, match="NaN"):
        exact_sign_flip([0.1, nan, 0.2])
    # And it still works on clean input.
    _c, _t, p, _ties = exact_sign_flip([0.1, 0.2, 0.3])
    assert p == 0.25


def test_rows_counts_only_the_seeds_that_were_scored():
    # The column is printed as coverage beside means computed over the
    # scored seeds only. It used to add the dropped seeds' rows too.
    import verify_claims as VC
    docs = VC.load(**dict(K.KETS_CELLS, z=10.0))
    t = K.cohort_table(docs, min_cohorts=(9,), min_rows=10)
    if 9 in t:
        assert t[9]["rows"] < 57 or t[9]["seeds"] == len(docs), t[9]
        assert t[9]["dropped_seeds"] == len(docs) - t[9]["seeds"], t[9]


def test_seed_list_tolerates_a_cell_with_no_seed():
    # A bare sorted() raises TypeError comparing int to None, and it
    # would do so AFTER the 11-hour run, in the line that announces the
    # arm.
    out = K.seed_list([{"config": {"seed": 2}}, {"config": {}},
                       {"config": {"seed": 1}}])
    assert out == [1, 2, None], out


def test_the_live_refall_branch_runs_end_to_end(monkeypatch):
    # [5d]'s present-arm branch had NO coverage: the tests only called
    # repair_report directly. This serves the narrow cells as the wide
    # arm, which is what would have caught attainable_floor(int) before
    # the run rather than after it.
    import verify_claims as VC
    real = VC.load
    def fake(**kw):
        if kw.get("refall"):
            return real(**dict(kw, refall=False))
        return real(**kw)
    monkeypatch.setattr(K.VC, "load", fake)
    rc, out = _run(dose=10.0, refall=True)
    seg = out[out.index("[5d]"):out.index("[6]")]
    assert "NOT RUN YET" not in seg, seg
    assert ">= 1" in seg and "+0.0000" in seg, seg
    assert "UNTESTABLE" in seg, seg
    assert rc == 0
