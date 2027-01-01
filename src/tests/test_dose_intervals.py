"""The dose curve must be resolvable, and the per-seed split must agree
with the pooled number it came from.

WHY THIS FILE EXISTS. `verify_auc.py` gave three pooled point estimates
(0.5555 / 0.8486 / 0.9881) and no way to ask whether the curve is
statistically resolved or whether more dose points are needed. A second
collection pass is exactly the place where a hand-made copy creeps in and
silently disagrees with the first, so these tests reconcile the two: the
records `collect_by_seed()` returns must rebuild `collect()`'s pooled AUC
EXACTLY, not approximately.

Marked `slow`: it loads 20 cells.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_auc as VA  # noqa: E402

pytestmark = pytest.mark.slow

requires_tree = pytest.mark.skipif(
    not (_REPO / "results/atk_alie_v2_a10_twagg").is_dir(),
    reason="dose-curve tree not in this checkout",
)


@pytest.fixture(scope="module")
def both():
    return VA.collect(), VA.collect_by_seed()


@requires_tree
def test_per_seed_records_rebuild_the_pooled_records_exactly(both):
    """RECONCILE: parts must add up to the whole, per the project rule."""
    (atk, hon, files), by_seed = both
    assert files == 20, "coverage: the documents say 20 cells"
    assert len(by_seed) == 10, "10 seeds, 2 cells each"
    for dose in (1, 5, 10):
        pooled = sorted(atk[dose])
        split = sorted(z for s in by_seed for z in by_seed[s][0][dose])
        assert len(split) == len(pooled), "dose %d row count" % dose
        assert split == pooled, "dose %d values" % dose
    hon_split = sorted(z for s in by_seed for z in by_seed[s][1])
    assert sorted(hon) == hon_split
    assert len(hon) == 4885, "the shared honest pool the documents quote"


@requires_tree
@pytest.mark.parametrize("dose,want", [(1, 0.5555), (5, 0.8486), (10, 0.9881)])
def test_pooled_anchors_still_reproduce(both, dose, want):
    (atk, hon, _files), _ = both
    assert abs(VA.auc(atk[dose], hon) - want) <= 0.0005


@requires_tree
def test_the_dose_curve_is_resolved_without_new_runs():
    """Adjacent doses must not overlap, or the curve says nothing.

    This is the measurement that answers "do we need z=2/3?": if these
    intervals were overlapping, three points would not establish a
    dose-response at all and more doses would be mandatory rather than
    optional.
    """
    rows = VA.dose_intervals()
    for dose in (1, 5, 10):
        assert rows[dose][4] == 10, "every dose must have all 10 seeds"
    (_m1, _s1, lo1, hi1, _n1, _v1) = rows[1]
    (_m5, _s5, lo5, hi5, _n5, _v5) = rows[5]
    (_m10, _s10, lo10, hi10, _n10, _v10) = rows[10]
    assert hi1 < lo5, "z=1 and z=5 intervals must be disjoint"
    assert hi5 < lo10, "z=5 and z=10 intervals must be disjoint"


@requires_tree
def test_the_uncertainty_is_concentrated_at_the_low_dose():
    """z=1 is where another dose point would buy something, and why.

    sd at z=1 is an order of magnitude above sd at z=10. A new dose point
    is worth running near z=1-3, not near z=10 where the curve is already
    pinned to four decimal places.
    """
    rows = VA.dose_intervals()
    sd1, sd10 = rows[1][1], rows[10][1]
    assert sd1 > 10 * sd10
    assert round(sd1, 4) == 0.1068
    assert round(sd10, 4) == 0.0053
    # z=1's interval straddles 0.5; z=5's and z=10's do not.
    assert rows[1][2] < 0.5 < rows[1][3]
    assert rows[5][2] > 0.5 and rows[10][2] > 0.5


@requires_tree
def test_collect_by_seed_reads_the_seed_relative_to_the_repo_root():
    """A checkout under a path containing 'seed1' must not collapse seeds."""
    by_seed = VA.collect_by_seed()
    assert sorted(by_seed) == list(range(1, 11))
