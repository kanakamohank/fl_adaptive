"""The shared AUC must equal the pairwise definition, exactly.

`verify_detector_cohort.auc` was lifted to module level and rewritten
rank-based so the KeTS scorer could import it instead of keeping a second
copy. Rank-based is O(n log n) where pairwise is O(n*m) -- the pooled KeTS
comparison is 9,941 x 39,559 = 393 million pairs -- but it is only
legitimate if it gives the SAME number, including on tied data.
"""

import importlib.util
import random
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _load():
    path = _REPO / "experiments" / "verify_detector_cohort.py"
    spec = importlib.util.spec_from_file_location("_vdc_auc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AUC = _load().auc


def _pairwise(pos, neg):
    """The definition, straight from the paper: P(pos>neg) + 0.5 P(tie)."""
    if not pos or not neg:
        return float("nan")
    n = 0.0
    for x in pos:
        n += sum(1 for y in neg if x > y) + 0.5 * sum(1 for y in neg if x == y)
    return n / (len(pos) * len(neg))


def test_matches_pairwise_on_random_continuous_data():
    rng = random.Random(0)
    for _ in range(20):
        pos = [rng.gauss(0.3, 1) for _ in range(rng.randint(5, 60))]
        neg = [rng.gauss(0.0, 1) for _ in range(rng.randint(5, 60))]
        assert AUC(pos, neg) == pytest.approx(_pairwise(pos, neg), abs=1e-12)


def test_matches_pairwise_on_heavily_tied_data():
    # The case that breaks naive rank implementations. BVD's max_z has
    # 1,363 exact zeros in the real data, so ties are not hypothetical.
    rng = random.Random(1)
    for _ in range(20):
        pos = [rng.choice([0.0, 0.0, 1.0, 2.0]) for _ in range(40)]
        neg = [rng.choice([0.0, 0.0, 1.0, 2.0]) for _ in range(60)]
        assert AUC(pos, neg) == pytest.approx(_pairwise(pos, neg), abs=1e-12)


def test_all_ties_give_exactly_one_half():
    assert AUC([1.0] * 10, [1.0] * 10) == pytest.approx(0.5, abs=1e-12)


def test_perfect_separation_is_one_and_reversed_is_zero():
    assert AUC([3.0, 4.0], [1.0, 2.0]) == pytest.approx(1.0, abs=1e-12)
    assert AUC([1.0, 2.0], [3.0, 4.0]) == pytest.approx(0.0, abs=1e-12)


def test_empty_input_returns_nan_not_a_crash():
    import math
    assert math.isnan(AUC([], [1.0]))
    assert math.isnan(AUC([1.0], []))
    assert math.isnan(AUC([], []))


def test_single_element_each_side():
    assert AUC([2.0], [1.0]) == pytest.approx(1.0)
    assert AUC([1.0], [1.0]) == pytest.approx(0.5)


def test_it_is_a_rank_statistic_so_monotone_rescaling_cannot_change_it():
    rng = random.Random(2)
    pos = [rng.gauss(0.5, 1) for _ in range(50)]
    neg = [rng.gauss(0.0, 1) for _ in range(50)]
    base = AUC(pos, neg)
    assert AUC([3 * x + 7 for x in pos],
               [3 * y + 7 for y in neg]) == pytest.approx(base, abs=1e-12)


def test_scales_to_the_pooled_kets_size():
    # 9,941 x 39,559 is 393 million pairs; the pairwise form cannot do it
    # in reasonable time and the rank form must. This is the reason the
    # refactor exists, so it is pinned.
    rng = random.Random(3)
    pos = [rng.gauss(0.1, 1) for _ in range(9941)]
    neg = [rng.gauss(0.0, 1) for _ in range(39559)]
    a = AUC(pos, neg)
    assert 0.0 <= a <= 1.0
    assert 0.5 < a < 0.65, f"expected a small positive shift, got {a}"
