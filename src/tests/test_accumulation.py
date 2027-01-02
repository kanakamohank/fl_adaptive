"""The accumulation model must be one executable definition.

WHY. docs/NEXT_DETECTOR.md S3's figures came from three session scratch
files no repo file contained. `experiments/verify_accumulation.py` is
those three, ported. Most of these tests use synthetic fixtures with a
KNOWN answer, so the definitions are pinned without touching a results
tree -- that is the difference between a test and a re-run.

The fixture tests are the load-bearing ones: a variance decomposition is
only meaningful if sigma_b^2, sigma_w^2 and the asymptote are each
computed the one stated way.
"""

import math
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_accumulation as VA  # noqa: E402


def _rows(spec, field="update_norm"):
    """spec: {(seed, round): [(byz, value), ...]} -> extract-shaped rows."""
    out = []
    for (seed, rnd), clients in spec.items():
        for i, (byz, val) in enumerate(clients):
            row = {"seed": seed, "round": rnd, "cfg": "c%d" % i, "byz": byz}
            for f in VA.SCALARS:
                row[f] = None
            row[field] = val
            row["num_examples"] = 100.0
            out.append(row)
    return out


# ------------------------------------------------------------ the model

def test_asymptote_is_the_stated_formula():
    """Phi(Delta / sqrt(2 sigma_b^2)), checked against a hand value."""
    vc = {"delta": 1.0, "sb2": 0.5, "sw2": 0.0, "nbar": 1.0}
    assert abs(VA.asymptote(vc) - VA.Phi(1.0)) < 1e-12
    assert abs(VA.asymptote(vc) - 0.8413447) < 1e-6


def test_zero_between_client_variance_means_no_ceiling():
    """sigma_b^2 = 0 is the sqrt(T) special case: separation is unbounded."""
    assert VA.asymptote({"delta": 0.1, "sb2": 0.0}) == float("inf")


def test_sigma_b_squared_subtracts_the_sampling_variance_of_a_clients_mean():
    """Without the subtraction sigma_b^2 is biased up and the ceiling too low.

    Build clients with IDENTICAL true offsets (so sigma_b^2 is truly 0) but
    noisy rounds. The observed variance of their means is sigma_w^2/n > 0;
    only the corrected estimator returns ~0.
    """
    import random
    rng = random.Random(7)
    ser = {}
    for i in range(40):
        z = [rng.gauss(0.0, 1.0) for _ in range(50)]
        ser[(1, "c%d" % i)] = (i < 20, z)
    vc = VA.variance_components(ser)
    assert abs(vc["sw2"] - 1.0) < 0.1, "within-client variance recovered"
    assert vc["sb2"] < 0.05, "no real between-client spread -> sigma_b^2 ~ 0"
    assert vc["vobs"] > vc["sb2"], "the raw observed variance is larger"


def test_sigma_b_squared_is_floored_at_zero_not_negative():
    """Failure path: the subtraction can overshoot on small samples."""
    ser = {(1, "a"): (True, [0.0] * 30), (1, "b"): (True, [0.0] * 30),
           (1, "c"): (False, [0.0] * 30), (1, "d"): (False, [0.0] * 30)}
    vc = VA.variance_components(ser)
    assert vc["sb2"] == 0.0


def test_variance_components_refuses_a_class_with_too_few_clients():
    """Failure path: one attacker cannot estimate a between-client spread."""
    ser = {(1, "a"): (True, [1.0, 2.0]),
           (1, "b"): (False, [1.0, 2.0]), (1, "c"): (False, [1.0, 2.0])}
    with pytest.raises(ValueError, match="need >=2 clients per class"):
        VA.variance_components(ser)


def test_clients_seen_once_are_dropped_from_the_decomposition():
    """A single observation has no within-client variance to contribute."""
    ser = {(1, "a"): (True, [1.0]), (1, "b"): (True, [1.0, 1.5]),
           (1, "c"): (True, [0.9, 1.4]),
           (1, "d"): (False, [0.0, 0.5]), (1, "e"): (False, [0.1, 0.4])}
    vc = VA.variance_components(ser)
    assert vc["n_att"] == 2, "the 1-observation client is excluded"


# ------------------------------------------------------- growth exponent

def test_growth_exponent_recovers_one_half_for_true_sqrt_growth():
    """d_eff = c*sqrt(n) must give p = 0.50, the sqrt(T) case."""
    pairs = [(n, VA.Phi(0.2 * math.sqrt(n) / math.sqrt(2)))
             for n in (10, 25, 50, 100, 200, 500)]
    p, npts = VA.growth_exponent(pairs)
    assert npts == 6
    assert abs(p - 0.5) < 0.01


def test_growth_exponent_recovers_zero_for_a_saturated_curve():
    pairs = [(n, 0.60) for n in (10, 25, 50, 100, 200, 500)]
    p, _ = VA.growth_exponent(pairs)
    assert abs(p) < 1e-6


def test_growth_exponent_is_not_estimable_from_too_few_usable_points():
    """Failure path: AUC <= 0.5 has no log, and must not be silently zeroed."""
    p, npts = VA.growth_exponent([(10, 0.50), (25, 0.49), (50, 0.4)])
    assert p is None and npts == 0


def test_phinv_inverts_phi():
    for x in (-2.0, -0.5, 0.0, 0.5, 2.0):
        assert abs(VA.Phinv(VA.Phi(x)) - x) < 1e-6
    assert VA.Phinv(0.0) != VA.Phinv(0.0), "out of range -> NaN"
    assert VA.Phinv(1.0) != VA.Phinv(1.0)


# --------------------------------------------------------- per-round core

def test_top_decile_on_a_ten_client_cohort_is_the_single_maximum():
    """This is why count_topdec is a TAIL statistic, not a mean."""
    rows = _rows({(1, 1): [(True, 9.0)] + [(False, float(i)) for i in range(9)]})
    rec = VA.per_round_scores(rows, "update_norm")[(1, 1)]
    assert sum(td for _c, _b, _d, _z, td in rec) == 1


def test_z_is_none_when_the_cohort_has_no_spread():
    """Failure path: a collapsed round must not divide by zero."""
    rows = _rows({(1, 1): [(True, 2.0), (False, 2.0), (False, 2.0)]})
    rec = VA.per_round_scores(rows, "update_norm")[(1, 1)]
    assert all(z is None for _c, _b, _d, z, _t in rec)


def test_orientation_is_fixed_once_and_flips_an_inverted_signal():
    low = _rows({(1, r): [(True, 0.0), (False, 5.0), (False, 6.0)]
                 for r in range(1, 21)})
    prs = VA.per_round_scores(low, "update_norm")
    sign, auc_z, npos, nneg = VA.orientation(prs)
    assert sign == -1, "attackers score LOW here"
    assert auc_z < 0.5
    assert (npos, nneg) == (20, 40)
    # And the flip must make the accumulated statistic separate upward.
    acc = VA.accumulate(prs, sign, 1, 500)
    pos = [st["mean_z"] for b, _n, st in acc.values() if b]
    neg = [st["mean_z"] for b, _n, st in acc.values() if not b]
    assert min(pos) > max(neg)


def test_a_negative_sign_inverts_the_top_decile_to_the_bottom_decile():
    low = _rows({(1, r): [(True, 0.0)] + [(False, float(i + 1))
                                          for i in range(9)]
                 for r in range(1, 11)})
    prs = VA.per_round_scores(low, "update_norm")
    sign, _a, _p, _n = VA.orientation(prs)
    assert sign == -1
    acc = VA.accumulate(prs, sign, 1, 500)
    atk = [st["count_topdec"] for b, _n, st in acc.values() if b][0]
    assert atk == 10.0, "the attacker is in the BOTTOM decile every round"


def test_cusum_k_is_explicit_and_one_sided():
    assert VA.CUSUM_K == 0.5
    assert VA.cusum([-5.0, -5.0, -5.0]) == 0.0, "never goes negative"
    assert VA.cusum([2.0, 2.0]) == 3.0, "(2-0.5) + (2-0.5)"


def test_accumulate_respects_the_round_bound():
    rows = _rows({(1, r): [(True, float(r)), (False, 0.0), (False, 1.0)]
                  for r in range(1, 11)})
    prs = VA.per_round_scores(rows, "update_norm")
    sign, _a, _p, _n = VA.orientation(prs)
    assert VA.accumulate(prs, sign, 1, 5)["c0"][1] == 5
    assert VA.accumulate(prs, sign, 1, 500)["c0"][1] == 10


def test_accumulate_ignores_other_seeds():
    rows = _rows({(1, 1): [(True, 5.0), (False, 0.0), (False, 1.0)],
                  (2, 1): [(True, 5.0), (False, 0.0), (False, 1.0)]})
    prs = VA.per_round_scores(rows, "update_norm")
    sign, _a, _p, _n = VA.orientation(prs)
    assert VA.accumulate(prs, sign, 1, 500)["c0"][1] == 1


# ------------------------------------------------------------ residualise

def test_residualising_removes_a_perfectly_linear_leak():
    """If the signal IS num_examples, the residual must be ~0 for everyone."""
    rows = []
    for i in range(10):
        rows.append({"seed": 1, "round": 1, "cfg": "c%d" % i, "byz": i < 2,
                     **{f: None for f in VA.SCALARS}})
        rows[-1]["num_examples"] = 100.0 + 10 * i
        rows[-1]["update_norm"] = 3.0 + 2.0 * (100.0 + 10 * i)
    out = VA.residualise_on(rows, "update_norm")
    assert all(abs(r["update_norm"]) < 1e-9 for r in out)


def test_residualising_keeps_a_signal_orthogonal_to_the_leak():
    rows = []
    for i in range(10):
        rows.append({"seed": 1, "round": 1, "cfg": "c%d" % i, "byz": i < 2,
                     **{f: None for f in VA.SCALARS}})
        rows[-1]["num_examples"] = 100.0
        rows[-1]["update_norm"] = float(i)
    out = VA.residualise_on(rows, "update_norm")
    vals = sorted(r["update_norm"] for r in out)
    assert abs(vals[-1] - vals[0] - 9.0) < 1e-9, "spread preserved"


# -------------------------------------------------------------- structure

def test_the_scan_is_the_1274_cells_the_document_claims():
    assert len(VA.DETECTOR_SIGNALS) == 14
    assert len(VA.STATS) == 7
    assert len(VA.FULL_T_GRID) == 13
    assert 14 * 7 * 13 == 1274


def test_mean_type_and_tail_type_partition_the_accumulators():
    """The SCOPE note depends on this split being exhaustive and disjoint."""
    assert VA.MEAN_TYPE | VA.TAIL_TYPE == set(VA.STATS)
    assert not (VA.MEAN_TYPE & VA.TAIL_TYPE)


def test_the_two_excluded_signals_are_out_of_the_scan_with_reasons():
    assert "num_examples" not in VA.DETECTOR_SIGNALS
    assert "cosine_vs_weighted_mean" not in VA.DETECTOR_SIGNALS
    for f, why in VA.EXCLUDED.items():
        assert f in VA.SCALARS and len(why) > 40


def test_auroc_comes_from_the_production_module():
    import inspect
    src = inspect.getsource(VA)
    assert "import _signals as S" in src
    assert "def auroc(" not in src


def test_extract_exits_cleanly_on_an_empty_tree():
    with pytest.raises(SystemExit):
        VA.extract("results/__does_not_exist__")


# ------------------------------------------------------------ real values

@pytest.mark.slow
@pytest.mark.skipif(not (_REPO / VA.REPAIR_TREE).is_dir(),
                    reason="z=1 repair tree not in this checkout")
def test_the_published_7_seed_figures_reproduce_exactly():
    """FIDELITY. This is what shows the port is the same computation.

    docs/NEXT_DETECTOR.md S3.3's ten cells were computed on this tree when
    it held 7 seeds. Restricted to seeds 1-7 every one must come back to
    4 dp, or the port is a different calculation wearing the same name.
    """
    rows = [r for r in VA.extract(VA.REPAIR_TREE) if r["seed"] <= 7]
    assert sorted({r["seed"] for r in rows}) == [1, 2, 3, 4, 5, 6, 7]
    lf = VA.variance_components(VA.series(rows, "update_norm", True)[0])
    raw = VA.variance_components(VA.series(rows, "update_norm", False)[0])
    assert round(lf["delta"], 4) == 0.1392
    assert round(lf["sw2"], 4) == 0.7609
    assert round(lf["sb2"], 4) == 0.1732
    assert round(VA.asymptote(lf), 4) == 0.5935
    assert round(raw["delta"], 4) == 0.2186
    assert round(raw["sw2"], 4) == 0.7417
    assert round(raw["sb2"], 4) == 0.1877
    assert round(VA.asymptote(raw), 4) == 0.6394


@pytest.mark.slow
@pytest.mark.skipif(not (_REPO / VA.REPAIR_TREE).is_dir(),
                    reason="z=1 repair tree not in this checkout")
def test_the_ten_seed_figures_are_what_the_documents_now_carry():
    rows = VA.extract(VA.REPAIR_TREE)
    assert sorted({r["seed"] for r in rows}) == list(range(1, 11))
    lf = VA.variance_components(VA.series(rows, "update_norm", True)[0])
    assert round(lf["delta"], 4) == 0.0749
    assert round(lf["sb2"], 4) == 0.1778
    assert round(VA.asymptote(lf), 4) == 0.5500
    # The finding: heterogeneity dwarfs the attack offset, by MORE than the
    # 7-seed figures said. sqrt(0.1778)/0.0749 = 5.6 against 3.0.
    assert lf["sb2"] ** 0.5 / lf["delta"] > 5.0


@pytest.mark.slow
@pytest.mark.skipif(not (_REPO / VA.REPAIR_TREE).is_dir(),
                    reason="z=1 repair tree not in this checkout")
def test_the_tail_statistic_exceeds_the_mean_type_asymptote():
    """S3's SCOPE note: a tail count is not bounded by the mean's ceiling."""
    rows = VA.extract(VA.REPAIR_TREE)
    seeds = sorted({r["seed"] for r in rows})
    src = VA.residualise_on(rows, "cosine_vs_simple_mean")
    prs = VA.per_round_scores(src, "cosine_vs_simple_mean")
    sign, _a, _p, _n = VA.orientation(prs)
    tail = VA.pooled_client_auc(prs, sign, seeds, 500, "count_topdec")[0]
    lf = VA.variance_components(VA.series(rows, "update_norm", True)[0])
    assert round(tail, 4) == 0.5736
    assert tail > VA.asymptote(lf)


@pytest.mark.slow
@pytest.mark.skipif(not (_REPO / VA.REPAIR_TREE).is_dir(),
                    reason="z=1 repair tree not in this checkout")
def test_script_exits_zero_at_both_sample_sizes():
    assert VA.main() == 0
    assert VA.main(only_seeds=[1, 2, 3, 4, 5, 6, 7]) == 0
