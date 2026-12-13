r"""Detector strength as a controlled variable (thesis plan P3).

WHY THIS FILE EXISTS
The schedule's cost/delay trade-off is a function of the detector's
per-check detection probability `d` (docs/ANALYSIS.md P0.1). With only BVD
we observe one `d`, so a scheduler result cannot be separated from a
detector artefact -- the obvious objection to the skip-rate-parity finding.
`detector_mode` makes `d` a dial.

These modes read GROUND TRUTH and are not deployable. The tests therefore
pin the safety properties as hard as the statistical ones: the default must
stay BVD, oracle must be perfect whatever the knobs say, and a run using
them must be tagged on disk so it can never be mixed with a real-detector
run or satisfy --skip-completed for one.
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.tavs_v2.tavs_esp_strategy import TavsEspConfig, TavsEspStrategy  # noqa: E402


def _strategy(**kw):
    """A bare object carrying only the config, bound to the real method."""
    st = types.SimpleNamespace()
    st.config = TavsEspConfig(**kw)
    st.synthetic_detect = types.MethodType(
        TavsEspStrategy.synthetic_detect, st)
    return st


ATTACKERS = {f"a{i}" for i in range(50)}
HONEST = {f"h{i}" for i in range(50)}
ALL = ATTACKERS | HONEST


# ---- defaults and safety ---------------------------------------------
def test_default_is_bvd_so_existing_runs_are_unchanged():
    assert TavsEspConfig().detector_mode == "bvd"


def test_oracle_is_perfect_regardless_of_the_knobs():
    """`--detector oracle --detector-recall 0.3` must still be an oracle."""
    st = _strategy(detector_mode="oracle",
                   synthetic_detector_recall=0.3,
                   synthetic_detector_fpr=0.9)
    _in, out, _sc = st.synthetic_detect(ALL, ATTACKERS, 1)
    assert out == ATTACKERS, "oracle missed attackers or flagged honest ones"


def test_out_of_range_rates_are_rejected():
    for r, f in ((1.5, 0.0), (-0.1, 0.0), (0.5, 2.0)):
        st = _strategy(detector_mode="synthetic",
                       synthetic_detector_recall=r, synthetic_detector_fpr=f)
        try:
            st.synthetic_detect({"a0"}, {"a0"}, 1)
        except ValueError:
            continue
        raise AssertionError(f"recall={r}, fpr={f} was accepted")


def test_invalid_mode_is_rejected_by_the_strategy():
    import inspect
    src = inspect.getsource(TavsEspStrategy.aggregate_fit)
    assert "detector_mode must be 'bvd', 'synthetic' or 'oracle'" in src, \
        "an unknown detector_mode would silently fall through to BVD"


# ---- the statistics it must produce ----------------------------------
def test_recall_and_fpr_are_hit_within_sampling_error():
    """Over many rounds the realised rates must match the requested ones."""
    st = _strategy(detector_mode="synthetic",
                   synthetic_detector_recall=0.3,
                   synthetic_detector_fpr=0.1)
    tp = fp = 0
    rounds = 200
    for r in range(1, rounds + 1):
        _in, out, _sc = st.synthetic_detect(ALL, ATTACKERS, r)
        tp += len(out & ATTACKERS)
        fp += len(out & HONEST)
    recall = tp / (len(ATTACKERS) * rounds)
    fpr = fp / (len(HONEST) * rounds)
    # n = 10000 draws per rate; 4 sigma on p=0.3 is ~0.018
    assert abs(recall - 0.3) < 0.02, recall
    assert abs(fpr - 0.1) < 0.02, fpr


def test_a_client_that_stood_down_is_treated_as_a_negative():
    r"""Ground truth is "attacked THIS round", not "is an attacker".

    Under adaptive evasion an attacker that stands down submits an honest
    update. Flagging it at the recall rate would credit the detector with
    catching an attack that never happened, and would inflate `d`.
    """
    st = _strategy(detector_mode="synthetic",
                   synthetic_detector_recall=1.0, synthetic_detector_fpr=0.0)
    stood_down = {"a0"}
    _in, out, _sc = st.synthetic_detect({"a0", "a1"}, {"a1"}, 1)
    assert out == {"a1"}
    assert not (out & stood_down), "a client that did not attack was flagged"


def test_zero_recall_flags_nothing_and_one_flags_every_attacker():
    st0 = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.0,
                    synthetic_detector_fpr=0.0)
    st1 = _strategy(detector_mode="synthetic", synthetic_detector_recall=1.0,
                    synthetic_detector_fpr=0.0)
    assert st0.synthetic_detect(ALL, ATTACKERS, 1)[1] == set()
    assert st1.synthetic_detect(ALL, ATTACKERS, 1)[1] == ATTACKERS


# ---- determinism and independence ------------------------------------
def test_draws_are_reproducible_for_the_same_round_and_key():
    a = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5)
    b = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5)
    for r in (1, 2, 7):
        assert a.synthetic_detect(ALL, ATTACKERS, r)[1] == \
            b.synthetic_detect(ALL, ATTACKERS, r)[1]


def test_draws_differ_between_rounds():
    st = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5)
    sets = {frozenset(st.synthetic_detect(ALL, ATTACKERS, r)[1])
            for r in range(1, 11)}
    assert len(sets) > 1, "the same clients are flagged every round"


def test_result_does_not_depend_on_client_iteration_order():
    r"""Set iteration order is not stable; the verdict must not follow it."""
    st = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5,
                   synthetic_detector_fpr=0.2)
    a = st.synthetic_detect(list(ALL), ATTACKERS, 3)[1]
    b = st.synthetic_detect(list(reversed(sorted(ALL))), ATTACKERS, 3)[1]
    assert a == b


def test_a_different_master_key_gives_different_draws():
    a = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5,
                  master_key=b"key_one")
    b = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5,
                  master_key=b"key_two")
    same = sum(a.synthetic_detect(ALL, ATTACKERS, r)[1]
               == b.synthetic_detect(ALL, ATTACKERS, r)[1]
               for r in range(1, 11))
    assert same < 10, "the master key does not affect the draws"


# ---- the contract the caller relies on -------------------------------
def test_returns_the_same_shape_as_bvd_and_scores_match_the_verdict():
    r"""behavior_scores must be 0/1 and agree with the outlier set.

    The streak also resets on `behavior_score <= cutoff`
    (algo1_tavs_scheduler:489), so if the scores disagreed with the flags
    the schedule would be driven by two different detectors at once and `d`
    would stop meaning what the analysis says.
    """
    st = _strategy(detector_mode="synthetic", synthetic_detector_recall=0.5,
                   synthetic_detector_fpr=0.3)
    inliers, outliers, scores = st.synthetic_detect(ALL, ATTACKERS, 5)
    assert inliers | outliers == ALL and not (inliers & outliers)
    assert set(scores) == ALL
    for cid, sc in scores.items():
        assert sc in (0.0, 1.0)
        assert (sc == 0.0) == (cid in outliers)
    cutoff = TavsEspConfig().streak_score_cutoff
    for cid in outliers:
        assert scores[cid] <= cutoff, "flagged client would keep its streak"
    for cid in inliers:
        assert scores[cid] > cutoff, "clean client would lose its streak"


# ---- the on-disk safety tag ------------------------------------------
def test_synthetic_runs_are_tagged_and_bvd_runs_are_not():
    import argparse
    from experiments.pilot_skip_comparison import _config_tag

    def tag(**kw):
        a = argparse.Namespace(
            data_split="dirichlet", data_alpha=1.0, num_clients=50,
            clients_per_round=10, noisy_client_fraction=0.4,
            label_noise_rate=1.0, label_noise_type="cifar10n",
            cifar10n_label_set="worst", local_epochs=5,
            trust_signal="pretrain_loss_var",
            pretrain_loss_var_rescale="0.6,1.5", alpha_trust=0.7,
            trust_weighted_aggregation=True, verification_policy="backoff",
            backoff_s=1.0, backoff_p_min=0.05, byzantine_fraction=0.0,
            log_oracle_signals=True, detector_mode="bvd",
            synthetic_detector_recall=1.0, synthetic_detector_fpr=0.0)
        for k, v in kw.items():
            setattr(a, k, v)
        return _config_tag(a)

    base = tag()
    assert "det-" not in base, "a plain BVD run must not gain a tag"
    syn = tag(detector_mode="synthetic", synthetic_detector_recall=0.3,
              synthetic_detector_fpr=0.1)
    assert "det-synthetic-r030-f010" in syn
    orc = tag(detector_mode="oracle")
    assert "det-oracle-r100-f000" in orc
    # and the three must land in DIFFERENT directories, or --skip-completed
    # would let one satisfy another
    assert len({base, syn, orc}) == 3


def test_every_round_warns_that_it_is_not_a_defence_result():
    import inspect
    src = inspect.getsource(TavsEspStrategy.aggregate_fit)
    assert "EXPERIMENTAL CONTROL using ground truth" in src
    assert "NOT a defence result" in src


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
