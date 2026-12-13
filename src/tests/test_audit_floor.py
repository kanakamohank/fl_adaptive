r"""Detector-independent audit floor q (thesis plan P4).

WHY THIS FILE EXISTS
`p_min` and `k^-s` are both functions of the clean streak, and the streak
moves only when the detector fires. So a client the detector cannot see
earns the same verification holiday as an honest one -- measured at z=1,
attacker skip 47.5% (150/316) against honest 47.4% (1519/3202). No value of
`s` or `p_min` removes that, because both act through the same streak.

`q` is a floor the detector cannot influence. These tests pin what it must
do (bound exposure for any history) and, just as importantly, what it must
NOT be claimed to do (identify anyone).
"""
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402


def _sched(q=0.0, s=1.0, p_min=0.05):
    return TavsScheduler(
        gamma_budget=0.35, theta_low=0.3, theta_high=0.7, alpha_trust=0.7,
        tau_ramp=5.0, k_trust=3, verification_policy="backoff",
        backoff_s=s, backoff_p_min=p_min, backoff_key="streak",
        audit_floor_q=q)


def _p(sch, streak, cid="c0"):
    sch.clean_streaks[cid] = streak
    return sch.backoff_probability(cid)


# ---- default must change nothing -------------------------------------
def test_default_is_zero_and_leaves_the_schedule_identical():
    """Every result on disk was produced without q; the default must be inert."""
    a, b = _sched(q=0.0), _sched()
    assert b.audit_floor_q == 0.0
    for streak in (0, 1, 5, 19, 50, 500):
        assert _p(a, streak) == _p(b, streak)
    # and it must equal the pre-q formula exactly
    for streak in (0, 1, 5, 19, 50, 500):
        assert _p(a, streak) == max(0.05, (streak + 1) ** -1.0)


def test_q_is_validated():
    for bad in (-0.01, 1.5):
        try:
            _sched(q=bad)
        except ValueError:
            continue
        raise AssertionError(f"audit_floor_q={bad} was accepted")


# ---- what q must do --------------------------------------------------
def test_q_bounds_the_probability_for_any_streak():
    sch = _sched(q=0.1)
    for streak in (0, 1, 10, 100, 10_000):
        assert _p(sch, streak) >= 0.1 - 1e-12, streak


def test_q_bounds_expected_exposure_regardless_of_history():
    r"""The property the thesis claims: exposure is bounded by construction.

    Without q, expected rounds to the next check grows without bound in the
    streak (it is 1/p = (streak+1)^s at s=1). With q it cannot exceed 1/q.
    """
    no_q, with_q = _sched(q=0.0, p_min=0.0), _sched(q=0.1, p_min=0.0)
    for streak in (9, 99, 999):
        assert abs(1.0 / _p(no_q, streak) - (streak + 1)) < 1e-9
        assert 1.0 / _p(with_q, streak) <= 10.0 + 1e-9
    # unbounded vs bounded, stated as the contrast
    assert 1.0 / _p(no_q, 999) == 1000.0
    assert 1.0 / _p(with_q, 999) == 10.0


def test_q_dominates_p_min_when_larger_and_defers_when_smaller():
    assert _p(_sched(q=0.2, p_min=0.05), 1000) == 0.2
    assert _p(_sched(q=0.01, p_min=0.05), 1000) == 0.05


def test_q_does_not_touch_the_early_schedule_it_is_below():
    """A fresh client is already verified with probability 1; q must not lower it."""
    sch = _sched(q=0.1)
    assert _p(sch, 0) == 1.0
    assert _p(sch, 1) == 0.5          # k^-s still dominates
    assert _p(sch, 2) == 1.0 / 3.0


def test_q_applies_under_the_trust_key_too():
    """backoff_key='trust' must not bypass the floor."""
    sch = TavsScheduler(
        gamma_budget=0.35, theta_low=0.3, theta_high=0.7, alpha_trust=0.7,
        tau_ramp=5.0, k_trust=3, verification_policy="backoff",
        backoff_s=1.0, backoff_p_min=0.0, backoff_key="trust",
        backoff_k_scale=20.0, audit_floor_q=0.1)
    sch.trust_scores["c0"] = 1.0       # maximum trust -> lowest probability
    assert sch.backoff_probability("c0") >= 0.1 - 1e-12


# ---- what q must NOT be claimed to do --------------------------------
def test_q_does_not_separate_attackers_from_honest_clients():
    r"""The honest limit of this fix, pinned as a test.

    q bounds exposure; it does not identify anyone. Two clients on the same
    streak get the same probability whatever their true nature, so the
    skip-rate parity that motivated q is NOT removed by q -- only bounded.
    Claiming otherwise in the thesis would be wrong, so the test states it.
    """
    sch = _sched(q=0.1)
    assert _p(sch, 30, cid="attacker") == _p(sch, 30, cid="honest")


def test_cost_of_q_is_what_the_analysis_says():
    r"""Expected checks over a long clean run, with and without the floor.

    This is the price side of the trade-off the frontier plots. Computed
    from the real probability function, not a reimplementation.
    """
    def checks(sch, T):
        cum, n = 0.0, 0
        while True:
            cum += 1.0 / _p(sch, n)
            if cum > T:
                return n
            n += 1
    base = checks(_sched(q=0.0, p_min=0.0), 400)
    floored = checks(_sched(q=0.1, p_min=0.0), 400)
    # sqrt(2*400) ~ 28 without a floor; the floor adds checks, never removes
    assert floored > base
    assert abs(base - math.sqrt(2 * 400)) < 2.0, base


# ---- plumbing --------------------------------------------------------
def test_config_and_strategy_pass_q_through():
    import inspect
    from src.tavs_v2.tavs_esp_strategy import TavsEspConfig, TavsEspStrategy
    assert TavsEspConfig().audit_floor_q == 0.0
    assert "audit_floor_q=getattr(self.config, 'audit_floor_q', 0.0)" in \
        inspect.getsource(TavsEspStrategy), \
        "the strategy never hands q to the scheduler"


def test_runs_with_q_are_tagged_separately():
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
            synthetic_detector_recall=1.0, synthetic_detector_fpr=0.0,
            audit_floor_q=0.0)
        for k, v in kw.items():
            setattr(a, k, v)
        return _config_tag(a)

    assert "q0" not in tag(), "a q=0 run must keep its existing directory name"
    assert "q010" in tag(audit_floor_q=0.1)
    assert len({tag(), tag(audit_floor_q=0.1), tag(audit_floor_q=0.2)}) == 3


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
