r"""P5 baselines: fixed-rate verification, Krum and trimmed-mean.

WHY THIS FILE EXISTS
Without a matched-cost comparator the frontier's cost axis has nothing to
beat, and without robust aggregators the obvious question -- "could you
skip verification entirely and just aggregate robustly?" -- is unanswered.
Both are the comparators Yang et al. 2026 themselves use, so they make our
numbers comparable to a current paper.

These tests pin the two things most likely to produce a flattering
baseline by accident: an aggregator that silently degrades to FedAvg when
its preconditions fail, and a fixed-rate policy that is not actually a
fair comparator because it differs from backoff in more than the rate.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402
from src.tavs_v2.robust_baselines import (  # noqa: E402
    ROBUST_AGGREGATORS, krum, trimmed_mean)


def _updates(n_honest=7, n_attack=0, d=6, scale=50.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for i in range(n_honest):
        out[f"h{i}"] = {"w": torch.randn(d, generator=g) * 0.01 + 1.0,
                        "b": torch.randn(2, generator=g) * 0.01}
    for i in range(n_attack):
        out[f"a{i}"] = {"w": torch.full((d,), scale),
                        "b": torch.full((2,), scale)}
    return out


# ---- Krum ------------------------------------------------------------
def test_krum_picks_an_honest_update_under_a_large_attack():
    up = _updates(n_honest=7, n_attack=2, scale=50.0)
    res = krum(up, num_byzantine=2)
    assert res is not None
    # the selected update must look honest (near 1.0), not near the attack
    assert abs(float(res["w"].mean()) - 1.0) < 0.1, float(res["w"].mean())


def test_krum_returns_none_rather_than_a_silent_mean():
    r"""n < f + 3 makes the score undefined.

    Returning a mean here would be FedAvg wearing Krum's name, and the
    baseline would look as weak as no defence while appearing to be one.
    """
    assert krum(_updates(n_honest=3), num_byzantine=2) is None
    assert krum({}, num_byzantine=0) is None


def test_krum_is_deterministic_and_order_independent():
    up = _updates(n_honest=7, n_attack=2)
    a = krum(up, num_byzantine=2)
    b = krum(dict(reversed(list(up.items()))), num_byzantine=2)
    assert torch.equal(a["w"], b["w"])


def test_multi_krum_averages_the_requested_number():
    up = _updates(n_honest=7, n_attack=1)
    one = krum(up, num_byzantine=1, multi_k=1)
    three = krum(up, num_byzantine=1, multi_k=3)
    assert not torch.equal(one["w"], three["w"]), "multi_k had no effect"
    assert abs(float(three["w"].mean()) - 1.0) < 0.1


def test_krum_preserves_shapes():
    up = _updates(n_honest=7, n_attack=2)
    res = krum(up, num_byzantine=2)
    for name, t in up["h0"].items():
        assert res[name].shape == t.shape


# ---- trimmed mean ----------------------------------------------------
def test_trimmed_mean_discards_the_extremes():
    up = _updates(n_honest=8, n_attack=2, scale=50.0)
    res = trimmed_mean(up, trim_ratio=0.2)
    assert res is not None
    assert abs(float(res["w"].mean()) - 1.0) < 0.1, float(res["w"].mean())


def test_trimmed_mean_with_zero_ratio_is_the_plain_mean():
    up = _updates(n_honest=5)
    res = trimmed_mean(up, trim_ratio=0.0)
    want = torch.stack([u["w"] for u in up.values()]).mean(dim=0)
    assert torch.allclose(res["w"], want, atol=1e-6)


def test_trimmed_mean_rejects_an_impossible_ratio():
    for bad in (0.5, 0.9, -0.1):
        try:
            trimmed_mean(_updates(n_honest=5), trim_ratio=bad)
        except ValueError:
            continue
        raise AssertionError(f"trim_ratio={bad} was accepted")


def test_trimmed_mean_returns_none_rather_than_a_silent_mean():
    assert trimmed_mean({}, trim_ratio=0.2) is None


def test_trimmed_mean_is_coordinatewise_not_clientwise():
    r"""An attacker extreme in ONE coordinate must be trimmed only there.

    If the rule dropped whole clients it would also discard that client's
    honest coordinates, which is a different (and stronger) algorithm than
    the one being cited.
    """
    # The fixture must DISTINGUISH the two algorithms. An earlier version
    # used 5 honest clients at [1,1] plus an attacker at [99,1]; both
    # coordinate-wise and client-wise trimming return [1,1] there, so the
    # test passed against a client-wise implementation -- confirmed by
    # mutation, and the first replacement fixture failed the same way.
    #
    # Here, with n=6 and k=1 per tail:
    #   coord 0: [1,1,1,1,1,99] -> drop 1 and 99 -> mean 1.0
    #   coord 1: [0,0,0,0,5,10] -> drop 0 and 10 -> mean of [0,0,0,5] = 1.25
    # while dropping the whole attacker leaves coord 1 = [0,0,0,0,10],
    # mean 2.0. The two algorithms now give different answers.
    up = {}
    for i, c1 in enumerate([0.0, 0.0, 0.0, 0.0, 10.0]):
        up[f"h{i}"] = {"w": torch.tensor([1.0, c1])}
    up["a0"] = {"w": torch.tensor([99.0, 5.0])}

    res = trimmed_mean(up, trim_ratio=0.2)
    assert abs(float(res["w"][0]) - 1.0) < 1e-6, float(res["w"][0])
    assert abs(float(res["w"][1]) - 1.25) < 1e-6, float(res["w"][1])

    # Pin the discrimination: a client-wise trimmer that drops the whole
    # attacker lands on 2.0, so this fixture rejects it.
    honest_only = torch.stack([up[f"h{i}"]["w"] for i in range(5)]).mean(dim=0)
    assert abs(float(honest_only[1]) - 2.0) < 1e-6
    assert abs(float(honest_only[1]) - float(res["w"][1])) > 0.5, \
        "fixture still cannot distinguish client-wise from coordinate-wise"


def test_registry_exposes_both():
    assert set(ROBUST_AGGREGATORS) == {"krum", "trimmed_mean"}


# ---- fixed-rate (uniform) verification policy ------------------------
def _sched(policy="uniform", p=0.2):
    return TavsScheduler(
        gamma_budget=0.35, theta_low=0.3, theta_high=0.7, alpha_trust=0.7,
        tau_ramp=5.0, k_trust=3, verification_policy=policy,
        backoff_s=1.0, backoff_p_min=0.05, uniform_verify_p=p)


def test_uniform_exists_because_s_zero_is_rejected():
    r"""The baseline must be runnable in our own code.

    backoff_s=0 would be the natural way to express a fixed rate and the
    constructor rejects it, so for a while the comparator the thesis
    prices against could not be run at all.
    """
    try:
        TavsScheduler(gamma_budget=0.35, theta_low=0.3, theta_high=0.7,
                      alpha_trust=0.7, tau_ramp=5.0, k_trust=3,
                      verification_policy="backoff", backoff_s=0.0)
        raise AssertionError("backoff_s=0 was accepted after all")
    except ValueError:
        pass
    _sched()            # must construct


def test_uniform_rate_is_hit_and_ignores_the_streak():
    sch = _sched(p=0.25)
    clients = [f"c{i}" for i in range(400)]
    for c in clients:                      # past the bootstrap gate
        sch.last_verified_round[c] = 0
    # give half the clients long clean streaks: must change nothing
    for c in clients[:200]:
        sch.clean_streaks[c] = 50
    v_long = v_short = 0
    for r in range(1, 21):
        V, P, D = sch.schedule_verifications(clients, r)
        v_long += len(V & set(clients[:200]))
        v_short += len(V & set(clients[200:]))
    rate_long = v_long / (200 * 20)
    rate_short = v_short / (200 * 20)
    assert abs(rate_long - 0.25) < 0.03, rate_long
    assert abs(rate_short - 0.25) < 0.03, rate_short
    assert abs(rate_long - rate_short) < 0.03, "the streak changed the rate"


def test_uniform_keeps_the_bootstrap_gate():
    """Otherwise it is weaker than backoff, not a fair comparator."""
    sch = _sched(p=0.0)
    V, P, D = sch.schedule_verifications(["fresh"], 1)
    assert V == {"fresh"}, "a never-seen client escaped verification"


def test_uniform_marks_verified_clients_as_decoys_like_backoff():
    r"""Both policies must tell the client the same thing.

    Backoff returns every verified client as a decoy, so an evading
    adversary is never told it is being watched. If uniform did not, the
    two arms would face different adversaries and the comparison would be
    measuring the threat model, not the schedule.
    """
    sch = _sched(p=1.0)
    for c in ("c0", "c1"):
        sch.last_verified_round[c] = 0
    V, P, D = sch.schedule_verifications(["c0", "c1"], 3)
    assert V == {"c0", "c1"} and D == V and P == set()


def test_uniform_p_is_validated():
    for bad in (-0.1, 1.2):
        try:
            _sched(p=bad)
        except ValueError:
            continue
        raise AssertionError(f"uniform_verify_p={bad} was accepted")


def test_baseline_runs_are_tagged_separately():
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
            audit_floor_q=0.0, robust_aggregator="",
            uniform_verify_p=0.1)
        for k, v in kw.items():
            setattr(a, k, v)
        return _config_tag(a)

    base = tag()
    assert "agg-" not in base and "unif" not in base
    tags = {base,
            tag(robust_aggregator="krum"),
            tag(robust_aggregator="trimmed_mean"),
            tag(verification_policy="uniform", uniform_verify_p=0.1),
            tag(verification_policy="uniform", uniform_verify_p=0.25)}
    assert len(tags) == 5, "baseline runs would share a directory"
    assert "agg-krum" in tag(robust_aggregator="krum")
    assert "unif025" in tag(verification_policy="uniform",
                            uniform_verify_p=0.25)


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
