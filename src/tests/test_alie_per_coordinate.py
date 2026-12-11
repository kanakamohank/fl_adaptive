r"""ALIE must perturb PER COORDINATE, not by a per-tensor scalar.

WHY THIS FILE EXISTS
The first ALIEAttacker computed `sd = float(d.std())` and subtracted that
one number from every coordinate. That is a uniform shift of the tensor,
which displaces the update's centre -- the single thing a distance-based
detector measures best. The measured consequence was that BVD recall on
the alie arm came out HIGHER than on sign_flip (45.7% vs 43.2% under
tavs_skip) while alie carried less than half the poison magnitude (mean
poison_norm 0.719 vs 1.535, 798 attacker-rounds each). The arm therefore
measured a coordinated offset, not stealth.

These tests pin the properties that make that bug impossible to
reintroduce silently, and the properties the replacement must have:

  1. collecting gradient stats does not change training at all
  2. sigma is genuinely per-coordinate (not constant within a tensor)
  3. sigma has the right scale law (grows with lr and with sqrt(n_steps))
  4. the perturbation is sigma-shaped, not a constant offset
  5. z scales the perturbation linearly, and z=0 is the identity
  6. the attack declines to arm rather than falling back to a scalar
  7. provenance metrics are always present and the CV guard fires
"""
import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.clients.honest_client import HonestClient          # noqa: E402
from src.attacks.projection_independent import ALIEAttacker  # noqa: E402

MODEL = "cifar_cnn"
KW = {}


def _loader(n=64, batch=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    # shuffle=False so two clients built the same way see identical batches;
    # the tests below compare runs and must not differ by data order.
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=False)


def _client(cls=HonestClient, collect=False, cid="c0", lr=0.01, epochs=1, **kw):
    tl, vl = _loader(), _loader(seed=1)
    if cls is HonestClient:
        return cls(cid, MODEL, KW, tl, vl, "cpu", epochs, lr,
                   collect_grad_stats=collect)
    return cls(cid, MODEL, KW, tl, vl, device="cpu", local_epochs=epochs,
               lr=lr, **kw)


def _params(c):
    return [p.detach().numpy().copy() for p in c.model.parameters()]


def _start(seed=7):
    c = _client()
    torch.manual_seed(seed)
    return [np.asarray(p) for p in _params(c)]


# ---- 1. collecting stats must not perturb training -------------------
def test_collecting_grad_stats_does_not_change_training():
    """Bit-identical weights with stats off and on.

    If this ever fails, every result on disk produced with collection off
    becomes incomparable to results produced with it on, and the opt-in
    default stops being safe.
    """
    p0 = _start()
    outs = []
    for collect in (False, True):
        torch.manual_seed(1234)
        c = _client(collect=collect)
        out, n, m = c.fit([p.copy() for p in p0], {"epochs": 1, "learning_rate": 0.01})
        outs.append(out)
    assert len(outs[0]) == len(outs[1])
    for a, b in zip(*outs):
        assert np.array_equal(a, b), "enabling grad stats changed the trained model"


def test_sigma_is_none_without_collection():
    c = _client(collect=False)
    c.fit(_start(), {"epochs": 1, "learning_rate": 0.01})
    assert c.update_sigma_per_coordinate() is None


def test_sigma_is_none_with_fewer_than_two_steps():
    """One mini-batch has no spread, so sigma must be None, never 0 or a scalar."""
    tl = _loader(n=8, batch=8)          # exactly 1 batch
    c = HonestClient("c0", MODEL, KW, tl, _loader(seed=1), "cpu", 1, 0.01,
                     collect_grad_stats=True)
    c.fit(_start(), {"epochs": 1, "learning_rate": 0.01})
    assert c._g_steps == 1
    assert c.update_sigma_per_coordinate() is None


# ---- 2. sigma must vary across coordinates ---------------------------
def test_sigma_is_per_coordinate_not_constant():
    c = _client(collect=True)
    c.fit(_start(), {"epochs": 2, "learning_rate": 0.01})
    sig = c.update_sigma_per_coordinate()
    assert sig is not None
    big = [s for s in sig if s.numel() >= 100]
    assert big, "no tensor large enough to judge variation"
    for s in big:
        assert float(s.min()) >= 0.0, "sigma must be non-negative"
        # The bug produced a constant tensor; a real per-coordinate sigma
        # has a spread comparable to its own mean.
        assert float(s.std(unbiased=False)) > 0.0, "sigma is constant -> uniform shift bug"
        assert float(s.std(unbiased=False)) / float(s.mean()) > 0.05


def test_sigma_shapes_match_parameters():
    c = _client(collect=True)
    c.fit(_start(), {"epochs": 1, "learning_rate": 0.01})
    sig = c.update_sigma_per_coordinate()
    shapes = [tuple(p.shape) for p in c.model.parameters()]
    assert [tuple(s.shape) for s in sig] == shapes


# ---- 3. scale law ----------------------------------------------------
def test_sigma_scales_linearly_with_lr():
    """sigma = lr * sqrt(n) * s_j, so doubling lr doubles sigma.

    Both runs must see identical gradients for the ratio to be exact, so
    the comparison uses the stored per-batch statistics directly: it
    rescales one run's accumulators rather than re-training, because a
    larger lr changes the weights and hence the gradients themselves.
    """
    c = _client(collect=True, lr=0.01)
    c.fit(_start(), {"epochs": 2, "learning_rate": 0.01})
    s1 = c.update_sigma_per_coordinate()
    c._last_lr = 0.02
    s2 = c.update_sigma_per_coordinate()
    for a, b in zip(s1, s2):
        if a.numel() == 0:
            continue
        m = a > 1e-12
        if m.any():
            r = (b[m] / a[m])
            assert torch.allclose(r, torch.full_like(r, 2.0), atol=1e-4), \
                "sigma is not linear in lr"


def test_sigma_matches_hand_computed_formula():
    """Reproduce sigma from the accumulators with the documented formula."""
    c = _client(collect=True, lr=0.01)
    c.fit(_start(), {"epochs": 2, "learning_rate": 0.01})
    n = float(c._g_steps)
    assert n >= 2
    sig = c.update_sigma_per_coordinate()
    for s_sum, s_sq, got in zip(c._g_sum, c._g_sqsum, sig):
        mean = s_sum / n
        var = (s_sq / n - mean * mean).clamp(min=0.0) * (n / (n - 1.0))
        want = var.sqrt() * (c._last_lr * math.sqrt(n))
        assert torch.allclose(got, want, atol=1e-7), "formula mismatch"


# ---- 4/5. the perturbation itself ------------------------------------
def _alie(z, cid="byz0", epochs=2):
    return _client(ALIEAttacker, cid=cid, epochs=epochs, attack_intensity=z, seed=3)


def test_perturbation_is_sigma_shaped_not_constant():
    a = _alie(1.0)
    p0 = _start()
    honest, _, _ = HonestClient.fit(a, [p.copy() for p in p0],
                                    {"epochs": 2, "learning_rate": 0.01})
    sig = a.update_sigma_per_coordinate()
    assert sig is not None
    delta = [torch.as_tensor(h) - torch.as_tensor(r) for h, r in zip(honest, p0)]
    out = a._transform([d.clone() for d in delta])
    assert out is not None
    for d, o, s in zip(delta, out, sig):
        diff = d - o                      # should equal z * sigma exactly
        assert torch.allclose(diff, s, atol=1e-6), "perturbation is not z*sigma"
        if d.numel() >= 100:
            assert float(diff.std(unbiased=False)) > 0.0, \
                "perturbation constant within tensor -> uniform shift bug"


def test_z_scales_perturbation_and_zero_is_identity():
    """z must scale the perturbation exactly linearly.

    All three values of z are applied to ONE trained client. Training a
    separate client per z would give each its own sigma -- different model
    init, different gradients -- and the ratio would then measure training
    variation rather than z. An earlier version of this test did that and
    failed for that reason; the code was correct.
    """
    a = _alie(1.0)
    p0 = _start()
    honest, _, _ = HonestClient.fit(a, [p.copy() for p in p0],
                                    {"epochs": 2, "learning_rate": 0.01})
    delta = [torch.as_tensor(h) - torch.as_tensor(r) for h, r in zip(honest, p0)]
    norms = {}
    for z in (0.0, 1.0, 2.0):
        a.attack_intensity = z
        out = a._transform([d.clone() for d in delta])
        assert out is not None
        norms[z] = float(torch.sqrt(sum(((d - o) ** 2).sum()
                                        for d, o in zip(delta, out))))
    assert norms[0.0] == 0.0, "z=0 must be the identity"
    assert norms[2.0] > norms[1.0] > 0.0
    assert abs(norms[2.0] / norms[1.0] - 2.0) < 1e-5, "perturbation not linear in z"


# ---- 6. declines rather than falling back ----------------------------
def test_declines_to_arm_without_spread():
    """One batch -> no sigma -> unarmed with a named reason, honest update."""
    tl = _loader(n=8, batch=8)
    a = ALIEAttacker("byz0", MODEL, KW, tl, _loader(seed=1), device="cpu",
                     local_epochs=1, lr=0.01, attack_intensity=1.0, seed=3)
    p0 = _start()
    out, n, m = a.fit([p.copy() for p in p0], {"epochs": 1, "learning_rate": 0.01})
    assert m["is_attacker"] is True
    assert m["attack_executed"] is False
    assert m["attack_unarmed_reason"] == "no_per_coordinate_gradient_spread_available"
    assert "poison_norm" not in m, "an unarmed round must not claim a poison norm"


def test_unarmed_reason_does_not_leak_into_a_later_armed_round():
    a = _alie(1.0)
    p0 = _start()
    a._unarmed_reason = "stale_reason_from_an_earlier_round"
    out, n, m = a.fit([p.copy() for p in p0], {"epochs": 2, "learning_rate": 0.01})
    assert m["attack_executed"] is True
    assert "attack_unarmed_reason" not in m


# ---- 7. provenance and the regression guard --------------------------
def test_armed_round_reports_provenance_and_cv_guard():
    a = _alie(1.0)
    p0 = _start()
    out, n, m = a.fit([p.copy() for p in p0], {"epochs": 2, "learning_rate": 0.01})
    assert m["attack_executed"] is True
    assert m["attack_type"] == "alie"
    assert m["is_attacker"] is True
    assert m["attack_intensity"] == 1.0
    assert m["poison_norm"] > 0.0
    assert m["alie_perturbation_ratio"] > 0.0
    # The guard that would read ~0 if a scalar sigma ever came back.
    assert m["alie_sigma_cv_mean"] > 0.05
    assert m["alie_sigma_cv_min"] >= 0.0
    # Output must actually differ from the honest update.
    honest, _, _ = HonestClient.fit(_alie(1.0, cid="byz0"), [p.copy() for p in p0],
                                    {"epochs": 2, "learning_rate": 0.01})
    assert any(not np.allclose(x, y) for x, y in zip(out, honest))


def test_registry_still_exposes_alie():
    from src.attacks.projection_independent import PROJECTION_INDEPENDENT_ATTACKS
    assert PROJECTION_INDEPENDENT_ATTACKS["alie"] is ALIEAttacker
    assert ALIEAttacker.needs_grad_stats is True
    # Other attacks must not pay the collection cost.
    from src.attacks.projection_independent import (
        SignFlipAttacker, ScalingAttacker, GaussianAttacker)
    for cls in (SignFlipAttacker, ScalingAttacker, GaussianAttacker):
        assert cls.needs_grad_stats is False


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:                      # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
