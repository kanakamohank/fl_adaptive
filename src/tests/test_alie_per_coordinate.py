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


def test_sigma_matches_an_independent_reference():
    r"""Check sigma against gradients captured separately, not against itself.

    An earlier version of this test recomputed the same expression from
    `_g_sum`/`_g_sqsum`, so any wrong-but-self-consistent formula -- say
    dropping the n/(n-1) correction from both sides -- would have passed.
    This version records every per-batch gradient with a forward hook-free
    wrapper, stacks them, and uses torch.std(unbiased=True) in float64 as
    the reference, which shares no code with the implementation.
    """
    c = _client(collect=True, lr=0.01)
    grabbed = []
    real_step = c.__class__  # unchanged; we wrap the optimiser instead

    p0 = _start()
    # Re-run training manually so each clipped gradient can be captured.
    import torch as _t
    c.set_parameters([p.copy() for p in p0])
    c.optimizer = _t.optim.SGD(c.model.parameters(), lr=0.01, momentum=0.9,
                               weight_decay=5e-4)
    c._last_lr = 0.01
    c._g_sum = [_t.zeros_like(p) for p in c.model.parameters()]
    c._g_sqsum = [_t.zeros_like(p) for p in c.model.parameters()]
    c._g_counts = [0] * len(c._g_sum)
    c._g_steps = 0
    c.model.train()
    for _ in range(2):
        for data, target in c.train_loader:
            c.optimizer.zero_grad()
            loss = c.criterion(c.model(data), target)
            loss.backward()
            _t.nn.utils.clip_grad_norm_(c.model.parameters(), max_norm=5.0)
            snap = []
            with _t.no_grad():
                for i, p in enumerate(c.model.parameters()):
                    g = p.grad.detach().clone()
                    snap.append(g)
                    c._g_sum[i].add_(g)
                    c._g_sqsum[i].addcmul_(g, g)
                    c._g_counts[i] += 1
            c._g_steps += 1
            grabbed.append(snap)
            c.optimizer.step()

    n = len(grabbed)
    assert n >= 2
    sig = c.update_sigma_per_coordinate()
    assert sig is not None
    worst = 0.0
    for i, got in enumerate(sig):
        stack = torch.stack([g[i].to(torch.float64) for g in grabbed], dim=0)
        want = stack.std(dim=0, unbiased=True) * (0.01 * math.sqrt(n))
        denom = want.abs().clamp(min=1e-12)
        worst = max(worst, float(((got.to(torch.float64) - want).abs() / denom).max()))
    assert worst < 1e-4, f"sigma disagrees with the independent reference: {worst}"


def test_config_learning_rate_is_the_one_used_for_sigma():
    r"""sigma must use the lr from config, not the constructor's.

    fit() reads `config["learning_rate"]` and falls back to self.lr. Nothing
    tested that _last_lr follows the config value, so a regression to
    self.lr would have silently mis-scaled sigma in every run with an LR
    schedule. Constructor lr and config lr are deliberately different here.
    """
    c = _client(collect=True, lr=0.01)
    c.fit(_start(), {"epochs": 2, "learning_rate": 0.05})
    assert c._last_lr == 0.05, c._last_lr
    s_cfg = c.update_sigma_per_coordinate()
    c._last_lr = 0.01
    s_ctor = c.update_sigma_per_coordinate()
    big = [(a, b) for a, b in zip(s_cfg, s_ctor) if a.numel() >= 100]
    assert big
    for a, b in big:
        m = b > 1e-12
        if m.any():
            r = a[m] / b[m]
            assert torch.allclose(r, torch.full_like(r, 5.0), atol=1e-4)


def test_accumulators_reset_between_rounds():
    """The reset is the stated reason the accumulator block exists."""
    c = _client(collect=True)
    p0 = _start()
    c.fit([p.copy() for p in p0], {"epochs": 1, "learning_rate": 0.01})
    n1, c1 = c._g_steps, list(c._g_counts)
    c.fit([p.copy() for p in p0], {"epochs": 1, "learning_rate": 0.01})
    assert c._g_steps == n1, "steps pooled across rounds instead of resetting"
    assert list(c._g_counts) == c1
    # And a longer second round must not carry the shorter first one's count.
    c.fit([p.copy() for p in p0], {"epochs": 2, "learning_rate": 0.01})
    assert c._g_steps == 2 * n1


def test_sigma_is_idempotent_and_does_not_consume_accumulators():
    """The in-place hazard: clamp_/sqrt_/mul_ must not touch the buffers."""
    c = _client(collect=True)
    c.fit(_start(), {"epochs": 2, "learning_rate": 0.01})
    sum_before = [t.clone() for t in c._g_sum]
    sq_before = [t.clone() for t in c._g_sqsum]
    a = c.update_sigma_per_coordinate()
    b = c.update_sigma_per_coordinate()
    d = c.update_sigma_per_coordinate()
    for x, y, z in zip(a, b, d):
        assert torch.equal(x, y) and torch.equal(y, z), "sigma not idempotent"
    for t, o in zip(c._g_sum, sum_before):
        assert torch.equal(t, o), "_g_sum mutated"
    for t, o in zip(c._g_sqsum, sq_before):
        assert torch.equal(t, o), "_g_sqsum mutated"


def test_parameter_with_no_gradient_gets_its_own_denominator():
    r"""A frozen parameter must not poison another's denominator.

    _g_steps counts batches; _g_counts counts observations PER parameter.
    With a frozen tensor the two differ, and sigma for the live tensors must
    still use their own count. Divided by the global count instead, a
    partially-frozen parameter's spread is understated.
    """
    c = _client(collect=True)
    ps = list(c.model.parameters())
    ps[-1].requires_grad_(False)          # freeze the last tensor
    try:
        c.fit(_start(), {"epochs": 1, "learning_rate": 0.01})
        assert c._g_counts[-1] == 0, "frozen parameter recorded observations"
        assert c._g_counts[0] == c._g_steps >= 2
        sig = c.update_sigma_per_coordinate()
        assert sig is not None
        assert float(sig[-1].abs().max()) == 0.0, \
            "frozen parameter must get sigma 0, and visibly so"
        assert float(sig[0].abs().max()) > 0.0
    finally:
        ps[-1].requires_grad_(True)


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
def test_armed_round_reports_provenance_and_guard_metrics():
    a = _alie(1.0)
    p0 = _start()
    out, n, m = a.fit([p.copy() for p in p0], {"epochs": 2, "learning_rate": 0.01})
    assert m["attack_executed"] is True
    assert m["attack_type"] == "alie"
    assert m["is_attacker"] is True
    assert m["attack_intensity"] == 1.0
    assert m["poison_norm"] > 0.0
    assert m["alie_perturbation_ratio"] > 0.0
    assert math.isfinite(m["alie_perturbation_ratio"])
    # Measured on the perturbation applied, so a per-tensor-constant
    # perturbation reads 0 whatever sigma looked like.
    assert m["alie_pert_cv_mean"] > 0.05
    assert m["alie_pert_cv_min"] > 0.0
    # The residual one-sided offset must be recorded, not implied away.
    assert 0.0 <= m["alie_dc_energy_fraction_mean"] <= 1.0
    # Output must actually differ from the honest update.
    honest, _, _ = HonestClient.fit(_alie(1.0, cid="byz0"), [p.copy() for p in p0],
                                    {"epochs": 2, "learning_rate": 0.01})
    assert any(not np.allclose(x, y) for x, y in zip(out, honest))


def test_guard_fires_when_the_uniform_shift_bug_is_reintroduced():
    r"""The guard must detect the regression, not merely coexist with it.

    An earlier guard took the CV of SIGMA. Review showed that does not
    work: collapsing sigma to its per-tensor mean at the point of use, while
    leaving the stored sigma untouched, left the metric at 0.764 and the
    alarm never fired. So this test reintroduces the bug in both shapes it
    could plausibly take and requires the guard to catch each.

    Shape A: per-coordinate sigma computed, then collapsed to its mean.
    Shape B: the original `sd = float(d.std())` scalar, computed from delta.
    """
    p0 = _start()

    class _CollapsedSigma(ALIEAttacker):
        """Shape A."""
        def _transform(self, delta):
            out = super()._transform(delta)
            if out is None:
                return None
            # Same total offset, but constant within each tensor.
            return [d - (d - o).mean() for d, o in zip(delta, out)]

    class _ScalarStd(ALIEAttacker):
        """Shape B -- verbatim the deleted implementation."""
        def _transform(self, delta):
            return [d - self.attack_intensity * float(d.std(unbiased=False))
                    for d in delta]

    for cls, label in ((_CollapsedSigma, "collapsed-to-mean"),
                       (_ScalarStd, "scalar-std")):
        a = _client(cls, cid="byz_bug", epochs=2, attack_intensity=1.0, seed=3)
        out, n, m = a.fit([p.copy() for p in p0],
                          {"epochs": 2, "learning_rate": 0.01})
        assert m["attack_executed"] is True, label
        cv = m.get("alie_pert_cv_mean")
        assert cv is not None, f"{label}: guard metric missing, so absence is the alarm"
        assert cv < 1e-6, (
            f"{label}: guard did not fire -- alie_pert_cv_mean={cv}, "
            f"but a per-tensor-constant perturbation must read 0")
        # And the DC share must saturate for a pure uniform shift.
        assert m["alie_dc_energy_fraction_mean"] > 0.99, label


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
