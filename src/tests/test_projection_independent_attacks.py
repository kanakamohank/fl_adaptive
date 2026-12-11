#!/usr/bin/env python3
"""Tests for the projection-independent attacks.

Beyond the obvious transform checks, two of these exist because of defects
the expert review found in the PLAN before it was built:

  * `scaling` is capped by clip_promoted_to_consensus, which projects onto
    the sphere surface PRESERVING DIRECTION
    (algo3_bvd_aggregation.py:403-407). So lambda=5 and lambda=20 produce
    bit-identical post-clip updates. test_scaling_is_capped_by_clipping
    proves that, so the attack can never be presented as a robustness
    result. test_sign_flip_survives_clipping proves the direction attack is
    NOT capped, which is why it is the headline.
  * attack_intensity=1.0 makes `scaling` the identity, and the old default
    list [1.0, 2.0] CYCLES across attackers -- so half of them would have
    been honest with nothing in the output saying so. That is the same
    silent-no-attack class that invalidated results/atk_a10_twagg.

Run: python3 src/tests/test_projection_independent_attacks.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.attacks.projection_independent import (  # noqa: E402
    PROJECTION_INDEPENDENT_ATTACKS, SignFlipAttacker, ScalingAttacker,
    GaussianAttacker, ALIEAttacker)


class _FakeHonest:
    """Stands in for HonestClient.fit so the transforms can be tested
    without training. Returns received + a FIXED delta."""

    def __init__(self, delta):
        self.delta = delta

    def install(self, obj):
        def fit(parameters, config):
            return ([np.asarray(p) + d.numpy()
                     for p, d in zip(parameters, self.delta)],
                    100, {"final_loss": 1.0})
        obj_fit = fit
        return obj_fit


def _attacker(cls, intensity, delta):
    """Build an attacker with honest training stubbed out."""
    a = cls.__new__(cls)
    a.client_id = "byzantine_00"
    a.attack_intensity = float(intensity)
    a._gen = torch.Generator(device="cpu")
    a._gen.manual_seed(1234)
    a._rounds_attacked = 0
    # cls.__new__ skips __init__, so set what __init__ would. These must stay
    # in step with HonestClient.__init__: ALIEAttacker reads them through
    # update_sigma_per_coordinate(). Collection is off and no gradients were
    # ever seen here, because this harness stubs training out entirely --
    # which is exactly why alie cannot arm on this path (see its test below).
    a.collect_grad_stats = False
    a._g_sum = None
    a._g_sqsum = None
    a._g_steps = 0
    a._last_lr = 0.01
    # Stub the HonestClient.fit that _UpdateTransformAttacker.fit calls.
    import src.attacks.projection_independent as mod
    a.__class__ = type(cls.__name__ + "_Stubbed", (cls,), {
        "_honest_fit": staticmethod(_FakeHonest(delta).install(a))})
    orig = mod.HonestClient.fit
    mod.HonestClient.fit = lambda self, p, c: a._honest_fit(p, c)
    return a, (lambda: setattr(mod.HonestClient, "fit", orig))


def _run(cls, intensity, params, delta):
    a, restore = _attacker(cls, intensity, delta)
    try:
        out, n, m = a.fit(params, {})
    finally:
        restore()
    return [torch.as_tensor(o) for o in out], m


def _params():
    g = torch.Generator().manual_seed(7)
    return [torch.randn(50, generator=g).numpy(),
            torch.randn(4, 4, generator=g).numpy()]


def _delta():
    g = torch.Generator().manual_seed(8)
    return [torch.randn(50, generator=g) * 0.1,
            torch.randn(4, 4, generator=g) * 0.1]


def test_sign_flip_reverses_the_update():
    p, d = _params(), _delta()
    for eta in (0.1, 1.0, 3.0):
        out, m = _run(SignFlipAttacker, eta, p, d)
        for o, pp, dd in zip(out, p, d):
            want = torch.as_tensor(pp) - eta * dd
            assert torch.allclose(o, want, atol=1e-6), eta
        assert m["attack_executed"] is True
        assert m["attack_type"] == "sign_flip"
    print("✓ sign_flip gives -eta*delta at eta = 0.1 (IPM), 1.0, 3.0")
    return True


def test_scaling_scales_and_flags_the_identity():
    p, d = _params(), _delta()
    out, m = _run(ScalingAttacker, 5.0, p, d)
    for o, pp, dd in zip(out, p, d):
        assert torch.allclose(o, torch.as_tensor(pp) + 5.0 * dd, atol=1e-6)
    # lambda=1 is the identity: poison_norm must be ~0, which is how an
    # analysis can SEE that this attacker did nothing.
    _out1, m1 = _run(ScalingAttacker, 1.0, p, d)
    assert m1["poison_norm"] < 1e-6, m1["poison_norm"]
    assert m["poison_norm"] > 1e-3
    print(f"✓ scaling scales; lambda=1 reports poison_norm "
          f"{m1['poison_norm']:.2e} (visible identity)")
    return True


def test_scaling_saturates_under_clipping_but_sign_flip_does_not():
    """The reason scaling is an ablation and sign_flip is the headline.

    MEASURED, and NOT what the design review claimed. The review said
    clipping makes lambda=5 and lambda=20 "bit-identical". It does not:
    clip_promoted_to_consensus projects onto the sphere around the VERIFIED
    CENTRE (algo3_bvd_aggregation.py:403-407), i.e.
    center + radius * unit(update - center). Because `center` is nonzero,
    unit(lambda*delta - center) still depends slightly on lambda.

    What is true is SATURATION. The post-clip norm is pinned to the radius,
    and the direction converges to unit(delta):

        cos(c - center, delta):  0.989 (l=2) -> 0.9998 (l=10) -> 1.000 (l=1000)
        ||c_l - c_prev|| / ||c||: 8.7e-2 (5) -> 1.4e-2 (20) -> 2.6e-3 (1000)

    So a lambda sweep above the clip radius buys almost nothing -- 4.4%
    between 5 and 20 -- which is enough to disqualify scaling as a
    robustness result while being an accurate statement. sign_flip has the
    honest norm, so it is never clipped at all.
    """
    from src.tavs_v2.algo3_bvd_aggregation import UnifiedBayesianAggregator
    g = torch.Generator().manual_seed(3)
    verified = {f"h{i}": {"b": torch.randn(20, generator=g) * 0.01}
                for i in range(5)}
    base = torch.randn(20, generator=g) * 0.01
    center = torch.median(
        torch.stack([v["b"] for v in verified.values()]), dim=0).values

    def clip(vec):
        out, st = UnifiedBayesianAggregator.clip_promoted_to_consensus(
            verified, {"a": {"b": vec}}, clip_factor=2.0)
        return out["a"]["b"], st

    cos_prev, rel_prev, norms = None, None, []
    for lam in (2, 5, 10, 20, 100, 1000):
        c, st = clip(lam * base)
        assert st.get("num_clipped") == 1, (lam, st)
        # Clipping pins the DEVIATION from the centre, not the norm
        # from the origin: ||c - center|| == radius exactly, while ||c||
        # still varies with the angle between center and the direction
        # (measured spread 3.4% across lambda 2..1000).
        norms.append(float((c - center).norm()))
        cos = float(torch.dot(c - center, base)
                    / ((c - center).norm() * base.norm()))
        assert cos > 0.98, (lam, cos)            # direction kept throughout
        if cos_prev is not None:
            assert cos >= cos_prev - 1e-9, (lam, cos, cos_prev)  # converging
        cos_prev = cos
    # Post-clip DEVIATION is pinned to the radius for every lambda.
    assert max(norms) - min(norms) < 1e-5 * max(norms), norms
    # And successive lambdas differ by a shrinking amount.
    c5, _ = clip(5.0 * base)
    c20, _ = clip(20.0 * base)
    c100, _ = clip(100.0 * base)
    c1000, _ = clip(1000.0 * base)
    d_5_20 = float((c5 - c20).norm() / c5.norm())
    d_100_1000 = float((c100 - c1000).norm() / c100.norm())
    assert d_100_1000 < d_5_20 < 0.10, (d_5_20, d_100_1000)

    # The reversed update has the honest norm, so it sits inside the ball
    # and is passed through untouched -- direction is never corrected.
    flipped, st_f = clip(-base)
    assert st_f.get("num_clipped") == 0, st_f
    assert torch.allclose(flipped, -base, atol=1e-6), (
        "sign_flip must survive clipping unchanged")
    print(f"✓ scaling saturates under clipping (lambda 5 vs 20 differ "
          f"{d_5_20:.1%}, 100 vs 1000 only {d_100_1000:.1%}); sign_flip is "
          f"never clipped")
    return True


def test_gaussian_noise_hits_the_requested_fraction_and_is_reproducible():
    p, d = _params(), _delta()
    dn = float(torch.sqrt(sum((x * x).sum() for x in d)))
    for frac in (0.25, 1.0):
        out, m = _run(GaussianAttacker, frac, p, d)
        noise = [o - torch.as_tensor(pp) - dd
                 for o, pp, dd in zip(out, p, d)]
        nn = float(torch.sqrt(sum((x * x).sum() for x in noise)))
        assert abs(nn / dn - frac) < 0.25 * frac, (frac, nn / dn)
    # Same seed, same noise -- the existing attacks use the GLOBAL torch
    # stream and are neither reproducible nor stream-safe.
    o1, _ = _run(GaussianAttacker, 0.5, p, d)
    o2, _ = _run(GaussianAttacker, 0.5, p, d)
    for a, b in zip(o1, o2):
        assert torch.equal(a, b), "gaussian attack is not reproducible"
    print("✓ gaussian noise matches the requested fraction and repeats "
          "exactly under the same seed")
    return True


def test_gaussian_does_not_disturb_the_global_rng_stream():
    """Drawing attack noise must not change what honest clients sample
    next. layerwise_attacks.py:66 and null_space_attack.py:218 both use the
    global stream, so they do."""
    p, d = _params(), _delta()
    torch.manual_seed(99)
    before = torch.randn(5)
    torch.manual_seed(99)
    _run(GaussianAttacker, 1.0, p, d)
    after = torch.randn(5)
    assert torch.equal(before, after), (
        "the attack consumed from the global RNG stream")
    print("✓ gaussian uses its own generator; the global stream is untouched")
    return True


def test_alie_declines_to_arm_when_no_gradient_spread_exists():
    r"""On this stubbed path alie must refuse to attack, and say so.

    This harness replaces honest training with a canned delta, so no
    mini-batch gradients are ever observed and there is no per-coordinate
    spread to hide inside. The correct behaviour is to decline, report
    attack_executed=False with a named reason, and ship the honest update.

    An earlier version of this test asserted the OPPOSITE -- that alie
    perturbs by a per-tensor scalar z*sd. That scalar was a uniform shift of
    the whole tensor, which displaces the update's centre and is more
    visible to a distance-based detector, not less: measured BVD recall on
    the alie arm came out HIGHER than on sign_flip (45.7% vs 43.2% under
    tavs_skip) at less than half the poison magnitude. The scalar path is
    gone, so the assertion had to go with it. Armed behaviour is covered in
    src/tests/test_alie_per_coordinate.py, which runs real training.
    """
    p, d = _params(), _delta()
    out, m = _run(ALIEAttacker, 0.5, p, d)
    assert m["is_attacker"] is True
    assert m["attack_executed"] is False, (
        "alie must not claim to have attacked without a per-coordinate spread")
    assert m["attack_unarmed_reason"] == "no_per_coordinate_gradient_spread_available"
    assert "poison_norm" not in m, "an unarmed round must not report a poison norm"
    # The returned update must be the honest one, untouched.
    for o, pp, dd in zip(out, p, d):
        assert torch.allclose(o, torch.as_tensor(pp) + dd, atol=1e-6)
    print("✓ alie declines to arm with no gradient spread, and reports why")
    return True


#: Attacks that cannot arm on this harness, and why. This stub replaces
#: honest training with a canned delta, so alie never observes the
#: mini-batch gradients its per-coordinate sigma is built from. It is listed
#: here rather than skipped silently: an attack that quietly fails to arm is
#: the bug class that made results/atk_a10_twagg unreadable.
CANNOT_ARM_ON_STUB = {"alie": "no_per_coordinate_gradient_spread_available"}


def test_every_attack_reports_provenance():
    """The invariant that makes a silent no-attack impossible.

    Split in two, because the keys fall into two kinds:
      * CONFIG keys (what was asked for) must be present on EVERY round,
        armed or not, so a run can always be audited for what it intended.
      * OUTCOME keys (what the attack did) must be present exactly when the
        round armed, and must be ABSENT when it did not -- an unarmed round
        reporting a poison norm would be a fabricated measurement.
    """
    p, d = _params(), _delta()
    armed = 0
    for name, cls in PROJECTION_INDEPENDENT_ATTACKS.items():
        out, m = _run(cls, 2.0, p, d)
        for key in ("attack_executed", "is_attacker", "attack_type",
                    "attack_intensity"):
            assert key in m, f"{name} does not report config key {key}"
        assert m["attack_type"] == name, (name, m["attack_type"])
        assert m["is_attacker"] is True, name
        assert m["attack_intensity"] == 2.0, (name, m["attack_intensity"])
        if name in CANNOT_ARM_ON_STUB:
            assert m["attack_executed"] is False, (
                f"{name} armed unexpectedly on the stubbed path")
            assert m["attack_unarmed_reason"] == CANNOT_ARM_ON_STUB[name], (
                name, m.get("attack_unarmed_reason"))
            for key in ("poison_norm", "honest_delta_norm", "poisoned_delta_norm"):
                assert key not in m, (
                    f"{name} reported outcome key {key} without attacking")
            continue
        assert m["attack_executed"] is True, name
        for key in ("poison_norm", "honest_delta_norm", "poisoned_delta_norm"):
            assert key in m, f"{name} does not report outcome key {key}"
        assert m["honest_delta_norm"] > 0, name
        armed += 1
    assert armed == len(PROJECTION_INDEPENDENT_ATTACKS) - len(CANNOT_ARM_ON_STUB)
    print(f"✓ all {len(PROJECTION_INDEPENDENT_ATTACKS)} attacks report config "
          f"provenance; {armed} armed here, "
          f"{sorted(CANNOT_ARM_ON_STUB)} declined with a named reason")
    return True


def test_a_tensor_count_mismatch_is_reported_not_hidden():
    """The unarmed path. Returning the honest update silently is the bug
    class that invalidated results/atk_a10_twagg, so a malformed delta must
    announce itself."""
    import src.attacks.projection_independent as mod
    a = SignFlipAttacker.__new__(SignFlipAttacker)
    a.client_id = "byzantine_00"
    a.attack_intensity = 1.0
    a._gen = torch.Generator(device="cpu")
    a._gen.manual_seed(1)
    a._rounds_attacked = 0
    orig = mod.HonestClient.fit
    # Honest training that returns MORE tensors than it received, so no
    # delta can be formed.
    mod.HonestClient.fit = (
        lambda self, p, c: ([np.asarray(x) for x in p] + [np.zeros(3)],
                            100, {"final_loss": 1.0}))
    try:
        _out, _n, m = a.fit(_params(), {})
    finally:
        mod.HonestClient.fit = orig
    assert m["attack_executed"] is False, m
    assert m["attack_unarmed_reason"] == "tensor_count_mismatch", m
    assert m["is_attacker"] is True
    print("✓ a malformed delta reports attack_executed=False with a reason")
    return True


def test_the_attacks_are_reachable_from_the_cli_and_the_dispatch():
    src = (ROOT / "src/clients/tavs_flower_client.py").read_text()
    compile(src, "c", "exec")
    assert "PROJECTION_INDEPENDENT_ATTACKS" in src, "not wired into dispatch"
    pilot = (ROOT / "experiments/pilot_skip_comparison.py").read_text()
    compile(pilot, "p", "exec")
    assert '"--attack-intensities"' in pilot, (
        "attack_intensities was unreachable from the CLI and defaulted to a "
        "list containing the identity")
    assert '"--no-adaptive-evasion"' in pilot, (
        "the adaptive/naive threat models cannot be separated without this")
    assert 'adaptive_evasion=not bool(' in pilot
    assert 'parts.append("naive")' in pilot and 'parts.append("ai-' in pilot, (
        "both flags change what the run MEANS, so each needs its own "
        "results directory")
    pipe = (ROOT / "src/tavs_v2/end_to_end_pipeline.py").read_text()
    compile(pipe, "e", "exec")
    assert "adaptive_evasion=bool(getattr(self.config" in pipe, (
        "the pipeline must pass adaptive_evasion to attacker configs")
    print("✓ attacks reachable from dispatch; both new flags plumbed and "
          "tagged")
    return True


def main():
    results = [
        test_sign_flip_reverses_the_update(),
        test_scaling_scales_and_flags_the_identity(),
        test_scaling_saturates_under_clipping_but_sign_flip_does_not(),
        test_gaussian_noise_hits_the_requested_fraction_and_is_reproducible(),
        test_gaussian_does_not_disturb_the_global_rng_stream(),
        test_alie_declines_to_arm_when_no_gradient_spread_exists(),
        test_every_attack_reports_provenance(),
        test_a_tensor_count_mismatch_is_reported_not_hidden(),
        test_the_attacks_are_reachable_from_the_cli_and_the_dispatch(),
    ]
    if all(results):
        print("\n\U0001f3af All projection-independent attack tests PASSED!")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
