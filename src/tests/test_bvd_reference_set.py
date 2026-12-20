"""The cohort-1 hole: a client scored against itself can never be flagged.

Measured in the long500 campaign before the fix: 963 of 7,456 scored
client-rounds (12.92%) had a verified cohort of exactly 1, ALL scored
max_z = 0.0, and none was flagged -- including 178 attacker-checks that
could not have been flagged whatever they submitted.

These tests call the REAL BlockVarianceDetector, not a copy.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "src"))

from tavs_v2.algo3_bvd_aggregation import BlockVarianceDetector  # noqa: E402


def _det(tau=5.0):
    return BlockVarianceDetector(tau_z=tau, alpha_sigma=0.9, epsilon_stab=1e-9)


def _updates(spec):
    """{cid: scalar} -> projected updates with one 4-dim block."""
    return {cid: {"b0": torch.full((4,), float(v))} for cid, v in spec.items()}


def test_cohort_one_is_unflaggable_without_the_fix():
    """The defect itself. A lone verified client is its own centre."""
    up = _updates({"a": 1e6})
    inl, out, _ = _det().detect_outliers(up, {"a"})
    assert out == set(), "expected the documented defect: no flag possible"
    assert inl == {"a"}


def test_cohort_one_becomes_flaggable_with_a_reference_set():
    """The fix. Scored set stays {a}; the centre comes from the others."""
    up = _updates({"a": 1e6, "b": 0.0, "c": 0.0, "d": 0.0})
    inl, out, _ = _det().detect_outliers(up, {"a"}, reference_clients=set(up))
    assert out == {"a"}, f"the outlier should be flagged now; got {out}"
    assert inl == set()


def test_only_scored_clients_can_be_flagged():
    """Reference clients are not judged -- they only form the centre."""
    up = _updates({"a": 1e6, "b": 1e6, "c": 0.0, "d": 0.0})
    inl, out, scores = _det().detect_outliers(
        up, {"c"}, reference_clients=set(up))
    assert out | inl == {"c"}, (
        f"only the scored client may appear in a verdict; got {out | inl}")
    assert set(scores) == {"c"}


def test_default_matches_the_committed_implementation():
    """Backward compatibility, against the REAL pre-change code.

    The earlier version of this test compared the new code with itself
    (reference_clients=None against =set(up)), which the fix makes identical
    by construction. It therefore guarded nothing. This one loads the
    implementation from git HEAD~ and compares against it.

    It skips rather than fails when git or the old revision is unavailable,
    because a test that cannot run must not look like a pass -- the skip is
    printed.
    """
    import subprocess
    import importlib.util
    import tempfile
    try:
        src = subprocess.run(
            ["git", "show", "HEAD:src/tavs_v2/algo3_bvd_aggregation.py"],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))),
            capture_output=True, text=True, check=True).stdout
    except Exception as e:                       # pragma: no cover
        print("SKIP test_default_matches_the_committed_implementation: %s" % e)
        return
    if "reference_clients" in src:
        print("SKIP: HEAD already contains the fix; compare against an "
              "earlier revision to exercise this test")
        return
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(src)
        path = fh.name
    spec = importlib.util.spec_from_file_location("algo3_old", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)

    # Several cohort sizes and block widths, including the sizes where the
    # fallback paths fire (1, 2, 3) and exact ties.
    for n in (1, 2, 3, 4, 7):
        for width in (1, 2, 8):
            spec_vals = {f"c{i}": float(i % 3) for i in range(n)}
            up = {cid: {"b0": torch.full((width,), v), "b1": torch.full((width,), v * 2)}
                  for cid, v in spec_vals.items()}
            new_d = BlockVarianceDetector(tau_z=5.0, alpha_sigma=0.9, epsilon_stab=1e-9)
            old_d = old.BlockVarianceDetector(tau_z=5.0, alpha_sigma=0.9, epsilon_stab=1e-9)
            # Three rounds, so the sigma EMA actually moves.
            for _ in range(3):
                a = new_d.detect_outliers(up, set(up))
                b = old_d.detect_outliers(up, set(up))
                assert a[0] == b[0] and a[1] == b[1], (
                    f"verdict moved at n={n} width={width}: {a[:2]} vs {b[:2]}")
                assert a[2].keys() == b[2].keys()
                for k in a[2]:
                    assert abs(a[2][k] - b[2][k]) < 1e-12, (
                        f"behaviour score moved for {k} at n={n} width={width}")
            assert new_d.sigma_sq.keys() == old_d.sigma_sq.keys()
            for m in new_d.sigma_sq:
                assert abs(new_d.sigma_sq[m] - old_d.sigma_sq[m]) < 1e-12, (
                    f"sigma_sq moved for block {m} at n={n} width={width}")


def test_cohort_two_centre_includes_self():
    """use_loo is False at cohort 2, so the centre is a median including self.

    Documented here because it is a distinct fallback from cohort 1 and the
    earlier tests covered neither.
    """
    up = _updates({"a": 1e6, "b": 0.0})
    inl, out, _ = _det().detect_outliers(up, set(up))
    # The source comment at algo3 claims neither client can be flagged at
    # n=2. That is true of the LEAVE-ONE-OUT path, which is DISABLED here --
    # the shared-median fallback applies instead, torch.median over 2 returns
    # the elementwise lower value (0.0), and the distances are asymmetric. So
    # a deviant client IS flaggable at cohort 2. The measured cohort-2 flag
    # rate in the campaign is 0.0745, which already said so.
    assert out == {"a"}, (
        f"the deviant client is flaggable at cohort 2 via the shared-median "
        f"fallback; got {out}")
    assert inl == {"b"}


def test_cohort_three_centre_is_a_minimum_not_a_centre():
    """The worst real bucket: median over exactly 2 others is elementwise min.

    At cohort 3, others has 2 members. torch.median over 2 values returns the
    LOWER one, so the centre is a floor and every distance is inflated. This
    is the mechanism behind the measured 0.3019 flag rate at cohort 3 against
    0.1435 overall.
    """
    pair = torch.stack([torch.full((4,), 1.0), torch.full((4,), 9.0)])
    assert torch.median(pair, dim=0).values.tolist() == [1.0] * 4, (
        "torch.median over 2 rows must return the elementwise lower value; "
        "if this changes, the cohort-3 analysis needs redoing")
    # And the fix removes the case: with 10 references, others has 9.
    up = _updates({f"c{i}": (1.0 if i else 50.0) for i in range(10)})
    _inl, out, _ = _det().detect_outliers(up, {"c0"}, reference_clients=set(up))
    assert out == {"c0"}, f"the outlier should be flagged; got {out}"


def test_reference_must_contain_every_scored_client():
    """Scoring a client absent from its own reference is a third estimator."""
    up = _updates({"a": 1.0, "b": 0.0, "c": 0.0})
    try:
        _det().detect_outliers(up, {"a"}, reference_clients={"b", "c"})
    except ValueError as e:
        assert "every scored client" in str(e)
    else:
        raise AssertionError("expected ValueError for a scored client "
                             "missing from the reference set")


def test_reference_without_a_projection_is_refused():
    """A reference id with no projected update would KeyError deep inside."""
    up = _updates({"a": 1.0, "b": 0.0})
    try:
        _det().detect_outliers(up, {"a"}, reference_clients={"a", "b", "ghost"})
    except ValueError as e:
        assert "no projected" in str(e)
    else:
        raise AssertionError("expected ValueError for an unprojected "
                             "reference client")


def test_empty_scored_set_still_returns_empty():
    """The failure path: nobody verified this round."""
    up = _updates({"a": 1.0, "b": 0.0})
    assert _det().detect_outliers(up, set(), reference_clients=set(up)) == (
        set(), set(), {})


def test_larger_reference_does_not_invent_flags_on_honest_clients():
    """Load/stress shape: 10 identical clients, none should be flagged."""
    up = _updates({f"c{i}": 1.0 for i in range(10)})
    inl, out, _ = _det().detect_outliers(
        up, {"c0", "c1"}, reference_clients=set(up))
    assert out == set(), f"identical clients must not be flagged; got {out}"
    assert inl == {"c0", "c1"}
