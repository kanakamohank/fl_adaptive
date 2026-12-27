"""The instrumented cells must not pool into the published arm.

The KeTS cells share EVERY filter field with the published arm -- that is
deliberate, so the head-to-head is paired -- so without a `kets` field in
the grouping key they are selected by every existing filter. When the first
ten landed on 2026-12-27 that is exactly what happened: RUNG1B_B went from
10 cells to 20, seeds [1,1,2,2,...], and the anchored detector AUC read
0.5160 instead of 0.5151.

Same bug shape as `atk` and `refall` before it. These tests pin the fix.
"""

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _vc():
    spec = importlib.util.spec_from_file_location(
        "_vc_kets", _REPO / "experiments" / "verify_claims.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


VC = _vc()


def test_kets_is_in_the_grouping_key():
    import inspect
    src = inspect.getsource(VC.load)
    assert '"kets"' in src, "the instrument flag is not in the grouping key"


def test_an_unpinned_filter_defaults_to_the_published_cells():
    # The crucial default. Every published claim was computed before the
    # instrument existed, so an unpinned filter must keep selecting exactly
    # those cells.
    docs = VC.load(**VC.RUNG1B_B)
    if not docs:
        pytest.skip("results tree not present in this checkout")
    seeds = sorted(d["config"].get("seed") for d in docs)
    assert seeds == sorted(set(seeds)), (
        f"duplicate seeds means two arms pooled: {seeds}")
    assert all(
        not bool((d["config"]["tavs_config"] or {}).get("log_kets_temporal",
                                                        False))
        for d in docs), "an instrumented cell leaked into the published arm"


def test_asking_for_kets_returns_only_instrumented_cells():
    docs = VC.load(**dict(VC.RUNG1B_B, kets=True))
    if not docs:
        pytest.skip("no instrumented cells in this checkout")
    seeds = sorted(d["config"].get("seed") for d in docs)
    assert seeds == sorted(set(seeds)), f"duplicate seeds: {seeds}"
    assert all(
        bool((d["config"]["tavs_config"] or {}).get("log_kets_temporal", False))
        for d in docs), "a non-instrumented cell leaked into the kets arm"


def test_the_two_arms_are_disjoint_and_the_same_size():
    pub = VC.load(**VC.RUNG1B_B)
    kets = VC.load(**dict(VC.RUNG1B_B, kets=True))
    if not pub or not kets:
        pytest.skip("results tree not present")
    assert len(pub) == len(kets), (
        f"arms differ in size: {len(pub)} vs {len(kets)} -- the comparison "
        f"is no longer paired")
    pub_ids = {id(d) for d in pub}
    assert not (pub_ids & {id(d) for d in kets})


def test_every_filter_constant_still_selects_without_duplicate_seeds():
    # Full sweep over the module's filter constants, not a sample: any one
    # of them could be the next to pool two arms silently.
    checked = 0
    for name in dir(VC):
        val = getattr(VC, name)
        if not (name.isupper() and isinstance(val, dict)):
            continue
        if "policy" not in val and "detector" not in val:
            continue
        docs = VC.load(**val)
        if not docs:
            continue
        checked += 1
        seeds = sorted(d["config"].get("seed") for d in docs)
        assert seeds == sorted(set(seeds)), (
            f"{name} selects duplicate seeds {seeds} -- two arms pooled")
    assert checked >= 5, f"only {checked} filter constants exercised"


# ------------------------------------------------------------------
# Attack dose (z) must isolate too -- added BEFORE any higher-dose cell
# exists, because the three previous instances of this bug shape were all
# found after the data had already moved a published number.
# ------------------------------------------------------------------

def test_dose_is_in_the_grouping_key():
    import inspect
    assert '"z"' in inspect.getsource(VC.load), (
        "attack intensity is not in the grouping key, so a z=5 cell would "
        "pool into every z=1 claim")


def test_an_unpinned_filter_defaults_to_the_campaign_dose():
    docs = VC.load(**VC.RUNG1B_B)
    if not docs:
        pytest.skip("results tree not present")
    for d in docs:
        zs = d["config"].get("attack_intensities") or [1.0]
        assert float(zs[0]) == pytest.approx(1.0), (
            f"a non-default dose {zs} leaked into the campaign arm")


def test_asking_for_another_dose_excludes_the_campaign_cells():
    # No higher-dose cells exist yet, so this must return nothing. When
    # they land it must return only them -- either way it must never
    # return the z=1 cells.
    for z in (5.0, 10.0):
        docs = VC.load(**dict(VC.RUNG1B_B, z=z))
        for d in docs:
            got = float((d["config"].get("attack_intensities") or [1.0])[0])
            assert got == pytest.approx(z), (
                f"filter z={z} returned a cell at dose {got}")
