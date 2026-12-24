"""Tests for the MATCH_P preflight.

This guard exists because a mis-pinned rate silently forks an arm: the
matched uniform stage names its directory from round(p * 1000), so a rate
that rounds differently stops `--skip-completed` recognising the finished
cells and they are re-run into a second directory. It happened once and
wasted three cells (unif0218 -> unif0213).

The sign_flip rate makes the arithmetic the sharp edge: 0.2985 * 1000 is
exactly 298.5, and Python rounds halves to EVEN, so it is 298 and not 299.
"""
import importlib.util
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "experiments", "preflight_match_p.py")


def _load():
    sys.path.insert(0, os.path.join(_ROOT, "experiments"))
    spec = importlib.util.spec_from_file_location("_pfm", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


# ------------------------------------------------------------------- tag

def test_signflip_rate_tags_the_directory_on_disk():
    """The value the 10-seed run must pin. 298.5 rounds to EVEN -> 298."""
    assert MOD.tag_for(0.2985) == "unif0298"


def test_one_step_higher_forks_the_arm():
    """0.2986 tags unif0299, which does not exist -- the failure mode."""
    assert MOD.tag_for(0.2986) == "unif0299"


def test_alie_rung1b_rate_tags_its_directory():
    """Reproduce check against a known committed arm."""
    assert MOD.tag_for(0.213) == "unif0213"


def test_the_historical_fork_pair_tags_differently():
    """The incident: a recomputed rate moved 0.2178 -> 0.2130 and the tag
    moved with it, so three finished cells stopped being recognised."""
    assert MOD.tag_for(0.2178) == "unif0218"
    assert MOD.tag_for(0.2130) == "unif0213"
    assert MOD.tag_for(0.2178) != MOD.tag_for(0.2130)


def test_tag_is_always_four_digits():
    """unif%04d: a sub-0.1 rate must not shorten the segment and break the
    path match."""
    for p in (0.01, 0.1, 0.9999):
        t = MOD.tag_for(p)
        assert t.startswith("unif") and len(t) == 8, t


def test_tag_accepts_a_string_as_the_shell_passes_it():
    assert MOD.tag_for("0.2985") == MOD.tag_for(0.2985)


def test_tag_matches_the_formatter_it_mirrors():
    """tag_for mirrors pilot_skip_comparison.py:284. If that line changes,
    this preflight starts lying, so pin the formula itself."""
    src = open(os.path.join(_ROOT, "experiments",
                            "pilot_skip_comparison.py")).read()
    assert 'parts.append("unif%04d" % int(round(' in src, (
        "the uniform tag formula moved; update tag_for() to match")


# ------------------------------------------------------------------ rung

def test_rung_strips_only_the_rate():
    a = "pol-uniform_bs100_byz020_atk-alie_unif0213_naive"
    b = "pol-uniform_bs100_byz020_atk-alie_unif0218_naive"
    assert MOD.rung_of(a) == MOD.rung_of(b)


def test_different_detectors_are_different_experiments():
    """Many rates per attack is normal -- one per detector/rung. Treating
    them as forks made the tool cry wolf on the ALIE arm."""
    a = "pol-uniform_byz020_atk-alie_unif0213_naive"
    b = "pol-uniform_byz020_atk-alie_unif0199_det-synthetic-r030-f005_naive"
    assert MOD.rung_of(a) != MOD.rung_of(b)


def test_different_rescale_windows_are_different_experiments():
    a = "pv-rescale-05-200_pol-uniform_atk-alie_unif0213_naive"
    b = "pv-rescale-06-15_pol-uniform_atk-alie_unif0213_naive"
    assert MOD.rung_of(a) != MOD.rung_of(b)


# --------------------------------------------------------------- on disk

def test_signflip_arm_resolves_cleanly_on_the_real_tree():
    """End to end on the committed cells: the pinned rate must name exactly
    ONE experiment.

    The seed COUNT is deliberately not asserted. An earlier version pinned
    it at 3 and went red the moment the arm was legitimately extended to 10
    -- a test that fails on correct work trains people to ignore it. The
    property that matters, and that stays true at any seed count, is that
    the rate resolves to a single directory: two would mean the arm forked.
    """
    rungs = MOD.existing_uniform_tags("sign_flip")
    if not rungs:
        pytest.skip("sign_flip cells not present in this checkout")
    hits = [(r, t, s) for r, tags in rungs.items()
            for t, s in tags.items() if t == "unif0298"]
    assert len(hits) == 1, "expected one uniform tag, got: %r" % (hits,)
    assert hits[0][2], "the tag resolves but holds no seeds"


def test_signflip_arm_has_not_forked():
    """The failure this whole preflight exists to catch: a second rate
    inside the same experiment."""
    rungs = MOD.existing_uniform_tags("sign_flip")
    if not rungs:
        pytest.skip("sign_flip cells not present in this checkout")
    for rung, tags in rungs.items():
        assert len(tags) == 1, (
            "sign_flip arm forked: %s holds %s" % (rung, sorted(tags)))


def test_exit_zero_for_the_rate_we_will_pin():
    rungs = MOD.existing_uniform_tags("sign_flip")
    if not rungs:
        pytest.skip("sign_flip cells not present in this checkout")
    assert MOD.main(["preflight", "0.2985", "sign_flip"]) == 0


def test_exit_nonzero_for_the_rate_that_would_fork_it():
    rungs = MOD.existing_uniform_tags("sign_flip")
    if not rungs:
        pytest.skip("sign_flip cells not present in this checkout")
    assert MOD.main(["preflight", "0.2986", "sign_flip"]) == 1


def test_unknown_attack_reports_a_new_arm_rather_than_crashing():
    """Failure path: nobody has run this attack yet."""
    assert MOD.main(["preflight", "0.2", "no_such_attack_xyz"]) == 1


def test_no_arguments_prints_usage_and_fails():
    assert MOD.main(["preflight"]) == 2


# --------------------------------------------------------- control mode

def test_control_arm_is_a_single_directory():
    """The control carries no byz/atk segments, so one rung = one directory.
    Two would mean they differ in noise, rescale or theta_low -- different
    controls, not one arm."""
    dirs = MOD.control_dirs()
    if not dirs:
        pytest.skip("no control cells in this checkout")
    assert len(dirs) == 1, sorted(dirs)


def test_control_dirs_excludes_every_attacked_cell():
    """An attacked directory carries byz and atk segments. Including one
    would silently compare an attacked arm against itself."""
    for base in MOD.control_dirs():
        assert "byz" not in base, base
        assert "atk-" not in base, base


def test_control_preflight_reports_the_missing_seeds():
    if not MOD.control_dirs():
        pytest.skip("no control cells in this checkout")
    assert MOD.main(["preflight", "--control", "1,2,3"]) == 0
    assert MOD.main(["preflight", "--control",
                     "1,2,3,4,5,6,7,8,9,10"]) == 0


def test_control_mode_defaults_to_ten_seeds():
    """`--control` with no list is the common case: are all ten there?"""
    if not MOD.control_dirs():
        pytest.skip("no control cells in this checkout")
    assert MOD.main(["preflight", "--control"]) == 0
