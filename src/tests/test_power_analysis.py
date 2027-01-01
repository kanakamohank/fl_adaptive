"""The power maths must reproduce the number already in the docs.

`docs/TODO.md:576` quotes MDE = 0.0545 at 80% power, n = 10, from sd =
0.0547. That number had no code behind it. These tests pin that the new
module reproduces it, and check both quantile functions against published
table values -- scipy is not installed here, so they are implemented from
the standard series and must be verified, not trusted.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import power_analysis as PA  # noqa: E402


# ---- the anchor ------------------------------------------------------

def test_it_reproduces_the_mde_already_in_the_docs():
    got = PA.paired_mde(0.0547, 10)
    assert abs(got - 0.0545) < 5e-4, (
        f"MDE came out {got:.6f}; docs/TODO.md:576 says 0.0545. Either the "
        f"maths is wrong or the doc is -- resolve before using either.")


def test_the_anchor_is_declared_as_frozen_history():
    """The doc text this once anchored against was retired on 2027-01-01
    when the arm was re-run at 10 seeds under determinism-fixed code. The
    anchor is kept as a frozen check on the MATHS, not as a live claim --
    and the module must say so, or a reader will go looking for 0.0547 in
    TODO.md and not find it."""
    src = (_REPO / "experiments" / "power_analysis.py").read_text()
    assert "RETIRED" in src and "FROZEN" in src.upper(), (
        "power_analysis.py must declare that its 0.0547 default is retired "
        "history, not a current measurement")
    assert "0.0398" in src, (
        "it should also name the CURRENT measured sd so a reader is not "
        "left with only the retired one")


# ---- the quantile functions, against published values ----------------

@pytest.mark.parametrize("df,p,want", [
    (1, 0.975, 5.0239), (1, 0.025, 0.000982),
    (2, 0.975, 7.3778), (2, 0.025, 0.0506),
    (4, 0.975, 11.1433), (4, 0.025, 0.4844),
    (9, 0.975, 19.0228), (9, 0.025, 2.7004),
])
def test_chi2_quantiles_match_published_tables(df, p, want):
    got = PA.chi2_ppf(p, df)
    assert abs(got - want) < max(1e-4, abs(want) * 1e-3), (df, p, got, want)


@pytest.mark.parametrize("df,p,want", [
    (1, 0.975, 12.7062), (9, 0.975, 2.2622), (9, 0.80, 0.8834),
    (29, 0.975, 2.0452), (1000, 0.975, 1.9623),
])
def test_t_quantiles_match_published_tables(df, p, want):
    got = PA.t_ppf(p, df)
    assert abs(got - want) < max(1e-3, abs(want) * 1e-3), (df, p, got, want)


# ---- the behaviour the decision rests on -----------------------------

def test_two_seeds_cannot_establish_a_small_spread():
    """The question the user asked, as an assertion."""
    lo, hi = PA.sigma_ci(1.0, 2)
    assert hi > 20, (
        f"at n=2 the upper 95% bound is {hi:.1f}x the measured sd; if this "
        f"ever drops below ~20 the advice in docs/SESSION_RULES.md is stale")
    assert lo < 0.6


def test_the_interval_narrows_with_more_seeds():
    widths = [PA.sigma_ci(1.0, n)[1] / PA.sigma_ci(1.0, n)[0]
              for n in (2, 3, 4, 5, 10)]
    assert widths == sorted(widths, reverse=True), widths


def test_mde_falls_as_seeds_rise():
    mdes = [PA.paired_mde(0.0547, n) for n in (2, 5, 10, 20, 50)]
    assert mdes == sorted(mdes, reverse=True), mdes


def test_seeds_needed_is_consistent_with_mde():
    n = PA.seeds_needed(0.0547, 0.0142)
    assert n is not None
    assert PA.paired_mde(0.0547, n) <= 0.0142
    assert PA.paired_mde(0.0547, n - 1) > 0.0142, "not the SMALLEST n"


# ---- failure paths ---------------------------------------------------

def test_fewer_than_two_pairs_is_refused():
    for n in (0, 1, -3):
        with pytest.raises(ValueError, match="at least 2"):
            PA.paired_mde(0.05, n)
        with pytest.raises(ValueError, match="at least 2"):
            PA.sigma_ci(0.05, n)


def test_a_zero_sd_gives_a_zero_mde_not_a_crash():
    # Two bit-identical runs really can give sd 0; it must not divide.
    assert PA.paired_mde(0.0, 10) == 0.0
    assert PA.sigma_ci(0.0, 10) == (0.0, 0.0)


def test_an_unreachable_effect_returns_none_rather_than_looping():
    assert PA.seeds_needed(1.0, 1e-9, cap=50) is None
