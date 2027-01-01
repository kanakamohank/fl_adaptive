"""Pin the six documents' z=1 repair numbers against the real results trees.

WHY THIS FILE EXISTS. `test_arm_contrast.py` pins the DEFINITION of the
contrast using synthetic fixtures. Nothing pinned the VALUES that
FINAL_POSITION.md, HEADLINE.md, README.md, DEMO.md, FIGURES.md and
NEXT_DETECTOR.md all quote, so six documents could drift against the data
with the whole suite still green. A reviewer found exactly that gap.

WHAT IT DOES AND DOES NOT GUARD. It pins CODE against the TREES ON DISK:
every expectation is recomputed through the production functions
(`VDC.arm_interval`, `VDC.paired_contrast`), never a reimplementation. The
expected values are hardcoded literals copied from the documents, so the
test catches the data or the code moving under a document. It does NOT
read the `.md` files, so editing a number in a document alone will not
fail it. Doc-text linting would need a separate check; this is the guard
that did not exist at all before.

Marked `slow`: it loads 20 cells of ~500 rounds.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_detector_cohort as VDC  # noqa: E402

REPAIR = "results/z1_repair_20261231T090919Z"
PUBLISHED = "results/z1_published_20261231T090919Z"
_PAT = "%s/**/pipeline_results.json"

pytestmark = pytest.mark.slow


def _present(tree):
    return (_REPO / tree).is_dir()


requires_trees = pytest.mark.skipif(
    not (_present(REPAIR) and _present(PUBLISHED)),
    reason="z=1 repair/published trees not in this checkout",
)


@pytest.fixture(scope="module")
def arms():
    return {
        "repair": VDC.arm_interval(VDC.load_seeded(_PAT % REPAIR)),
        "published": VDC.arm_interval(VDC.load_seeded(_PAT % PUBLISHED)),
    }


@requires_trees
@pytest.mark.parametrize("arm,mean,sd,lo,hi", [
    # docs/FINAL_POSITION.md S1 and S4.4; docs/HEADLINE.md.
    ("repair", 0.5080, 0.0440, 0.4766, 0.5395),
    ("published", 0.4989, 0.0225, 0.4828, 0.5150),
])
def test_arm_interval_matches_documents(arms, arm, mean, sd, lo, hi):
    got_mean, got_sd, got_lo, got_hi, n, _vals = arms[arm]
    assert n == 10, "the documents say 10 seeds"
    assert round(got_mean, 4) == mean
    assert round(got_sd, 4) == sd
    assert (round(got_lo, 4), round(got_hi, 4)) == (lo, hi)


@requires_trees
def test_interval_is_student_t_not_normal(arms):
    """The documents say Student-t, df 9. The normal would be 13% narrower."""
    mean, sd, lo, hi, n, _ = arms["repair"]
    half = (hi - lo) / 2
    assert round(half / (sd / n ** 0.5), 3) == 2.262
    assert round(VDC.t_975(9), 3) == 2.262


@requires_trees
@pytest.mark.parametrize("metric,mean,pos,p", [
    # docs/FINAL_POSITION.md S4.4's four-metric table. "budget" is the
    # primary estimand; the other three are reported for comparison.
    ("budget", -0.0013, 5, 0.9238),
    ("matched", -0.0042, 3, 0.7051),
    ("whole", +0.0092, 4, 0.5195),
    ("nozero", +0.0025, 6, 0.8105),
])
def test_paired_contrast_matches_documents(metric, mean, pos, p):
    r = VDC.paired_contrast(_PAT % REPAIR, _PAT % PUBLISHED, metric)
    assert r["n"] == 10
    assert r["only_a"] == [] and r["only_b"] == []
    assert round(r["mean"], 4) == mean
    assert r["pos"] == pos
    assert round(r["p"], 4) == p
    # No seed is tied, so the floor is 2/2**10 on all four metrics.
    assert round(r["floor"], 4) == 0.0020


@requires_trees
def test_repaired_interval_contains_both_chance_and_a_usable_detector(arms):
    """The wording rests on this: the interval spans 0.5 AND 0.5395.

    If it ever stopped containing 0.5, "not distinguishable from chance"
    would be wrong; if it stopped reaching above ~0.53, "it is at chance"
    would become defensible again. Both wordings are pinned here.
    """
    _m, _sd, lo, hi, _n, _ = arms["repair"]
    assert lo < 0.5 < hi
    assert hi > 0.53


# docs/NEXT_DETECTOR.md S2.1's z=1 row. NOT reproducible from this repo --
# its source is a session scratchpad that was never committed -- so these
# two are frozen literals, not measurements, and the test says so rather
# than pretending otherwise. Port the scorer and these become computed.
Z1_HEADROOM_UNVERIFIED = 0.0526
Z1_CAPTURED_UNVERIFIED = 0.0173


@requires_trees
def test_mde_exceeds_the_captured_effect_but_not_the_headroom():
    """Both comparisons, in the right direction. One of them was wrong.

    Revisions 2-3 of the documents said the n=10 MDE was "larger than" /
    "above" the 0.0526 headroom. 0.0396 < 0.0526, so that was backwards,
    and it survived two reviewer passes because nothing executed the
    comparison. This test executes both:

      MDE < headroom  -> a full-headroom effect WOULD have been detected
      MDE > captured  -> the effect actually delivered was NOT detectable

    Only the second supports "underpowered". If either flips, the wording
    in HEADLINE.md, FINAL_POSITION.md and NEXT_DETECTOR.md is wrong.
    """
    import power_analysis as PA
    r = VDC.paired_contrast(_PAT % REPAIR, _PAT % PUBLISHED, "budget")
    mde = PA.paired_mde(r["sd"], r["n"])
    assert round(mde, 4) == 0.0396
    assert mde < Z1_HEADROOM_UNVERIFIED, "headroom is above the MDE"
    assert mde > Z1_CAPTURED_UNVERIFIED, "captured effect is below the MDE"
    assert mde > abs(r["mean"]), "the measured contrast is below the MDE too"


def test_load_seeded_exits_when_the_glob_matches_nothing():
    """Failure path: 'nobody has run this yet' must not look like zero effect."""
    with pytest.raises(SystemExit):
        VDC.load_seeded("results/__does_not_exist__/**/pipeline_results.json")


def test_load_seeded_rejects_a_path_with_no_seed_segment(tmp_path, monkeypatch):
    """Failure path: a cell whose path does not name a seed cannot be paired."""
    (tmp_path / "noseed").mkdir()
    (tmp_path / "noseed" / "pipeline_results.json").write_text("{}")
    monkeypatch.setattr(VDC, "_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="no seed segment"):
        VDC.load_seeded("noseed/**/pipeline_results.json")


def test_load_seeded_rejects_two_cells_claiming_one_seed(tmp_path, monkeypatch):
    """Failure path: a silent overwrite would pair a seed with itself."""
    for d in ("a_seed3", "b_seed3"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "pipeline_results.json").write_text("{}")
    monkeypatch.setattr(VDC, "_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="two cells for seed 3"):
        VDC.load_seeded("*_seed3/**/pipeline_results.json")


def test_load_seeded_reads_the_seed_from_the_cell_not_the_checkout_path(
        tmp_path, monkeypatch):
    """A checkout under /home/user/seed1_work/ must not make every cell seed 1."""
    root = tmp_path / "seed1_work"
    for d, want in (("cell_seed7", 7), ("cell_seed10", 10)):
        (root / d).mkdir(parents=True)
        (root / d / "pipeline_results.json").write_text("{}")
    monkeypatch.setattr(VDC, "_ROOT", str(root))
    assert sorted(VDC.load_seeded("cell_seed*/**/pipeline_results.json")) == [7, 10]


@requires_trees
def test_paired_contrast_reports_unshared_seeds_instead_of_dropping_them():
    r = VDC.paired_contrast(_PAT % REPAIR, _PAT % REPAIR, "budget")
    assert r["seeds"] == sorted(r["seeds"])
    assert r["only_a"] == [] and r["only_b"] == []
    # An arm against itself must be exactly zero on every seed.
    assert all(g == 0.0 for g in r["gaps"])
    assert r["floor"] == 1.0, "all ties: the test cannot return anything small"
