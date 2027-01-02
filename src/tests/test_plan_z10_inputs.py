"""The z=10 plan's premises must be executable, and must fail when they stop
holding.

WHY. docs/PLAN_Z10_SCHEDULING_ARM.md spends ~11 hours of compute on one
premise: that PREREGISTRATION B2's never-caught endpoint is degenerate at
z=10, so the arm must be run against a different endpoint. If that premise
silently stops being true -- new cells land, the loader changes, the dose
tree moves -- the plan is wrong and nothing would say so.

These tests call `plan_z10_inputs`, the same code the document cites, and
derive expectations from disk where the quantity is a property of the data
rather than a published figure.

Marked `slow`: it loads 40 campaign cells of 500 rounds.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import plan_z10_inputs as PZ  # noqa: E402

pytestmark = pytest.mark.slow

requires_campaign = pytest.mark.skipif(
    not (_REPO / "results/long500").is_dir(),
    reason="campaign results tree not in this checkout",
)


@requires_campaign
def test_only_two_doses_exist_full_population():
    """An absolute needs the whole population, not a probe of five values."""
    by_dose = PZ.cells_by_dose()
    assert sorted(by_dose) == [1.0, 10.0]
    assert by_dose[1.0] > 0 and by_dose[10.0] > 0
    # The plan's section 2 says z=2/3/5 have no cells at all.
    for z in (2.0, 3.0, 5.0):
        assert z not in by_dose


@requires_campaign
def test_no_uniform_arm_exists_at_z10():
    """This is the arm the plan exists to commission."""
    space = PZ.design_space()
    uniform_at_z10 = [k for k in space if k[0] == "uniform" and k[3] == "100"]
    assert uniform_at_z10 == [], (
        "a uniform z=10 arm now exists -- the plan is complete, not pending")
    # Sanity: the backoff partner it pairs against DOES exist, instrumented
    # and repaired, or there is nothing to compare to.
    partners = [k for k in space
                if k[0] == "backoff" and k[3] == "100"
                and k[4] == "kets" and k[5] == "refall"]
    assert partners, "the backoff partner at z=10 with refall must exist"
    assert space[partners[0]] == 10, "10 seeds"


@requires_campaign
def test_the_registered_primary_endpoint_is_degenerate_at_z10():
    """THE blocking finding. If this ever fails, B2 is usable again."""
    nc10 = PZ.never_caught(PZ.Z10_KETS)
    nc1 = PZ.never_caught(PZ.Z1_PUBLISHED)
    assert len(nc10) == len(nc1) == 10
    assert sum(1 for x in nc10 if x == 0.0) >= 9, (
        "the plan rests on the z=10 backoff arm catching everyone in at "
        "least 9 of 10 seeds")
    # And the contrast: at z=1 the endpoint is alive.
    assert sum(1 for x in nc1 if x == 0.0) <= 2
    # Not a strict separation: z=1 has seeds at 0.1 too. What matters is
    # that z=10's WHOLE distribution sits at the floor -- mean 0.01 against
    # 0.21 -- so the paired difference is pinned by one side.
    import statistics as st
    assert st.mean(nc10) <= 0.02 < 0.15 <= st.mean(nc1)


@requires_campaign
def test_tau_25_is_chosen_for_a_stated_reason_not_an_outcome():
    """tau=25 censors little and has a smaller sd. Both, or the choice is bare."""
    r25 = PZ.rmttd_at(PZ.Z10_KETS, PZ.PLAN_TAU)
    r100 = PZ.rmttd_at(PZ.Z10_KETS, PZ.B3_TAU)
    import statistics as st
    sd25 = st.stdev(r25)
    sd100 = st.stdev(r100)
    assert sd25 < sd100 / 2, "tau=25's sd must be well under tau=100's"
    # "censors little": tau must sit well above the mean detection time.
    assert PZ.PLAN_TAU > 5 * st.mean(r25) / 2
    # Monotone in tau -- a restricted mean cannot fall as the bound rises.
    vals = [st.mean(PZ.rmttd_at(PZ.Z10_KETS, t)) for t in (8, 16, 25, 50, 100)]
    assert vals == sorted(vals)


@requires_campaign
def test_the_comparator_rate_is_matched_to_the_partner_it_pairs_against():
    """0.232 must come from the partner arm, not from the z=1 arm."""
    import statistics as st
    partner = st.mean(PZ.verify_rate(PZ.Z10_REFALL))
    assert round(partner, 3) == 0.232
    # It must NOT be the z=1 rate: using that would mismatch the budget.
    z1 = st.mean(PZ.verify_rate(PZ.Z1_PUBLISHED))
    assert abs(partner - z1) > 0.01, (
        "if these ever coincide, say so rather than implying one was derived")
    # The plan's per-seed tolerance must be achievable by a SINGLE fixed
    # rate. Measured on the partner: max deviation from its own mean is
    # 0.0221, so a 0.02 tolerance would flag a seed before the comparator
    # has even run. The plan states 0.025 for this reason.
    assert max(abs(r - partner) for r in PZ.verify_rate(PZ.Z10_REFALL)) <= 0.025
    assert max(abs(r - partner) for r in PZ.verify_rate(PZ.Z10_REFALL)) > 0.02


@requires_campaign
def test_the_accuracy_endpoint_has_room_to_move():
    """The co-primary needs a gap larger than its own noise."""
    import statistics as st
    a1 = PZ.final_accuracy(PZ.Z1_PUBLISHED)
    a10 = PZ.final_accuracy(PZ.Z10_KETS)
    gap = st.mean(a1) - st.mean(a10)
    assert gap > 0.2, "z=10 must cost materially more accuracy than z=1"
    assert gap > 10 * max(st.stdev(a1), st.stdev(a10))


@requires_campaign
def test_plan_script_exits_zero_while_its_premises_hold():
    """The document tells a reader to run this; it must pass for them too."""
    assert PZ.main() == 0


def test_never_caught_calls_the_production_implementation():
    """No hand-made copy of the endpoint: the rule this repo broke 16 times."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(PZ.never_caught).lstrip())
    fn = tree.body[0]
    stmts = fn.body[1:] if ast.get_docstring(fn) else fn.body
    body = "\n".join(ast.unparse(s) for s in stmts)
    assert "VTD.rmttd_by_seed" in body
    assert "detection_delay" not in body, (
        "re-deriving the fraction here would be a second implementation")
