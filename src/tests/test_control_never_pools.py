"""A no-attack control must never be pooled into an attacked arm.

This is the fifth grouping bug of the same shape in this repo (after floor,
theta_low+noise, rescale, and detector+recall). It is the worst of the five,
because a control is BY CONSTRUCTION identical to its attacked arm in every
setting except one -- so a key that omits `byzantine_fraction` is guaranteed
to collide, not merely likely to.

These tests assert the property directly, so the next person who adds a
field to a cell cannot reintroduce it silently.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "experiments"))

import analyse_long500 as AL  # noqa: E402
import verify_claims as VC  # noqa: E402


def _cell(byz, **over):
    """A minimal cell as analyse_long500.group() consumes it."""
    base = dict(policy="backoff", s=1.0, p=None, floor=True, tlow=0.0,
                noise=0.0, rs="0.5,20", det="bvd", recall=1.0, byz=byz,
                refall=False,
                # Field 14. Added because the AST guard below failed the
                # moment `atk` entered group() -- which is what it is for:
                # one loud failure instead of three opaque KeyErrors in the
                # analysis scripts.
                #
                # Held CONSTANT, deliberately, and not derived from `byz`.
                # A real byz=0 run tags as "none" (cell_identity.attack_tag),
                # but if this fixture did that then `byz` and `atk` would
                # both vary between _cell(0.2) and _cell(0.0), and
                # test_byz_is_in_the_key_at_all could no longer tell whether
                # `byz` is in the key -- it would pass on `atk` alone. These
                # are unit tests OF THE KEY, so exactly one field may vary.
                # The real byz-to-atk relationship is tested in
                # test_attack_type_plumbing.py instead.
                atk="alie")
    base.update(over)
    return base


def test_fixture_covers_every_field_group_reads():
    """Guard against the recurring grouping-field bug, 12 instances so far.

    Each time a new grouping field was added (floor, theta_low, noise,
    rescale, detector, recall, byz, refall) it had to be threaded through
    several scripts, and it was repeatedly missed in the second or third.
    This test fails in ONE place the next time a field is added to
    group() without being added to this fixture, instead of surfacing as
    three opaque KeyErrors.
    """
    import ast
    import inspect
    import textwrap
    # Parse the AST rather than regex-matching `c["field"]`, so the guard
    # does not quietly pass if the loop variable is renamed -- a silent
    # false pass here is worse than no guard at all.
    tree = ast.parse(textwrap.dedent(inspect.getsource(AL.group)))
    needed = {
        node.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    }
    assert needed, "found no subscripted field reads in group(); guard is blind"
    have = set(_cell(0.2))
    assert not (needed - have), (
        "group() reads fields the test fixture does not set: %s"
        % sorted(needed - have))


def test_control_and_attacked_get_different_keys():
    """The property the bug violated: same settings, different attack status."""
    g = AL.group([_cell(0.2), _cell(0.0)])
    assert len(g) == 2, (
        "a no-attack control was pooled with its attacked arm; "
        f"keys={list(g)}")


def test_byz_is_in_the_key_at_all():
    """Guards against someone extracting `byz` but forgetting the key."""
    g = AL.group([_cell(0.2), _cell(0.0)])
    keys = list(g)
    differing = [i for i in range(len(keys[0])) if keys[0][i] != keys[1][i]]
    assert differing, "keys are identical, so byz is not in the key"
    assert len(differing) == 1, (
        f"keys differ in {len(differing)} positions, expected exactly 1")


def test_uniform_control_also_separates():
    """The uniform arm has its own key branch; it needs the field too."""
    g = AL.group([_cell(0.2, policy="uniform", s=None, p=0.213),
                  _cell(0.0, policy="uniform", s=None, p=0.213)])
    assert len(g) == 2, f"uniform control pooled with attacked; keys={list(g)}"


def test_every_verify_claims_filter_pins_byz():
    """A filter without `byz` silently widens when a control lands.

    RUNG1B_B would have gone from 7 docs to 10, shifting every claim built
    on it -- the attacker budget share worst, because the honest denominator
    grows while the attacker numerator cannot.
    """
    names = [n for n in dir(VC)
             if n.split("_")[0] in ("RUNG1B", "RUNG1", "RUNG4", "DET", "DET5",
                                    "DET3")
             and isinstance(getattr(VC, n), dict)]
    assert names, "no filter constants found -- test is not checking anything"
    missing = [n for n in names if "byz" not in getattr(VC, n)]
    assert not missing, f"filters missing a byz pin: {missing}"


def test_verify_claims_loader_extracts_byz():
    """The loader must read byzantine_fraction, or the pin cannot match.

    Checked BEHAVIOURALLY. This used to read `inspect.getsource(VC.load)`
    for the strings '"byz"' and "byzantine_fraction", which broke the
    moment the key extraction moved into `cell_key` for the index -- while
    the guarantee itself was intact. A source-text assertion fails on a
    harmless refactor and passes on a mutation that keeps the words, which
    is the wrong way round.
    """
    # The extraction, on a real cell.
    attacked = VC.load(**dict(VC.RUNG1B_B))
    assert attacked, "no attacked cells found; this test proves nothing"
    key = VC.cell_key(attacked[0])
    assert "byz" in key, "the cell key does not carry byzantine_fraction"
    assert key["byz"] == attacked[0]["config"]["byzantine_fraction"]

    # The consequence: a control must not be returned under an attacked pin.
    # The control differs in TWO keys, not one -- with no attackers
    # `attack_tag` returns "none", not "alie" -- so both must be relaxed to
    # select it. That is itself the point of the pins.
    control = VC.load(**dict(VC.RUNG1B_B, byz=0.0, atk="none"))
    atk_seeds = {d["config"]["seed"] for d in attacked}
    ctl_seeds = {d["config"]["seed"] for d in control}
    assert control, "no control cells found; this test proves nothing"
    assert all(d["config"]["byzantine_fraction"] == 0.0 for d in control)
    assert all(d["config"]["byzantine_fraction"] > 0.0 for d in attacked)
    # Same seeds, disjoint arms -- which is exactly why the pin is needed.
    assert atk_seeds == ctl_seeds, (
        "the two arms should cover the same seeds; if they do not, this "
        "test is no longer exercising the pooling risk it was written for")


def test_gate_defaults_to_attacked_cells_only():
    """A control must not contribute to a matched verification rate.

    If it did, the uniform arm's p would move and --skip-completed would
    stop recognising the finished uniform cells -- the arm-forking failure
    already documented in run_long500_all.sh.
    """
    import inspect
    import long500_gate as LG
    src = inspect.getsource(LG)
    assert 'LONG500_BYZ' in src, "gate has no byz filter"
    assert 'os.environ.get("LONG500_BYZ", "0.2")' in src, (
        "gate's byz filter does not default to attacked-only (0.2)")
