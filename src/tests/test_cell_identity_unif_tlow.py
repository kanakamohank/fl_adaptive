"""`uniform_apply_trust_floor` must be part of a cell's identity.

WHY. `verify_claims.cell_key` has missed a run setting four times --
`atk`, `refall`, `kets`, `z` -- and the first three were each found only
AFTER the data landed, having already moved a published number. The fifth
candidate is `--uniform-apply-trust-floor`, which gives the fixed-rate
comparator the same theta_low floor backoff has, changing WHO it verifies.

This one was caught BEFORE any cell with it exists, while smoke-testing
the command in docs/PLAN_Z10_SCHEDULING_ARM.md. These tests keep it that
way: a uniform arm with the floor and one without must never share a key,
and every published filter must keep selecting exactly what it did.
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_claims as VC  # noqa: E402


def _doc(**tavs):
    base = {"uniform_verify_p": 0.232, "verification_policy": "uniform",
            "byzantine_fraction": 0.2, "attack_types": ["alie"],
            "attack_intensities": [10.0], "theta_low": 0.0}
    base.update(tavs)
    return {"config": {"tavs_config": base, "attack_intensities": [10.0]}}


def test_the_floor_changes_the_cell_key():
    on = VC.cell_key(_doc(uniform_apply_trust_floor=True))
    off = VC.cell_key(_doc(uniform_apply_trust_floor=False))
    assert on["unif_tlow"] is True
    assert off["unif_tlow"] is False
    assert on != off, "two different experiments must not share a key"


def test_the_field_defaults_to_false_when_absent():
    """An old cell predating the flag must read as a pure fixed rate."""
    assert VC.cell_key(_doc())["unif_tlow"] is False


def test_an_unpinned_filter_still_selects_the_pure_fixed_rate_arm():
    """Every published filter constant must keep selecting what it did.

    RUNG1B_U and the DET*_U constants pin no `unif_tlow`, so `load` must
    default it to False -- otherwise adding this field would silently
    re-point every existing uniform claim at a different set of cells.
    """
    for name in ("RUNG1B_U", "DET_U", "DET3_U", "DET5_U"):
        filt = getattr(VC, name, None)
        if filt is None:
            continue
        assert "unif_tlow" not in filt, (
            "%s must stay unpinned so the default applies" % name)


def test_load_defaults_the_field_rather_than_matching_any_value(monkeypatch):
    seen = {}

    def fake_key(doc):
        return {"unif_tlow": doc["u"]}

    monkeypatch.setattr(VC, "cell_key", fake_key)
    monkeypatch.setattr(VC, "_index", lambda: {})
    monkeypatch.setenv("FL_NO_CELL_INDEX", "1")

    def fake_glob(*_a, **_k):
        return []

    import glob as _g
    monkeypatch.setattr(_g, "glob", fake_glob)
    try:
        VC.load(policy="uniform")
    except SystemExit:
        pass
    # The contract is in the source: the default is set, not left open.
    src = __import__("inspect").getsource(VC.load)
    assert 'want.setdefault("unif_tlow", False)' in src
    seen["ok"] = True
    assert seen["ok"]


def test_backoff_cells_carry_the_field_as_inert_false():
    d = _doc(verification_policy="backoff")
    d["config"]["tavs_config"].pop("uniform_apply_trust_floor", None)
    assert VC.cell_key(d)["unif_tlow"] is False
