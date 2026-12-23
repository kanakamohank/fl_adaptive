"""Attack type is part of a cell's identity, in every script that groups cells.

This is the 13th field of this kind. The first twelve were each added to one
script and missed in another, so these tests check the property that actually
matters: THE SCRIPTS AGREE WITH EACH OTHER, and the runner can produce the
cells they can tell apart.

Covered here:
  1. cell_identity.attack_tag() semantics, including "no attackers means no
     attack" and order-independence.
  2. All three grouping scripts import the SAME definition (not a copy).
  3. analyse_long500.group() actually separates two attacks.
  4. Every verify_claims filter constant pins it, or claims widen silently.
  5. The runner's bash guard list matches the authoritative Python set.
"""
import ast
import importlib.util
import inspect
import os
import re
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_EXP = os.path.join(_ROOT, "experiments")
sys.path.insert(0, _EXP)
sys.path.insert(0, _ROOT)

import analyse_long500 as AL  # noqa: E402
import cell_identity as CI  # noqa: E402
import verify_claims as VC  # noqa: E402


def _load_gate():
    spec = importlib.util.spec_from_file_location(
        "_gate", os.path.join(_EXP, "long500_gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------- 1. the definition

def test_no_attackers_means_no_attack():
    """The control carries attack_types=['null_space'] with zero attackers.
    Measured on disk; keying it raw would split identical controls."""
    assert CI.attack_tag(
        {"byzantine_fraction": 0.0, "attack_types": ["null_space"]}) == "none"


def test_two_controls_with_different_nominal_attacks_agree():
    """A control queued beside an ALIE sweep and one queued beside a
    sign_flip sweep are physically identical and must pool."""
    a = CI.attack_tag({"byzantine_fraction": 0.0, "attack_types": ["null_space"]})
    b = CI.attack_tag({"byzantine_fraction": 0.0, "attack_types": ["sign_flip"]})
    assert a == b == "none"


def test_attacked_arms_separate_by_attack():
    assert CI.attack_tag(
        {"byzantine_fraction": 0.2, "attack_types": ["alie"]}) == "alie"
    assert CI.attack_tag(
        {"byzantine_fraction": 0.2, "attack_types": ["sign_flip"]}) == "sign_flip"


def test_order_does_not_matter():
    """The same multi-type run however the list was spelled."""
    x = CI.attack_tag({"byzantine_fraction": 0.2,
                       "attack_types": ["sign_flip", "alie"]})
    y = CI.attack_tag({"byzantine_fraction": 0.2,
                       "attack_types": ["alie", "sign_flip"]})
    assert x == y == "alie,sign_flip"


def test_multi_type_is_its_own_arm():
    """A two-attack run is a different experiment from either single one."""
    multi = CI.attack_tag({"byzantine_fraction": 0.2,
                           "attack_types": ["alie", "sign_flip"]})
    assert multi not in ("alie", "sign_flip")


def test_string_config_is_split():
    """Failure path: a config that stored the field unsplit."""
    assert CI.attack_tag({"byzantine_fraction": 0.2,
                          "attack_types": "alie,sign_flip"}) == "alie,sign_flip"


def test_missing_and_empty_fields_do_not_crash():
    """Failure paths: absent key, empty list, None, blank entries."""
    assert CI.attack_tag({"byzantine_fraction": 0.2}) == "none"
    assert CI.attack_tag({"byzantine_fraction": 0.2, "attack_types": []}) == "none"
    assert CI.attack_tag({"byzantine_fraction": 0.2, "attack_types": None}) == "none"
    assert CI.attack_tag({"byzantine_fraction": 0.2,
                          "attack_types": ["", "  "]}) == "none"
    assert CI.attack_tag({}) == "none"


def test_byzantine_fraction_as_string_is_handled():
    """A config that stored the fraction as text must not read as attacked."""
    assert CI.attack_tag(
        {"byzantine_fraction": "0.0", "attack_types": ["alie"]}) == "none"


def test_always_returns_a_string():
    """It goes into a tuple key and an equality filter; None would poison both."""
    for cfg in ({}, {"byzantine_fraction": 0.2}, {"attack_types": ["alie"]}):
        assert isinstance(CI.attack_tag(cfg), str)


# --------------------------------------------- 2. one definition, not three

def test_all_three_scripts_import_the_shared_definition():
    """A copy is how the first twelve fields drifted. Each script must use
    cell_identity.attack_tag, not its own inline extraction."""
    missing = []
    for name, path in (("analyse_long500", os.path.join(_EXP, "analyse_long500.py")),
                       ("verify_claims", os.path.join(_EXP, "verify_claims.py")),
                       ("long500_gate", os.path.join(_EXP, "long500_gate.py"))):
        src = open(path).read()
        if "from cell_identity import attack_tag" not in src:
            missing.append(name)
    assert not missing, f"scripts not using the shared definition: {missing}"


def test_every_script_iterates_the_SAME_arm_list():
    """Instance 14 of the bug shape, one level up: not a missing FIELD but a
    missing ARM. Three scripts each kept their own copy of the campaign's
    paired arms; adding sign_flip reached two of them, so the figures
    silently dropped an entire arm while every anchor still passed.
    Asserting the same object catches a future copy; three correct-looking
    lists do not."""
    gate = _load_gate()  # noqa: F841 - imported for symmetry with below
    import importlib.util

    def _mod(name, fname):
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(_EXP, fname))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    vtd = _mod("_arm_vtd", "verify_targeting_decomposition.py")
    dbd = _mod("_arm_dbd", "verify_damage_before_detection.py")
    assert vtd.ARMS is VC.CAMPAIGN_ARMS
    assert dbd.ARMS is VC.CAMPAIGN_ARMS
    pytest.importorskip("matplotlib")
    figs = _mod("_arm_fig", "make_figures.py")
    assert figs.ARMS is VC.CAMPAIGN_ARMS


def test_campaign_arms_covers_every_attack_on_disk():
    """A new attack arm must be ADDED to the list, not just produce cells.
    Without this an arm can exist on disk and be absent from every
    analysis -- which is exactly what happened to sign_flip's figures."""
    attacks = {a[2].get("atk") for a in VC.CAMPAIGN_ARMS}
    assert "alie" in attacks and "sign_flip" in attacks


def test_scripts_agree_on_the_same_config():
    """The property that matters: identical input, identical answer."""
    gate = _load_gate()
    assert AL.attack_tag is CI.attack_tag
    assert VC.attack_tag is CI.attack_tag
    assert gate.attack_tag is CI.attack_tag


# ------------------------------------------------ 3. grouping actually splits

def _cell(**over):
    base = dict(policy="backoff", s=1.0, p=None, floor=True, tlow=0.0,
                noise=0.0, rs="0.5,20", det="bvd", recall=1.0, byz=0.2,
                refall=False, atk="alie")
    base.update(over)
    return base


def test_group_separates_two_attack_types():
    """The bug this prevents: a sign_flip cell pooled into the ALIE arm
    because it differs in no other key."""
    g = AL.group([_cell(atk="alie"), _cell(atk="sign_flip")])
    assert len(g) == 2, "two attacks pooled into one arm"


def test_group_pools_the_same_attack():
    g = AL.group([_cell(atk="alie"), _cell(atk="alie")])
    assert len(g) == 1


def test_group_separates_uniform_arms_too():
    """The uniform side has its own key branch and was missed before."""
    g = AL.group([_cell(policy="uniform", s=None, p=0.213, atk="alie"),
                  _cell(policy="uniform", s=None, p=0.213, atk="sign_flip")])
    assert len(g) == 2


def test_atk_is_actually_in_the_key():
    """Guards against extracting the field but forgetting the key."""
    keys = list(AL.group([_cell(atk="alie"), _cell(atk="sign_flip")]))
    assert keys[0] != keys[1], "keys identical, so atk is not in the key"


def test_group_fixture_covers_every_field_group_reads():
    """Same AST guard as test_control_never_pools, so field 14 fails here
    too rather than as an opaque KeyError."""
    tree = ast.parse(inspect.getsource(AL.group).strip())
    needed = {
        node.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    }
    assert needed, "no subscripted field reads found; guard is blind"
    assert not (needed - set(_cell())), (
        "group() reads fields this fixture does not set: %s"
        % sorted(needed - set(_cell())))


# ------------------------------------------- 4. every filter pins the field

def test_every_verify_claims_filter_pins_the_attack():
    """Without the pin, the first sign_flip cell silently widens every
    anchored ALIE claim -- the exact failure byz and refall each caused."""
    names = [n for n in dir(VC)
             if n.isupper() and isinstance(getattr(VC, n), dict)
             and "policy" in getattr(VC, n)]
    assert names, "found no filter constants to check"
    missing = [n for n in names if "atk" not in getattr(VC, n)]
    assert not missing, f"filters missing an atk pin: {missing}"


def test_verify_claims_loader_extracts_the_attack():
    src = open(os.path.join(_EXP, "verify_claims.py")).read()
    assert '"atk": attack_tag(cfg)' in src, (
        "verify_claims.load() does not extract the attack type")


def test_gate_filters_on_the_attack_and_defaults_to_alie():
    src = open(os.path.join(_EXP, "long500_gate.py")).read()
    assert "LONG500_ATK" in src, "gate has no attack filter"
    assert '"alie"' in src, "gate's attack filter does not default to alie"
    assert 'c["atk"] != want_atk' in src, "gate extracts atk but never filters"


# ------------------------------------- 5. the runner's list matches reality

def _bash_known_attacks():
    src = open(os.path.join(_EXP, "run_long500_all.sh")).read()
    m = re.search(r"^\s*(alie\|[a-z_|]+)\)\s*;;", src, re.M)
    assert m, "could not find the ATTACK_TYPES case list in the runner"
    return set(m.group(1).split("|"))


def test_runner_accepts_the_attacks_the_tool_accepts():
    """The runner's early guard must match pilot_skip_comparison.py's
    _KNOWN_ATTACKS. If either side grows, this fails instead of a cell
    dying after it has consumed a slot."""
    try:
        from src.attacks.projection_independent import (
            PROJECTION_INDEPENDENT_ATTACKS)
    except Exception as e:                       # torch missing in this env
        pytest.skip("cannot import the authoritative set: %s" % e)
    authoritative = ({"null_space", "layerwise", "distributed"}
                     | set(PROJECTION_INDEPENDENT_ATTACKS))
    assert _bash_known_attacks() == authoritative, (
        "runner guard and pilot_skip_comparison._KNOWN_ATTACKS disagree:\n"
        "  only in runner: %s\n  only in Python: %s"
        % (sorted(_bash_known_attacks() - authoritative),
           sorted(authoritative - _bash_known_attacks())))


def test_runner_exports_the_gate_filter():
    """The matched-rate lookup must be told which arm is being built, or an
    ALIE cell's cost is averaged into a sign_flip arm and forks it."""
    src = open(os.path.join(_EXP, "run_long500_all.sh")).read()
    assert 'export LONG500_ATK="$ATTACK_TYPES"' in src
    assert 'export LONG500_ATK="none"' in src, (
        "control path does not tell the gate it is a control")


def test_runner_no_longer_hardcodes_alie():
    src = open(os.path.join(_EXP, "run_long500_all.sh")).read()
    assert "--attack-types alie " not in src, (
        "the attack type is still hardcoded in ATTACK_FLAGS")
    assert 'ATTACK_TYPES="${ATTACK_TYPES:-alie}"' in src, (
        "no ATTACK_TYPES override, so sign_flip still needs a file edit")
