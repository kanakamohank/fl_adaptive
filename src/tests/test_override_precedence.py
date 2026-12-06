#!/usr/bin/env python3
"""The Byzantine detector's verdict must be final.

Every trust_signal branch in aggregate_fit replaces behavior_scores for the
verified clients. Before this guard it replaced them for ALL verified
clients, including the ones BVD had just flagged -- so a client-REPORTED
statistic could overrule the server-side detector.

Measured consequence, results/atk_a10_twagg, 10 seeds, 20% Byzantine:
attackers finished with HIGHER trust than honest clients, 0.7859 vs 0.7083
(+0.0776 over 100 attacker and 400 honest client-instances). The attackers
hold clean labels while half the honest clients hold noisy ones, so the
attackers score BETTER on pretrain_loss_var (AUROC 0.290 = inverted) and
the override rewarded them. Under backoff, trust drives clean_streak, which
sets each client's own verification probability.

Source-level via compile() -- flwr is importable here but the strategy
needs a live Flower context to exercise aggregate_fit, and these are
structural invariants about which code path can write which variable.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRATEGY = ROOT / "src/tavs_v2/tavs_esp_strategy.py"
PILOT = ROOT / "experiments/pilot_skip_comparison.py"


def _src(path):
    s = path.read_text()
    compile(s, str(path), "exec")       # rejects duplicate kwargs; ast.parse does not
    return s


def test_every_override_branch_is_guarded():
    """A new trust_signal added without the guard would silently reopen the
    hole, so count the branches and require one guard each."""
    s = _src(STRATEGY)
    tree = ast.parse(s)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "aggregate_fit")
    seg = ast.get_source_segment(s, fn)
    # Each branch compares trust_signal to a signal name.
    branches = [n for n in ast.walk(fn)
                if isinstance(n, ast.Compare)
                and getattr(n.left, "id", None) == "trust_signal"]
    # "bvd" needs no override; the rest write behavior_scores.
    names = sorted({n.comparators[0].value for n in branches
                    if isinstance(n.comparators[0], ast.Constant)})
    guards = seg.count("_may_override(cid)")
    overriding = [x for x in names if x != "bvd"]
    assert guards >= len(overriding), (
        f"{len(overriding)} overriding branches {overriding} but only "
        f"{guards} _may_override guard(s)")
    print(f"✓ {guards} guard(s) for {len(overriding)} overriding branch(es): "
          f"{overriding}")
    return True


def test_the_guard_is_built_from_bvds_outlier_set():
    """It must protect exactly the clients BVD flagged -- not inliers, not
    everyone."""
    s = _src(STRATEGY)
    assert "_protected = set(outliers) if _verdict_final else set()" in s, (
        "the protected set must come from BVD's `outliers`")
    assert ("def _may_override(cid: str) -> bool:" in s
            and "return cid not in _protected" in s), (
        "_may_override must return False exactly for protected clients")
    # And it must be computed BEFORE the first branch, or the first branch
    # would run unguarded.
    assert s.index("_protected = set(outliers)") < s.index(
        'if trust_signal == "small_loss_fraction"'), (
        "the guard is computed after a branch that uses it")
    print("✓ the guard protects exactly BVD's outliers, and is set up first")
    return True


def test_default_is_the_safe_behaviour():
    """A security fix that is off by default is not a fix."""
    s = _src(STRATEGY)
    assert "detector_verdict_is_final: bool = True" in s, (
        "TavsEspConfig must default to the detector winning")
    assert '"detector_verdict_is_final", True' in s, (
        "the getattr fallback must also be True, for configs predating the "
        "field")
    print("✓ detector_verdict_is_final defaults to True in both places")
    return True


def test_the_escape_hatch_exists_and_is_tagged():
    """Old runs must be reproducible, but a run made unsafe on purpose must
    not land in the same results directory as a safe one."""
    s = _src(PILOT)
    assert '"--allow-signal-to-override-detector"' in s
    assert "detector_verdict_is_final=not bool(" in s, (
        "the flag must invert into the config field")
    assert 'parts.append("sigovr")' in s, (
        "an unsafe run needs its own results directory")
    i = s.index('parts.append("sigovr")')
    guard = s[max(0, i - 200):i]
    assert "allow_signal_to_override_detector" in guard and "if bool(" in guard, (
        "the tag must be conditional, or every pre-fix directory is orphaned "
        "from --skip-completed")
    print("✓ escape hatch exists, inverts correctly, and tags its own dir")
    return True


def test_bvd_snapshot_still_precedes_any_override():
    """Oracle logging needs BVD's pristine score. The snapshot must be taken
    before the guard and before any branch."""
    s = _src(STRATEGY)
    snap = s.index("bvd_behavior_scores_snapshot = dict(behavior_scores)")
    assert snap < s.index("_protected = set(outliers)")
    assert snap < s.index('if trust_signal == "small_loss_fraction"')
    print("✓ BVD's score is snapshotted before the guard and before any branch")
    return True


def test_is_outlier_is_still_passed_separately():
    """The binary flag was ALREADY authoritative -- it resets the clean
    streak regardless of the score. This fix closes the score half; it must
    not accidentally remove the flag half."""
    s = _src(STRATEGY)
    assert "is_outlier=cid in outliers" in s, (
        "update_trust must still receive BVD's binary verdict")
    print("✓ is_outlier is still passed to update_trust independently")
    return True


def main():
    results = [
        test_every_override_branch_is_guarded(),
        test_the_guard_is_built_from_bvds_outlier_set(),
        test_default_is_the_safe_behaviour(),
        test_the_escape_hatch_exists_and_is_tagged(),
        test_bvd_snapshot_still_precedes_any_override(),
        test_is_outlier_is_still_passed_separately(),
    ]
    if all(results):
        print("\n\U0001f3af All override-precedence tests PASSED!")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
