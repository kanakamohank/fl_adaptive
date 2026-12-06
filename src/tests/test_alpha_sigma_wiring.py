#!/usr/bin/env python3
"""alpha_sigma must be reachable from a config and from the CLI.

It was hardcoded in BlockVarianceDetector's signature and never forwarded,
so every run on disk used 0.9 and the constant could not be swept. Its own
docstring records a 66.7% false-positive rate through the early variance
ramp at 0.9 versus 9.3% at 0.0, justified on a 100-round horizon -- while
every run is 40 rounds. Whether BVD is unsuited to this data or merely
mis-calibrated for this horizon cannot be answered until this is settable.

Source-level assertions (ast/compile, no torch import needed) so the suite
runs wherever the analysis does.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRATEGY = ROOT / "src/tavs_v2/tavs_esp_strategy.py"
PILOT = ROOT / "experiments/pilot_skip_comparison.py"
BVD = ROOT / "src/tavs_v2/algo3_bvd_aggregation.py"


def _parses(path):
    # compile(), not ast.parse(): ast.parse accepts duplicate keyword
    # arguments that compile() rejects, and a duplicate alpha_sigma= is
    # exactly the mistake this file could introduce.
    src = path.read_text()
    compile(src, str(path), "exec")
    return src


def test_bvd_default_is_unchanged():
    """0.9 must stay the default everywhere, or every result on disk becomes
    incomparable to every new one."""
    src = _parses(BVD)
    assert "alpha_sigma: float = 0.9" in src, "BVD's own default moved"
    print("✓ BlockVarianceDetector still defaults to alpha_sigma=0.9")
    return True


def test_strategy_forwards_alpha_sigma_to_the_detector():
    src = _parses(STRATEGY)
    tree = ast.parse(src)
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "BlockVarianceDetector"):
            found.append({kw.arg for kw in node.keywords})
    assert found, "BlockVarianceDetector is never constructed"
    for kws in found:
        assert "alpha_sigma" in kws, (
            f"a BlockVarianceDetector(...) call omits alpha_sigma: {kws}")
    assert "alpha_sigma: float = 0.9" in src, (
        "TavsEspConfig must expose alpha_sigma with the historical default")
    print(f"✓ all {len(found)} BlockVarianceDetector call(s) forward "
          f"alpha_sigma; config default is 0.9")
    return True


def test_pilot_exposes_the_flag_and_passes_it():
    src = _parses(PILOT)
    assert '"--alpha-sigma"' in src, "no --alpha-sigma flag"
    assert 'dest="alpha_sigma"' in src
    assert 'alpha_sigma=float(getattr(args, "alpha_sigma", 0.9))' in src, (
        "the flag exists but is not put on the TavsEspConfig")
    print("✓ --alpha-sigma exists and reaches TavsEspConfig")
    return True


def test_non_default_alpha_sigma_gets_its_own_results_directory():
    """Without a tag segment, --skip-completed would treat an alpha_sigma=0.0
    run as already done because a 0.9 run sits in the same directory -- and
    the sweep would silently produce nothing."""
    src = _parses(PILOT)
    assert 'parts.append(f"as{int(round(_as * 100)):03d}")' in src, (
        "no config-tag segment for a non-default alpha_sigma")
    # And the default must NOT be tagged, or every existing directory is
    # orphaned from --skip-completed.
    i = src.index('_as = float(getattr(args, "alpha_sigma", 0.9))')
    guard = src[i:i + 200]
    assert "abs(_as - 0.9)" in guard, (
        "the tag must be conditional on a non-default value")
    for val, expect in ((0.0, "as000"), (0.5, "as050")):
        assert f"{int(round(val * 100)):03d}" == expect[2:], (val, expect)
    print("✓ only a non-default alpha_sigma is tagged (0.0 -> as000, "
          "0.5 -> as050)")
    return True


def main():
    results = [
        test_bvd_default_is_unchanged(),
        test_strategy_forwards_alpha_sigma_to_the_detector(),
        test_pilot_exposes_the_flag_and_passes_it(),
        test_non_default_alpha_sigma_gets_its_own_results_directory(),
    ]
    if all(results):
        print("\n\U0001f3af All alpha_sigma wiring tests PASSED!")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
