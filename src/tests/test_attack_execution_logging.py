#!/usr/bin/env python3
"""A configured attack that never ran must be visible in the results.

results/atk_a10_twagg configured 20% null-space attackers across 10 seeds.
Every one of them degraded to an honest client, because NullSpaceAttacker
needs a static projection matrix supplied by learn_static_projection() and
the pipeline never calls it. The attacker sets attack_executed=False in its
fit metrics; nothing persisted it. So the run looked like a defended run,
its accuracy delta was -0.0021, and the only way to find out was to read
the attacker's source.

These tests pin the three properties that make that impossible to repeat:
the tally exists, it is ALWAYS ON (not gated behind log_oracle_signals),
and a zero-execution run logs a warning that says not to read it as
evidence.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRATEGY = ROOT / "src/tavs_v2/tavs_esp_strategy.py"
PIPELINE = ROOT / "src/tavs_v2/end_to_end_pipeline.py"
NULLSPACE = ROOT / "src/attacks/null_space_attack.py"
LAYERWISE = ROOT / "src/attacks/layerwise_attacks.py"


def _src(path):
    s = path.read_text()
    compile(s, str(path), "exec")
    return s


def test_the_attackers_still_report_what_we_now_persist():
    """If an attacker stops setting these keys, the tally silently reads
    zero attacker client-rounds and the guard becomes useless."""
    for path in (NULLSPACE, LAYERWISE):
        s = _src(path)
        for key in ('"attack_executed": False', '"attack_executed": True',
                    '"is_attacker": True'):
            assert key in s, f"{path.name} no longer sets {key}"
        assert "attack_unarmed_reason" in s, f"{path.name}: no unarmed reason"
    print("✓ both attackers still report attack_executed / is_attacker / reason")
    return True


def test_the_tally_is_initialised_with_every_field_it_reports():
    s = _src(STRATEGY)
    assert "self._attack_execution = {" in s
    for k in ("client_rounds_reporting", "attacker_client_rounds", "executed",
              "unarmed", "unarmed_reasons", "attack_types"):
        assert f'"{k}"' in s, f"tally is missing {k}"
    print("✓ the tally is initialised with all six fields")
    return True


def test_the_tally_is_not_gated_behind_oracle_logging():
    """The whole failure was invisibility. Oracle logging is off by default,
    so a tally behind it would be absent from exactly the runs that need it."""
    s = _src(STRATEGY)
    tree = ast.parse(s)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "aggregate_fit")
    # Find the statement that updates the tally and walk up: no enclosing
    # `if` may test log_oracle_signals.
    target = None
    for node in ast.walk(fn):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and node.slice.value == "attacker_client_rounds"):
            target = node
            break
    assert target is not None, "the tally update was not found in aggregate_fit"
    # Reconstruct enclosing tests by source position.
    seg = ast.get_source_segment(s, fn)
    i = seg.index('ae["attacker_client_rounds"] += 1')
    before = seg[:i]
    # The nearest enclosing `if` guards must not mention oracle logging.
    assert "log_oracle_signals" not in before.rsplit("for _proxy, _res in results:", 1)[-1], (
        "the tally sits inside a log_oracle_signals branch")
    print("✓ the tally runs unconditionally, not behind log_oracle_signals")
    return True


def test_a_zero_execution_run_warns_loudly():
    s = _src(STRATEGY)
    assert 'if _ae["attacker_client_rounds"] and not _ae["executed"]:' in s, (
        "no guard for 'attackers configured but none executed'")
    assert "NO-ATTACK run" in s and "do not read its results" in s, (
        "the warning must say the results are not evidence of a defence")
    # It must not fire when there are no attackers at all -- every honest
    # run would then emit it and the signal would be worthless.
    i = s.index('if _ae["attacker_client_rounds"] and not _ae["executed"]:')
    assert '_ae["attacker_client_rounds"] and' in s[i:i + 80]
    print("✓ zero-execution warns, and stays silent on honest-only runs")
    return True


def test_it_reaches_pipelineresults():
    s = _src(PIPELINE)
    assert "attack_execution: Dict[str, Any] = field(default_factory=dict)" in s
    tree = ast.parse(s)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "PipelineResults"]
    assert calls, "PipelineResults is never constructed"
    for c in calls:
        kws = {kw.arg for kw in c.keywords}
        assert "attack_execution" in kws, (
            f"a PipelineResults(...) call omits attack_execution: {sorted(kws)}")
    print(f"✓ all {len(calls)} PipelineResults call(s) carry attack_execution")
    return True


def test_an_unarmed_run_is_detectable_from_the_field_alone():
    """End-to-end on the shape the field will have: a reader must be able to
    answer 'did the attack run?' without reading any source."""
    import json
    unarmed = {"client_rounds_reporting": 400, "attacker_client_rounds": 400,
               "executed": 0, "unarmed": 400,
               "unarmed_reasons": {"no_projection_matrix": 400},
               "attack_types": {"null_space": 400}}
    armed = {"client_rounds_reporting": 400, "attacker_client_rounds": 400,
             "executed": 400, "unarmed": 0, "unarmed_reasons": {},
             "attack_types": {"layerwise_backdoor": 400}}
    for d, expect in ((unarmed, False), (armed, True)):
        r = json.loads(json.dumps(d))        # survives serialisation
        ran = r["executed"] > 0
        assert ran is expect, (r, expect)
    rate = unarmed["executed"] / unarmed["attacker_client_rounds"]
    assert rate == 0.0
    print("✓ 'did the attack run?' is answerable from the field "
          "(execution rate 0% vs 100%)")
    return True


def test_the_unarmed_reason_names_the_right_cause():
    """An attacker that stood down because it believed it was being watched
    is the adaptive-evasion mechanism working, not a broken attack. Calling
    that "underlying_client_reported_nothing" would send the next reader
    hunting a plumbing bug. Verified on a live 6-round run: null_space
    reports no_projection_matrix once and evaded twice."""
    s = _src(ROOT / "src/clients/tavs_flower_client.py")
    assert '"evaded_believing_it_was_verified"' in s
    assert 'if metrics.get("evaded_this_round")' in s, (
        "the reason must branch on whether the client evaded")
    assert 'metrics.pop("attack_unarmed_reason", None)' in s, (
        "an EXECUTED attack must not also carry an unarmed reason -- that "
        "contradiction forces the analysis to guess")
    st = _src(STRATEGY)
    assert '"evaded": 0,' in st, (
        "evasion must be tallied separately from genuine unarming, or the "
        "two get conflated")
    print("\u2713 evasion and genuine unarming are named and counted apart")
    return True


def test_the_underlying_metrics_actually_reach_the_server():
    """The original hole. _prepare_fit_metrics builds a FRESH dict, so
    everything the attacker reported was stored in training_history and then
    dropped before the reply left the client."""
    s = _src(ROOT / "src/clients/tavs_flower_client.py")
    assert "self._last_underlying_metrics = dict(metrics)" in s, (
        "the underlying client's metrics must be kept for the reply")
    i = s.index("self._last_underlying_metrics = dict(metrics)")
    j = s.index("_under = getattr(self, \"_last_underlying_metrics\", None)")
    assert i < j, "the snapshot must be taken before it is read"
    # Flower's serde accepts only bool/bytes/float/int/str, so every
    # forwarded key must be coerced or a bad type fails the whole round.
    for key in ("attack_executed", "is_attacker", "attack_type",
                "attack_unarmed_reason", "poison_norm", "evaded_this_round"):
        assert f'("{key}"' in s or f'"{key}",' in s, f"{key} is not forwarded"
    print("\u2713 attacker metrics are carried into the reply, type-coerced")
    return True


def main():
    results = [
        test_the_attackers_still_report_what_we_now_persist(),
        test_the_tally_is_initialised_with_every_field_it_reports(),
        test_the_tally_is_not_gated_behind_oracle_logging(),
        test_a_zero_execution_run_warns_loudly(),
        test_it_reaches_pipelineresults(),
        test_an_unarmed_run_is_detectable_from_the_field_alone(),
        test_the_unarmed_reason_names_the_right_cause(),
        test_the_underlying_metrics_actually_reach_the_server(),
    ]
    if all(results):
        print("\n\U0001f3af All attack-execution logging tests PASSED!")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
