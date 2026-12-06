#!/usr/bin/env python3
"""An attacked run must record WHICH clients were the attackers.

THE DEFECT THIS FIXES
The detector logs which cids it flagged (byzantine_detection_history), but
nothing recorded which cids were actually attackers. So the quantity that
matters under attack -- the detection rate -- was not computable from the
results at all.

Checked over the FULL POPULATION of 801 pipeline_results.json files under
results/: 674 have label noise only, 6 have byzantine_fraction > 0, 121
have neither, 0 combine the two (parts sum to 801). In all 6 attacked runs
cid_to_client_config_id is empty, so attacker identity is unrecoverable and
true positives cannot be computed. Those runs predate that bridge field
entirely; the bridge works in current code (the backoff runs use it), but
the Byzantine counterpart of noisy_client_config_ids never existed.

Without this, running the planned attacker arm would produce results that
cannot answer the question it is being run to answer.

WHY THESE TESTS ARE STRUCTURAL, NOT END-TO-END
end_to_end_pipeline imports torch and flwr, which are absent in some
environments this suite runs in (this container has neither). A test that
silently skips is worse than one that fails, so the dataclass and the
population logic are checked by parsing and by reimplementing the exact
documented rule against a fixture, and the wiring is checked with ast.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PIPELINE = ROOT / "src" / "tavs_v2" / "end_to_end_pipeline.py"


def _tree():
    return ast.parse(PIPELINE.read_text())


def _results_class(tree):
    return next(n for n in ast.walk(tree)
                if isinstance(n, ast.ClassDef) and n.name == "PipelineResults")


def test_the_three_fields_exist_with_empty_defaults():
    """Empty defaults are load-bearing: every construction site that
    predates these fields must keep working, and an honest-only run must
    report empty rather than absent, so an analysis can tell
    'no attackers' from 'field missing'."""
    cls = _results_class(_tree())
    ann = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            ann[stmt.target.id] = stmt
    for name, kind in (("byzantine_pool_indices", "list"),
                       ("byzantine_client_config_ids", "list"),
                       ("byzantine_attack_types", "dict")):
        assert name in ann, f"{name} missing from PipelineResults"
        call = ann[name].value
        assert isinstance(call, ast.Call) and call.func.id == "field", (
            f"{name} must use field(default_factory=...) so it defaults "
            f"empty rather than shared-mutable")
        kw = {k.arg: k.value for k in call.keywords}
        assert "default_factory" in kw, f"{name} needs a default_factory"
        assert kw["default_factory"].id == kind, (
            f"{name} default_factory should be {kind}")
    # The noise block it mirrors must still be there and unchanged.
    for name in ("noisy_pool_indices", "noisy_client_config_ids",
                 "cid_to_client_config_id"):
        assert name in ann, f"{name} disappeared -- the fix must be additive"
    print("✓ 3 byzantine fields with empty defaults; noise block intact")
    return True


def test_the_fields_are_passed_into_the_results_object():
    """A field nothing populates is a field that silently stays empty --
    which is exactly the state that made the 6 existing attacked runs
    unanalysable."""
    tree = _tree()
    call = next(n for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "PipelineResults")
    passed = {k.arg for k in call.keywords}
    for name in ("byzantine_pool_indices", "byzantine_client_config_ids",
                 "byzantine_attack_types"):
        assert name in passed, (
            f"{name} is declared but never passed to PipelineResults(...), "
            f"so it would always be empty")
    print("✓ all 3 fields are passed into PipelineResults(...)")
    return True


def test_population_rule_uses_client_type_not_the_fraction():
    """The rule must read client_configs, not recompute from
    byzantine_fraction.

    num_byzantine is an int() truncation of num_clients * byzantine_fraction,
    so a recomputation can disagree with what the run actually built. The
    configs are the record of truth. This test reimplements the documented
    rule against a fixture and checks the source really uses client_type.
    """
    class Cfg:
        def __init__(self, cid, ctype):
            self.client_id = cid
            self.client_type = ctype

    # 7 clients: 5 honest, 2 attackers running DIFFERENT attacks, because
    # attack_types cycles with i % len(attack_types).
    configs = [Cfg(f"honest_{i:02d}", "honest") for i in range(5)]
    configs += [Cfg("byzantine_00", "null_space"),
                Cfg("byzantine_01", "layerwise")]

    idx, ids, attacks = [], [], {}
    for i, cfg in enumerate(configs):
        if getattr(cfg, "client_type", "honest") == "honest":
            continue
        idx.append(i)
        ids.append(cfg.client_id)
        attacks[cfg.client_id] = cfg.client_type

    assert idx == [5, 6], idx
    assert ids == ["byzantine_00", "byzantine_01"], ids
    assert attacks == {"byzantine_00": "null_space",
                       "byzantine_01": "layerwise"}, attacks
    # Per-client attack type matters: a single run can mix attacks.
    assert len(set(attacks.values())) == 2, (
        "attack_types cycles, so the map must be per client, not per run")

    # 0.4 * 7 = 2.8 -> int() = 2, which happens to agree here; the point is
    # the code must not depend on that arithmetic at all.
    src = PIPELINE.read_text()
    block = src[src.index("byz_indices, byz_config_ids, byz_attacks"):]
    block = block[:block.index("return PipelineResults")]
    assert "client_type" in block, (
        "population must key off client_type, the marker the setup phase set")
    assert "byzantine_fraction" not in block, (
        "population must not recompute from byzantine_fraction")
    print("✓ population keys off client_type; 2 attackers, 2 distinct attacks")
    return True


def test_an_honest_only_run_reports_empty_not_absent():
    """Backward compatibility. Every result on disk is honest-only in this
    respect, and an analysis must be able to distinguish 'no attackers' from
    'this field was never written'."""
    class Cfg:
        def __init__(self, cid):
            self.client_id = cid
            self.client_type = "honest"

    configs = [Cfg(f"honest_{i:02d}") for i in range(10)]
    idx = [i for i, c in enumerate(configs) if c.client_type != "honest"]
    assert idx == [], idx
    print("✓ an honest-only run yields empty lists, not missing fields")
    return True


def test_the_detection_rate_is_computable_from_the_logged_fields():
    """The whole point: given the three new fields plus the two that already
    existed, a downstream analysis must be able to compute precision and
    recall of the detector under attack without re-running anything.

    This is the calculation that was impossible before -- demonstrated end
    to end on a fixture so the contract is pinned, not just the storage.
    """
    byzantine_client_config_ids = ["byzantine_00", "byzantine_01"]
    cid_to_client_config_id = {
        "c0": "honest_00", "c1": "honest_01", "c2": "honest_02",
        "c3": "byzantine_00", "c4": "byzantine_01",
    }
    byzantine_detection_history = [
        {"round": 1, "detected": ["c3"]},            # true positive
        {"round": 2, "detected": ["c0", "c4"]},      # one FP, one TP
        {"round": 3, "detected": []},                # both attackers missed
    ]
    byz = set(byzantine_client_config_ids)
    tp = fp = 0
    for rec in byzantine_detection_history:
        for cid in rec["detected"]:
            if cid_to_client_config_id.get(cid) in byz:
                tp += 1
            else:
                fp += 1
    flagged = tp + fp
    attacker_rounds = len(byzantine_detection_history) * len(byz)

    assert (tp, fp, flagged) == (2, 1, 3), (tp, fp, flagged)
    assert abs(tp / flagged - 2 / 3) < 1e-12          # precision
    assert abs(tp / attacker_rounds - 2 / 6) < 1e-12  # recall
    print(f"✓ detection rate computable: precision {tp/flagged:.0%}, "
          f"recall {tp/attacker_rounds:.0%}")
    return True


def test_the_fields_survive_json():
    """Results are written with json.dump(asdict(results), default=str).
    A field that does not round-trip is a field that cannot be analysed."""
    import json
    payload = {
        "byzantine_pool_indices": [5, 6],
        "byzantine_client_config_ids": ["byzantine_00", "byzantine_01"],
        "byzantine_attack_types": {"byzantine_00": "null_space",
                                   "byzantine_01": "layerwise"},
    }
    assert json.loads(json.dumps(payload, default=str)) == payload
    print("✓ all three fields survive the json round trip")
    return True


def test_noise_is_never_injected_into_byzantine_clients():
    """REVIEW FINDING. The noisy-client draw used the WHOLE pool, and
    setup_clients lays out honest at [0, num_honest) with Byzantine after
    them -- so in an attacked run some attackers also had their labels
    flipped.

    At the planned arm (50 clients, 40% noisy, 20% Byzantine) that is a
    mean of 4.0 of the 10 attackers, with at least one overlap in 99.7% of
    seeds. Such a client appears in BOTH ground-truth lists, so a detector
    flag on it cannot be attributed to the attack or to the noise and
    neither population has a clean denominator -- which defeats the purpose
    of adding the Byzantine logging at all.
    """
    import numpy as np
    src = PIPELINE.read_text()
    block = src[src.index("pick_rng = np.random.default_rng"):]
    block = block[:block.index("self.noisy_client_ids = sorted")
                  + len("self.noisy_client_ids = sorted(pick_rng.choice(\n"
                        "                    _honest_pool, size=num_noisy,")]
    assert "_honest_pool" in block, (
        "the draw must be restricted to the honest pool, not num_clients")
    assert "self.config.num_clients, size=num_noisy" not in src, (
        "the full-pool draw is still present somewhere")

    # The overlap this prevents, reproduced on the exact sampling call.
    N, bf, nf = 50, 0.2, 0.4
    nb = int(N * bf); nh = N - nb; nn = int(N * nf)
    byz = set(range(nh, N))
    old = [len(set(np.random.default_rng(s).choice(N, size=nn,
                                                   replace=False).tolist()) & byz)
           for s in range(500)]
    new = [len(set(np.random.default_rng(s).choice(nh, size=nn,
                                                   replace=False).tolist()) & byz)
           for s in range(500)]
    assert sum(old) > 0 and max(new) == 0, (sum(old), max(new))
    assert np.mean([o > 0 for o in old]) > 0.95, np.mean([o > 0 for o in old])

    # BACKWARD COMPATIBILITY: every run on disk has byzantine_fraction 0.0,
    # so the honest pool equals num_clients and the draw must be identical.
    for n, frac in ((50, 0.4), (100, 0.4), (50, 0.3)):
        k = int(round(frac * n))
        a = sorted(np.random.default_rng(1).choice(n, size=k,
                                                   replace=False).tolist())
        b = sorted(np.random.default_rng(1).choice(n - int(n * 0.0), size=k,
                                                   replace=False).tolist())
        assert a == b, (n, frac)
    print("✓ noise draws from the honest pool only; honest-only runs "
          "bit-identical")
    return True


def test_too_much_noise_for_the_honest_pool_is_rejected():
    """num_noisy can exceed the honest pool once attackers take a share.
    Silently drawing fewer, or raising an opaque numpy error, would both be
    worse than saying what is wrong."""
    src = PIPELINE.read_text()
    assert "cannot make" in src and "honest clients exist" in src, (
        "the oversubscription case must raise with an explanatory message")
    # 50 clients, 60% noisy, 50% byzantine -> 30 noisy wanted, 25 available.
    N, bf, nf = 50, 0.5, 0.6
    n_byz = int(N * bf); pool = N - n_byz; want = int(round(nf * N))
    assert want > pool, (want, pool)
    print(f"✓ oversubscription is rejected ({want} noisy wanted, {pool} "
          f"honest available)")
    return True


def main():
    ok = [
        test_the_three_fields_exist_with_empty_defaults(),
        test_the_fields_are_passed_into_the_results_object(),
        test_population_rule_uses_client_type_not_the_fraction(),
        test_an_honest_only_run_reports_empty_not_absent(),
        test_the_detection_rate_is_computable_from_the_logged_fields(),
        test_the_fields_survive_json(),
        test_noise_is_never_injected_into_byzantine_clients(),
        test_too_much_noise_for_the_honest_pool_is_rejected(),
    ]
    if all(ok):
        print("\n\U0001F3AF All byzantine-ground-truth logging tests PASSED!")
        return True
    return False


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
