"""The KeTS signal must actually reach the results file.

The unit tests prove the maths. These prove the WIRING: config flag ->
strategy -> per-round record. That gap is this repo's recurring bug class
(a knob in the grouping key but not the label; an arm list copied into three
scripts; `inactive_this_round` set in fit() and dropped by the metrics
whitelist). So it gets its own file.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[2]
_STRATEGY = _REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py"


# ------------------------------------------------------------------
# Off by default: an existing run must not change shape.
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# A REAL strategy, driven through aggregate_fit.
#
# WHY THIS EXISTS. An earlier version of this file tested the hook by
# grepping the strategy's source text. A reviewer mutated the hook to
# `if _out is not None and False` -- killing the feature outright -- and
# all 39 tests still passed. Source-text assertions cannot catch that.
# These drive the real code path instead, using the harness that
# test_client_failure_handling.py already provides.
# ------------------------------------------------------------------

import numpy as np
from flwr.common import ndarrays_to_parameters

from src.core.models import get_model
from src.tavs_v2.tavs_esp_strategy import TavsEspConfig, TavsEspStrategy


class _Proxy:
    def __init__(self, cid):
        self.cid = cid


class _Res:
    def __init__(self, ndarrays, metrics=None, num_examples=10):
        self.parameters = ndarrays_to_parameters(ndarrays)
        self.metrics = metrics or {}
        self.num_examples = num_examples


_RUN_CACHE = {}


def _run_rounds(flag, n_rounds=3, n_clients=4, model_type="cifar_cnn"):
    """Drive the REAL aggregate_fit and return its scheduling_history.

    Cached per (flag, rounds, clients, model): this builds and runs a real
    strategy over a real 1.1M-parameter model, which costs minutes, and
    five tests want the same two runs. The cache keeps the suite usable
    without weakening any assertion.
    """
    key = (flag, n_rounds, n_clients, model_type)
    if key in _RUN_CACHE:
        return _RUN_CACHE[key]
    class _Cfg:
        tavs_config = TavsEspConfig(log_kets_temporal=flag)
    m = get_model(model_type, num_classes=10)
    strat = TavsEspStrategy(config=_Cfg(), model_structure=m.structure)
    base = [p.detach().numpy() for p in m.parameters()]
    rng = np.random.default_rng(0)
    for r in range(1, n_rounds + 1):
        results = []
        for c in range(n_clients):
            nd = [b + rng.normal(0, 0.01, size=b.shape).astype(b.dtype)
                  for b in base]
            results.append((_Proxy(f"c{c}"), _Res(nd)))
        try:
            strat.aggregate_fit(r, results, [])
        except Exception:
            # The harness is not a full pipeline; what matters is whether
            # the hook ran and recorded. Keep going.
            pass
    hist = getattr(strat, "scheduling_history", []) or []
    _RUN_CACHE[key] = hist
    return hist


def test_the_real_strategy_records_the_signal_when_the_flag_is_on():
    hist = _run_rounds(flag=True)
    assert hist, "no scheduling_history produced; harness is not exercising the hook"
    assert any("kets_per_client" in r for r in hist), (
        "the flag is on but no round recorded kets_per_client -- the "
        "feature is dead")


def test_the_real_strategy_records_nothing_when_the_flag_is_off():
    hist = _run_rounds(flag=False)
    assert hist, "no scheduling_history produced"
    assert not any("kets_per_client" in r for r in hist), (
        "the key must be ABSENT when off, not present-and-empty")


def test_round_one_is_present_and_marked_first_sight():
    # REGRESSION for the round-1 ambiguity: with the key gated on the row
    # being non-empty, round 1 (where every client is a first sight) had NO
    # key, which an analysis cannot tell apart from the flag being off.
    hist = _run_rounds(flag=True)
    rows = [r for r in hist if "kets_per_client" in r]
    assert rows, "no kets rows at all"
    first = rows[0]["kets_per_client"]
    assert first, "round 1 recorded an empty dict instead of first-sight rows"
    assert all(v.get("kets_first_sight") is True for v in first.values()), (
        f"round 1 should be all first-sight, got {first}")


def test_later_rounds_carry_a_real_cosine_for_every_client():
    hist = _run_rounds(flag=True, n_rounds=3)
    rows = [r["kets_per_client"] for r in hist if "kets_per_client" in r]
    assert len(rows) >= 2, f"expected >=2 recorded rounds, got {len(rows)}"
    later = rows[-1]
    assert later, "the last round recorded nothing"
    scored = [v for v in later.values() if "kets_cosine" in v]
    assert scored, f"no client scored in the last round: {later}"
    for v in scored:
        assert -1.0 <= v["kets_cosine"] <= 1.0
        assert v["kets_l2"] >= 0.0
        assert v["kets_gap"] >= 1


def test_every_returned_client_is_observed_not_just_the_verified_ones():
    # The coverage claim, tested behaviourally: all 4 clients must appear,
    # not only whichever subset the schedule verified.
    hist = _run_rounds(flag=True, n_clients=4)
    rows = [r["kets_per_client"] for r in hist if "kets_per_client" in r]
    assert rows
    assert len(rows[0]) == 4, (
        f"expected all 4 returned clients observed, got {sorted(rows[0])}")


def test_the_flag_defaults_to_off():
    from src.tavs_v2.tavs_esp_strategy import TavsEspConfig
    cfg = TavsEspConfig()
    assert cfg.log_kets_temporal is False


def test_the_signal_survives_a_realistic_multi_block_update():
    from src.tavs_v2.kets_temporal_signal import KeTSTemporalSignal
    k = KeTSTemporalSignal(enabled=True)
    blocks = {"conv1": torch.randn(320), "fc1": torch.randn(1024),
              "fc2": torch.randn(128)}
    assert k.observe("honest_00", blocks, 1) is None
    out = k.observe("honest_00", {kk: vv.clone() for kk, vv in blocks.items()}, 2)
    assert out["kets_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert out["kets_l2"] == pytest.approx(0.0, abs=1e-4)
    assert k.memory_report()["vector_dim"] == 320 + 1024 + 128


def test_an_attacker_that_turns_on_is_separable_from_a_steady_honest_client():
    # The behavioural question the whole instrument exists to answer,
    # on a toy case with a known answer. NOT evidence about the real
    # detector -- that needs a run.
    from src.tavs_v2.kets_temporal_signal import KeTSTemporalSignal
    torch.manual_seed(0)
    k = KeTSTemporalSignal(enabled=True)
    base = torch.randn(2048)

    # Honest: drifts a little each round.
    k.observe("h", {"m": base}, 1)
    honest = k.observe("h", {"m": base + 0.1 * torch.randn(2048)}, 2)

    # Attacker: trains honestly, then sign-flips.
    k.observe("a", {"m": base}, 1)
    attacker = k.observe("a", {"m": -base}, 2)

    assert honest["kets_cosine"] > 0.9
    assert attacker["kets_cosine"] == pytest.approx(-1.0, abs=1e-5)


def test_memory_at_the_campaign_scale_is_measured_not_guessed():
    # The campaign is N = 50 clients. Measure what 50 slots of a
    # CIFAR-10-CNN-sized vector actually cost, rather than estimating.
    # Uses a 1/100-scale vector and scales the arithmetic, so the test
    # itself does not allocate 223 MB.
    from src.tavs_v2.kets_temporal_signal import KeTSTemporalSignal
    k = KeTSTemporalSignal(enabled=True)
    # CORRECTION: this said 1,115,836, which is a tau>0 COORDINATE count
    # from docs/ANALYSIS.md, not a parameter count. The CIFAR-10 CNN has
    # 1,147,466 parameters (measured from get_model).
    dim_scaled = 11475          # 1,147,466 / 100, rounded
    for i in range(50):
        k.observe(f"c{i}", {"m": torch.zeros(dim_scaled)}, 1)
    rep = k.memory_report()
    assert rep["tracked_clients"] == 50
    full_mb = rep["bytes_float32"] * 100 / (1024 * 1024)
    # Pin the order of magnitude so a future change that makes this
    # quadratic, or that forgets to free, shows up as a failing test.
    assert 215 < full_mb < 225, f"{full_mb:.1f} MiB at N=50 (expect 218.9)"


# ------------------------------------------------------------------
# The instrument must not perturb the run.
#
# NOTE ON HOW THIS IS TESTED. The obvious check -- run the pipeline with
# and without the flag and compare -- CANNOT work here: the pipeline is not
# bit-reproducible to begin with. Two identical control runs of
# `--rounds 4 --num-clients 6 --clients-per-round 4 --byzantine-fraction
# 0.33 --attack-types sign_flip --seeds 1` gave different accuracy
# trajectories (full_verify final 0.6198 vs 0.6207; random_skip 0.5810 vs
# 0.6181), with no instrument involved at all. So run-level identity is
# untestable, and these tests pin the MECHANISM by which an instrument
# could perturb a run instead: consuming randomness.
# ------------------------------------------------------------------

def test_observing_consumes_no_torch_randomness():
    # The only way a passive observer can change a training run is by
    # drawing from a shared RNG and shifting every later draw. Pin that it
    # does not: the global torch RNG state must be byte-identical before
    # and after a full observe cycle.
    from src.tavs_v2.kets_temporal_signal import KeTSTemporalSignal
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    k = KeTSTemporalSignal(enabled=True)
    for r in (1, 2, 3):
        for cid in ("a", "b", "c"):
            k.observe(cid, {"m": torch.ones(512) * r}, r)
    after = torch.get_rng_state()
    assert torch.equal(before, after), "the instrument moved the torch RNG"


def test_the_stored_vector_is_a_copy_not_a_live_view():
    # If the stored "previous update" aliased the caller's tensor, a later
    # in-place edit anywhere in the pipeline would silently rewrite history
    # and the next round's cosine would compare against the wrong thing.
    from src.tavs_v2.kets_temporal_signal import KeTSTemporalSignal
    k = KeTSTemporalSignal(enabled=True)
    buf = torch.tensor([1.0, 0.0, 0.0])
    k.observe("a", {"m": buf}, 1)
    buf.mul_(-1.0)                     # the pipeline reuses its buffer
    out = k.observe("a", {"m": torch.tensor([1.0, 0.0, 0.0])}, 2)
    assert out["kets_cosine"] == pytest.approx(1.0, abs=1e-6), (
        "stored vector aliased the caller's buffer")
