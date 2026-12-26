"""Tests for the KeTS temporal signal instrument.

Covers: the maths, the off-by-default guarantee, the block-ordering trap,
the ESP-reseeding trap the module exists to avoid, the gap bookkeeping,
memory/scale, and the failure paths (zero-norm update, first sight, missing
block, shape mismatch, eviction).
"""

import math

import pytest

torch = pytest.importorskip("torch")

from src.tavs_v2.kets_temporal_signal import (  # noqa: E402
    KeTSTemporalSignal,
    cosine_and_l2,
)


def _upd(*vals, block="full_model"):
    return {block: torch.tensor(list(vals), dtype=torch.float32)}


# ------------------------------------------------------------------
# The maths.
# ------------------------------------------------------------------

def test_identical_updates_give_cosine_one_and_zero_distance():
    a = torch.tensor([1.0, 2.0, 3.0])
    cos, l2 = cosine_and_l2(a, a.clone())
    assert cos == pytest.approx(1.0, abs=1e-6)
    assert l2 == pytest.approx(0.0, abs=1e-6)


def test_opposite_updates_give_cosine_minus_one():
    a = torch.tensor([1.0, 2.0, 3.0])
    cos, l2 = cosine_and_l2(a, -a)
    assert cos == pytest.approx(-1.0, abs=1e-6)
    assert l2 == pytest.approx(2 * float(torch.linalg.vector_norm(a)), abs=1e-5)


def test_orthogonal_updates_give_cosine_zero():
    cos, _ = cosine_and_l2(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    assert cos == pytest.approx(0.0, abs=1e-6)


def test_cosine_ignores_scale_but_l2_does_not():
    # This is WHY both are logged. A scaling attack changes magnitude only:
    # cosine cannot see it, L2 can.
    a = torch.tensor([1.0, 2.0, 3.0])
    cos, l2 = cosine_and_l2(a, a * 10.0)
    assert cos == pytest.approx(1.0, abs=1e-6)
    assert l2 > 0.0


def test_pure_python_path_matches_the_torch_path():
    a, b = [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]
    c1, l1 = cosine_and_l2(a, b)
    c2, l2 = cosine_and_l2(torch.tensor(a), torch.tensor(b))
    assert c1 == pytest.approx(c2, abs=1e-6)
    assert l1 == pytest.approx(l2, abs=1e-6)


# ------------------------------------------------------------------
# Off by default -- an existing run must not change.
# ------------------------------------------------------------------

def test_disabled_by_default_and_stores_nothing():
    k = KeTSTemporalSignal()
    assert k.enabled is False
    assert k.observe("c0", _upd(1.0, 2.0), 1) is None
    assert k.observe("c0", _upd(1.0, 2.0), 2) is None
    assert k.tracked_clients == 0
    assert k.memory_report()["bytes_float32"] == 0


# ------------------------------------------------------------------
# First sight and the gap.
# ------------------------------------------------------------------

def test_first_sight_returns_none_then_scores_on_the_second():
    k = KeTSTemporalSignal(enabled=True)
    assert k.observe("c0", _upd(1.0, 0.0), 1) is None
    out = k.observe("c0", _upd(1.0, 0.0), 2)
    assert out["kets_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert out["kets_l2"] == pytest.approx(0.0, abs=1e-6)
    assert out["kets_prev_round"] == 1
    assert out["kets_gap"] == 1


def test_the_gap_records_rounds_skipped_by_the_schedule():
    # Under a verification schedule a client is NOT seen every round. KeTS's
    # own analysis assumes consecutive observations, so the gap has to be
    # recorded and controlled for rather than averaged over.
    k = KeTSTemporalSignal(enabled=True)
    k.observe("c0", _upd(1.0, 0.0), 3)
    out = k.observe("c0", _upd(0.0, 1.0), 47)
    assert out["kets_gap"] == 44
    assert out["kets_prev_round"] == 3


def test_clients_are_tracked_independently():
    k = KeTSTemporalSignal(enabled=True)
    k.observe("a", _upd(1.0, 0.0), 1)
    k.observe("b", _upd(0.0, 1.0), 1)
    assert k.observe("a", _upd(1.0, 0.0), 2)["kets_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert k.observe("b", _upd(0.0, -1.0), 2)["kets_cosine"] == pytest.approx(-1.0, abs=1e-6)


def test_a_sign_flip_between_rounds_is_visible_as_cosine_minus_one():
    # The behavioural point of the whole instrument: a client that trains
    # honestly then flips should show up.
    k = KeTSTemporalSignal(enabled=True)
    k.observe("atk", _upd(0.5, -0.25, 0.75), 1)
    out = k.observe("atk", _upd(-0.5, 0.25, -0.75), 2)
    assert out["kets_cosine"] == pytest.approx(-1.0, abs=1e-6)


# ------------------------------------------------------------------
# The block-ordering trap.
# ------------------------------------------------------------------

def test_block_order_is_stable_across_rounds_not_dict_order():
    # If the second round's dict were iterated in insertion order, the
    # vectors would be concatenated differently and the cosine would compare
    # the wrong coordinates while still returning a plausible number.
    k = KeTSTemporalSignal(enabled=True)
    r1 = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([0.0, 2.0])}
    r2 = {"b": torch.tensor([0.0, 2.0]), "a": torch.tensor([1.0, 0.0])}  # swapped
    k.observe("c0", r1, 1)
    out = k.observe("c0", r2, 2)
    assert out["kets_cosine"] == pytest.approx(1.0, abs=1e-6), (
        "dict order leaked into the comparison")


def test_a_missing_block_raises_rather_than_silently_comparing_less():
    k = KeTSTemporalSignal(enabled=True)
    k.observe("c0", {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}, 1)
    with pytest.raises(KeyError, match="must be"):
        k.observe("c0", {"a": torch.tensor([1.0])}, 2)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        cosine_and_l2(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0, 3.0]))


# ------------------------------------------------------------------
# Failure paths.
# ------------------------------------------------------------------

def test_zero_norm_update_returns_none_cosine_not_a_fake_zero():
    # A client that submits an all-zero update has an UNDEFINED angle.
    # Returning 0.0 would read as "perfectly orthogonal", which is a lie
    # that would land in the AUC as a mid-range score.
    cos, l2 = cosine_and_l2(torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0]))
    assert cos is None
    assert l2 == pytest.approx(math.sqrt(2.0), abs=1e-6)


def test_zero_norm_through_observe():
    k = KeTSTemporalSignal(enabled=True)
    k.observe("c0", _upd(0.0, 0.0), 1)
    out = k.observe("c0", _upd(1.0, 1.0), 2)
    assert out["kets_cosine"] is None
    assert out["kets_l2"] > 0.0


def test_negative_round_rejected():
    k = KeTSTemporalSignal(enabled=True)
    with pytest.raises(ValueError, match="round_num"):
        k.observe("c0", _upd(1.0), -1)


def test_falsy_zero_does_not_slip_past_validation():
    # REGRESSION. The first version wrote `int(x) if x else None`, which
    # maps 0 to None because 0 is FALSY, so the guard never fired. Same
    # trap as the seed-0 bug this project already fixed.
    with pytest.raises(ValueError, match="max_clients"):
        KeTSTemporalSignal(enabled=True, max_clients=0)
    with pytest.raises(ValueError, match="max_clients"):
        KeTSTemporalSignal(enabled=True, max_clients=-5)
    assert KeTSTemporalSignal(enabled=True, max_clients=None).max_clients is None


def test_the_random_sketch_option_is_gone():
    # It was REMOVED because it made memory WORSE, not better: a dense
    # K x d projection matrix is larger than the vectors it saves unless
    # K < N. Measured at d=8192, K=128, N=20: exact 655,360 B vs sketch
    # 10,240 B + a 4,194,304 B matrix = 6.4x worse -- while the old
    # memory_report() hid the matrix and a test certified a "64x saving".
    with pytest.raises(TypeError):
        KeTSTemporalSignal(enabled=True, sketch_dim=128)
    assert not hasattr(KeTSTemporalSignal(enabled=True), "_apply_sketch")


def test_nobody_has_used_it_yet():
    # Empty-state path: a fresh instrument must report cleanly, not divide
    # by zero or guess a dimension.
    k = KeTSTemporalSignal(enabled=True)
    rep = k.memory_report()
    assert rep["tracked_clients"] == 0
    assert rep["vector_dim"] == 0
    assert rep["megabytes_float32"] == 0.0
    assert rep["refused_over_cap"] == 0


def test_refusal_over_the_cap_is_counted_not_silent():
    # The cap REFUSES a new client; it does not evict an old one. An
    # earlier comment claimed "evict", which it never did -- and evicting
    # would silently restart a client's history, which is worse.
    k = KeTSTemporalSignal(enabled=True, max_clients=2)
    k.observe("a", _upd(1.0), 1)
    k.observe("b", _upd(1.0), 1)
    k.observe("c", _upd(1.0), 1)          # refused admission
    assert k.tracked_clients == 2
    assert k.refused_over_cap == 1
    assert k.memory_report()["refused_over_cap"] == 1
    # The clients already admitted keep working.
    assert k.observe("a", _upd(1.0), 2)["kets_cosine"] == pytest.approx(1.0, abs=1e-6)


def test_reset_clears_everything():
    k = KeTSTemporalSignal(enabled=True)
    k.observe("a", _upd(1.0), 1)
    k.reset()
    assert k.tracked_clients == 0 and k.refused_over_cap == 0


# ------------------------------------------------------------------
# The ESP trap this module exists to avoid.
# ------------------------------------------------------------------

def test_esp_really_does_reseed_per_round_the_premise_of_this_module():
    # Verify the claim in the module docstring against the REAL ESP code,
    # rather than asserting it. If ESP ever stopped reseeding, the cheap
    # storage option would become available and this module's design note
    # would be wrong.
    from src.tavs_v2.algo2_esp_projection import EphemeralStructuredProjection
    esp = EphemeralStructuredProjection(
        target_k=32, model_blocks={"full_model": 64},
        master_key=b"kets_design_note_check")
    g = {"full_model": torch.arange(64, dtype=torch.float32)}
    p1 = esp.project_client_update(g, 1)["full_model"]
    p2 = esp.project_client_update(g, 2)["full_model"]
    assert not torch.allclose(p1, p2), (
        "ESP no longer reseeds per round -- revisit this module's design note")


def test_memory_report_matches_what_is_actually_held():
    k = KeTSTemporalSignal(enabled=True)
    for i in range(10):
        k.observe(f"c{i}", {"full_model": torch.zeros(1000)}, 1)
    rep = k.memory_report()
    assert rep["tracked_clients"] == 10
    assert rep["vector_dim"] == 1000
    assert rep["bytes_float32"] == 10 * 1000 * 4


def test_cost_is_linear_in_clients_not_quadratic():
    # Stress direction: doubling the cohort must double the memory, not
    # square it. A quadratic instrument would be unusable at scale.
    sizes = {}
    for n in (25, 50, 100):
        k = KeTSTemporalSignal(enabled=True)
        for i in range(n):
            k.observe(f"c{i}", {"full_model": torch.zeros(256)}, 1)
        sizes[n] = k.memory_report()["bytes_float32"]
    assert sizes[50] == 2 * sizes[25]
    assert sizes[100] == 2 * sizes[50]
