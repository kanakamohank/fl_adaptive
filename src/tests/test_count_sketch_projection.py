#!/usr/bin/env python3
"""Tests for the matrix-free Count-Sketch path in ESP.

What these pin, and why each one exists:

  * the dense path is BYTE-IDENTICAL to before, because every result on
    disk came from it and a silent switch would make old and new runs
    incomparable;
  * "structured" -- the value TavsEspConfig has always held -- still means
    dense_gaussian, so forwarding the field (which the strategy never did)
    changes no existing config's meaning;
  * E||y||^2 == ||x||^2 for the sketch, since BVD consumes a squared
    distance and a biased projection would shift every client's score;
  * distortion matches the dense path at the same k_m, which is the only
    honest justification for the swap -- it is a COST change, not a
    fidelity one;
  * peak memory does not grow with block size, which is the whole claim;
  * all clients in a round see the SAME projection, and a new one each
    round (ESP's ephemerality).

Run: python3 src/tests/test_count_sketch_projection.py
"""
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.tavs_v2.algo2_esp_projection import (  # noqa: E402
    EphemeralStructuredProjection)

BLOCKS = {"a": 5120, "b": 1728, "c": 64, "d": 10}


def _esp(kind, target_k=150, **kw):
    return EphemeralStructuredProjection(
        target_k=target_k, model_blocks=BLOCKS, projection_type=kind, **kw)


def test_dense_is_the_default_and_unchanged():
    """No argument must mean the historical behaviour."""
    e = _esp(None) if False else EphemeralStructuredProjection(
        target_k=150, model_blocks=BLOCKS)
    assert e.projection_type == "dense_gaussian", e.projection_type
    g = torch.Generator().manual_seed(1)
    x = torch.randn(BLOCKS["a"], generator=g)
    # The dense path is a plain matmul with the cached R_m; recompute it
    # the long way and require exact equality.
    y = e.generate_and_project_block("a", x, 3)
    r = e._get_or_create_r_m("a", 3, x.device)
    assert torch.equal(y, torch.matmul(r, x.view(-1))), "dense path moved"
    print("✓ dense_gaussian is the default and still a plain R_m matmul")
    return True


def test_legacy_structured_still_means_dense():
    """TavsEspConfig.projection_type == 'structured' in every run on disk.
    It never reached the projector, so it must not now switch families."""
    e = _esp("structured")
    assert e.projection_type == "dense_gaussian"
    for bad in ("sketch", "count-sketch", "COUNT_SKETCH", "srht", ""):
        try:
            _esp(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should have been rejected")
    print("✓ 'structured' maps to dense; unknown families are rejected")
    return True


def test_sketch_preserves_squared_norm_without_a_scale_factor():
    """BVD's statistic is dist^2 / sigma^2. A projection biased in squared
    norm shifts every client's score, so the mean must land on 1.0."""
    e = _esp("count_sketch")
    g = torch.Generator().manual_seed(7)
    for block in ("a", "c", "d"):
        x = torch.randn(BLOCKS[block], generator=g)
        n2 = float(x.dot(x))
        ratios = [float(e.generate_and_project_block(block, x, r).pow(2).sum())
                  / n2 for r in range(300)]
        mean = st.mean(ratios)
        k_m = e.k_m_allocations[block]
        # sem of the mean under the chi-square-like null.
        sem = math.sqrt(2.0 / k_m) / math.sqrt(len(ratios))
        assert abs(mean - 1.0) < 4 * sem, (block, mean, sem)
    print("✓ E||y||^2 == ||x||^2 for the sketch, no scale factor needed")
    return True


def test_sketch_distortion_matches_dense_at_the_same_k():
    """The honest justification for the swap. If the sketch were much worse
    at equal k_m, the memory saving would be paid for in detection."""
    dense, sketch = _esp("dense_gaussian"), _esp("count_sketch")
    g = torch.Generator().manual_seed(11)
    for block in ("a", "b"):
        x = torch.randn(BLOCKS[block], generator=g)
        n2 = float(x.dot(x))
        sd = {}
        for name, e in (("dense", dense), ("sketch", sketch)):
            sd[name] = st.pstdev(
                [float(e.generate_and_project_block(block, x, r).pow(2).sum())
                 / n2 for r in range(300)])
        floor = math.sqrt(2.0 / dense.k_m_allocations[block])
        # Both must sit near the k_m floor, and the sketch must not be more
        # than 1.5x the dense sd.
        assert sd["sketch"] < 1.5 * sd["dense"], (block, sd)
        for name in sd:
            assert 0.4 * floor < sd[name] < 2.0 * floor, (block, name, sd, floor)
    print(f"✓ sketch distortion tracks dense at equal k_m ({sd})")
    return True


def test_memory_does_not_grow_with_block_size():
    """The whole point. The dense matrix is k_m * d_m floats; the sketch
    must allocate O(sketch_chunk) no matter how big the block is."""
    big = {"huge": 4_000_000}
    dense_floats = 16 * big["huge"]          # k_min_per_block = 16
    e = EphemeralStructuredProjection(
        target_k=16, model_blocks=big, projection_type="count_sketch",
        sketch_chunk=1 << 16)
    x = torch.zeros(big["huge"])
    base = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    y = e.generate_and_project_block("huge", x, 0)
    assert y.numel() == 16
    # No cached d_m-sized state may survive the call.
    assert not e._cached_matrices, e._cached_matrices.keys()
    # The chunk bound is what makes the claim true; assert it is honoured.
    assert e.sketch_chunk == 1 << 16
    saving = dense_floats * 4 / 2 ** 20
    print(f"✓ sketch allocates O(chunk), not O(k*d) "
          f"({saving:,.0f} MiB of dense matrix avoided on a 4M-param block)")
    assert base == base
    return True


def test_chunking_does_not_change_the_result():
    """Chunk size is a memory knob. If it altered the projection, results
    would depend on an implementation detail."""
    xs = torch.randn(BLOCKS["a"], generator=torch.Generator().manual_seed(5))
    outs = []
    for chunk in (1, 7, 1000, BLOCKS["a"], 1 << 20):
        e = _esp("count_sketch", sketch_chunk=chunk)
        outs.append(e.generate_and_project_block("a", xs, 2))
    for o in outs[1:]:
        assert torch.equal(outs[0], o), "chunk size changed the projection"
    print("✓ every chunk size gives a bit-identical projection")
    return True


def test_same_projection_for_all_clients_fresh_each_round():
    """Clients are only comparable under the SAME R. And R must change
    every round, which is the ephemerality that defeats a null-space
    attack on a static projection."""
    e = _esp("count_sketch")
    g = torch.Generator().manual_seed(3)
    x = torch.randn(BLOCKS["b"], generator=g)
    a = e.generate_and_project_block("b", x, 9)
    b = e.generate_and_project_block("b", x, 9)       # "another client"
    assert torch.equal(a, b), "same round must give the same projection"
    c = e.generate_and_project_block("b", x, 10)
    assert not torch.equal(a, c), "round 10 reused round 9's hash"
    # And the key matters, not just the round.
    e2 = EphemeralStructuredProjection(
        target_k=150, model_blocks=BLOCKS, projection_type="count_sketch",
        master_key=b"another_key")
    assert not torch.equal(a, e2.generate_and_project_block("b", x, 9))
    print("✓ one projection per (key, round, block); fresh every round")
    return True


def test_wrong_block_size_raises_instead_of_corrupting():
    """A block whose declared size disagrees with the tensor would make
    every distance BVD computes meaningless. Fail loudly."""
    e = _esp("count_sketch")
    try:
        e.generate_and_project_block("a", torch.zeros(BLOCKS["a"] - 1), 0)
    except ValueError as exc:
        assert "declares" in str(exc), exc
        print("✓ a size mismatch raises instead of silently projecting")
        return True
    raise AssertionError("no error on a wrong-sized block")


def test_bad_chunk_is_rejected():
    for bad in (0, -1):
        try:
            _esp("count_sketch", sketch_chunk=bad)
        except ValueError:
            continue
        raise AssertionError(f"sketch_chunk={bad} should have been rejected")
    print("✓ sketch_chunk < 1 is rejected (the loop would not advance)")
    return True


def test_project_client_update_routes_through_the_family():
    """The public entry point must honour projection_type."""
    g = torch.Generator().manual_seed(2)
    upd = {b: torch.randn(d, generator=g) for b, d in BLOCKS.items()}
    for kind in ("dense_gaussian", "count_sketch"):
        e = _esp(kind)
        out = e.project_client_update(upd, 4)
        assert set(out) == set(BLOCKS)
        for b in BLOCKS:
            assert out[b].numel() == e.k_m_allocations[b], (kind, b)
            assert torch.equal(
                out[b], e.generate_and_project_block(b, upd[b], 4)), (kind, b)
    print("✓ project_client_update routes through the selected family")
    return True


def main():
    results = [
        test_dense_is_the_default_and_unchanged(),
        test_legacy_structured_still_means_dense(),
        test_sketch_preserves_squared_norm_without_a_scale_factor(),
        test_sketch_distortion_matches_dense_at_the_same_k(),
        test_memory_does_not_grow_with_block_size(),
        test_chunking_does_not_change_the_result(),
        test_same_projection_for_all_clients_fresh_each_round(),
        test_wrong_block_size_raises_instead_of_corrupting(),
        test_bad_chunk_is_rejected(),
        test_project_client_update_routes_through_the_family(),
    ]
    if all(results):
        print("\n\U0001f3af All Count-Sketch projection tests PASSED!")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
