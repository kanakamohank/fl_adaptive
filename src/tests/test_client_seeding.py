"""Local client training must be reproducible.

MEASURED CAUSE (2026-12-30). torch.manual_seed is called once, in the
DRIVER. Under the Ray simulation backend clients run in separate worker
processes that never inherit it, and CIFARCNN applies nn.Dropout(0.25) in
train mode. Two runs of the same seed, same config, same commit, same
PYTHONHASHSEED gave detector AUC 0.6051 and 0.6590 -- a gap of 0.0539,
3.8x the effect the campaign was measuring and as large as the spread
across ten different seeds.

The fix keys each client's RNG on (run seed, partition, round). These
tests pin the three properties that matter: same inputs give the same
stream, DIFFERENT clients and DIFFERENT rounds give different streams,
and the keying cannot collide.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

torch = pytest.importorskip("torch")

from src.clients.tavs_flower_client import TAVSFlowerClient  # noqa: E402


class _Stub(TAVSFlowerClient):
    """Only the seeding path; no Flower, no data."""

    def __init__(self, run_seed, partition_id):
        self.run_seed = run_seed
        self.partition_id = partition_id


def _draw(run_seed, pid, rnd, n=6):
    c = _Stub(run_seed, pid)
    c._seed_local_training(rnd)
    return torch.randn(n).tolist()


def test_the_same_run_client_and_round_give_the_same_stream():
    assert _draw(1, 0, 5) == _draw(1, 0, 5), (
        "the whole point: identical inputs must give an identical stream")


def test_different_clients_get_different_streams():
    # Seeding every client identically would make their dropout masks the
    # same, which is a DIFFERENT experiment, not a reproducible one.
    assert _draw(1, 0, 5) != _draw(1, 1, 5)


def test_different_rounds_get_different_streams():
    # Otherwise every round reuses one dropout mask, which would quietly
    # change what the model learns.
    assert _draw(1, 0, 5) != _draw(1, 0, 6)


def test_different_run_seeds_get_different_streams():
    assert _draw(1, 0, 5) != _draw(2, 0, 5)


def test_the_keying_does_not_collide():
    # (seed, partition, round) must map injectively over the ranges this
    # project uses, or two different situations share a stream.
    #
    # This test used to RECOMPUTE the formula inline. It therefore stayed
    # green whatever the real method did, and it swept only pid < 50,
    # which is exactly the region where the old prime-mixing formula
    # happened not to collide -- it DOES collide at 100 partitions
    # ((2, 0, 697) and (1, 100, 0) both give 2000703). The sweep now
    # calls the real method and covers the full declared range.
    seen = {}
    for seed in (1, 2, 3, 10, 2047):
        for pid in (0, 1, 49, 50, 99, 100, 1023):
            for rnd in (0, 1, 500, 697, 1023):
                c = _Stub(seed, pid)
                c._seed_local_training(rnd)
                s = torch.initial_seed()
                key = (seed, pid, rnd)
                assert s not in seen, f"collision: {key} and {seen[s]}"
                seen[s] = key
    assert len(seen) == 5 * 7 * 5


def test_the_old_prime_formula_is_gone():
    # Pins the FIX, not the symptom: the stream for (1, 100, 0) must not
    # be the one the superseded formula produced.
    c = _Stub(1, 100)
    c._seed_local_training(0)
    assert torch.initial_seed() != (1 * 1000003 + 100 * 10007 + 0)


def test_a_key_outside_the_injective_range_is_refused_not_wrapped():
    # Failure path. Silently wrapping would reintroduce collisions.
    import pytest
    for seed, pid, rnd in ((2048, 0, 0), (1, 1024, 0), (1, 0, 1024)):
        c = _Stub(seed, pid)
        with pytest.raises(ValueError, match="injective range"):
            c._seed_local_training(rnd)


def test_a_missing_run_seed_is_a_no_op_not_a_crash():
    # Older call sites construct the client without run_seed. They must
    # keep working -- unreproducible, as before, but not broken.
    c = _Stub(None, 0)
    before = torch.randn(3).tolist()
    c._seed_local_training(1)
    after = torch.randn(3).tolist()
    assert before != after, "a None run_seed must not pin the stream"


def test_a_missing_run_seed_warns_rather_than_failing_silently():
    # The defect this whole change fixes was invisible for weeks because
    # nothing said the client was unseeded. The driver already logs
    # loudly when PYTHONHASHSEED is unset; this deserves the same.
    import logging
    c = _Stub(None, 0)
    with _caplog_ctx() as rec:
        c._seed_local_training(1)
    assert any("NOT reproducible" in r.getMessage() for r in rec.records), (
        [r.getMessage() for r in rec.records])
    assert any(r.levelno >= logging.WARNING for r in rec.records)


class _caplog_ctx:
    """Capture records from the client module's logger."""

    def __enter__(self):
        import logging
        self._h = logging.handlers.MemoryHandler(1000)
        self.records = self._h.buffer
        self._lg = logging.getLogger("src.clients.tavs_flower_client")
        self._lg.addHandler(self._h)
        self._old = self._lg.level
        self._lg.setLevel(logging.WARNING)
        return self

    def __exit__(self, *a):
        self._lg.removeHandler(self._h)
        self._lg.setLevel(self._old)
        return False


def test_a_missing_partition_id_still_seeds():
    c = _Stub(7, None)
    c._seed_local_training(3)
    a = torch.randn(3).tolist()
    c._seed_local_training(3)
    assert torch.randn(3).tolist() == a


def test_dropout_is_actually_what_this_protects():
    # If dropout were inactive the whole bug would not exist; pin that it
    # is live, so a future model change that removes it does not silently
    # make these tests vacuous.
    from src.core.models import CIFARCNN
    m = CIFARCNN()
    assert any(isinstance(mod, torch.nn.Dropout) and mod.p > 0
               for mod in m.modules()), "no active dropout in CIFARCNN"


def test_seeding_makes_a_real_forward_pass_reproducible():
    # End to end on the real model: same seed -> identical dropout mask.
    from src.core.models import CIFARCNN
    x = torch.randn(4, 3, 32, 32)
    outs = []
    for _ in range(2):
        c = _Stub(11, 2)
        c._seed_local_training(9)
        m = CIFARCNN()
        m.train()
        outs.append(m(x).detach().clone())
    assert torch.equal(outs[0], outs[1]), (
        "same (seed, client, round) still gave different activations")

    c = _Stub(11, 3)          # different client
    c._seed_local_training(9)
    m = CIFARCNN()
    m.train()
    assert not torch.equal(m(x), outs[0])


def test_the_pipeline_passes_the_run_seed_to_the_client():
    src = (_REPO / "src" / "tavs_v2" / "end_to_end_pipeline.py").read_text()
    assert "run_seed=self.config.seed" in src, (
        "the client seeds itself only if the pipeline tells it the run seed")
    fac = (_REPO / "src" / "clients" / "tavs_flower_client.py").read_text()
    assert "run_seed=run_seed," in fac, "the factory drops run_seed"


def test_fit_seeds_before_training():
    # Match on the CODE, not the docstring: fit's docstring says
    # "delegates training to the underlying client", and a naive search
    # for "train" lands there, ahead of the seeding call, failing on
    # correct code.
    import ast
    src = (_REPO / "src" / "clients" / "tavs_flower_client.py").read_text()
    tree = ast.parse(src)
    fit = next(n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "fit")
    calls = [(n.lineno, getattr(n.func, "attr", getattr(n.func, "id", "")))
             for n in ast.walk(fit) if isinstance(n, ast.Call)]
    seed_lines = [ln for ln, name in calls if name == "_seed_local_training"]
    assert seed_lines, "fit() never seeds"
    train_lines = [ln for ln, name in calls
                   if name in ("fit", "train", "train_local", "_train")]
    assert all(min(seed_lines) < ln for ln in train_lines), (
        f"seeding at line {min(seed_lines)} must precede every training "
        f"call {train_lines}")
