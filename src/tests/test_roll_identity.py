"""The verification roll must be keyed on a STABLE client identity.

MEASURED DEFECT (2026-12-30). `_csprng_roll` hashed
`master_key + client_id + round`, and `client_id` is the Flower cid, which
Flower draws from os.urandom for every simulation call. Two runs of the
same seed, same commit, same PYTHONHASHSEED therefore gave every client a
different verification roll: 25,000 of 25,000 client-rounds differed
between results/det_probe_c and results/det_probe_d, the verified set
agreed on only 71 of 500 rounds, and the scored-row populations were ~85%
disjoint (Jaccard 0.1478).

The cohort SAMPLER was already immune, because it draws partition-ids
(tavs_esp_strategy.py:928). The scheduler was not. These tests pin the
asymmetry closed.

NOTE for anyone comparing old and new results: this CHANGES the
verification schedule. A re-run of an existing arm will not reproduce its
old per-round numbers -- it will produce a schedule that is reproducible,
which the old one was not.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402


def _sched(**kw):
    s = TavsScheduler.__new__(TavsScheduler)
    s.master_key = b'default_paper_key'
    s.identity_resolver = kw.get("identity_resolver")
    s.require_stable_identity = kw.get("require_stable_identity", False)
    s._warned_unstable_identity = False
    return s


# ------------------------------------------------------------------
# The defect itself.
# ------------------------------------------------------------------

def test_two_runs_with_different_cids_give_the_SAME_roll():
    # THE REGRESSION. Same partition, different cid (what Flower does on
    # every run) must give the same roll.
    run_a = {"8660483061828380121": 3}      # real cids from det_probe_c/d
    run_b = {"2533571690564884288": 3}
    a = _sched(identity_resolver=run_a.get)
    b = _sched(identity_resolver=run_b.get)
    for rnd in (1, 2, 7, 250, 500):
        assert a._csprng_roll("8660483061828380121", rnd) == \
            b._csprng_roll("2533571690564884288", rnd), f"round {rnd}"


def test_without_the_fix_those_two_cids_would_have_disagreed():
    # Guards against a vacuous test above: if the roll ignored its input
    # entirely, the test would pass for the wrong reason.
    n = _sched()
    assert n._csprng_roll("8660483061828380121", 2) != \
        n._csprng_roll("2533571690564884288", 2)


def test_different_partitions_still_get_different_rolls():
    # Keying on a stable id must not collapse clients onto one roll;
    # that would verify all-or-none every round.
    m = {f"cid{i}": i for i in range(50)}
    s = _sched(identity_resolver=m.get)
    rolls = {s._csprng_roll(f"cid{i}", 5) for i in range(50)}
    assert len(rolls) == 50, f"only {len(rolls)} distinct rolls for 50 clients"


def test_different_rounds_still_get_different_rolls():
    s = _sched(identity_resolver={"cid0": 0}.get)
    rolls = {s._csprng_roll("cid0", r) for r in range(1, 51)}
    assert len(rolls) == 50


def test_the_roll_stays_in_the_unit_interval():
    m = {f"cid{i}": i for i in range(20)}
    s = _sched(identity_resolver=m.get)
    vals = [s._csprng_roll(f"cid{i}", r) for i in range(20)
            for r in range(1, 26)]
    assert min(vals) >= 0.0 and max(vals) <= 1.0, (min(vals), max(vals))


# ------------------------------------------------------------------
# Failure paths. These are the ones that keep the fix honest.
# ------------------------------------------------------------------

def test_a_missing_resolver_is_refused_under_strict_identity():
    # Mirrors _sample_cohort's "failed" latch: a silent fallback to cid is
    # exactly what would reintroduce the defect invisibly.
    s = _sched(require_stable_identity=True)
    with pytest.raises(RuntimeError, match="stable identity"):
        s._csprng_roll("somecid", 1)


def test_an_unresolvable_cid_is_refused_under_strict_identity():
    # The resolver exists but does not know this cid -- a late-joining
    # proxy. Falling back to the cid for that ONE client would make that
    # client alone non-reproducible, which is harder to spot than all of
    # them being broken.
    s = _sched(identity_resolver={"known": 1}.get,
               require_stable_identity=True)
    with pytest.raises(RuntimeError, match="stable identity"):
        s._csprng_roll("unknown", 1)


def test_without_strict_identity_it_falls_back_to_the_cid_and_warns():
    # Unit tests and mock client managers have no partition map. They must
    # keep working, but not silently.
    s = _sched()
    with pytest.warns(RuntimeWarning, match="not reproducible"):
        v = s._csprng_roll("somecid", 1)
    assert 0.0 <= v <= 1.0


def test_the_fallback_warns_once_not_every_round():
    # 500 rounds x 10 clients would be 5,000 identical warnings, which is
    # how a real warning gets filtered out of a log.
    s = _sched()
    with pytest.warns(RuntimeWarning):
        s._csprng_roll("c", 1)
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for r in range(2, 20):
            s._csprng_roll("c", r)
    assert not [x for x in w if issubclass(x.category, RuntimeWarning)], (
        "warned more than once")


def test_partition_zero_is_not_treated_as_missing():
    # `or` instead of `is None` on a resolver returning 0 would send
    # partition 0 down the fallback path. Partition 0 exists.
    s = _sched(identity_resolver={"c0": 0}.get, require_stable_identity=True)
    v = s._csprng_roll("c0", 1)        # must not raise
    assert 0.0 <= v <= 1.0


# ------------------------------------------------------------------
# End to end: the decision, not just the roll.
# ------------------------------------------------------------------

def test_the_verified_set_is_identical_across_two_cid_namespaces():
    """The property that actually matters: same schedule, different cids."""
    from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler as S

    def build(cids):
        # Campaign settings: backoff s=1.0, p_min=0.05, theta_low=0.0
        # (experiments/pilot_skip_comparison.py's z=1 repair arm).
        s = S(gamma_budget=0.35, theta_low=0.0, theta_high=0.8,
              alpha_trust=0.7, tau_ramp=30.0, k_trust=10,
              verification_policy="backoff",
              backoff_s=1.0, backoff_p_min=0.05,
              master_key=b'default_paper_key')
        s.identity_resolver = {c: i for i, c in enumerate(cids)}.get
        s.require_stable_identity = True
        # Give every client a clean history so the bootstrap gate does NOT
        # fire and the roll is what decides. Without this the test passes
        # trivially -- round 1 force-verifies everyone.
        for c in cids:
            s.last_verified_round[c] = 1
            s.clean_streaks[c] = 3
            s.trust_scores[c] = 0.9
        return s

    run_a = [f"a{i}" for i in range(10)]
    run_b = [f"zzz{i}" for i in range(10)]
    Va, Pa, Da = build(run_a).schedule_verifications(run_a, 5)
    Vb, Pb, Db = build(run_b).schedule_verifications(run_b, 5)
    # Compare by partition index, not by cid.
    assert sorted(run_a.index(c) for c in Va) == \
        sorted(run_b.index(c) for c in Vb)
    assert sorted(run_a.index(c) for c in Pa) == \
        sorted(run_b.index(c) for c in Pb)
    # Non-vacuous: the roll must actually have split the cohort.
    assert Va and Pa, (
        f"all-or-nothing split (V={len(Va)}, P={len(Pa)}); this test would "
        f"pass even if the roll were constant")


# ------------------------------------------------------------------
# Sites 4 and 5, found by sweeping the class after site 2 was fixed.
# ------------------------------------------------------------------

def test_the_phase2_tiebreak_is_keyed_on_the_stable_identity():
    """Site 5. Reachable only under verification_policy='tiered'.

    `sorted(P, key=(trust, str(cid)))` broke ties on a per-run-random
    string, so a different client was demoted on each re-run.
    """
    src = (_REPO / "src" / "tavs_v2" / "algo1_tavs_scheduler.py").read_text()
    line = [ln for ln in src.splitlines() if "sorted_promoted = sorted" in ln]
    assert line, "the Phase-2 tie-break is gone; update this test"
    body = src[src.index("sorted_promoted = sorted"):]
    body = body[:body.index("\n\n")]
    assert "_stable" in body, (
        "the tie-break still sorts on the raw cid, which Flower "
        "regenerates every run")


def test_the_random_skip_baseline_orders_by_the_stable_identity():
    """Site 4. This is the arm the thesis compares TAVS against.

    The draws come from a seeded sequence, but WHICH client gets the k-th
    draw was decided by lexicographic cid order.
    """
    src = (_REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    body = src[src.index("class RandomSkipStrategy"):]
    assert "client_ids = sorted(" in body
    call = body[body.index("client_ids = sorted("):]
    call = call[:call.index("\n        if not client_ids")]
    assert "_stable_id" in call, (
        "RandomSkipStrategy still orders its Bernoulli draws by cid, so "
        "the baseline skips a different set of clients on each re-run")


def test_one_resolution_point_not_two():
    """Rule 4, as a test.

    The roll was fixed and the tie-break was missed because each resolved
    the identity separately. Both now go through `_stable`.
    """
    src = (_REPO / "src" / "tavs_v2" / "algo1_tavs_scheduler.py").read_text()
    assert src.count("def _stable(") == 1
    assert "resolver(client_id)" in src, (
        "the resolver should be called in exactly one place, _stable")
    assert src.count("identity_resolver\", None)") <= 1, (
        "more than one site resolves the identity itself; that is how site "
        "5 was missed")
