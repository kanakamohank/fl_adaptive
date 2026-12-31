"""Aggregation must consume client results in a run-invariant order.

MEASURED 2026-12-30/31. After the verification roll was keyed on the
partition-id, two runs of identical code (results/det_probe_e_run1 vs
results/det_probe_e, `git diff 0f9d762 389a8a4 -- ':!results'` empty)
agreed on the verified set in 479 of 500 rounds and on the scored-row set
with Jaccard 0.9647 -- up from 71/500 and 0.1478. What remained was NOT a
random draw:

  * round 1 per-client detector values: IDENTICAL
  * server_losses[1]: 2.304313577664126 vs 2.304313565515409 (1.2e-08)
  * detector values first differ at round 2
  * the first VERIFIED-set difference is round 12

i.e. a last-bit difference in round 1's aggregation feeds a slightly
different global model into round 2, drift accumulates, and at round 12 it
crosses a decision threshold.

CAUSE: `aggregate_fit` iterated `results` in whatever order Ray delivered
them, at nine sites. Floating-point addition is not associative, so the
sum moves in the last bits when the order changes.

These tests pin the order. They do NOT claim the fix makes a run
bit-identical -- torch kernel non-determinism is not ruled out. That is
what a probe pair measures, not what a unit test can assert.
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

pytest.importorskip("torch")
pytest.importorskip("flwr")

from src.tavs_v2.tavs_esp_strategy import TavsEspStrategy  # noqa: E402


class _Proxy:
    def __init__(self, cid):
        self.cid = cid


def _strategy(partitions):
    s = TavsEspStrategy.__new__(TavsEspStrategy)
    s._cid_to_partition = dict(partitions)
    s._partition_map_status = "ready"
    s._warned_stable_id_fallback = True
    return s


# ------------------------------------------------------------------
# The ordering helper itself.
# ------------------------------------------------------------------

def test_results_are_ordered_by_stable_identity_not_arrival():
    pmap = {"zzz": 0, "aaa": 1, "mmm": 2}
    s = _strategy(pmap)
    # Two arrival orders of the same three clients.
    a = [(_Proxy("mmm"), "r1"), (_Proxy("zzz"), "r2"), (_Proxy("aaa"), "r3")]
    b = [(_Proxy("aaa"), "r3"), (_Proxy("mmm"), "r1"), (_Proxy("zzz"), "r2")]
    oa = [p.cid for p, _ in s._order_results(a)]
    ob = [p.cid for p, _ in s._order_results(b)]
    assert oa == ob, (oa, ob)
    # And it is the PARTITION order, not the cid order. cid-sorted would
    # be aaa,mmm,zzz; partition order is zzz(0),aaa(1),mmm(2).
    assert oa == ["zzz", "aaa", "mmm"], oa


def test_cid_sorting_would_not_have_been_enough():
    """Guards against "just sort by cid", which is what RandomSkipStrategy
    did and which is run-random, since Flower regenerates the cid."""
    run1 = {"c_alpha": 0, "c_beta": 1}
    run2 = {"q_zulu": 0, "a_yank": 1}          # same partitions, new cids
    o1 = [_strategy(run1)._cid_to_partition[p.cid]
          for p, _ in _strategy(run1)._order_results(
              [(_Proxy("c_beta"), 1), (_Proxy("c_alpha"), 0)])]
    o2 = [_strategy(run2)._cid_to_partition[p.cid]
          for p, _ in _strategy(run2)._order_results(
              [(_Proxy("a_yank"), 1), (_Proxy("q_zulu"), 0)])]
    assert o1 == o2 == [0, 1], (o1, o2)


def test_the_payload_travels_with_its_proxy():
    # A sort that reordered proxies independently of their FitRes would
    # attribute every client's update to the wrong client -- far worse
    # than the bug being fixed.
    s = _strategy({"x": 1, "y": 0})
    out = s._order_results([(_Proxy("x"), "X-PAYLOAD"),
                            (_Proxy("y"), "Y-PAYLOAD")])
    assert [(p.cid, r) for p, r in out] == [("y", "Y-PAYLOAD"),
                                            ("x", "X-PAYLOAD")]


def test_nothing_is_added_or_dropped():
    s = _strategy({f"c{i}": i for i in range(10)})
    rows = [(_Proxy(f"c{i}"), i) for i in (7, 2, 9, 0, 4, 1, 8, 3, 6, 5)]
    out = s._order_results(rows)
    assert len(out) == len(rows)
    assert {p.cid for p, _ in out} == {p.cid for p, _ in rows}


def test_an_unmapped_cid_is_kept_and_ordered_deterministically():
    # FAILURE PATH. A proxy with no partition (late join, mock manager)
    # must not be dropped -- dropping a client silently changes the
    # experiment. It sorts last, by cid, which is stable within a run.
    s = _strategy({"known": 0})
    out = s._order_results([(_Proxy("zz_unknown"), 1), (_Proxy("known"), 0),
                            (_Proxy("aa_unknown"), 2)])
    cids = [p.cid for p, _ in out]
    assert cids[0] == "known", cids
    assert set(cids[1:]) == {"aa_unknown", "zz_unknown"}
    assert cids[1:] == sorted(cids[1:]), "unmapped clients must be ordered"
    assert len(out) == 3, "an unmapped client was dropped"


def test_an_empty_list_is_fine():
    assert _strategy({})._order_results([]) == []


def test_no_partition_map_at_all_still_returns_every_client():
    s = _strategy({})
    out = s._order_results([(_Proxy("b"), 1), (_Proxy("a"), 0)])
    assert [p.cid for p, _ in out] == ["a", "b"], "fall back to cid order"


# ------------------------------------------------------------------
# It must actually be WIRED IN, not merely defined.
# ------------------------------------------------------------------

def test_aggregate_fit_orders_before_it_parses_anything():
    src = (_REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    body = src[src.index("def aggregate_fit("):]
    body = body[:body.index("\n    def ", 10)]
    assert "_order_results(results)" in body, (
        "aggregate_fit does not order its results; Ray's arrival order "
        "then decides the floating-point summation order")
    # Before the first consumer, or the ordering achieves nothing.
    assert body.index("_order_results(results)") < \
        body.index("_parse_client_updates(results)"), (
        "results are parsed before being ordered")


def test_the_ordering_survives_the_failed_client_filter():
    # `results` is rebound by _drop_failed_clients. If that reordered,
    # the sort above would be undone for everything after line 1230.
    src = (_REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    body = src[src.index("def _drop_failed_clients"):]
    body = body[:body.index("\n    def ", 10)]
    assert "sorted(" not in body and ".sort(" not in body, (
        "_drop_failed_clients reorders results, undoing the sort")


# ------------------------------------------------------------------
# THE BEHAVIOURAL TEST. The nine above are greps and unit checks; a
# reviewer showed that removing the fix turned only ONE of them red, and
# that one was a source-grep. This asserts the thing that matters: the
# aggregate itself does not depend on the cid namespace.
#
# MEASURED, which is why this test exists: two cid namespaces with
# identical partition-ids and identical payloads produced aggregates
# differing by up to 2.98e-08 across 107,359 of 150,000 coordinates --
# and the FIRST version of the fix (ordering aggregate_fit's `results`
# list) left that byte-identical, because the summation order is decided
# downstream, by a set of cids at tavs_esp_strategy.py ~1757.
# ------------------------------------------------------------------

def test_stable_order_is_invariant_across_cid_namespaces():
    """The property, at the level the summation actually consumes."""
    # Same partitions, totally different cid strings -- what two runs of
    # the same config really look like.
    run1 = {"8660483061828380121": 0, "1265717977944468380": 1,
            "14879937733188608246": 2, "15705656554099931412": 3}
    run2 = {"2533571690564884288": 0, "11699696234029405729": 1,
            "576206363078146253": 2, "12074007568618302500": 3}

    def order(pmap):
        s = _strategy(pmap)
        # Feed a SET, as the production call site does: the set's own
        # iteration order is what used to leak into the aggregate.
        return [pmap[c] for c in s._stable_order(set(pmap))]

    assert order(run1) == order(run2) == [0, 1, 2, 3], (
        order(run1), order(run2))


def test_a_set_input_does_not_leak_its_iteration_order():
    # Non-vacuous guard: prove the raw set order differs from the stable
    # order for at least one of these namespaces, so the assertion above
    # is testing something.
    pmap = {"8660483061828380121": 0, "1265717977944468380": 1,
            "14879937733188608246": 2, "15705656554099931412": 3}
    raw = [pmap[c] for c in set(pmap)]
    stable = [pmap[c] for c in _strategy(pmap)._stable_order(set(pmap))]
    assert stable == [0, 1, 2, 3]
    if raw == stable:
        pytest.skip("this interpreter happened to hash these cids in "
                    "partition order; the invariance test above still holds")


def test_the_aggregation_dicts_are_built_in_stable_order():
    """Wiring check at the site that decides the summation.

    `results` ordering alone was measured NOT to change the aggregate.
    """
    src = (_REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    for name in ("verified_updates", "promoted_updates"):
        i = src.index(f"{name} = {{cid: all_updates[cid]")
        seg = src[i:i + 200]
        assert "_stable_order(" in seg, (
            f"{name} is built by iterating a set of cids, so the fold in "
            f"algo3_bvd_aggregation.py:689 still sums in cid-hash order")


def test_there_is_one_resolution_point():
    """Only _partition_of may look the map up.

    AST, not a line grep: the first version of this test matched its own
    explanatory DOCSTRING, which mentions the attribute in prose. An
    assertion that a comment can fail is not an assertion about the code.
    """
    import ast
    src = (_REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    tree = ast.parse(src)
    assert sum(1 for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef)
               and n.name == "_partition_of") == 1

    # Every real attribute access, docstrings and comments excluded.
    readers = set()
    fn_of_line = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            for ln in range(n.lineno, (n.end_lineno or n.lineno) + 1):
                fn_of_line.setdefault(ln, n.name)
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "_cid_to_partition":
            readers.add((fn_of_line.get(n.lineno, "<module>"), n.lineno))
    allowed = {"_partition_of", "__init__", "_ensure_partition_map"}
    stray = sorted(r for r in readers if r[0] not in allowed)
    assert not stray, (
        "these read _cid_to_partition outside the one resolution point "
        f"(_partition_of) and will drift apart from it: {stray}")


def test_unmapped_clients_are_warned_about_not_silently_cid_ordered():
    import logging
    from src.tavs_v2 import tavs_esp_strategy as mod
    s = _strategy({})
    h = logging.handlers.MemoryHandler(100)
    lg = logging.getLogger(mod.__name__)
    lg.addHandler(h)
    try:
        s._stable_order({"b", "a"})
    finally:
        lg.removeHandler(h)
    assert any("NOT run-invariant" in r.getMessage() for r in h.buffer), (
        [r.getMessage() for r in h.buffer])
