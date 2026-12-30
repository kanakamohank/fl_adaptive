"""The cohort scorer's AUC path must be ONE implementation.

On 2026-12-30 the determinism probes (results/det_probe_{a,b,c,d}) needed
scoring. The AUC extraction lived inline inside
`verify_detector_cohort.main()`, so scoring a probe directory meant either
copying the loop or not scoring it. Copying a metric into a second place
is this repo's most-repeated bug shape, so the loop was lifted to
`zs_by_cohort()` / `pooled_auc()` and a `score_path()` entry point added.

These tests pin that the extraction is behaviour-preserving and that the
new entry point cannot silently score nothing.
"""

import json
import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_detector_cohort as VDC  # noqa: E402


def _doc(rows, nv_per_round, byz_cfg=("byz_0",)):
    """A minimal pipeline_results-shaped doc.

    `rows` is {round: {cid: max_z}}; `nv_per_round` is {round: cohort size}.
    Built to the SHAPE the real loader reads, so a field rename in the
    scorer breaks this test rather than passing on a convenient stub.
    """
    cids = sorted({c for r in rows.values() for c in r})
    return {
        "scheduling_history": [
            {"round": r, "num_verified": nv_per_round[r]}
            for r in sorted(nv_per_round)
        ],
        "byzantine_client_config_ids": list(byz_cfg),
        "cid_to_client_config_id": {
            c: (byz_cfg[0] if c.startswith("b") else "honest_0") for c in cids
        },
        "byzantine_detection_history": [],
        "final_trust_state": {
            "oracle_signal_history": {
                str(r): {c: {"bvd_max_z": z} for c, z in cl.items()}
                for r, cl in rows.items()
            }
        },
    }


def test_zs_by_cohort_splits_attackers_from_honest_by_cohort_size():
    d = _doc({1: {"b0": 9.0, "h0": 1.0}, 2: {"b0": 8.0, "h0": 2.0}},
             {1: 10, 2: 3})
    atk, hon = VDC.zs_by_cohort([d])
    assert dict(atk) == {10: [9.0], 3: [8.0]}
    assert dict(hon) == {10: [1.0], 3: [2.0]}


def test_rows_without_a_max_z_are_skipped_not_counted_as_zero():
    # A missing bvd_max_z means the row was never scored. Treating it as
    # 0.0 would invent an unflaggable row and drag AUC toward 0.5.
    d = _doc({1: {"b0": 9.0, "h0": 1.0, "h1": None}}, {1: 10})
    d["final_trust_state"]["oracle_signal_history"]["1"]["h1"] = {
        "bvd_max_z": None}
    atk, hon = VDC.zs_by_cohort([d])
    assert dict(hon) == {10: [1.0]}, "a None max_z must not become a row"


def test_pooled_auc_matches_the_shared_auc_on_the_same_pool():
    d = _doc({1: {"b0": 9.0, "h0": 1.0}, 2: {"b0": 8.0, "h0": 2.0}},
             {1: 10, 2: 3})
    atk, hon = VDC.zs_by_cohort([d])
    assert VDC.pooled_auc(atk, hon) == VDC.auc([9.0, 8.0], [1.0, 2.0])
    assert VDC.pooled_auc(atk, hon, lambda k: k == 10) == VDC.auc([9.0], [1.0])


def test_the_predicate_actually_filters():
    # A predicate that selected everything regardless would make every
    # stratified anchor in main() vacuous.
    d = _doc({1: {"b0": 9.0, "h0": 1.0}, 2: {"b0": 0.0, "h0": 5.0}},
             {1: 10, 2: 1})
    atk, hon = VDC.zs_by_cohort([d])
    assert VDC.pooled_auc(atk, hon, lambda k: k == 10) == 1.0
    assert VDC.pooled_auc(atk, hon, lambda k: k == 1) == 0.0
    assert VDC.pooled_auc(atk, hon) == 0.5


def test_score_path_refuses_an_empty_tree_rather_than_returning_a_number():
    # Failure path. Silently returning 0.5 (or nan) for a typo'd path is
    # how a determinism verdict gets reported for files nobody read.
    with pytest.raises(SystemExit, match="no pipeline_results.json"):
        VDC.score_path("results/no_such_probe_dir_xyz/**/pipeline_results.json")


def test_score_path_reads_a_real_probe_tree_if_present():
    # Not an anchor on the VALUE -- the probes are a moving experiment.
    # This pins only that the entry point reaches real files and returns a
    # well-formed triple, so a glob or loader change is caught.
    probe = _REPO / "results" / "det_probe_c"
    if not probe.exists():
        pytest.skip("det_probe_c not in this tree")
    n, rows, a = VDC.score_path(
        "results/det_probe_c/**/pipeline_results.json")
    assert n >= 1
    assert rows > 0
    assert 0.0 <= a <= 1.0


def test_the_inline_loop_is_gone_from_main():
    # The point of the extraction. If someone re-inlines it, the probe
    # scorer and the anchors drift apart again.
    src = (_REPO / "experiments" / "verify_detector_cohort.py").read_text()
    body = src[src.index("def main("):]
    assert "atk_z = defaultdict(list)" not in body, (
        "main() builds its own z-score dicts again; it must call "
        "zs_by_cohort so the probe scorer and the anchors stay one path")
    assert "zs_by_cohort(docs)" in body
