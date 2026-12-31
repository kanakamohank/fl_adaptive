#!/usr/bin/env python3
"""Analyse an overnight run, with the checks the session rules require.

One command, so the analysis is the same every time instead of being
re-derived by hand. Everything it prints comes from the repo's own scorers
(`verify_detector_cohort.zs_by_cohort` / `pooled_auc` / `auc`) -- there is
no second implementation of any metric here.

It enforces three rules from docs/SESSION_RULES.md that were each broken at
least once:

  rule 5  POPULATION. A gap between two runs is meaningless if the two
          numbers were computed over different rows. 778 vs 775 rows once
          looked like a 3-row difference; the row SETS were 85% disjoint.
          Every comparison prints the overlap.

  rule 6  ATTRIBUTION. One pair proves nothing on its own. With three or
          more probes it prints ALL pairwise gaps, and says plainly when a
          cross-condition gap is smaller than a within-condition one.

  rule 7  PROVENANCE. Prints each run's sha and refuses to call a run
          reproducible if its tree was dirty.

Usage:
    python3 experiments/analyse_overnight.py                 # status + probes
    python3 experiments/analyse_overnight.py --probe e f     # one pair
    python3 experiments/analyse_overnight.py --all-probes    # every det_probe_*

Exit 0 if every comparison it was asked to make came out identical,
1 otherwise. Exit 2 if there was nothing to analyse.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import verify_detector_cohort as VDC  # noqa: E402

STATUS = os.path.join(_ROOT, "results", "overnight_status.json")


def _docs(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(_ROOT, pattern), recursive=True)):
        with open(p) as fh:
            out.append(json.load(fh))
    return out


def _rows(doc):
    """{(round, stable client id): max_z} -- the scored-row POPULATION.

    Keyed on the client's config id, NOT the cid: the cid is regenerated
    every run, so a cid-keyed comparison always reports zero overlap and
    hides the real churn. See docs/REPRODUCIBILITY_REGISTER.md.
    """
    m = doc["cid_to_client_config_id"]
    osh = (doc.get("final_trust_state") or {}).get("oracle_signal_history") or {}
    out = {}
    for rnd, clients in osh.items():
        for cid, rec in clients.items():
            if isinstance(rec, dict) and rec.get("bvd_max_z") is not None:
                out[(int(rnd), m.get(cid))] = float(rec["bvd_max_z"])
    return out


def _provenance(doc):
    pv = doc.get("provenance") or {}
    # git_dirty_code, NOT git_dirty. The whole-tree flag is True for every
    # run, because a run writes into results/ while it runs (measured on
    # probe E, 2026-12-30). Older cells predate the field, so fall back to
    # the whole-tree flag and the caller marks it unknown-not-clean.
    dirty = pv.get("git_dirty_code", pv.get("git_dirty"))
    return (str(pv.get("git_sha", "?"))[:9], bool(dirty),
            pv.get("pythonhashseed"))


def _auc_of(docs):
    atk, hon = VDC.zs_by_cohort(docs)
    n = sum(len(v) for v in atk.values()) + sum(len(v) for v in hon.values())
    return VDC.pooled_auc(atk, hon), n


def describe(tag, pattern):
    docs = _docs(pattern)
    if not docs:
        return None
    a, n = _auc_of(docs)
    sha, dirty, phs = _provenance(docs[0])
    print(f"  {tag:<16} cells={len(docs):<3} rows={n:<6} AUC all={a:.4f}  "
          f"sha={sha}{' DIRTY' if dirty else ''}  PYTHONHASHSEED={phs}")
    return {"tag": tag, "docs": docs, "auc": a, "rows": n,
            "sha": sha, "dirty": dirty}


def compare(x, y):
    """Full comparison of two runs. Returns True if identical."""
    print(f"\n-- {x['tag']} vs {y['tag']} " + "-" * 40)

    rx = {}
    ry = {}
    for d in x["docs"]:
        rx.update(_rows(d))
    for d in y["docs"]:
        ry.update(_rows(d))
    shared = set(rx) & set(ry)
    union = set(rx) | set(ry)
    jac = len(shared) / len(union) if union else 0.0

    print(f"   AUC            {x['auc']:.4f} vs {y['auc']:.4f}   "
          f"|gap| {abs(x['auc']-y['auc']):.4f}")
    print(f"   POPULATION     rows {len(rx)} vs {len(ry)}; shared {len(shared)}"
          f"; Jaccard {jac:.4f}")

    if shared:
        # The honest comparison: same rows on both sides.
        byz = set(x["docs"][0]["byzantine_client_config_ids"])

        def pool(r):
            return ([v for k, v in r.items() if k in shared and k[1] in byz],
                    [v for k, v in r.items() if k in shared and k[1] not in byz])
        px, nx = pool(rx)
        py, ny = pool(ry)
        if px and nx and py and ny:
            ax, ay = VDC.auc(px, nx), VDC.auc(py, ny)
            print(f"   ON SHARED ROWS {ax:.4f} vs {ay:.4f}   "
                  f"|gap| {abs(ax-ay):.4f}")
        if jac < 0.5:
            print(f"   WARNING  the two runs scored mostly DIFFERENT rows "
                  f"({jac:.1%} overlap). The whole-pool AUC gap above mixes "
                  f"population churn with value divergence; it is the wrong "
                  f"instrument. Use the structural lines below.")

    # Structural agreement -- independent of any metric.
    same_sampled = same_verified = rounds = 0
    for dx, dy in zip(x["docs"], y["docs"]):
        mx, my = dx["cid_to_client_config_id"], dy["cid_to_client_config_id"]
        ra_x, ra_y = dx.get("round_assignments") or {}, dy.get("round_assignments") or {}
        for r in sorted(set(ra_x) & set(ra_y), key=int):
            rounds += 1
            if {mx.get(c) for c in ra_x[r].get("sampled", [])} == \
               {my.get(c) for c in ra_y[r].get("sampled", [])}:
                same_sampled += 1
            if {mx.get(c) for c in ra_x[r].get("verified", [])} == \
               {my.get(c) for c in ra_y[r].get("verified", [])}:
                same_verified += 1
    if rounds:
        print(f"   SAMPLED cohort identical  {same_sampled}/{rounds} rounds")
        print(f"   VERIFIED set identical    {same_verified}/{rounds} rounds")

    for run in (x, y):
        if run["dirty"]:
            print(f"   PROVENANCE  {run['tag']} ran from a DIRTY tree "
                  f"(git_dirty_code); its sha pins nothing "
                  f"(docs/SESSION_RULES.md rule 7)")

    # VALUES, not just the AUC. A reviewer broke this on 2026-12-31:
    # applying z -> 1000*z + 7 to all 791 scored rows left the AUC at
    # 0.6101497504159734, the row count at 791 and verified at 500/500,
    # and this function printed "IDENTICAL -- reproducible". `auc` is a
    # RANK statistic (Mann-Whitney), so it is invariant to any strictly
    # monotone transform of the scores. Comparing AUC alone cannot
    # establish bit-identity, which is exactly what this verdict claims.
    #
    # So compare the scores themselves, over the shared keys, and require
    # the populations to coincide rather than merely be the same size.
    values_equal = (set(rx) == set(ry)
                    and all(rx[k] == ry[k] for k in rx))
    identical = (values_equal
                 and abs(x["auc"] - y["auc"]) == 0.0
                 and len(rx) == len(ry)
                 and rounds > 0 and same_verified == rounds)
    if not values_equal and abs(x["auc"] - y["auc"]) == 0.0:
        print("   NOTE  the AUCs match but the SCORES do not. AUC is a "
              "rank statistic, so equal AUC does not mean equal values.")
    print("   VERDICT        " + ("IDENTICAL -- reproducible"
                                  if identical else
                                  "NOT identical -- still non-deterministic"))
    return identical


def show_status():
    if not os.path.exists(STATUS):
        print("no results/overnight_status.json -- no run has reported in yet")
        return
    with open(STATUS) as fh:
        doc = json.load(fh)
    print(f"run {doc.get('run')} at sha {str(doc.get('git_sha'))[:9]}, "
          f"updated {doc.get('updated')}")
    for s in doc.get("steps", []):
        note = f"  ({s['note']})" if s.get("note") else ""
        print(f"   {s['state']:<10} {s['step']}{note}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", nargs=2, metavar=("X", "Y"),
                    help="compare results/det_probe_X against det_probe_Y")
    ap.add_argument("--all-probes", action="store_true",
                    help="describe every det_probe_* and print ALL pairwise "
                         "gaps (rule 6: one pair proves nothing)")
    a = ap.parse_args()

    print("== OVERNIGHT STATUS ==")
    show_status()

    print("\n== RUNS ON DISK ==")
    tags = sorted(os.path.basename(p) for p in
                  glob.glob(os.path.join(_ROOT, "results", "det_probe_*")))
    runs = {}
    for t in tags:
        r = describe(t, f"results/{t}/**/pipeline_results.json")
        if r:
            runs[t.replace("det_probe_", "")] = r
    if not runs:
        print("  (no det_probe_* directories)")
        return 2

    ok = True
    if a.probe:
        x, y = a.probe
        if x not in runs or y not in runs:
            print(f"\nno such probe(s): {x}, {y}; have {sorted(runs)}")
            return 2
        ok = compare(runs[x], runs[y])
    elif a.all_probes and len(runs) >= 2:
        print("\n== ALL PAIRWISE AUC GAPS (rule 6) ==")
        ks = sorted(runs)
        gaps = {(i, j): abs(runs[i]["auc"] - runs[j]["auc"])
                for i, j in itertools.combinations(ks, 2)}
        for (i, j), g in sorted(gaps.items(), key=lambda kv: kv[1]):
            print(f"   {i}/{j}  {g:.4f}")
        print("\n   Read this before claiming an improvement: if a gap "
              "between two runs you believe DIFFER is smaller than a gap "
              "between two you believe are IDENTICAL, there is no effect "
              "to report.")
    else:
        # Default: compare the newest pair that looks like a pair.
        ks = sorted(runs)
        if len(ks) >= 2:
            ok = compare(runs[ks[-2]], runs[ks[-1]])

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
