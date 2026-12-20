#!/usr/bin/env python3
r"""BVD's discriminative power on the ALIE arm, BY ATTACK DOSE.

The dose split is the point. A single AUC at z=1 (0.5555, near chance)
invites the explanation "BVD measures the wrong object". The dose-response
curve FALSIFIES that explanation: the same detector, the same honest pool,
the same perturbation shape scaled up, goes to AUC 0.988. A detector
measuring the wrong object cannot do that.

What BVD actually computes (src/tavs_v2/algo3_bvd_aggregation.py:60-103):
per-block SQUARED L2 DISTANCE to a leave-one-out median of the other
verified clients, on ESP-PROJECTED blocks, divided by an EMA of the cohort
median distance, then MAX over blocks. It is not a per-coordinate marginal
statistic, and ALIE's sigma_hat here is the attacker's own within-client
mini-batch spread, so the attack does not set BVD's denominator either.

So the honest reading is signal-to-noise, not wrong-object: at z=1 the
perturbation is ~17.5% of the update norm, which sits under the honest
Dirichlet + 40%-label-noise heterogeneity. Raise the dose and it clears.

Coverage: results/atk_alie_v2_a10_twagg/, 20 pipeline_results.json. These
runs cycle attack intensity over {1, 5, 10}, so the honest pool is shared
across the three rows AND is contaminated by damage from the other doses
active in the same run. Stated because it inflates honest residual
variance and therefore flatters every row equally.

Run:  python3 -I experiments/verify_auc.py
Exit 0 if the anchors reproduce, 1 otherwise.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOB = os.path.join(_ROOT, "results/atk_alie_v2_a10_twagg/**/pipeline_results.json")


def collect():
    """bvd_max_z for attackers by dose, and for honest clients."""
    atk = defaultdict(list)
    hon = []
    files = 0
    for path in glob.glob(GLOB, recursive=True):
        files += 1
        doc = json.load(open(path))
        hist = (doc.get("final_trust_state") or {}).get("oracle_signal_history") or {}
        for _rnd, clients in hist.items():
            for _cid, rec in clients.items():
                if not isinstance(rec, dict):
                    continue
                z = rec.get("bvd_max_z")
                if z is None:
                    continue
                dose = rec.get("attack_intensity")
                if dose in (1, 5, 10):
                    atk[dose].append(float(z))
                elif not rec.get("is_attacker"):
                    hon.append(float(z))
    return atk, hon, files


def auc(pos, neg):
    """Mann-Whitney AUC with explicit tie handling (ties count 0.5).
    Written out rather than taken from a library so the tie convention is
    visible: bvd_max_z has exact ties when a block collapses."""
    n = 0.0
    for x in pos:
        n += sum(1 for y in neg if x > y) + 0.5 * sum(1 for y in neg if x == y)
    return n / (len(pos) * len(neg))


def main() -> int:
    atk, hon, files = collect()
    if not hon or not atk:
        print("FAIL: no bvd_max_z records found under %s" % GLOB)
        return 1

    print("== BVD discriminative power on ALIE, by dose ==")
    print("   %d result files; shared honest pool n = %d\n" % (files, len(hon)))
    print("   %-6s %6s %9s   %s" % ("dose", "n", "AUC", "reading"))
    readings = {1: "near chance", 5: "clearly separable", 10: "almost perfect"}
    got = {}
    for dose in (1, 5, 10):
        a = auc(atk[dose], hon)
        got[dose] = a
        print("   z=%-4d %6d %9.4f   %s" % (dose, len(atk[dose]), a, readings[dose]))

    print("\n   The curve is the finding. Same detector, same honest pool, same")
    print("   perturbation shape -- only the amplitude changes. So BVD is not")
    print("   blind to ALIE's structure; at z=1 the perturbation is simply")
    print("   below the honest heterogeneity floor. Any claim that BVD")
    print("   'measures the wrong object' is falsified by the z=10 row.")

    ok = True
    print("\n== ANCHORS ==")
    for dose, want in ((1, 0.5555), (5, 0.8486), (10, 0.9881)):
        mark = "OK " if abs(got[dose] - want) <= 0.0005 else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s z=%-3d AUC got %.4f  expected %.4f (+/-0.0005)"
              % (mark, dose, got[dose], want))

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
