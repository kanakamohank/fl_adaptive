#!/usr/bin/env python3
r"""How much attacker signal EXISTS in a round, at each dose?

THE QUESTION. BVD scores near chance at z=1. Is that BVD's fault, or is
there nothing in a round to see? This scores every scalar the pipeline
records per client-round as a detector in its own right, WITHIN round.
None of these depends on BVD's reference set, so whatever ceiling they
show applies to both arms equally. It measures the information available,
not BVD's use of it.

WHY THIS FILE EXISTS. docs/NEXT_DETECTOR.md S2.1 published 0.5692, 0.9396,
0.0526 and 0.2107 from `scratchpad/bvd/s6_ceiling.py`, a session scratch
file that was never committed. Three reviewers could reproduce none of
them. This is that script, ported, with the exclusion rule made explicit
and tests.

WITHIN-ROUND, AND WHY. A client-round is compared only against the other
clients in the SAME round of the SAME seed. Pooling across rounds would
let a signal score well merely by drifting over training, which is not
something a per-round detector could use. Rounds are weighted by
len(attackers) * len(honest), so a round with more comparisons counts for
more -- that is the same weighting the pooled Mann-Whitney AUC applies.

max(AUC, 1-AUC), AND WHY. A signal that separates in either direction is
information a detector could use; it only has to learn the sign. So the
ceiling is a bound on available information, NOT a claim that any of these
is a usable detector as logged.

Run:  python3 -I experiments/verify_signal_ceiling.py
Exit 0 if the anchors reproduce, 1 otherwise.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import verify_claims as VC  # noqa: E402
from verify_detector_cohort import auc  # noqa: E402

VC.GLOB = os.path.join(_ROOT, VC.GLOB)

# Every per-client scalar the pipeline logs, in the order s6_ceiling.py
# had them, so the ported table can be read against the original output.
FIELDS = [
    "update_norm", "cosine_vs_simple_mean", "cosine_vs_weighted_mean",
    "cosine_vs_clean_oracle_mean", "first_batch_grad_norm",
    "memorization_gap", "loss_epoch_first", "loss_epoch_last",
    "pretrain_loss_mean", "pretrain_loss_var", "small_loss_fraction",
    "num_examples", "bvd_max_z", "bvd_raw_dist", "bvd_sigma_sq",
]

# Fields excluded from the CEILING, each for a stated reason. The ceiling
# is "what a deployable detector could have used", so a field that is the
# label, or that is computed from the detector's own output, cannot be in
# it. The table still PRINTS them -- the exclusion is visible, not hidden.
EXCLUDED = {
    "num_examples":
        "Identity, not behaviour. It scores 0.9572 identically at z=1 and "
        "z=10, which no attack-strength signal can do: the attackers are a "
        "fixed set of partitions and this field names them. A real server "
        "cannot treat partition size as guilt.",
    "cosine_vs_weighted_mean":
        "Circular. The weights come from trust, and trust is driven by the "
        "detector, so this measures the detector's own output fed back.",
    "bvd_max_z":
        "This IS the detector under test; it cannot bound itself.",
    "bvd_raw_dist":
        "BVD's numerator: the same statistic before the variance divide, "
        "so it cannot bound the statistic it is half of.",
    "bvd_sigma_sq":
        "BVD's denominator: the EMA of the cohort median distance, so it "
        "is part of the detector, not an independent signal about a "
        "client.",
}

# Minimum comparison weight before a field may set the ceiling. A field
# logged on a handful of client-rounds can score 1.0 by luck.
MIN_WEIGHT = 500


def harvest(docs):
    """One row per (seed, round, client) with every FIELD, NaNs dropped."""
    out = []
    for d in docs:
        byz_cfg = set(d["byzantine_client_config_ids"])
        byz = {c for c, v in d["cid_to_client_config_id"].items()
               if v in byz_cfg}
        osh = (d.get("final_trust_state") or {}).get(
            "oracle_signal_history") or {}
        for rnd, clients in osh.items():
            for cid, rec in clients.items():
                if not isinstance(rec, dict):
                    continue
                row = {"seed": d["config"]["seed"], "round": int(rnd),
                       "is_attacker": cid in byz}
                for f in FIELDS:
                    v = rec.get(f)
                    # v != v catches NaN without importing math.
                    row[f] = None if v is None or v != v else float(v)
                out.append(row)
    return out


def within_round_auc(rows, field):
    """(AUC, total comparison weight) for one field, stratified by round.

    Uses `verify_detector_cohort.auc` -- the repo's single AUC
    implementation, with its tie convention -- never a local copy.
    """
    g = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            g[(r["seed"], r["round"])].append(r)
    num = den = 0.0
    for v in g.values():
        a = [r[field] for r in v if r["is_attacker"]]
        h = [r[field] for r in v if not r["is_attacker"]]
        if not a or not h:
            continue          # a round with one class gives no comparison
        w = len(a) * len(h)
        num += auc(a, h) * w
        den += w
    return (num / den if den else float("nan")), den


def signal_table(rows):
    """{field: (two_sided_auc, weight)} for every FIELD."""
    out = {}
    for f in FIELDS:
        a, w = within_round_auc(rows, f)
        out[f] = (float("nan") if a != a else max(a, 1 - a), w)
    return out


def ceiling(rows, table=None):
    """(auc, field) of the best DEPLOYABLE signal -- the information ceiling.

    Deployable means: not in EXCLUDED, and carrying at least MIN_WEIGHT
    comparisons.
    """
    t = table if table is not None else signal_table(rows)
    best = (0.0, "")
    for f, (a, w) in t.items():
        if f in EXCLUDED or a != a or w < MIN_WEIGHT:
            continue
        if a > best[0]:
            best = (a, f)
    return best


def headroom(rows_pub, rows_rep):
    """What the reference-set repair had available, and what it took.

    headroom = ceiling - BVD published. captured = (rep - pub) / headroom.

    THE CEILING IS THE PUBLISHED ARM'S. Headroom means "what BVD as
    published had available to win", so the reference point must be
    measured on the arm BVD-as-published ran in. The repaired arm's
    ceiling is reported beside it, because the premise is that the ceiling
    does not depend on the reference set -- and it very nearly does not,
    but not exactly: measured, 0.9396 against 0.9474 at z=10, a 0.0078
    gap. The gap exists because the repair changes WHICH client-rounds get
    scored, so the two arms' row populations are not identical. Taking
    max() of the two would mix an arm's own advantage into its own
    headroom, which is why it is not taken.
    """
    c_pub = ceiling(rows_pub)
    c_rep = ceiling(rows_rep)
    bp = within_round_auc(rows_pub, "bvd_max_z")[0]
    br = within_round_auc(rows_rep, "bvd_max_z")[0]
    ceil = c_pub[0]
    head = ceil - bp
    return {
        "ceiling": ceil, "ceiling_field": c_pub[1],
        "ceiling_published_arm": c_pub[0], "ceiling_repaired_arm": c_rep[0],
        "bvd_published": bp, "bvd_repaired": br,
        "headroom": head, "gained": br - bp,
        "captured": (br - bp) / head if head else float("nan"),
    }


def _load(z, refall):
    """The instrumented cells at one dose and one reference-set setting.

    kets=True because z=10 exists ONLY instrumented: measured, every z=10
    cell under the campaign glob carries the `kets` tag (see
    plan_z10_inputs.design_space). Using kets=True at BOTH doses keeps the
    two rows comparable.
    """
    return VC.load(**dict(VC.RUNG1B_B, z=z, refall=refall, kets=True))


def arms():
    """{(dose, arm): rows} for the four cells the table needs."""
    import glob as _g
    import json as _j

    def tree(path):
        docs = []
        for p in sorted(_g.glob(os.path.join(_ROOT, path, "**",
                                             "pipeline_results.json"),
                                recursive=True)):
            with open(p) as fh:
                docs.append(_j.load(fh))
        if not docs:
            raise SystemExit("no cells under %s" % path)
        return docs

    # z=1 comes from the 10-seed re-run trees, which are what every other
    # z=1 number in the documents now uses. The ORIGINAL scratch run used
    # these same two trees when they held 7 seeds; that is the whole of the
    # difference between S2.1's z=1 row and this one.
    return {
        (1.0, "published"): harvest(tree("results/z1_published_20261231T090919Z")),
        (1.0, "repaired"): harvest(tree("results/z1_repair_20261231T090919Z")),
        (10.0, "published"): harvest(_load(10.0, False)),
        (10.0, "repaired"): harvest(_load(10.0, True)),
    }


def main() -> int:
    H = arms()
    tables = {k: signal_table(v) for k, v in H.items()}

    print("WITHIN-ROUND AUC OF EVERY RECORDED PER-CLIENT SIGNAL, BY DOSE")
    print("Reported as max(AUC, 1-AUC). * = excluded from the ceiling.\n")
    print("  %-30s %9s %9s %9s %9s" % ("signal", "z1 pub", "z1 rep",
                                       "z10 pub", "z10 rep"))
    for f in FIELDS:
        print("  %-30s %9.4f %9.4f %9.4f %9.4f%s"
              % (f, tables[(1.0, "published")][f][0],
                 tables[(1.0, "repaired")][f][0],
                 tables[(10.0, "published")][f][0],
                 tables[(10.0, "repaired")][f][0],
                 "  *" if f in EXCLUDED else ""))

    print("\nEXCLUDED from the ceiling, and why:")
    for f, why in EXCLUDED.items():
        print("  %s" % f)
        for line in (why[i:i + 66] for i in range(0, len(why), 66)):
            print("      %s" % line)

    print("\nTHE INFORMATION CEILING (best deployable per-round signal)")
    for k in sorted(H):
        a, f = ceiling(H[k], tables[k])
        print("  z=%-5g %-10s %.4f  (%s)" % (k[0], k[1], a, f))

    print("\nHEADROOM ACCOUNTING")
    print("  %-6s %9s %9s %9s %9s %9s"
          % ("dose", "ceiling", "BVD pub", "BVD rep", "headroom", "captured"))
    hr = {}
    for z in (1.0, 10.0):
        h = headroom(H[(z, "published")], H[(z, "repaired")])
        hr[z] = h
        print("  z=%-5g %9.4f %9.4f %9.4f %9.4f %8.0f%%"
              % (z, h["ceiling"], h["bvd_published"], h["bvd_repaired"],
                 h["headroom"], 100 * h["captured"]))

    ok = True
    print("\n== ANCHORS ==")

    def check(label, got, want, tol=0.0005):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print("   %s %-40s got %-9.4f expected %s"
              % ("OK " if good else "FAIL", label, got, want))

    # z=10 reproduces docs/NEXT_DETECTOR.md S2.1 exactly: 10 seeds then,
    # 10 seeds now.
    check("z=10 ceiling (S2.1)", hr[10.0]["ceiling"], 0.9396)
    check("z=10 ceiling, repaired arm",
          hr[10.0]["ceiling_repaired_arm"], 0.9474)
    check("z=10 BVD published (S2.1)", hr[10.0]["bvd_published"], 0.7289)
    check("z=10 headroom (S2.1)", hr[10.0]["headroom"], 0.2107)
    # The identity leak, which must stay identical across doses or the
    # reason for excluding it is wrong.
    check("num_examples at z=1",
          tables[(1.0, "published")]["num_examples"][0], 0.9572)
    check("num_examples at z=10",
          tables[(10.0, "published")]["num_examples"][0], 0.9572)
    # z=1 at the FULL 10 seeds. S2.1's 0.5692/0.0526 were 7-seed figures
    # and do NOT reproduce here; see the note printed below.
    check("z=1 ceiling (10 seeds)", hr[1.0]["ceiling"], 0.5496)
    check("z=1 BVD published (10 seeds)", hr[1.0]["bvd_published"], 0.5025)
    check("z=1 headroom (10 seeds)", hr[1.0]["headroom"], 0.0471)

    print("\nCORRECTION TO docs/NEXT_DETECTOR.md S2.1, measured here:")
    print("  S2.1's z=1 row was computed when the two z=1 trees held 7")
    print("  seeds. At the full 10 the ceiling is %.4f, not 0.5692, and the"
          % hr[1.0]["ceiling"])
    print("  headroom is %.4f, not 0.0526. The z=10 row is unchanged"
          % hr[1.0]["headroom"])
    print("  because it was always 10 seeds. The CONCLUSION is unchanged and")
    print("  slightly strengthened: the z=1 ceiling is lower than published,")
    print("  so there was even less for the repair to win.")

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
