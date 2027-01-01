#!/usr/bin/env python3
r"""Is BVD's strength a property of the detector, or of the schedule?

A reviewer argued that rationing verification starves BVD's reference set,
so the recall `d` quoted as a detector property is really a schedule
artefact. This script tests that, and the answer is more specific than the
claim.

WHAT IS TRUE, and it is a defect, not a confound:
  BVD needs cohort >= 3 for leave-one-out (`algo3_bvd_aggregation.py:80`,
  `use_loo = len(others) >= 2`). At cohort 1 `others` is empty, so the
  centre falls back to the median of the single client -- ITSELF -- and the
  distance is exactly 0. Every such client-round scores max_z = 0.0 and is
  STRUCTURALLY UNFLAGGABLE, attackers included.

WHAT IS NOT TRUE:
  That this explains BVD's near-chance discrimination. Recall is
  NON-MONOTONIC in cohort size and the false-positive rate tracks it almost
  exactly, so what changes with cohort size is the detector's THRESHOLD, not
  its ability to separate. (`verify_auc.py` locates the z=1 weakness in
  signal-to-noise instead: the same detector reaches AUC 0.9881 at z=10.)

Run:  python3 experiments/verify_detector_cohort.py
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

VC.GLOB = os.path.join(_ROOT, VC.GLOB)

# Cohort size below which leave-one-out is disabled, from
# algo3_bvd_aggregation.py:80 -- `use_loo = len(others) >= 2` means the
# client plus 2 others, i.e. a verified cohort of 3.
LOO_MIN_COHORT = 3


def auc(pos, neg):
    """AUC = P(pos > neg) + 0.5 * P(tie). Shared, not copied.

    Rank-based (Mann-Whitney U with average ranks for ties), which is
    mathematically identical to the pairwise count but O(n log n) instead
    of O(n*m). That matters: the pooled KeTS comparison is 9,941 x 39,559
    = 393 million pairs, which the pairwise form cannot do in reasonable
    time, while the cohort comparison here is 18.6 million.

    `src/tests/test_auc_shared.py` asserts this agrees with the pairwise
    definition exactly, including on heavily tied data.

    Lifted to module level on 2026-12-27 so the KeTS scorer imports it
    rather than keeping a second copy. A metric computed twice in two
    places is this repo's most-repeated bug shape (14 instances; one
    silently dropped an entire arm from the figures).
    """
    if not pos or not neg:
        return float("nan")
    n1, n2 = len(pos), len(neg)
    merged = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg],
                    key=lambda t: t[0])
    ranks = [0.0] * len(merged)
    i = 0
    while i < len(merged):
        j = i
        while j + 1 < len(merged) and merged[j + 1][0] == merged[i][0]:
            j += 1
        avg = (i + j + 2) / 2.0          # ranks are 1-based
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    r1 = sum(r for r, (_v, lab) in zip(ranks, merged) if lab == 1)
    return (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n2)


def cohort_sizes(docs):
    """Verified clients per round, over every round in every cell."""
    hist = defaultdict(int)
    for doc in docs:
        for row in doc["scheduling_history"]:
            hist[int(row.get("num_verified") or 0)] += 1
    return hist


def scores_by_cohort(docs):
    """Per scored client-round: cohort size, class, flagged, and max_z.

    Rounds are 1-indexed in byzantine_detection_history and
    oracle_signal_history; scheduling_history is a list, so index i is
    round i+1. Stated because an off-by-one here silently mislabels every
    row's cohort.
    """
    atk = defaultdict(lambda: [0, 0])
    hon = defaultdict(lambda: [0, 0])
    zero_at_one = total_at_one = 0
    total = 0
    for doc in docs:
        nv = {i + 1: int(r.get("num_verified") or 0)
              for i, r in enumerate(doc["scheduling_history"])}
        byz_cfg = set(doc["byzantine_client_config_ids"])
        byz = {c for c, v in doc["cid_to_client_config_id"].items()
               if v in byz_cfg}
        flagged = {int(e["round"]): set(e.get("detected") or [])
                   for e in doc["byzantine_detection_history"]}
        hist = (doc.get("final_trust_state") or {}).get(
            "oracle_signal_history") or {}
        for rnd, clients in hist.items():
            r = int(rnd)
            n = nv.get(r, 0)
            for cid, rec in clients.items():
                if not isinstance(rec, dict) or rec.get("bvd_max_z") is None:
                    continue
                total += 1
                tgt = atk if cid in byz else hon
                tgt[n][0] += 1
                if cid in flagged.get(r, set()):
                    tgt[n][1] += 1
                if n == 1:
                    total_at_one += 1
                    if float(rec["bvd_max_z"]) == 0.0:
                        zero_at_one += 1
    return atk, hon, total, total_at_one, zero_at_one


def zs_by_cohort(docs):
    """{cohort size: [bvd_max_z, ...]} for attackers and for honest rows.

    Lifted out of main() on 2026-12-30 so the determinism probes score
    through the SAME code as the published anchors instead of a copy. A
    metric computed twice in two places is this repo's most-repeated bug
    shape, so the extraction is the fix, not a convenience.
    """
    atk_z = defaultdict(list)
    hon_z = defaultdict(list)
    for doc in docs:
        nv = {i + 1: int(r.get("num_verified") or 0)
              for i, r in enumerate(doc["scheduling_history"])}
        byz_cfg = set(doc["byzantine_client_config_ids"])
        byz = {c for c, v in doc["cid_to_client_config_id"].items()
               if v in byz_cfg}
        osh = (doc.get("final_trust_state") or {}).get(
            "oracle_signal_history") or {}
        for rnd, clients in osh.items():
            n = nv.get(int(rnd), 0)
            for cid, rec in clients.items():
                if not isinstance(rec, dict) or rec.get("bvd_max_z") is None:
                    continue
                (atk_z if cid in byz else hon_z)[n].append(
                    float(rec["bvd_max_z"]))
    return atk_z, hon_z


def pooled_auc(atk_z, hon_z, pred=lambda k: True):
    """AUC over the cohort sizes `pred` selects. Uses the shared `auc`."""
    return auc([x for k in atk_z if pred(k) for x in atk_z[k]],
               [x for k in hon_z if pred(k) for x in hon_z[k]])


def scored_rows(doc, keep_rounds=None, drop_zero_z=False):
    """{(round, client_config_id): bvd_max_z} for one cell.

    Keyed on the CONFIG id, never the Flower cid: the cid is redrawn from
    os.urandom every run, so a cid-keyed comparison across runs reports
    zero overlap (measured: 0 of 50 shared between two runs of the same
    seed). `client_config_id` is stable.
    """
    m = doc["cid_to_client_config_id"]
    osh = (doc.get("final_trust_state") or {}).get("oracle_signal_history") or {}
    out = {}
    for rnd, clients in osh.items():
        r = int(rnd)
        if keep_rounds is not None and r not in keep_rounds:
            continue
        for cid, rec in clients.items():
            if not isinstance(rec, dict) or rec.get("bvd_max_z") is None:
                continue
            z = float(rec["bvd_max_z"])
            if drop_zero_z and z == 0.0:
                continue
            out[(r, m.get(cid))] = z
    return out


def equal_cohort_rounds(doc_a, doc_b, n_rounds=500):
    """Rounds where BOTH cells verified the same number of clients.

    This is the only confound-free basis for comparing two arms whose
    verification BUDGETS differ. Measured: --bvd-reference-all-sampled
    cuts `sum(num_verified)` to 67-75% of the arm without it, and AUC
    rises with cohort size in this data (0.5045 below 3 vs 0.5576 at >=5),
    so a whole-pool contrast mixes a schedule change into a detector
    claim.
    """
    sa, sb = doc_a["scheduling_history"], doc_b["scheduling_history"]
    n = min(n_rounds, len(sa), len(sb))
    return {i + 1 for i in range(n)
            if int(sa[i].get("num_verified") or 0)
            == int(sb[i].get("num_verified") or 0)}


def arm_contrast(doc_a, doc_b, metric="budget"):
    """AUC(a) - AUC(b) for one seed, under a NAMED restriction.

    WHY THIS IS HERE AND NOT IN A SCRATCH SCRIPT. The headline of
    docs/NEXT_DETECTOR.md was computed ad hoc, three readings of the same
    English sentence produced three different numbers (-0.0013, -0.0018,
    +0.0003) and one of them flipped the sign. A reviewer could not
    reproduce any of them because no repo file implemented the metric.
    Putting it here makes the definition executable, which is the only way
    the dispute resolves.

    metric:
      "whole"   - every scored row in each cell
      "matched" - rows scored in BOTH cells (post-treatment selection;
                  reported for comparison, not as the primary estimand)
      "budget"  - rows from rounds where both cells verified an equal
                  cohort size. THE PRIMARY ESTIMAND.
      "nozero"  - every scored row with max_z != 0, both cells
    """
    byz = set(doc_a["byzantine_client_config_ids"])
    if metric == "budget":
        keep = equal_cohort_rounds(doc_a, doc_b)
        ra, rb = scored_rows(doc_a, keep_rounds=keep), scored_rows(doc_b, keep_rounds=keep)
        keys = None
    elif metric == "nozero":
        ra, rb = scored_rows(doc_a, drop_zero_z=True), scored_rows(doc_b, drop_zero_z=True)
        keys = None
    else:
        ra, rb = scored_rows(doc_a), scored_rows(doc_b)
        keys = (set(ra) & set(rb)) if metric == "matched" else None

    def pool(rows):
        items = rows.items() if keys is None else (
            (k, v) for k, v in rows.items() if k in keys)
        pos, neg = [], []
        for k, v in items:
            (pos if k[1] in byz else neg).append(v)
        return pos, neg

    pa, na = pool(ra)
    pb, nb = pool(rb)
    if not (pa and na and pb and nb):
        raise ValueError(f"metric={metric!r}: a class is empty "
                         f"({len(pa)}/{len(na)} vs {len(pb)}/{len(nb)})")
    return auc(pa, na) - auc(pb, nb)


def load_seeded(glob_pattern):
    """{seed: doc} for one arm's results tree.

    The seed comes from the `...seed<N>` path segment, which is how the
    runner names cells; nothing inside the document records it. Raises if
    two cells claim the same seed, because a silent overwrite would make a
    paired test compare a seed against itself.
    """
    import glob as _g
    import json as _j
    import re as _re
    out = {}
    for p in sorted(_g.glob(os.path.join(_ROOT, glob_pattern),
                            recursive=True)):
        # Search the path RELATIVE to the repo root, never the absolute
        # path: a checkout under /home/user/seed1_work/ would otherwise
        # read every cell as seed 1. The duplicate check below catches
        # that loudly, but the relative path removes the hazard.
        rel = os.path.relpath(p, _ROOT)
        m = _re.search(r"seed(\d+)", rel)
        if not m:
            raise ValueError("no seed segment in path: %s" % rel)
        s = int(m.group(1))
        if s in out:
            raise ValueError("two cells for seed %d under %s" % (s, glob_pattern))
        with open(p) as fh:
            out[s] = _j.load(fh)
    if not out:
        raise SystemExit("no pipeline_results.json under %s" % glob_pattern)
    return out


def t_975(df):
    """Two-sided 95% Student-t quantile. Delegates to power_analysis.

    The 95% intervals in docs/FINAL_POSITION.md are Student-t with df =
    n-1, NOT normal: at n = 10 the multiplier is 2.262, not 1.96, and the
    normal would understate the interval by 13%. One implementation, here,
    so the documents and the tests cannot drift apart.
    """
    import power_analysis as PA
    return PA.t_ppf(0.975, df)


def arm_interval(docs_by_seed, byz=None):
    """(mean, sd, lo, hi, n) over per-seed whole-pool AUCs for one arm.

    Each seed contributes ONE AUC (mean of per-seed AUCs), not a pooled
    row count, so seeds with more scored rows do not dominate. 95%
    Student-t interval on the mean, df = n-1.
    """
    vals = []
    for s in sorted(docs_by_seed):
        doc = docs_by_seed[s]
        b = set(doc["byzantine_client_config_ids"]) if byz is None else byz
        rows = scored_rows(doc)
        pos = [v for k, v in rows.items() if k[1] in b]
        neg = [v for k, v in rows.items() if k[1] not in b]
        vals.append(auc(pos, neg))
    n = len(vals)
    mean = sum(vals) / n
    sd = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    h = t_975(n - 1) * sd / n ** 0.5 if n > 1 else 0.0
    return mean, sd, mean - h, mean + h, n, vals


def paired_contrast(glob_a, glob_b, metric="budget", loaded=None):
    """Paired per-seed arm_contrast between two results trees.

    THIS IS THE COMMAND THE DOCUMENTS CITE. It existed only as a
    session scratch script once, which is how the headline ended up
    unreproducible; see `arm_contrast`.

    Returns a dict with the per-seed gaps, their mean/sd, the count of
    positive seeds, the exact sign-flip p-value and its attainable floor.
    Seeds present in only one tree are reported, not silently dropped.
    """
    import verify_targeting_decomposition as VTD
    # `loaded` lets a caller that asks for several metrics parse each tree
    # once. Measured: loading the two z=1 trees costs 0.92 s + 1.08 s,
    # while the contrast itself costs 0.019 s for ten seeds, so four
    # metrics without this argument spend ~8 s of a ~10 s run re-parsing
    # JSON it already had.
    a, b = loaded if loaded is not None else (load_seeded(glob_a),
                                             load_seeded(glob_b))
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("no seed is present in both trees")
    gaps = [arm_contrast(a[s], b[s], metric) for s in shared]
    n = len(gaps)
    mean = sum(gaps) / n
    sd = (sum((g - mean) ** 2 for g in gaps) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return {
        "metric": metric,
        "seeds": shared,
        "only_a": sorted(set(a) - set(b)),
        "only_b": sorted(set(b) - set(a)),
        "gaps": gaps,
        "mean": mean,
        "sd": sd,
        "pos": sum(1 for g in gaps if g > 0),
        "n": n,
        "p": VTD.exact_sign_flip(gaps)[2],
        "floor": VTD.attainable_floor(gaps),
    }


def score_path(glob_pattern):
    """Score an arbitrary results tree (a probe run) through this code.

    Returns (n_docs, n_rows, auc_all). `glob_pattern` is relative to the
    repo root, e.g. 'results/det_probe_c/**/pipeline_results.json'. The
    cell-identity filters are NOT applied: a probe directory holds one
    arm by construction, and filtering it by RUNG1B_B would silently
    return zero docs for a directory that is not in the campaign.
    """
    import glob as _g
    import json as _j
    docs = []
    for p in sorted(_g.glob(os.path.join(_ROOT, glob_pattern),
                            recursive=True)):
        with open(p) as fh:
            docs.append(_j.load(fh))
    if not docs:
        raise SystemExit(f"no pipeline_results.json under {glob_pattern}")
    atk_z, hon_z = zs_by_cohort(docs)
    rows = sum(len(v) for v in atk_z.values()) + sum(
        len(v) for v in hon_z.values())
    return len(docs), rows, pooled_auc(atk_z, hon_z)


def main() -> int:
    ok = True
    docs = VC.load(**VC.RUNG1B_B)
    if not docs:
        print("FAIL: no rung-1b backoff cells")
        return 1

    hist = cohort_sizes(docs)
    rounds = sum(hist.values())
    mean = sum(k * v for k, v in hist.items()) / rounds
    below = sum(v for k, v in hist.items() if k < LOO_MIN_COHORT)

    print("== 1. VERIFIED COHORT SIZE PER ROUND (%d cells, %d rounds) =="
          % (len(docs), rounds))
    print("   mean verified per round: %.2f" % mean)
    print("   rounds with cohort < %d (leave-one-out DISABLED): %d (%.1f%%)"
          % (LOO_MIN_COHORT, below, 100 * below / rounds))
    print("   distribution: %s" % dict(sorted(hist.items())))

    atk, hon, total, at_one, zero = scores_by_cohort(docs)

    print("\n== 2. THE COHORT-1 HOLE: structurally unflaggable ==")
    # TWO denominators, because they differ and mixing them was an error this
    # file made: `checks` is the number of client-rounds the server actually
    # verified (sum of num_verified); `scored` additionally counts rows that
    # carry a bvd_max_z without is_verified. The cohort-1 count is a count of
    # CHECKS, so `checks` is its denominator.
    checks = sum(k * v for k, v in hist.items())
    print("   cohort-1 client-rounds: %d" % at_one)
    print("     as a share of CHECKS  (sum num_verified = %d): %.2f%%  <- correct"
          % (checks, 100 * at_one / checks))
    print("     as a share of SCORED ROWS (with a bvd_max_z = %d): %.2f%%"
          % (total, 100 * at_one / total))
    print("     an earlier version of this file quoted the second against a")
    print("     numerator drawn from the first. That is the denominator error")
    print("     rule G3 in docs/SESSION_RULES.md exists to prevent.")
    print("   of those, max_z exactly 0.0:      %d (%.1f%%)"
          % (zero, 100 * zero / at_one if at_one else 0))
    print("   attacker checks %d -> flags %d;  honest checks %d -> flags %d"
          % (atk[1][0], atk[1][1], hon[1][0], hon[1][1]))
    print("   At cohort 1 `others` is empty, so the centre is the median of")
    print("   the client itself and the distance is 0 by construction. These")
    print("   attacker-checks could not have been flagged whatever was sent.")

    print("\n== 3. RECALL AND FPR BY COHORT SIZE ==")
    print("   %-7s %8s %8s %8s %8s %9s"
          % ("cohort", "att chk", "recall", "hon chk", "FPR", "recall-FPR"))
    for n in sorted(set(atk) | set(hon)):
        a, h = atk[n], hon[n]
        if a[0] + h[0] < 50:
            continue
        rc = a[1] / a[0] if a[0] else 0.0
        fp = h[1] / h[0] if h[0] else 0.0
        print("   %-7d %8d %8.3f %8d %8.3f %+9.3f"
              % (n, a[0], rc, h[0], fp, rc - fp))
    print("   Recall is NOT monotonic in cohort size, and FPR tracks it.")
    print("   What cohort size moves is the threshold, not the separation:")
    print("   recall-FPR is near zero at every level, including cohort 3")
    print("   where it is NEGATIVE. So 'small cohorts weaken the detector' is")
    print("   not what the data shows; see verify_auc.py for where the z=1")
    print("   weakness actually lives (signal-to-noise, AUC 0.9881 at z=10).")

    # ---- 4. the question that decides what the repair is FOR
    print("\n== 4. DOES A BIGGER COHORT MAKE BVD SEPARATE BETTER? ==")
    print("   Recall and FPR both rise with cohort size (block 3), which looks")
    print("   like a stronger detector. AUC asks whether the SEPARATION")
    print("   improves or only the threshold moves.")

    # Extracted to zs_by_cohort() so the probe scorer uses the same code.
    # `hist` above holds the cohort-size histogram; the extraction also
    # removes the shadowing hazard that once broke the anchor block.
    atk_z, hon_z = zs_by_cohort(docs)

    _auc = auc            # module-level, shared with the KeTS scorer

    small = pooled_auc(atk_z, hon_z, lambda k: k < 3)
    big = pooled_auc(atk_z, hon_z, lambda k: k >= 5)
    full = _auc(atk_z.get(10, []), hon_z.get(10, []))
    allz = pooled_auc(atk_z, hon_z)
    print("   AUC, cohort < 3 : %.4f" % small)
    print("   AUC, cohort >= 5: %.4f" % big)
    print("   AUC, cohort = 10: %.4f  (full verification -- no rationing at all)" % full)
    print("   AUC, all        : %.4f" % allz)
    print("   FLAT AT THIS DOSE. Separation does not improve with cohort")
    print("   size here -- but that is a statement about z = 1, not about")
    print("   the detector. On the z = 10 arm the same quantity runs")
    print("   0.5000 at cohort 1 to 0.9484 at cohort 10.")
    print()
    print("   ---- THE PREDICTION BELOW WAS WRONG. KEPT, AND CORRECTED. ----")
    print("   This block used to read: widening the reference is a")
    print("   CORRECTNESS fix ... it should NOT be expected to improve")
    print("   detection. If a validation run shows AUC jumping materially")
    print("   above ~0.53, treat that as a bug in the change, not as a")
    print("   win.  -- and: fixing that does not help, because the")
    print("   statistic does not separate at any cohort size. The problem")
    print("   is the score, not the cohort.")
    print()
    print("   IT WAS RUN ON 2026-12-29 AND BOTH HALVES FAILED.")
    print("   At z = 10, 10 seeds: BVD goes 0.6458 -> 0.9108 at cohort")
    print("   >= 1 (+0.2650, 10/10 seeds, p = 0.0020), and a placebo at")
    print("   cohort 10 -- where the flag cannot act because every")
    print("   returned client is already verified -- reads +0.0026, so it")
    print("   is the reference set and not a run-to-run difference.")
    print("   At z = 1, 3 of 10 seeds so far: 0.5151 -> 0.5960, higher on")
    print("   all three, but untestable at 3 seeds (floor 0.2500).")
    print()
    print("   WHY THE REASONING FAILED: it assumed the repair only removes")
    print("   structurally dead rows. Measured, that is a small part --")
    print("   dropping the max_z == 0 rows lifts the published arm")
    print("   0.6678 -> 0.6946, about 0.027 of the ~0.246 gap. The rest is")
    print("   genuine re-ordering from a better centre estimate.")
    print("   So: the problem was BOTH the score and the cohort, and the")
    print("   cohort half is fixable. See FINAL_POSITION.md 4.4.")

    print("\n== ANCHORS ==")
    checks = [("mean cohort", mean, 2.13, 0.01),
              ("frac below %d" % LOO_MIN_COHORT, below / rounds, 0.663, 0.002),
              ("cohort-1 client-rounds", at_one, 1363, 0),
              ("cohort-1 share of checks", at_one / sum(k * v for k, v in hist.items()),
               0.1277, 0.0005),
              ("cohort-1 rows with max_z==0", zero, 1363, 0),
              ("cohort-1 attacker flags", atk[1][1], 0, 0),
              ("cohort-1 honest flags", hon[1][1], 0, 0),
              ("AUC cohort<3", small, 0.5045, 0.0005),
              ("AUC cohort>=5", big, 0.5576, 0.0005),
              ("AUC all", allz, 0.5151, 0.0005),
              # docs/README.md cites this one; it had no anchor, so the
              # page guaranteed a value no script could fail on.
              # Tolerance 0.02, not 0.0005. This subgroup is ~190 rows
              # against 10,674 for "AUC all", so one added seed moves it
              # far more than a 4th-decimal band -- it would go red on
              # legitimate data growth, and README tells readers a red
              # script means the documents are wrong. 0.02 still catches
              # the thing this anchor is for: a jump toward 0.6+.
              ("AUC cohort=10 (full verification)", full, 0.5220, 0.02)]
    for label, got, want, tol in checks:
        mark = "OK " if abs(got - want) <= tol else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s %-28s got %-10s expected %s" % (mark, label, got, want))

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__)
    _ap.add_argument(
        "--score-path", action="append", default=None, metavar="GLOB",
        help="Score an arbitrary results tree instead of running the "
             "anchor checks, e.g. 'results/det_probe_c/**/"
             "pipeline_results.json'. Repeat to compare trees; with two "
             "or more, the gap between the first two is printed. Exits 1 "
             "if two trees that should be identical are not.")
    _ap.add_argument(
        "--arm-contrast", nargs=2, default=None, metavar=("TREE_A", "TREE_B"),
        help="Paired per-seed AUC contrast between two results trees, "
             "e.g. --arm-contrast results/z1_repair_20261231T090919Z "
             "results/z1_published_20261231T090919Z. Prints each arm's "
             "mean AUC with its 95%% Student-t interval and all four "
             "contrast metrics. This is the command the documents cite.")
    _a = _ap.parse_args()
    if _a.arm_contrast:
        _ta, _tb = _a.arm_contrast
        _pat = "%s/**/pipeline_results.json"
        _cache = {}
        for _label, _tree in (("A", _ta), ("B", _tb)):
            _cache[_tree] = load_seeded(_pat % _tree.rstrip("/"))
            _m, _sd, _lo, _hi, _n, _vals = arm_interval(_cache[_tree])
            print("%s %-44s mean AUC %.4f sd %.4f  95%% CI [%.4f, %.4f]  n=%d"
                  % (_label, os.path.basename(_tree.rstrip("/")),
                     _m, _sd, _lo, _hi, _n))
        _only_a = sorted(set(_cache[_ta]) - set(_cache[_tb]))
        _only_b = sorted(set(_cache[_tb]) - set(_cache[_ta]))
        if _only_a or _only_b:
            print("   seeds only in A: %s; only in B: %s" % (_only_a, _only_b))
        print("   (arm AUCs above are WHOLE-POOL, one per seed. The "
              "contrasts below are\n    separate estimands: the headline "
              "-0.0013 is BUDGET-MATCHED, so the gap\n    between the two "
              "arm means is the `whole` row, not the `budget` row.)\n")
        _loaded = (_cache[_ta], _cache[_tb])
        for _met in ("budget", "matched", "whole", "nozero"):
            _r = paired_contrast(_pat % _ta.rstrip("/"),
                                 _pat % _tb.rstrip("/"), _met,
                                 loaded=_loaded)
            print("%-8s mean %+.4f sd %.4f  %d/%d positive  p=%.4f  "
                  "floor=%.4f" % (_met, _r["mean"], _r["sd"], _r["pos"],
                                  _r["n"], _r["p"], _r["floor"]))
        sys.exit(0)
    if not _a.score_path:
        sys.exit(main())
    _res = []
    for _g_pat in _a.score_path:
        _n, _rows, _auc_all = score_path(_g_pat)
        print("%-34s cells=%d rows=%d  AUC all=%.4f"
              % (_g_pat.split("/")[1], _n, _rows, _auc_all))
        _res.append((_g_pat, _n, _rows, _auc_all))
    if len(_res) >= 2:
        _d = abs(_res[0][3] - _res[1][3])
        print("\n|AUC difference| between the first two: %.4f" % _d)
        print("rows: %d vs %d (a row-count difference is itself a "
              "divergence)" % (_res[0][2], _res[1][2]))
        if _d == 0.0 and _res[0][2] == _res[1][2]:
            print("IDENTICAL -- the run is reproducible on this metric")
            sys.exit(0)
        print("NOT IDENTICAL -- the run is still non-deterministic")
        sys.exit(1)
    sys.exit(0)
