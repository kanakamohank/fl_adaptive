#!/usr/bin/env python3
r"""Score KeTS's temporal signal against BVD, on identical cells.

WHY THIS EXISTS
---------------
`docs/FINAL_POSITION.md` argues the ceiling on a verification schedule is
the detector it schedules. The evidence for the detector half was ONE
measurement -- BVD's pooled AUC 0.5151 -- whose attacker-vs-honest flag gap
is not significant (d = 323/2086, f = 1221/8588, z = 1.475, p = 0.1401).
A claim about detectors resting on one detector is thin.

This scores a SECOND, orthogonal signal on the SAME clients, the SAME
attack and the SAME rounds: KeTS's temporal self-consistency (Gangwal,
Conti & Pauselli, arXiv 2501.06729v1) -- the cosine and L2 distance between
a client's update and ITS OWN previous update.

THE ANALYSIS IS PRE-REGISTERED
------------------------------
`PREREGISTRATION.md` Part B12, written 2026-12-26 BEFORE these cells
existed. Its terms, which this script follows:

  PRIMARY    gap == 1 only -- the regime KeTS's own method assumes.
  SECONDARY  all gaps, reported per stratum.
  DIAGNOSTIC AUC as a function of gap. If AUC falls as the gap grows, the
             dilution argument holds.

WHY THE GAP MATTERS (the whole reason for the stratification)
-------------------------------------------------------------
KeTS compares a client to its own last PARTICIPATION (their Algorithm A.2
uses `ClientsUpdates[c][-1]`). Their experiments run 80 of 100 clients per
round (their Table 1), so that gap is ~1.25. We sample 10 of 50, so ours is
~5. A bigger gap means the global model moved further in between, which
inflates distance for reasons that have nothing to do with attacking.

Measured on the pre-instrumentation cells, that gap is NOT confounded with
being an attacker (mean 4.936 attacker vs 4.964 honest; share at gap 1
0.2028 vs 0.2049), so it is noise, not bias. But noise still dilutes, and
pooling over gaps would understate KeTS.

Run:  python3 -I experiments/verify_kets_detector.py
Exit 0 if every anchor and every reproduce-first check holds, 1 otherwise.
"""
from __future__ import annotations

import os
import statistics
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import verify_claims as VC                      # noqa: E402
from verify_detector_cohort import auc          # noqa: E402  SHARED, not copied
from verify_targeting_decomposition import (    # noqa: E402  SHARED
    attainable_floor,
    exact_sign_flip,
)

# The published arm, and the same arm instrumented. Identical in every
# filter field except `kets`, which is the point: the comparison is paired.
BVD_CELLS = dict(VC.RUNG1B_B)
KETS_CELLS = dict(VC.RUNG1B_B, kets=True)

# A dose run changes ALIE's z and nothing else. It is isolated by the `z`
# key in verify_claims.load (default 1.0), so a z = 10 arm cannot pool
# into the campaign's claims -- and the BVD cells it is compared against
# must be at the SAME dose, or the comparison is confounded by amplitude.

# Reproduce-first anchors. Each is a number this repo already published.
ANCHOR_BVD_AUC = 0.5151          # verify_detector_cohort.py, "AUC all"
ANCHOR_SEEDS = 10
ANCHOR_ROWS_PER_CELL = 5000      # 500 rounds x cohort 10
ANCHOR_FIRST_SIGHT_PER_CELL = 50  # one per client, 50 clients


def attacker_ids(doc):
    """Flower cids of the attackers in this cell."""
    byz = {str(x) for x in (doc.get("byzantine_client_config_ids") or [])}
    c2c = {str(k): str(v)
           for k, v in (doc.get("cid_to_client_config_id") or {}).items()}
    return {cid for cid, cfg in c2c.items() if cfg in byz}


def collect(docs):
    """Pull every KeTS observation, labelled attacker/honest, keyed by gap.

    Returns (rows, counts) where rows is a list of dicts. One pass, no
    per-round allocation beyond the row itself, so cost is linear in the
    number of observations.
    """
    rows = []
    counts = {"rows": 0, "scored": 0, "first_sight": 0, "errors": 0,
              "no_cosine": 0}
    for doc in docs:
        atk = attacker_ids(doc)
        for rec in (doc.get("scheduling_history") or []):
            kp = rec.get("kets_per_client")
            if kp is None:
                continue
            rnd = int(rec.get("round") or 0)
            for cid, v in kp.items():
                counts["rows"] += 1
                if "kets_error" in v:
                    counts["errors"] += 1
                    continue
                if v.get("kets_first_sight"):
                    counts["first_sight"] += 1
                    continue
                counts["scored"] += 1
                cos = v.get("kets_cosine")
                if cos is None:
                    # Undefined angle (a zero-norm update). Counted, not
                    # silently dropped: an absent score is a coverage hole.
                    counts["no_cosine"] += 1
                    continue
                rows.append({
                    "key": (rnd, str(cid)),
                    "is_attacker": str(cid) in atk,
                    "gap": int(v.get("kets_gap", 0)),
                    "cos": float(cos),
                    "l2": float(v.get("kets_l2", 0.0)),
                    # KeTS's own distance term, Eq. 5 branch 1:
                    # d = (1 - cos) + ||u_t - u_{t-1}||. Higher = more
                    # suspicious, so it is used directly as a score.
                    "kets_d": (1.0 - float(cos)) + float(v.get("kets_l2", 0.0)),
                })
    return rows, counts


def bvd_scores(doc):
    """BVD's max_z per scored client-round, from the field the published
    AUC is computed from (`oracle_signal_history[round][cid]['bvd_max_z']`,
    the same source as verify_detector_cohort.scores_by_cohort).

    Returns (attacker scores, honest scores) for ONE cell, so BVD and KeTS
    can be scored on the SAME cell and paired by seed.
    """
    atk = attacker_ids(doc)
    hist = (doc.get("final_trust_state") or {}).get(
        "oracle_signal_history") or {}
    out = {}
    for rnd, clients in hist.items():
        for cid, rec in clients.items():
            if not isinstance(rec, dict) or rec.get("bvd_max_z") is None:
                continue
            out[(int(rnd), str(cid))] = (float(rec["bvd_max_z"]),
                                         str(cid) in atk)
    return out


def seed_list(docs):
    """Seeds of these cells, sorted, tolerating a missing one.

    A bare sorted() over config["seed"] raises TypeError the moment one
    cell has no seed (int vs NoneType), and it would do so AFTER an
    11-hour run, in the line that merely announces the arm. The pairing
    code already guarded this; the announcement did not.
    """
    seeds = [(d.get("config", {}) or {}).get("seed") for d in docs]
    return sorted(seeds, key=lambda s: (s is None, s))


def per_seed_auc(docs, score_key, gap=None):
    """AUC per cell, so the comparison can be paired by seed.

    The project's standard is a seed-level exact test. A pooled AUC over
    client-rounds is pseudo-replicated -- `DETECTOR_LIMITS.md` §6 item 7 --
    so it is reported for scale but never tested.
    """
    out = {}
    for doc in docs:
        seed = doc["config"].get("seed")
        rows, _counts = collect([doc])
        sel = rows if gap is None else [r for r in rows if r["gap"] == gap]
        pos = [r[score_key] for r in sel if r["is_attacker"]]
        neg = [r[score_key] for r in sel if not r["is_attacker"]]
        a = auc(pos, neg)
        if score_key == "cos":
            a = 1.0 - a
        out[seed] = a
    return out


def auc_for(rows, key, gap=None):
    """AUC of one score, optionally within one gap stratum."""
    sel = rows if gap is None else [r for r in rows if r["gap"] == gap]
    pos = [r[key] for r in sel if r["is_attacker"]]
    neg = [r[key] for r in sel if not r["is_attacker"]]
    return auc(pos, neg), len(pos), len(neg)


def exact_cohort_auc(docs, sizes=range(0, 11)):
    """BVD's pooled AUC at each EXACT verified-cohort size.

    WHY EXACT SIZES, when cohort_table uses "at least k". The "at least"
    strata overlap, so a difference between two arms there can come from
    the two arms having different mixes of cohort sizes rather than from
    scoring differently. Exact sizes hold the mix fixed by construction.

    It also gives a PLACEBO. At cohort 10 every returned client is
    verified, so the narrow and wide reference sets are the SAME set by
    construction and a genuine scoring effect must be ~0 there. A gain
    that persists at cohort 10 would mean the comparison is measuring
    something other than the reference set.

    Pooled over seeds within a size, because the per-size row counts are
    too small to score per seed (cohort 10 has 170 rows over 10 cells).
    Returns {size: (auc, n_rows, n_attacker_rows)}; a size with no rows,
    or only one class, is ABSENT rather than nan.
    """
    import math
    buckets = {}
    for doc in docs:
        nv = {int(r.get("round") or (i + 1)): int(r.get("num_verified") or 0)
              for i, r in enumerate(doc["scheduling_history"])}
        for key, (z, is_atk) in bvd_scores(doc).items():
            buckets.setdefault(nv.get(key[0], 0), ([], []))[
                0 if is_atk else 1].append(z)
    out = {}
    for size in sizes:
        pos, neg = buckets.get(size, ([], []))
        if not pos or not neg:
            continue
        a = auc(pos, neg)
        if math.isnan(a):
            continue
        out[size] = (a, len(pos) + len(neg), len(pos))
    return out


def cohort_table(docs, min_cohorts=(1, 2, 3, 5), min_rows=10):
    """Per-stratum KeTS and BVD AUC, paired by seed.

    ONE implementation, called for every arm. Block [5c] (narrow
    reference) and block [5d] (wide reference) must not each keep their
    own copy of this loop: a second copy of a filter or a stratum rule is
    this repo's recurring bug shape, and here it would silently compare
    two arms computed by slightly different rules -- the worst possible
    failure for a before/after table, because it looks like a result.

    `min_rows` drops a seed from a stratum when the intersection is too
    small to score. That CHANGES the attainable floor between rows, so
    the seed count is returned and printed.

    Returns {min_cohort: {kets, bvd, diff, favour, p, seeds, rows,
    kets_list, bvd_list, diff_list}}. A stratum no seed reached is
    ABSENT, never a zero -- a caller must be able to tell "unanswered"
    from "measured as nothing".
    """
    import math
    # Parse each cell ONCE, not once per stratum. collect() was called
    # inside the stratum loop, so every cell was re-parsed four times and
    # [5c] cost four times what it needed to.
    per_doc = []
    for doc in docs:
        # Round number from the RECORD, not from the enumerate index.
        # The index happened to agree on all ten cells (0 of 5,000 rows
        # mismatch), but r["round"] is the field that means it.
        nv = {int(r.get("round") or (i + 1)): int(r.get("num_verified") or 0)
              for i, r in enumerate(doc["scheduling_history"])}
        kr, _ = collect([doc])
        per_doc.append((doc["config"].get("seed"), nv, bvd_scores(doc),
                        {r["key"]: r for r in kr if r["gap"] == 1}))
    out = {}
    for mc in min_cohorts:
        diffs, ka, ba, rows, seeds = [], [], [], 0, []
        dropped = {"rows": 0, "undefined": 0, "dropped_rows": 0}
        for seed, nv, bvd_all, kg in per_doc:
            b = {k: v for k, v in bvd_all.items() if nv.get(k[0], 0) >= mc}
            both = sorted(set(kg) & set(b))
            if len(both) < min_rows:
                dropped["rows"] += 1
                dropped["dropped_rows"] += len(both)
                continue
            kp = [kg[k]["kets_d"] for k in both if kg[k]["is_attacker"]]
            kn = [kg[k]["kets_d"] for k in both if not kg[k]["is_attacker"]]
            bp = [b[k][0] for k in both if b[k][1]]
            bn = [b[k][0] for k in both if not b[k][1]]
            k_auc, b_auc = auc(kp, kn), auc(bp, bn)
            # A CLASS-PURE STRATUM HAS NO AUC. With no attackers (or no
            # honest clients) above the cohort threshold, auc() returns
            # nan -- and nan poisons everything downstream: exact_sign_flip
            # counts no assignment as extreme and returns p = 0.0000, the
            # most significant value there is, from a seed that could not
            # be scored at all. attainable_floor counts it as informative,
            # understating the floor, and `nan > 0` is False so the verdict
            # silently takes the negative branch. min_rows guards the ROW
            # count, which does not imply both classes are present.
            if math.isnan(k_auc) or math.isnan(b_auc):
                dropped["undefined"] += 1
                dropped["dropped_rows"] += len(both)
                continue
            rows += len(both)
            diffs.append(k_auc - b_auc)
            ka.append(k_auc)
            ba.append(b_auc)
            seeds.append(seed)
        if not diffs:
            continue
        _c, _t, p, _tie = exact_sign_flip(diffs)
        out[mc] = {
            "kets": statistics.mean(ka), "bvd": statistics.mean(ba),
            "diff": statistics.mean(diffs), "p": p,
            "favour": sum(1 for x in diffs if x > 0), "seeds": len(diffs),
            # `rows` now counts ONLY the seeds that were scored. It used to
            # add every seed's rows including the ones the stratum then
            # dropped, so the column printed as "coverage" described a
            # population the means were not computed over.
            "rows": rows, "kets_list": ka, "bvd_list": ba,
            "diff_list": diffs, "seed_ids": seeds,
            "dropped_seeds": dropped["rows"] + dropped["undefined"],
            "dropped_for_rows": dropped["rows"],
            "dropped_undefined": dropped["undefined"],
            "dropped_rows": dropped["dropped_rows"],
        }
    return out


def repair_report(narrow, wide, n_seeds):
    """BVD narrow vs wide reference, paired by seed. Returns lines.

    PURE: two tables in, text out. It is a function rather than inline
    printing so BOTH verdict branches can be exercised with real measured
    tables before the wide arm exists -- otherwise the branch that runs
    after an 11-hour job has never executed, and a bug in it is found the
    next morning. (`src/tests/test_kets_refall_block.py` drives the
    positive branch with the real cohort >= 5 table standing in for a
    recovered arm, and the negative branch with a table against itself.)
    """
    lines = []
    # DUPLICATE SEEDS COLLAPSE SILENTLY. dict(zip(...)) keeps the LAST
    # value for a repeated seed, and `verify_claims.load` will happily
    # return 11 cells if one seed is re-run (verify_claims.py documents
    # exactly this: "the arm reported seeds [1, 1, 2, 3, ...] -- 11 cells
    # across two detectors"). A real +0.05 repair on 10/10 seeds then
    # reads as p = 1.0000 with no warning, because one arm's seed 1 is
    # the re-run and the other's is the original.
    for _name, _tbl in (("narrow", narrow), ("wide", wide)):
        for _mc, _r in sorted(_tbl.items()):
            _ids = _r["seed_ids"]
            _dup = sorted({s for s in _ids if _ids.count(s) > 1},
                          key=lambda s: (s is None, s))
            if _dup:
                lines.append(
                    f"    FAIL  the {_name} arm has duplicate seed(s) "
                    f"{_dup} at cohort >= {_mc}: the arm holds more than "
                    f"one cell per seed, so it is not one experiment. "
                    f"Pairing is refused.")
                return lines
    lines.append(f"    {'min cohort':>11} {'BVD narrow':>11} "
                 f"{'BVD wide':>9} {'change':>8} {'favour':>8} "
                 f"{'exact p':>9} {'rows n/w':>15}")
    rep = {}
    for mc in sorted(set(narrow) & set(wide)):
        # Align by SEED ID. A stratum can drop different seeds in each
        # arm, so zipping two lists by position would pair seed 4's
        # narrow AUC with seed 5's wide one and call it a result.
        n_by = dict(zip(narrow[mc]["seed_ids"], narrow[mc]["bvd_list"]))
        w_by = dict(zip(wide[mc]["seed_ids"], wide[mc]["bvd_list"]))
        common = sorted(set(n_by) & set(w_by), key=lambda s: (s is None, s))
        if len(common) < 2:
            lines.append(f"    {'>= ' + str(mc):>11}   too few shared "
                         f"seeds ({len(common)}) to pair")
            continue
        delta = [w_by[s] - n_by[s] for s in common]
        _c, _t, p, _tie = exact_sign_flip(delta)
        rep[mc] = {"delta": statistics.mean(delta), "p": p,
                   "favour": sum(1 for x in delta if x > 0),
                   "seeds": len(common), "delta_list": delta}
        lines.append(
            f"    {'>= ' + str(mc):>11} "
            f"{statistics.mean([n_by[s] for s in common]):>11.4f} "
            f"{statistics.mean([w_by[s] for s in common]):>9.4f} "
            f"{statistics.mean(delta):>+8.4f} "
            f"{str(rep[mc]['favour']) + '/' + str(len(common)):>8} "
            f"{p:>9.4f} "
            f"{str(narrow[mc]['rows']) + '/' + str(wide[mc]['rows']):>15}")
    # The floor of the DECISIVE test, computed from its own differences.
    #
    # This read `attainable_floor(n_seeds)`, passing a seed COUNT to a
    # function that takes the list of paired differences -- it counts the
    # NON-TIED ones, because tied seeds carry no information and raise the
    # smallest p the test can return. That is a TypeError, and it would
    # have crashed this block after the 11-hour run rather than in a test.
    # Found by the tests that drive the success branch.
    # Defaults to 1.0 (nothing is testable) so the verdict below can
    # never read an undefined floor as a permissive one.
    _fl = 1.0
    if 1 in rep:
        _fl = attainable_floor(rep[1]["delta_list"])
        _tied = sum(1 for d in rep[1]["delta_list"] if round(d, 9) == 0)
        lines.append(
            f"    attainable floor of the cohort >= 1 test: {_fl:.4f}"
            + (f"  ({_tied} tied seed(s) carry no information)"
               if _tied else ""))
        if _fl >= 0.05:
            lines.append("    AT OR ABOVE 0.05: this test COULD NOT return "
                         "a significant")
            lines.append("    result whatever the data, so a null here "
                         "means nothing.")
    else:
        lines.append(f"    arm has {n_seeds} seed(s); no cohort >= 1 test "
                     f"was possible")
    lines.append("")
    # THE VERDICT. Three ways, not two.
    #
    # It had TWO branches: significant-and-positive, or "THE REPAIR DOES
    # NOT RECOVER". So any arm whose test could not reach 0.05 -- five
    # shared seeds have a floor of 0.0625, an all-tied arm a floor of
    # 1.0000 -- printed the negative verdict REGARDLESS of the data. A
    # review reproduced +0.1448 AUC on 5 of 5 seeds being published as
    # "the repair does not recover", two lines under this script's own
    # notice that the test could not return a significant result. Block
    # [6] of this same file already had the correct three-way shape; this
    # had regressed it.
    if 1 not in rep:
        lines += ["    NOT ANSWERED at cohort >= 1, the stratum the",
                  "    dispute is about. Read nothing into the rest."]
    elif _fl >= 0.05:
        lines += [
            "    UNTESTABLE at cohort >= 1. The floor above is at or over",
            f"    0.05, so this arm's {rep[1]['seeds']} usable seed(s)",
            "    could not have produced a significant result whatever",
            "    the data. The observed change is "
            f"{rep[1]['delta']:+.4f} AUC on "
            f"{rep[1]['favour']}/{rep[1]['seeds']} seeds -- reported as a",
            "    MEASUREMENT, not as a test. Neither verdict below is",
            "    available. Add seeds and re-run."]
    elif rep[1]["p"] < 0.05 and rep[1]["delta"] > 0:
        lines += [
            "    BVD's small-cohort AUC IS HIGHER with a wide reference",
            f"    set: {rep[1]['delta']:+.4f} on "
            f"{rep[1]['favour']}/{rep[1]['seeds']} seeds, p = "
            f"{rep[1]['p']:.4f}.",
            "    WHAT THAT DOES AND DOES NOT MEAN. It does not establish",
            "    that a wider centre SCORES better. Both arms are 500-round",
            "    feedback loops: the flag changes max_z, which changes the",
            "    outlier verdict, which changes trust, which changes who",
            "    gets verified and what the global model becomes. The",
            "    per-seed difference contains that whole loop, so 'the",
            "    reference set was starved' is ONE reading of it and is",
            "    not isolated by this design.",
            "    Also not settled: whether a wide reference is sound under",
            "    attack. Every returned client now shapes the centre,",
            "    attackers included, so a colluding cohort could move it.",
            "    Both need their own experiment."]
    else:
        lines += [
            "    NO IMPROVEMENT at cohort >= 1: "
            f"{rep[1]['delta']:+.4f} on "
            f"{rep[1]['favour']}/{rep[1]['seeds']} seeds, p = "
            f"{rep[1]['p']:.4f}",
            f"    against a floor of {_fl:.4f}, so the test COULD have",
            "    found one. BVD's small-cohort weakness survives a wider",
            "    reference set, which is consistent with it being a",
            "    property of scoring a client against peers when few are",
            "    verified, rather than this implementation starving",
            "    itself. [5c]'s reading stands on a second arm.",
            "    NOT ruled out: a different spatial detector, or a",
            "    different centre estimator, might still recover."]
    # STRATUM CHOICE AND MULTIPLICITY, stated rather than buried.
    lines += [
        "",
        "    CAVEATS THAT APPLY TO EVERY ROW ABOVE:",
        "    1. The cohort strata, and the choice of cohort >= 1 as the",
        f"       decisive one, were picked AFTER seeing [5c]. "
        f"PREREGISTRATION",
        "       Part B12 registers the GAP stratification only, not this.",
        f"    2. {len(rep)} p-value(s) are printed here and 4 in [5c], with",
        "       no multiplicity correction. At 4 independent tests the",
        "       family-wise error rate at 0.05 is about 0.185.",
        "    3. The strata are POST-TREATMENT. num_verified is set by the",
        "       scheduler from trust, trust is updated from the detector's",
        "       own outlier verdict, so widening the reference set can",
        "       change which rounds land in 'cohort >= k'. The row counts",
        "       are printed so a change in coverage is visible, but the",
        "       delta is not attributable to the scoring change alone.",
    ]
    return lines


def main(dose=None, refall=False) -> int:
    bad = 0
    global BVD_CELLS, KETS_CELLS
    if dose is not None:
        # Both arms move to the new dose. BVD is re-scored on the SAME
        # instrumented cells (section 5 uses the intersection), so there is
        # no need for a separate uninstrumented dose arm.
        KETS_CELLS = dict(KETS_CELLS, z=float(dose))
        BVD_CELLS = dict(BVD_CELLS, z=float(dose))
    print("KeTS temporal signal vs BVD, on identical cells")
    print("Pre-registered analysis: PREREGISTRATION.md Part B12")
    print()

    # ---- 0. the two arms must be the same experiment but for the flag ----
    bvd_docs = VC.load(**BVD_CELLS)
    kets_docs = VC.load(**KETS_CELLS)
    print("[0] the two arms")
    print(f"    published (kets=False): {len(bvd_docs)} cells, seeds "
          f"{seed_list(bvd_docs)}")
    print(f"    instrumented (kets=True): {len(kets_docs)} cells, seeds "
          f"{seed_list(kets_docs)}")
    if not kets_docs:
        print("    FAIL no instrumented cells matched. If this is a dose")
        print("    run, the cells may not exist yet; check the filter's")
        print("    `z` value against the run's --attack-intensities.")
        return 1
    if dose is None and len(kets_docs) != ANCHOR_SEEDS:
        print(f"    FAIL expected {ANCHOR_SEEDS} instrumented cells at the "
              f"campaign dose")
        return 1
    if dose is not None:
        print(f"    DOSE RUN at z = {dose:g}. n = {len(kets_docs)} cells, so")
        print(f"    the exact test's attainable floor is "
              f"{2 / 2 ** len(kets_docs):.4f}. This arm is a MEASUREMENT of")
        print("    the dose curve; it supports no significance claim unless")
        print("    that floor is below 0.05.")
    # Every filter field except `kets` must be identical by construction.
    diff = {k: (BVD_CELLS.get(k), KETS_CELLS.get(k))
            for k in set(BVD_CELLS) | set(KETS_CELLS)
            if BVD_CELLS.get(k) != KETS_CELLS.get(k)}
    print(f"    filters differ only in: {sorted(diff)}")
    if sorted(diff) != ["kets"]:
        print("    FAIL the arms differ in more than the instrument flag")
        bad += 1
    else:
        print("    ok   the comparison is paired")

    # ---- 1. REPRODUCE FIRST: the instrumented run is the same arm --------
    print()
    print("[1] reproduce-first: does the instrumented run behave like the arm?")
    # The gap between a client's consecutive appearances is Geometric(q)
    # with q = m/N = 0.2, so its mean is 1/q = 5.0 and its sd is
    # sqrt(1-q)/q = 4.472. The tolerance is 4 standard errors of the MEAN,
    # which scales with the number of observations.
    #
    # An earlier version used a fixed 4.9-5.0 band, calibrated on the
    # 10-cell arm. On the 3-cell dose arm that band is only +/-1.23 SE
    # wide, so it fired on an attacker mean of 4.867 that is 1.64 SE from
    # expectation -- ordinary noise. A check that cannot pass on a smaller
    # arm is a broken check, not a finding.
    import math as _math
    _Q = 10.0 / 50.0
    _EXP = 1.0 / _Q
    _SD = _math.sqrt(1.0 - _Q) / _Q
    print(f"    B12-P1: mean gap should be 1/q = {_EXP:.1f} for BOTH classes,")
    print("    because cohort sampling is unchanged by the instrument.")
    print(f"    Tolerance is 4 standard errors, which scales with n.")
    rows, counts = collect(kets_docs)
    ga = [r["gap"] for r in rows if r["is_attacker"]]
    gh = [r["gap"] for r in rows if not r["is_attacker"]]
    for lab, g in (("attacker", ga), ("honest  ", gh)):
        m = statistics.mean(g)
        se = _SD / _math.sqrt(len(g))
        dev = abs(m - _EXP) / se
        ok = dev <= 4.0
        bad += 0 if ok else 1
        print(f"    {lab}: n={len(g):,}  mean gap {m:.3f}  "
              f"({dev:.2f} SE from {_EXP:.1f}, tol 4.00)  "
              f"share at gap 1 {sum(1 for x in g if x == 1)/len(g):.4f}  "
              f"{'ok' if ok else 'FAIL (B12-P1)'}")

    print()
    print("[2] coverage, and the parts must reconcile")
    n_cells = len(kets_docs)
    exp_rows = n_cells * ANCHOR_ROWS_PER_CELL
    print(f"    rows {counts['rows']:,} (expected {exp_rows:,})  "
          f"scored {counts['scored']:,}  first-sight {counts['first_sight']:,}"
          f"  errors {counts['errors']:,}  undefined-cosine "
          f"{counts['no_cosine']:,}")
    total = counts["scored"] + counts["first_sight"] + counts["errors"]
    if total != counts["rows"]:
        print(f"    FAIL parts {total:,} != rows {counts['rows']:,}")
        bad += 1
    elif counts["rows"] != exp_rows:
        print(f"    FAIL row count {counts['rows']:,} != {exp_rows:,}")
        bad += 1
    else:
        print("    ok   parts reconcile to the total exactly")
    if counts["first_sight"] != n_cells * ANCHOR_FIRST_SIGHT_PER_CELL:
        print(f"    FAIL first-sight {counts['first_sight']} != "
              f"{n_cells * ANCHOR_FIRST_SIGHT_PER_CELL} "
              f"(one per client per cell)")
        bad += 1
    if counts["errors"]:
        print(f"    WARNING {counts['errors']} observation(s) errored")

    # ---- 3. PRIMARY endpoint --------------------------------------------
    print()
    print("[3] PRIMARY (B12): AUC at gap == 1, the regime KeTS assumes")
    print(f"    {'score':<12} {'AUC':>8} {'attacker n':>11} {'honest n':>9}")
    primary = {}
    for key, label in (("kets_d", "KeTS d"), ("cos", "cosine"),
                       ("l2", "L2")):
        a, np_, nn = auc_for(rows, key, gap=1)
        # cosine: LOW is suspicious, so its AUC is reported flipped to keep
        # "higher = more suspicious" consistent across rows.
        if key == "cos":
            a = 1.0 - a
        primary[key] = a
        print(f"    {label:<12} {a:>8.4f} {np_:>11,} {nn:>9,}")
    _bp, _bn = [], []
    for doc in kets_docs:
        for _k, (z, is_a) in bvd_scores(doc).items():
            (_bp if is_a else _bn).append(z)
    print(f"    BVD on THESE cells, all its scored rows: {auc(_bp, _bn):.4f}")
    print(f"    BVD published (kets=False cells, pooled): "
          f"{ANCHOR_BVD_AUC:.4f}")
    print("    NOTE: BVD's pooled figure is dragged down by structurally")
    print("    unflaggable cohort-1 rows (max_z exactly 0.0). At cohort >= 5")
    print("    BVD is 0.5576 on the published cells -- above KeTS d and")
    print("    level with cosine. Comparing KeTS's best stratum against")
    print("    BVD including its known-broken rows would flatter KeTS.")

    # ---- 4. DIAGNOSTIC: AUC by gap --------------------------------------
    print()
    print("[4] DIAGNOSTIC (B12): AUC by gap. B12-P3 predicted AUC at gap 1")
    print("    would be AT LEAST the AUC pooled over all gaps.")
    print(f"    {'gap':>4} {'KeTS d AUC':>11} {'attacker n':>11}")
    for g in (1, 2, 3, 4, 5):
        a, np_, _nn = auc_for(rows, "kets_d", gap=g)
        print(f"    {g:>4} {a:>11.4f} {np_:>11,}")
    pooled, pa, pn = auc_for(rows, "kets_d")
    print(f"    pooled (all gaps): {pooled:.4f}  "
          f"attacker {pa:,}  honest {pn:,}")
    p3 = primary["kets_d"] >= pooled - 1e-9
    print(f"    B12-P3 (gap1 >= pooled): {'HELD' if p3 else 'FAILED'}  "
          f"{primary['kets_d']:.4f} vs {pooled:.4f}")
    if not p3:
        bad += 1
    # B12-P2: 1,900-2,150 attacker observations at gap 1. Checked, not
    # merely printed -- a registered prediction that cannot fail the
    # script is decoration.
    _a1 = sum(1 for r in rows if r["gap"] == 1 and r["is_attacker"])
    if dose is not None:
        # Do NOT print HELD against a range this arm was never meant to
        # meet: at 3 cells the yield is ~605, and an earlier version
        # printed "HELD got 625" against "1,900-2,150", which is a verdict
        # contradicting its own numbers.
        _p2 = True
        print(f"    B12-P2 is a 10-cell campaign-dose prediction "
              f"(1,900-2,150). SKIPPED on this {len(kets_docs)}-cell dose "
              f"arm; its yield is {_a1:,}.")
    else:
        _p2 = 1900 <= _a1 <= 2150
        print(f"    B12-P2 (1,900-2,150 attacker obs at gap 1): "
              f"{'HELD' if _p2 else 'FAILED'}  got {_a1:,}")
    if not _p2:
        bad += 1

    # ---- 4b. WHY it fails: the separation, in units of the spread ------
    # An AUC near 0.5 says "it did not work". This says WHY, by printing
    # the two class distributions and the gap between them measured in
    # standard deviations. That is the number that decides detectability,
    # and it is the one a reader needs to judge "is the attack too weak?"
    print()
    print("[4b] WHY: class separation at gap 1, in units of the spread")
    g1 = [r for r in rows if r["gap"] == 1]
    print(f"    {'signal':<8} {'attacker mean':>14} {'honest mean':>12} "
          f"{'difference':>11} {'pooled sd':>10} {'d (sd units)':>12}")
    for key, lab in (("cos", "cosine"), ("l2", "L2"), ("kets_d", "KeTS d")):
        a = [r[key] for r in g1 if r["is_attacker"]]
        h = [r[key] for r in g1 if not r["is_attacker"]]
        ma, mh = statistics.mean(a), statistics.mean(h)
        sa, sh = statistics.pstdev(a), statistics.pstdev(h)
        sp = (((len(a) - 1) * sa ** 2 + (len(h) - 1) * sh ** 2)
              / (len(a) + len(h) - 2)) ** 0.5
        d = (ma - mh) / sp if sp else float("nan")
        print(f"    {lab:<8} {ma:>14.6f} {mh:>12.6f} {ma-mh:>+11.6f} "
              f"{sp:>10.6f} {d:>+12.4f}")
    print("    Cohen's d is the class gap divided by the within-class")
    print("    spread. |d| below ~0.2 is conventionally 'negligible', and")
    print("    an AUC of 0.56 corresponds to |d| ~ 0.21 under normality.")
    print()
    print("    Why the angular term has so little room: consecutive updates")
    print("    from the SAME client are nearly parallel for everyone --")
    print("    honest mean cosine is printed above -- because every update")
    print("    is dominated by the shared descent direction. The part that")
    print("    could distinguish an attacker is the small residual.")

    # ---- 5. THE REGISTERED TEST, ON THE SAME CLIENT-ROUNDS ------------
    # WHY THE INTERSECTION. An earlier version of this block scored KeTS on
    # its gap-1 rows and BVD on ALL its verified client-rounds. B12 called
    # that "power-matched", but it matched COUNTS, not IDENTITY: measured,
    # only 2,361 rows are in both sets (23.3% of KeTS's 10,123, 21.7% of
    # BVD's 10,870). Two different samples are not a paired comparison of
    # detectors. Every number below is computed on rows where BOTH
    # detectors scored the SAME client in the SAME round.
    print()
    print("[5] SEED-LEVEL paired test, on the SAME client-rounds")
    bvd_by_cell, inter_n, kets_n, bvd_n = {}, 0, 0, 0
    per_cell = {}
    for doc in kets_docs:
        sd = doc["config"].get("seed")
        bmap = bvd_scores(doc)
        krows, _c = collect([doc])
        kg1 = {r["key"]: r for r in krows if r["gap"] == 1}
        both = sorted(set(kg1) & set(bmap))
        kets_n += len(kg1); bvd_n += len(bmap); inter_n += len(both)
        per_cell[sd] = (kg1, bmap, both)
    print(f"    KeTS gap-1 rows {kets_n:,}   BVD-scored rows {bvd_n:,}   "
          f"in BOTH {inter_n:,} "
          f"({100*inter_n/max(1,kets_n):.1f}% / "
          f"{100*inter_n/max(1,bvd_n):.1f}%)")
    if inter_n == 0:
        print("    FAIL no overlapping client-rounds; nothing to compare")
        return 1

    results = {}
    for key, label, status in (
            # corr(kets_d, L2) = 0.999999 over 10,123 rows: the composite
            # IS its magnitude term. The angular term spans ~3.6e-3 against
            # an L2 of ~0.6-0.7, so it contributes nothing numerically.
            # That does NOT mean the angular term is wrong: attackers'
            # mean cosine is 0.999391 against honest 0.999599 at cohort
            # >= 5, i.e. attackers ARE less self-consistent, exactly as
            # KeTS predicts. It is directionally right and numerically
            # swamped -- two different criticisms, and only the second
            # applies.
            ("kets_d", "KeTS d (Eq. 5) == L2 numerically, r=0.999999",
             "angular term is directionally right but swamped"),
            ("cos", "cosine", "EXPLORATORY -- B12 names no score"),
            ("l2", "L2", "EXPLORATORY -- B12 names no score")):
        diffs, seeds, ka, ba = [], [], [], []
        for sd in sorted(per_cell):
            kg1, bmap, both = per_cell[sd]
            kpos = [kg1[k][key] for k in both if kg1[k]["is_attacker"]]
            kneg = [kg1[k][key] for k in both if not kg1[k]["is_attacker"]]
            bpos = [bmap[k][0] for k in both if bmap[k][1]]
            bneg = [bmap[k][0] for k in both if not bmap[k][1]]
            a_k = auc(kpos, kneg)
            if key == "cos":
                a_k = 1.0 - a_k
            a_b = auc(bpos, bneg)
            seeds.append(sd); ka.append(a_k); ba.append(a_b)
            diffs.append(a_k - a_b)
        _cnt, _tot, pv, _ties = exact_sign_flip(diffs)
        fl = attainable_floor(diffs)
        results[key] = (statistics.mean(diffs), pv, fl,
                        sum(1 for d in diffs if d > 0), len(diffs))
        print()
        print(f"    --- {label}  [{status}] ---")
        print(f"    {'seed':>5} {'KeTS AUC':>9} {'BVD AUC':>9} {'diff':>9} "
              f"{'rows':>6}")
        for sd, a_k, a_b, d in zip(seeds, ka, ba, diffs):
            print(f"    {sd:>5} {a_k:>9.4f} {a_b:>9.4f} {d:>+9.4f} "
                  f"{len(per_cell[sd][2]):>6,}")
        print(f"    mean {statistics.mean(diffs):+.4f}, "
              f"{sum(1 for d in diffs if d > 0)} of {len(diffs)} favour "
              f"KeTS, exact p = {pv:.4f} ({_cnt}/{_tot}), floor {fl:.4f}")

    mean_d, pval, floor, n_pos, n_seeds = results["kets_d"]

    # ---- 5c. IS IT JUST BVD'S BROKEN ROWS? -------------------------------
    # BVD compares a client to the median of the OTHER verified clients. At
    # a verified cohort of 1 there are no others, the score is 0.0 by
    # construction, and the client cannot be flagged whatever it sent. A
    # "KeTS beats BVD" result computed over those rows may be measuring
    # BVD's starvation rather than any property of the temporal signal.
    #
    # So repeat the SAME seed-level test, restricted to rounds with at
    # least k verified clients. If the advantage survives, it is real; if
    # it collapses, it was the broken rows. This block exists because the
    # first 10-seed run printed "ESTABLISHED ... goes AGAINST the
    # corollary" without it.
    print()
    print("[5c] SENSITIVITY: does the advantage survive once BVD has peers?")
    print("    Printing BOTH detectors, not just their difference: the")
    print("    difference alone cannot tell 'KeTS falls' from 'BVD rises',")
    print("    and it is the latter.")
    print(f"    {'min cohort':>11} {'KeTS':>7} {'BVD':>7} {'mean diff':>10} "
          f"{'favour':>8} {'exact p':>9} {'seeds':>6} {'rows':>7}")
    _table = cohort_table(kets_docs)
    _sens = {}
    for _mc, _row in sorted(_table.items()):
        _sens[_mc] = (_row["diff"], _row["p"], _row["favour"], _row["seeds"])
        # Seed count is printed because strata drop seeds with too few
        # rows, which CHANGES the attainable floor between rows of this
        # table. An unannounced floor change is how a null gets misread.
        print(f"    {'>= ' + str(_mc):>11} {_row['kets']:>7.4f} "
              f"{_row['bvd']:>7.4f} {_row['diff']:>+10.4f} "
              f"{str(_row['favour']) + '/' + str(_row['seeds']):>8} "
              f"{_row['p']:>9.4f} {_row['seeds']:>6} {_row['rows']:>7,}"
              + (f"   ({_row['dropped_seeds']} seed(s) dropped: "
                 f"{_row['dropped_for_rows']} too few rows, "
                 f"{_row['dropped_undefined']} class-pure)"
                 if _row["dropped_seeds"] else ""))
    # "FLAT" AND "RISES" ARE CLAIMS, SO COMPUTE THEM.
    # They were read off four column means with no test, which is
    # eyeballing. This pairs each detector's own cohort >= 5 AUC against
    # its cohort >= 1 AUC WITHIN each seed and tests the change.
    if 1 in _table and 5 in _table:
        print()
        print("    Is KeTS flat and BVD rising? Tested, not eyeballed:")
        print("    each detector's own cohort >= 5 minus cohort >= 1, "
              "within seed.")
        for _who, _k in (("KeTS", "kets_list"), ("BVD", "bvd_list")):
            _lo = dict(zip(_table[1]["seed_ids"], _table[1][_k]))
            _hi = dict(zip(_table[5]["seed_ids"], _table[5][_k]))
            _sh = sorted(set(_lo) & set(_hi), key=lambda s: (s is None, s))
            _dl = [_hi[s] - _lo[s] for s in _sh]
            if len(_dl) < 2:
                print(f"    {_who:>5}: too few shared seeds to test")
                continue
            _c, _t, _p, _ti = exact_sign_flip(_dl)
            print(f"    {_who:>5}: {statistics.mean(_dl):>+8.4f}  "
                  f"{sum(1 for x in _dl if x > 0)}/{len(_dl)} seeds  "
                  f"p = {_p:.4f}  floor {attainable_floor(_dl):.4f}  "
                  f"range {min(_dl):+.4f} to {max(_dl):+.4f}")
        print("    Also the spread the means hide, cohort >= 5 per seed:")
        for _who, _k in (("KeTS", "kets_list"), ("BVD", "bvd_list")):
            _v = _table[5][_k]
            print(f"    {_who:>5}: min {min(_v):.4f}  max {max(_v):.4f}  "
                  f"mean {statistics.mean(_v):.4f}")

    # WHERE THE 8.4% AND 74.4% COME FROM. They were printed as literals
    # with no code behind them in this file, which makes them a hand-made
    # copy however they were obtained. Measured here, over every
    # BVD-scored client-round in this arm.
    _dist = {}
    for _dc in kets_docs:
        _nv = {int(r.get("round") or (i + 1)): int(r.get("num_verified") or 0)
               for i, r in enumerate(_dc["scheduling_history"])}
        for (_rn, _cd) in bvd_scores(_dc):
            _n = _nv.get(_rn, 0)
            _dist[_n] = _dist.get(_n, 0) + 1
    _call = sum(_dist.values())
    _c1 = _dist.get(1, 0)
    _c0 = _dist.get(0, 0)
    _c14 = sum(v for k, v in _dist.items() if 1 <= k <= 4)
    _c04 = sum(v for k, v in _dist.items() if k <= 4)
    _pc = (lambda n: 100 * n / max(1, _call))
    print()
    print(f"    Cohort coverage over all {_call:,} BVD-scored client-rounds "
          f"in this arm")
    print(f"    ({len(kets_docs)} cells). Full distribution, so the shares "
          f"below reconcile:")
    print(f"      {dict(sorted(_dist.items()))}")
    print(f"      cohort == 1: {_c1:,} = {_pc(_c1):.1f}%    "
          f"cohorts 1-4: {_c14:,} = {_pc(_c14):.1f}%    "
          f"cohorts 0-4: {_c04:,} = {_pc(_c04):.1f}%")
    if _c0:
        # AN INCONSISTENCY, NOT A ROUNDING DETAIL. These rounds log zero
        # verified clients and yet carry a BVD score, which BVD cannot
        # produce without a cohort. Until it is explained, any share
        # quoted over this denominator inherits it.
        print(f"    OPEN INCONSISTENCY: {_c0:,} client-rounds "
              f"({_pc(_c0):.1f}%) log")
        print("    num_verified == 0 and still carry a bvd_max_z. A cohort "
              "of 0")
        print("    cannot produce a score, so either the counter or the "
              "score is")
        print("    wrong for those rows. Not yet diagnosed; the 'cohorts "
              "0-4'")
        print("    share above includes them and 'cohorts 1-4' does not.")

    # A missing stratum is NOT evidence of collapse. If no seed reached
    # the row threshold at cohort >= 5 the question is unanswered, and
    # saying "COLLAPSES" would be absence of evidence rendered as evidence
    # of absence -- in the very block written to prevent that.
    _have5 = 5 in _sens
    _survives = _have5 and _sens[5][1] < 0.05 and _sens[5][0] > 0
    print()
    if not _have5:
        print("    NOT ANSWERED: no stratum at cohort >= 5 had enough rows.")
        print("    Do not read this as collapse OR as survival.")
    elif not _survives:
        print("    IT CONVERGES. The two detectors meet at cohort >= 5.")
        print("    Look at the KeTS and BVD columns, not the difference:")
        print("    KeTS is FLAT across strata, BVD RISES. The whole")
        print("    gradient is BVD's.")
        print("    So the claim is 'BVD DEGRADES as its reference set")
        print("    shrinks, while the temporal signal does not care' --")
        print("    NOT 'the temporal signal separates better'.")
        print("    'Degrades', not 'cannot': the score is identically 0 by")
        print(f"    construction only at cohort 1, which is "
              f"{100 * _c1 / max(1, _call):.1f}% of scored")
        print("    client-rounds (measured above). At cohorts 2-4 BVD")
        print("    produces a real ordering and is merely poor.")
        print("    This matters operationally because cohorts 1-4 are")
        print(f"    {100 * _c14 / max(1, _call):.1f}% of all BVD-scored "
              f"client-rounds under this")
        print("    schedule.")
        print("    SETTLED 2026-12-29, and it went the other way: the")
        print("    experiment named here as 'not ruled out' was run.")
        print("    bvd_reference_all_sampled widens the reference set to")
        print("    every returned client, and BVD's AUC at cohort >= 1")
        print("    goes 0.6458 -> 0.9108 (+0.2650, 10/10 seeds,")
        print("    p = 0.0020) -- repaired BVD then BEATS KeTS at every")
        print("    stratum. So this IS a fixable implementation defect,")
        print("    not a property of spatial detection. Run this with")
        print("    --refall to see block [5d] and the cohort-10 placebo.")
    elif _survives:
        print("    IT SURVIVES at cohort >= 5, so the advantage is not an")
        print("    artefact of BVD's unflaggable rows.")

    # ---- 5d. the reference-set repair -----------------------------------
    # The one experiment that separates "spatial detection needs a cohort"
    # from "this implementation starved its own reference set".
    # bvd_reference_all_sampled widens BVD's reference centre from the
    # VERIFIED cohort to every RETURNED client; only verified clients are
    # still scored and flagged.
    if refall:
        print()
        print("[5d] REPAIR: does BVD recover when its reference set is wide?")
        _re_cells = dict(KETS_CELLS, refall=True)
        _re_docs = VC.load(**_re_cells)
        print(f"    wide-reference arm: {len(_re_docs)} cells, seeds "
              f"{seed_list(_re_docs)}")
        if not _re_docs:
            # FAILURE PATH FIRST. Nobody has run this yet, and the block
            # must say so rather than render an empty arm as a measured
            # zero. That is the exact defect an external review caught in
            # `_survives` above, so it is written for it here before the
            # arm exists.
            print("    NOT RUN YET. No cells matched "
                  f"{_re_cells}.")
            print("    This is NOT evidence that the repair fails, and NOT")
            print("    evidence that it works. The question is unanswered.")
            print("    To answer it:")
            _dose_arg = "" if dose is None else f" --dose {dose:g}"
            print(f"      python3.13 experiments/preflight_kets.py"
                  f"{_dose_arg} --refall")
            print("    then run the command it prints (measured 11.2 h for")
            print("    10 cells) and re-run this with --refall.")
        else:
            _wide = cohort_table(_re_docs)
            print()
            print("    BVD's own cohort gradient, narrow vs wide reference.")
            print("    Paired by SEED, not by client-round: the flag changes")
            print("    which clients are flagged, so trust and aggregation")
            print("    diverge and the two arms do NOT contain the same")
            print("    rows. Row counts are printed for both so a change in")
            print("    coverage cannot be mistaken for a change in skill.")
            for _line in repair_report(_table, _wide, n_seeds=len(_re_docs)):
                print(_line)
            # THE DECISIVE CHECK, and it carries its own placebo.
            # Exact cohort sizes hold the mix fixed; at cohort 10 the two
            # arms' reference sets are the SAME set by construction, so a
            # real scoring effect must vanish there. If it does not, the
            # comparison is measuring something other than the reference
            # set and nothing above can be read as a repair.
            print()
            print("    BVD by EXACT cohort size (mix held fixed), and the")
            print("    cohort-10 PLACEBO where both arms' reference sets are")
            print("    identical by construction:")
            print(f"    {'cohort':>7} {'narrow':>8} {'wide':>8} {'gain':>8} "
                  f"{'rows n/w':>13}")
            _en = exact_cohort_auc(kets_docs)
            _ew = exact_cohort_auc(_re_docs)
            for _sz in sorted(set(_en) & set(_ew)):
                _mark = "   <- placebo" if _sz == 10 else ""
                print(f"    {_sz:>7} {_en[_sz][0]:>8.4f} {_ew[_sz][0]:>8.4f} "
                      f"{_ew[_sz][0] - _en[_sz][0]:>+8.4f} "
                      f"{str(_en[_sz][1]) + '/' + str(_ew[_sz][1]):>13}"
                      f"{_mark}")
            if 10 in _en and 10 in _ew:
                _pl = _ew[10][0] - _en[10][0]
                print()
                if abs(_pl) < 0.05:
                    print(f"    PLACEBO PASSES: {_pl:+.4f} at cohort 10, where")
                    print("    the flag changes nothing. So the gain at small")
                    print("    cohorts is the reference set, not a difference")
                    print("    between the two runs at large.")
                else:
                    print(f"    PLACEBO FAILS: {_pl:+.4f} at cohort 10, where")
                    print("    the flag cannot act. Something OTHER than the")
                    print("    reference set differs between these arms; do")
                    print("    not read the rows above as a repair.")
            else:
                print()
                print("    PLACEBO NOT AVAILABLE: no cohort-10 rows in one")
                print("    arm. The mix-free evidence above is weaker without")
                print("    it.")

    # ---- 6. the verdict, DERIVED -----------------------------------------
    # Derived from the test, never a hardcoded threshold: this repo has
    # twice shipped a printed verdict its own output contradicted
    # (DETECTOR_LIMITS.md corrections 13 and 23).
    print()
    print("[6] what this says about the thesis")
    print(f"    VERDICT IS DRIVEN BY `kets_d`, the paper's own composite,")
    print(f"    because B12 registered the gap stratum but NOT a score.")
    print(f"    Reporting the best of three would be selection after the")
    print(f"    fact. All three tests are printed above.")
    best_pooled = max(primary.values())
    print(f"    best KeTS pooled AUC at gap 1 : {best_pooled:.4f} "
          f"(exploratory)")
    if dose is None:
        print(f"    BVD pooled AUC (published)    : {ANCHOR_BVD_AUC:.4f}")
    else:
        _bp2, _bn2 = [], []
        for _dc in kets_docs:
            for _k, (_z, _ia) in bvd_scores(_dc).items():
                (_bp2 if _ia else _bn2).append(_z)
        print(f"    BVD pooled AUC on THESE cells : {auc(_bp2, _bn2):.4f}")
        print(f"    (NOT the published 0.5151, which is a z = 1 figure --")
        print(f"     comparing a z = 10 KeTS number to it is a dose")
        print(f"     mismatch, which an earlier version of this block did.)")
    if pval >= floor and floor >= 0.05:
        print("    UNTESTABLE: p sits at or above its own floor, so the")
        print("    test could not have returned a significant answer. This")
        print("    is NOT a null.")
    elif pval < 0.05:
        if mean_d > 0 and _survives:
            print(f"    ESTABLISHED, and it goes AGAINST the corollary: the")
            print(f"    temporal signal separates better than BVD by "
                  f"{mean_d:+.4f} AUC, p = {pval:.4f} at a floor of "
                  f"{floor:.4f}, AND it survives restricting to rounds")
            print("    where BVD had peers (see [5c]).")
            print("    The detector ceiling is NOT intrinsic to this attack.")
        elif mean_d > 0:
            print(f"    QUALIFIED. Over all scored rows the temporal signal")
            print(f"    leads by {mean_d:+.4f} AUC at p = {pval:.4f}, but "
                  f"[5c] shows that")
            print("    advantage CONVERGES once BVD has at least 5 peers.")
            print("    So the honest claim is 'KeTS scores where BVD is")
            print("    STARVED of peers' -- not 'temporal beats spatial',")
            print("    and not 'where BVD structurally cannot', which this")
            print("    block printed until an external review showed BVD's")
            print("    score is 0 by construction only at cohort 1:")
            print(f"    {_pc(_c1):.1f}% of scored client-rounds, measured "
                  f"above, not the bulk.")
            print("    Under a rationing schedule that is still an")
            print("    operational advantage -- small cohorts are common --")
            print("    but it does not overturn the corollary.")
        else:
            print(f"    ESTABLISHED: BVD separates BETTER than the temporal")
            print(f"    signal ({mean_d:+.4f} AUC, p = {pval:.4f}).")
    else:
        print(f"    GENUINE NULL: p = {pval:.4f} against a floor of "
              f"{floor:.4f}, so the test COULD have found a difference and")
        print("    did not. Two orthogonal detectors, neither separating.")
        print("    That STRENGTHENS the corollary -- the ceiling is the")
        print("    detector, and a second one does not lift it. It does NOT")
        print("    show no detector can: the dose curve reaches 0.9881 at")
        print("    z = 10, so the signal is there and both statistics miss")
        print("    it at this amplitude.")
        print()
        print("    QUALIFIED 2026-12-29, RESOLVED 2027-01-01 at 10 seeds:")
        print("    both detectors here are measured in the PUBLISHED BVD")
        print("    configuration, which the reference-set repair has since")
        print("    shown was starving BVD of peers. The 3-seed reading of")
        print("    that repair (pooled 0.5960 vs 0.5151) was UNTESTABLE --")
        print("    a floor of 0.2500 -- and it DID NOT SURVIVE the full")
        print("    sample. At 10 seeds the repair delivers nothing at this")
        print("    dose: budget-matched -0.0013, 5/10 seeds, p = 0.9238 at")
        print("    a floor of 0.0020 (TODO item 6, CLOSED; reproduce with")
        print("    verify_detector_cohort.py --arm-contrast). So BOTH")
        print("    statements now hold: a second detector does not lift")
        print("    the ceiling, AND the ceiling is where we measured it.")
        print("    Note the contrast with z = 10, where the same repair")
        print("    DOES lift BVD, 0.6458 -> 0.9108 (+0.2650, 10/10 seeds,")
        print("    p = 0.0020, block [5d] under --dose 10 --refall). The")
        print("    repair works; at z = 1 there is nothing for it to win.")

    print()
    if bad:
        print(f"FAILED: {bad} check(s). Do not quote these numbers.")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description="Score KeTS against BVD.")
    _ap.add_argument("--dose", type=float, default=None, metavar="Z",
                     help="Score a higher-dose arm instead of the campaign "
                          "dose. Both detectors move to that dose.")
    _ap.add_argument("--refall", action="store_true",
                     help="Also run [5d]: BVD's cohort gradient with a WIDE "
                          "reference set (bvd_reference_all_sampled) beside "
                          "the narrow one, paired by seed. This is the test "
                          "that separates 'spatial detection needs a cohort' "
                          "from 'this implementation starved its own "
                          "reference set'. Prints NOT RUN YET, not a verdict, "
                          "if the wide arm does not exist.")
    _args = _ap.parse_args()
    sys.exit(main(dose=_args.dose, refall=_args.refall))
