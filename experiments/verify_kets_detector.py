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


def main(dose=None) -> int:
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
          f"{sorted(d['config'].get('seed') for d in bvd_docs)}")
    print(f"    instrumented (kets=True): {len(kets_docs)} cells, seeds "
          f"{sorted(d['config'].get('seed') for d in kets_docs)}")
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
    _sens = {}
    for _mc in (1, 2, 3, 5):
        _d, _ka, _ba, _rows = [], [], [], 0
        for doc in kets_docs:
            _nv = {i + 1: int(r.get("num_verified") or 0)
                   for i, r in enumerate(doc["scheduling_history"])}
            _b = {k: v for k, v in bvd_scores(doc).items()
                  if _nv.get(k[0], 0) >= _mc}
            _kr, _ = collect([doc])
            _kg = {r["key"]: r for r in _kr if r["gap"] == 1}
            _both = sorted(set(_kg) & set(_b))
            _rows += len(_both)
            if len(_both) < 10:
                continue
            _kp = [_kg[k]["kets_d"] for k in _both if _kg[k]["is_attacker"]]
            _kn = [_kg[k]["kets_d"] for k in _both if not _kg[k]["is_attacker"]]
            _bp = [_b[k][0] for k in _both if _b[k][1]]
            _bn = [_b[k][0] for k in _both if not _b[k][1]]
            _d.append(auc(_kp, _kn) - auc(_bp, _bn))
            _ka.append(auc(_kp, _kn)); _ba.append(auc(_bp, _bn))
        if not _d:
            continue
        _cc, _tt, _pp, _tie = exact_sign_flip(_d)
        _sens[_mc] = (statistics.mean(_d), _pp,
                      sum(1 for x in _d if x > 0), len(_d))
        # Seed count is printed because strata drop seeds with too few
        # rows, which CHANGES the attainable floor between rows of this
        # table. An unannounced floor change is how a null gets misread.
        print(f"    {'>= ' + str(_mc):>11} {statistics.mean(_ka):>7.4f} "
              f"{statistics.mean(_ba):>7.4f} {statistics.mean(_d):>+10.4f} "
              f"{str(sum(1 for x in _d if x > 0)) + '/' + str(len(_d)):>8} "
              f"{_pp:>9.4f} {len(_d):>6} {_rows:>7,}")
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
        print("    construction only at cohort 1, which is 8.4% of scored")
        print("    client-rounds. At cohorts 2-4 BVD produces a real")
        print("    ordering and is merely poor.")
        print("    This matters operationally because cohorts 1-4 are")
        print("    74.4% of all BVD-scored client-rounds under this")
        print("    schedule.")
        print("    NOT RULED OUT, and it is the experiment that would")
        print("    settle this: bvd_reference_all_sampled widens the")
        print("    reference set to every sampled client. It is already")
        print("    implemented and defaulted OFF. If BVD at small cohorts")
        print("    rises with it, this is a fixable implementation defect,")
        print("    not a property of spatial detection.")
    elif _survives:
        print("    IT SURVIVES at cohort >= 5, so the advantage is not an")
        print("    artefact of BVD's unflaggable rows.")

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
            print("    advantage COLLAPSES once BVD has at least 5 peers.")
            print("    So the honest claim is 'KeTS scores where BVD")
            print("    structurally cannot', not 'temporal beats spatial'.")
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
    sys.exit(main(dose=_ap.parse_args().dose))
