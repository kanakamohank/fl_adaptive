#!/usr/bin/env python3
"""Recompute every headline number in docs/ONE_PAGER.md from the raw runs.

WHY THIS EXISTS. Across this campaign the analysis errors were not
arithmetic slips; every one of them was a DEFINITION error -- a number
computed on a basis that did not match the thing it was compared against:

  * an arm-wide cost rate compared to a model of the backoff rule only
    (the fixed-rate arm scored the same on it, so it measured nothing);
  * attacker catches compared to the all-client check mix, a denominator
    84% composed of clients that can never be caught;
  * small_loss_fraction measured when the configured signal was
    pretrain_loss_var;
  * an idealised backoff delay compared to a fixed rate funded at
    backoff's realised -- and 56% larger -- budget;
  * a grouping key missing theta_low, noise and the rescale window, which
    merged two different experiments into one arm;
  * mean streak inferred as 1/p - 1 when p is averaged over appearances.

None of these is caught by a unit test, because each component was
correct in isolation. They are caught by recomputing the published number
from the raw data, with the basis written down. That is all this does.

Every claim names: where the number lives in the one-pager, the files it
comes from, the filter that selects them, and the exact denominator. A
claim that cannot be expressed that way does not belong in the document.

Run:  python3 -I experiments/verify_claims.py
Exit: 0 if every claim reproduces within tolerance, 1 otherwise.
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cell_identity import attack_tag  # noqa: E402

GLOB = "results/long500/**/pipeline_results.json"


def cell_key(doc):
    """The filter identity of one cell: the fields `load` matches on.

    Split out of `load` so the identity can be CACHED. `load` used to parse
    every file in the tree to read this handful of config fields and then
    return the few that matched -- 135 parses to return 10, on every call.
    The fields and their defaults are unchanged; moving them here must not
    change which cells any filter selects, and a test asserts that over the
    whole tree for every published filter.
    """
    cfg, tavs = doc["config"], doc["config"]["tavs_config"]
    return {
            "policy": tavs["verification_policy"],
            "s": tavs.get("backoff_s"),
            "p": tavs.get("uniform_verify_p"),
            "tlow": float(tavs.get("theta_low", 0.3)),
            "noise": float(cfg.get("label_noise_client_fraction") or 0.0),
            "rs_hi": float(tavs.get("pretrain_loss_var_rescale_hi", 3.0)),
            "detector": str(tavs.get("detector_mode") or "bvd"),
            # Recall too: two synthetic cells at different recalls are
            # different experiments. Leaving it out pooled the recall-0.5
            # cells into the Result 5 claims the moment they landed, which
            # is what this file exists to catch.
            "det_recall": float(tavs.get("synthetic_detector_recall", 1.0)),
            # Whether attackers exist. A no-attack control shares every other
            # setting with its attacked arm by construction, so without this
            # the control widens RUNG1B_B from 7 docs to 10 and shifts every
            # claim computed from it -- the attacker budget share worst, from
            # 0.2001 toward 0.14, because the honest denominator grows while
            # the attacker numerator cannot.
            "byz": float(cfg.get("byzantine_fraction") or 0.0),
            # Whether BVD's reference centre came from all sampled clients.
            # This is a DIFFERENT DETECTOR. Without it the repaired
            # validation cell pooled into RUNG1B_B and the arm reported
            # seeds [1, 1, 2, 3, ...] -- 11 cells across two detectors.
            "refall": bool(tavs.get("bvd_reference_all_sampled", False)),
            # WHICH ATTACK. Every filter constant below pins this, because
            # without it the first sign_flip cell to land would widen every
            # ALIE claim silently -- the cells differ in no other key. The
            # canonical definition (including "no attackers means no attack")
            # is cell_identity.py, shared with analyse_long500.py and
            # long500_gate.py so the three cannot drift apart again.
            "atk": attack_tag(cfg),
            # Whether the KeTS temporal signal was logged. The instrumented
            # cells share EVERY other key with the published arm -- that is
            # the point of them, so the head-to-head is paired -- so without
            # this field they pool in silently. When the first ten landed on
            # 2026-12-27 RUNG1B_B went from 10 cells to 20, seeds
            # [1, 1, 2, 2, ...], and every pooled number moved: the detector
            # AUC read 0.5160 against the anchored 0.5151.
            #
            # DEFAULT FALSE below, so every existing filter constant keeps
            # selecting exactly the cells it selected before and no
            # published number changes. Ask for kets=True to get them.
            #
            # This is the same bug shape as `atk` and `refall` above, now
            # the third time: a new setting threaded into the runner and the
            # directory tag but not into the analysis filter. The directory
            # tag protects --skip-completed; it does NOT protect the
            # filters, because they read the config, not the path.
            "kets": bool(tavs.get("log_kets_temporal", False)),
            # THE FIXED-RATE ARM'S TRUST FLOOR. `--uniform-apply-trust-floor`
            # gives the uniform comparator the same theta_low floor backoff
            # has. It changes WHO the comparator verifies, so a uniform arm
            # with the floor and one without are different experiments --
            # and until 2027-01-02 they shared a cell_key, so a later arm
            # would have pooled silently into an earlier one's numbers.
            #
            # Added BEFORE any cell with it exists, found while smoke-testing
            # docs/PLAN_Z10_SCHEDULING_ARM.md's command. That makes it the
            # FIRST of these five caught before the data landed: `atk`,
            # `refall`, `kets` and `z` were all found afterwards, and the
            # first three had already moved a published number.
            #
            # DEFAULT FALSE below and in `load`, so every existing filter
            # constant keeps selecting exactly the cells it selected before.
            # It is meaningful only with policy="uniform"; a backoff cell
            # carries False and the field is inert there.
            "unif_tlow": bool(tavs.get("uniform_apply_trust_floor", False)),
            # ATTACK DOSE. For ALIE this is z in u = delta - z * sigma_hat,
            # i.e. how many of the client's OWN per-coordinate standard
            # deviations the poison is worth. It changes the attack's
            # amplitude by an order of magnitude and nothing else, so a
            # z = 5 cell shares every other key with the z = 1 campaign.
            #
            # Added 2026-12-27 BEFORE any higher-dose cell exists, because
            # this is the same bug shape as `kets`, `atk` and `refall` --
            # and the previous three were all found AFTER the data landed
            # and had already moved a published number. The directory tag
            # does separate these (`ai-50`), but the tag protects
            # --skip-completed; the filters read the config, not the path.
            #
            # DEFAULT 1.0 below, the campaign's dose, so every existing
            # filter constant keeps selecting exactly what it selected.
        "z": float((cfg.get("attack_intensities") or [1.0])[0]),
    }


# ---------------------------------------------------------------- index
#
# WHY. `load` is called a few dozen times by the analysis scripts and the
# tests, and each call parsed all 135 long500 files (1.8 GB, ~86 ms each)
# to read each one's tiny `config` and then return the ~10 that matched.
# That is 13.5x more parsing than the answer needs, and it was measured as
# 84% of the whole test suite's runtime (1,509 s of 1,787 s).
#
# The index stores ONLY each file's cell_key, keyed by path, and is
# revalidated per file by size and mtime, so a re-run or a new cell is
# picked up. Matching cells are then parsed in full as before; the rest are
# never opened.
#
# THE DANGER, and what guards it. If a new filter field is added to
# cell_key -- which has happened four times (`atk`, `refall`, `kets`, `z`)
# -- every cached key would be missing it, and `load` would silently select
# the wrong cells. That is this repo's worst bug class. So the index stores
# a FINGERPRINT of cell_key's own source plus `attack_tag`'s, and any change
# to either discards the whole index. Set FL_NO_CELL_INDEX=1 to bypass.
_INDEX_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".cache", "cell_index.json")
_INDEX = None


def _fingerprint():
    """Identity of the key-computation code itself."""
    import hashlib
    import inspect
    h = hashlib.sha256()
    for fn in (cell_key, attack_tag):
        try:
            h.update(inspect.getsource(fn).encode())
        except OSError:                       # pragma: no cover
            return "unknown"                  # -> never matches -> no cache
    h.update(GLOB.encode())
    return h.hexdigest()


def _index():
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    fp = _fingerprint()
    try:
        with open(_INDEX_PATH) as f:
            blob = json.load(f)
        _INDEX = blob["cells"] if blob.get("fingerprint") == fp else {}
    except (OSError, ValueError, KeyError, TypeError):
        _INDEX = {}
    return _INDEX


def _save_index():
    try:
        os.makedirs(os.path.dirname(_INDEX_PATH), exist_ok=True)
        # PER-PROCESS temp name. This was a fixed ".tmp", which is atomic
        # for ONE writer and corrupting for several: under `pytest -n 4`
        # four workers open the same path, interleave their writes, and
        # each then os.replace()s whatever the file happens to hold onto
        # the real index. The next read gets a truncated or spliced JSON
        # and either throws or -- worse -- parses as a short index, which
        # silently drops cells from every claim. Found when enabling
        # xdist on 2026-12-30, before it ran, not after.
        tmp = f"{_INDEX_PATH}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump({"fingerprint": _fingerprint(), "cells": _INDEX}, f)
        os.replace(tmp, _INDEX_PATH)          # atomic: never a half file
    except OSError:                           # pragma: no cover
        pass                                  # a cache that cannot be written
                                              # is not an error


def load(**want):
    """Cells matching an exact configuration. Every filter is explicit:
    a claim that does not state its filter cannot be checked."""
    # Fields the caller did not pin take their DEFAULT, not "any value".
    # Three such fields: `kets` (unpinned means the pre-instrumentation
    # cells), `z` (unpinned means the campaign's dose of 1.0) and
    # `unif_tlow` (unpinned means a pure fixed-rate comparator). Every
    # published claim was computed from those defaults, so leaving a filter
    # alone must keep selecting exactly the same cells.
    want = dict(want)
    want.setdefault("kets", False)
    want.setdefault("z", 1.0)
    want.setdefault("unif_tlow", False)

    use_index = not os.environ.get("FL_NO_CELL_INDEX")
    idx = _index() if use_index else {}
    dirty = False
    out = []
    for path in sorted(glob.glob(GLOB, recursive=True)):
        got = None
        if use_index:
            try:
                st = os.stat(path)
            except OSError:
                continue
            ent = idx.get(path)
            if (ent and ent.get("size") == st.st_size
                    and ent.get("mtime_ns") == st.st_mtime_ns):
                got = ent["key"]
        if got is None:
            doc = json.load(open(path))
            got = cell_key(doc)
            if use_index:
                idx[path] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                             "key": got}
                dirty = True
        if all(abs(got[k] - v) < 1e-6 if isinstance(v, float) else got[k] == v
               for k, v in want.items()):
            # Parse in full ONLY for a cell the caller actually gets.
            out.append(json.load(open(path)))
    if dirty:
        _save_index()
    return out


def cost(doc):
    """Verified over DECIDED client-rounds: num_verified + num_promoted,
    matching pilot_skip_comparison.py:640-643. NOT cohort_size."""
    s = doc["scheduling_history"]
    v = sum(r["num_verified"] for r in s)
    p = sum(r["num_promoted"] for r in s)
    return v / (v + p)


def roll_rate(doc):
    """P(verify | the client reached the backoff roll). Decoy is the roll
    path; bootstrap and the theta_low floor add to V before it."""
    s = doc["scheduling_history"]
    d = sum(r["num_decoys"] for r in s)
    p = sum(r["num_promoted"] for r in s)
    return d / (d + p)


def caught(docs):
    """Attackers ever flagged, over ALL attackers -- censored included."""
    f = n = 0
    for doc in docs:
        per = doc["detection_delay"]["per_client"]
        n += len(per)
        f += sum(1 for c in per.values() if c.get("flagged"))
    return f, n


def hazard(docs):
    """Flags over attacker-appearances AT RISK. The denominator is exposure,
    not attacker count, so an arm that leaves attackers uncaught is not
    rewarded by having fewer of them to average over."""
    f = e = 0
    for doc in docs:
        for c in doc["detection_delay"]["per_client"].values():
            f += 1 if c.get("flagged") else 0
            e += c["exposure_appearances"]
    return f / e


RUNG1B_B = dict(detector="bvd", det_recall=1.0, policy="backoff", tlow=0.0, noise=0.0, rs_hi=20.0, byz=0.2, refall=False, atk="alie")
RUNG1B_U = dict(detector="bvd", det_recall=1.0, policy="uniform", p=0.213, noise=0.0, rs_hi=20.0, byz=0.2, refall=False, atk="alie")
RUNG1_B = dict(detector="bvd", det_recall=1.0, policy="backoff", tlow=0.0, noise=0.0, rs_hi=1.5, byz=0.2, refall=False, atk="alie")
RUNG4_B = dict(detector="bvd", det_recall=1.0, policy="backoff", s=1.0, tlow=0.3, noise=0.4, rs_hi=1.5, byz=0.2, refall=False, atk="alie")
DET_B = dict(policy="backoff", tlow=0.0, noise=0.0, rs_hi=20.0,
             detector="synthetic", det_recall=0.9, byz=0.2, refall=False, atk="alie")
DET_U = dict(policy="uniform", tlow=0.3, noise=0.0, rs_hi=20.0,
             detector="synthetic", det_recall=0.9, byz=0.2, refall=False, atk="alie")
DET5_B = dict(policy="backoff", tlow=0.0, noise=0.0, rs_hi=20.0,
              detector="synthetic", det_recall=0.5, byz=0.2, refall=False, atk="alie")
DET5_U = dict(policy="uniform", tlow=0.3, noise=0.0, rs_hi=20.0,
              detector="synthetic", det_recall=0.5, byz=0.2, refall=False, atk="alie")
# Recall 0.3: the rung BETWEEN real BVD (~0.16) and the recall-0.5 point
# where the sign changed. It is the test of whether that single
# significant result sits on a trend or stands alone.
DET3_B = dict(policy="backoff", tlow=0.0, noise=0.0, rs_hi=20.0,
              detector="synthetic", det_recall=0.3, byz=0.2, refall=False, atk="alie")
DET3_U = dict(policy="uniform", tlow=0.3, noise=0.0, rs_hi=20.0,
              detector="synthetic", det_recall=0.3, byz=0.2, refall=False, atk="alie")
# SIGN_FLIP: the same real-BVD rung-1b comparison against an attack that
# demonstrably hurts. ALIE costs -0.0171 accuracy and could not be shown to
# make the schedule matter (verify_damage_before_detection.py); this arm
# exists to test the same question against a consequential adversary.
# Landed 2026-12-23, 3 seeds per arm.
SIGNFLIP_B = dict(policy="backoff", tlow=0.0, noise=0.0, rs_hi=20.0,
                  detector="bvd", det_recall=1.0, byz=0.2, refall=False,
                  atk="sign_flip")
SIGNFLIP_U = dict(policy="uniform", tlow=0.3, noise=0.0, rs_hi=20.0,
                  detector="bvd", det_recall=1.0, byz=0.2, refall=False,
                  atk="sign_flip")

# THE CAMPAIGN'S PAIRED ARMS, DEFINED ONCE. Three scripts used to carry
# their own copy of this list, and adding the sign_flip arm reached two of
# them -- so the figures silently dropped a whole arm while every anchor
# still passed. That is the same bug shape as the grouping fields (13
# instances), one level up: not a missing FIELD but a missing ARM.
# Every script that iterates the campaign imports THIS tuple;
# src/tests/test_attack_type_plumbing.py asserts they share the object.
CAMPAIGN_ARMS = (
    ("real BVD", RUNG1B_B, RUNG1B_U),
    ("recall 0.3", DET3_B, DET3_U),
    ("recall 0.5", DET5_B, DET5_U),
    ("recall 0.9", DET_B, DET_U),
    ("sign_flip", SIGNFLIP_B, SIGNFLIP_U),
)


def attacker_budget_share(docs):
    """Attacker share of verified client-rounds. Attackers are 20% of the
    population, so above 0.20 means the schedule concentrates scrutiny."""
    a = h = 0
    for doc in docs:
        byz = set(doc["byzantine_client_config_ids"])
        cmap = doc["cid_to_client_config_id"]
        for _rnd, row in doc["round_assignments"].items():
            for cid in (row.get("verified") or []):
                if cmap.get(cid) in byz:
                    a += 1
                else:
                    h += 1
    return a / (a + h) if a + h else float("nan")


def claims():
    """(label, where in the one-pager, expected, tolerance, compute)."""
    return [
        ("rung 1b backoff cost", "4a-bis table", 0.2130, 0.001,
         lambda: statistics.mean(cost(d) for d in load(**RUNG1B_B))),
        ("rung 1b backoff roll-conditional", "4a-bis table", 0.205, 0.002,
         lambda: statistics.mean(roll_rate(d) for d in load(**RUNG1B_B))),
        ("rung 1 backoff roll-conditional", "4a-bis table", 0.780, 0.002,
         lambda: statistics.mean(roll_rate(d) for d in load(**RUNG1_B))),
        ("rung 4 backoff roll-conditional", "4a-bis context", 0.4121, 0.002,
         lambda: statistics.mean(roll_rate(d) for d in load(**RUNG4_B))),
        ("rung 1b uniform cost", "4b table", 0.2194, 0.001,
         lambda: statistics.mean(cost(d) for d in load(**RUNG1B_U))),
        ("rung 1b backoff caught", "4b table", 79, 0,
         lambda: caught(load(**RUNG1B_B))[0]),
        ("rung 1b uniform caught", "4b table", 90, 0,
         lambda: caught(load(**RUNG1B_U))[0]),
        ("rung 1b backoff never caught", "4b table", 21, 0,
         lambda: (lambda f, n: n - f)(*caught(load(**RUNG1B_B)))),
        ("rung 1b uniform never caught", "4b table", 10, 0,
         lambda: (lambda f, n: n - f)(*caught(load(**RUNG1B_U)))),
        ("rung 1b hazard ratio", "4b text", 0.65, 0.02,
         lambda: hazard(load(**RUNG1B_B)) / hazard(load(**RUNG1B_U))),
        ("rung 1b outlier rate (= reset rate)", "4b-bis text", 0.1435, 0.002,
         lambda: (lambda ds: sum(sum(r["num_outliers"] for r in d["scheduling_history"]) for d in ds)
                  / sum(sum(r["num_verified"] for r in d["scheduling_history"]) for d in ds))(
             load(**RUNG1B_B))),
        ("rung 1 outlier rate", "4b-bis text", 0.0149, 0.002,
         lambda: (lambda ds: sum(sum(r["num_outliers"] for r in d["scheduling_history"]) for d in ds)
                  / sum(sum(r["num_verified"] for r in d["scheduling_history"]) for d in ds))(
             load(**RUNG1_B))),
        ("det pair hazard ratio", "Result 5", 0.89, 0.02,
         lambda: hazard(load(**DET_B)) / hazard(load(**DET_U))),
        ("det pair backoff cost", "Result 5", 0.3155, 0.002,
         lambda: statistics.mean(cost(d) for d in load(**DET_B))),
        ("backoff targeting, strong detector", "Result 5a", 0.588, 0.005,
         lambda: attacker_budget_share(load(**DET_B))),
        # SAME QUANTITY as verify_targeting_decomposition.py's "real BVD
        # total" anchor. They disagreed: this one passed 0.1954 at a 0.005
        # tolerance while that one failed it at 0.0005, so two of our own
        # scripts returned opposite verdicts on identical data. Pinned to
        # the same value at the same tolerance. A loose tolerance does not
        # make an anchor forgiving, it makes it blind.
        ("backoff targeting, weak detector", "Result 5a", 0.1954, 0.0005,
         lambda: attacker_budget_share(load(**RUNG1B_B))),
        ("recall-0.5 targeting", "Result 5b", 0.457, 0.005,
         lambda: attacker_budget_share(load(**DET5_B))),
        ("recall-0.5 hazard ratio", "Result 5b", 1.93, 0.03,
         lambda: hazard(load(**DET5_B)) / hazard(load(**DET5_U))),
        ("recall-0.3 backoff cost", "recall sweep", 0.1984, 0.002,
         lambda: statistics.mean(cost(d) for d in load(**DET3_B))),
        ("recall-0.3 uniform cost", "recall sweep", 0.2087, 0.002,
         lambda: statistics.mean(cost(d) for d in load(**DET3_U))),
        ("recall-0.3 hazard ratio", "recall sweep", 1.7103, 0.03,
         lambda: hazard(load(**DET3_B)) / hazard(load(**DET3_U))),
        # n=10. B8 asks whether the PRIMARY endpoint clears on a second
        # adjacent quality. It does not: 2 of 10 seeds move, exact
        # p = 0.5000. But the SECONDARY endpoint reverses sign against
        # real BVD (-6.27 vs +9.10 appearances) and is driven by TIMING
        # (-8.27) not cure (+2.00), which is the opposite of what B3
        # pre-declared. Median delay among caught: 6.0 vs 14.8.
        # NO DUPLICATE ANCHORS. A first version of this block added
        # "... n10" copies of the hazard ratio and both costs, which are the
        # same quantities already anchored above -- two anchors for one
        # number is how two scripts came to return opposite verdicts on
        # 0.1954. The existing anchors were moved to their n=10 values
        # instead. Only genuinely new quantities are added here.
        ("recall-0.3 uniform caught n10", "recall sweep", 100, 0,
         lambda: caught(load(**DET3_U))[0]),
        ("recall-0.3 backoff never caught", "recall sweep", 2, 0,
         lambda: (lambda f, n: n - f)(*caught(load(**DET3_B)))),
        ("recall-0.3 uniform never caught", "recall sweep", 0, 0,
         lambda: (lambda f, n: n - f)(*caught(load(**DET3_U)))),
        ("recall-0.3 targeting", "recall sweep", 0.3445, 0.005,
         lambda: attacker_budget_share(load(**DET3_B))),
        ("rung 4 forced share", "4a-bis text", 0.778, 0.005,
         lambda: 1 - statistics.mean(
             sum(r["num_decoys"] for r in d["scheduling_history"])
             / sum(r["num_verified"] for r in d["scheduling_history"])
             for d in load(**RUNG4_B))),
    ]


def main() -> int:
    rows = claims()
    bad = 0
    print(f"{'claim':<36} {'where':<18} {'expected':>9} {'actual':>9}  ok")
    print("-" * 80)
    for label, where, expected, tol, fn in rows:
        try:
            got = fn()
        except Exception as exc:  # noqa: BLE001
            print(f"{label:<36} {where:<18} {expected:>9} {'ERROR':>9}  "
                  f"{type(exc).__name__}: {exc}")
            bad += 1
            continue
        ok = abs(got - expected) <= tol
        if not ok:
            bad += 1
        gs = f"{got:.4f}" if isinstance(got, float) else str(got)
        es = f"{expected:.4f}" if isinstance(expected, float) else str(expected)
        print(f"{label:<36} {where:<18} {es:>9} {gs:>9}  "
              f"{'ok' if ok else 'MISMATCH'}")
    print("-" * 80)
    if bad:
        print(f"{bad} of {len(rows)} claims do not reproduce. The document is "
              f"wrong, or this file is -- do not publish either until they agree.")
    else:
        print(f"all {len(rows)} claims reproduce from the raw runs.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
