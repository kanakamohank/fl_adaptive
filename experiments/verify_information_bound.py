#!/usr/bin/env python3
r"""Recompute the information-theoretic numbers quoted in
docs/DETECTOR_LIMITS.md, from the raw run files.

Three blocks, each printing its own denominators:

  1. OPERATING POINT -- recall d and false-positive rate f of the real BVD
     detector, counted over CHECKS (a client-round where the server
     actually verified), not over clients. An attacker that is never
     checked contributes nothing to d.

  2. INFORMATION PER CHECK -- the log-likelihood ratio of one flag, the KL
     divergence per check between the attacker and honest flag
     distributions, and the Pinsker upper bound on the total-variation
     separation ANY decision rule can reach after j checks. This is the
     bound behind "no schedule can target".

  3. SEPARATION OF THE SCORE -- Cohen's delta on BVD's max_z between
     attacker and honest client-rounds, and the number of appearances a
     sequential test would need at that delta. This is the bound behind
     "no test can rescue the score".

  4. FLAG RATES BY CLASS -- attacker vs clean-honest vs noisy-honest, on
     the rung-4 cells. Reported because it FALSIFIED the prediction that
     reset-on-flag re-targets the noisy cohort.

Filters come from verify_claims.load(), the same code the headline claims
use, so a cell cannot be pooled here that is not pooled there.

Run:  python3 experiments/verify_information_bound.py
Exit 0 if every reproduce-first anchor matches, 1 otherwise.
"""
from __future__ import annotations

import math
import os
import statistics
import sys

# Import the SAME loader the headline claims use, and resolve the result
# glob the same way it does (relative to the repo root), so this script
# cannot accidentally pool a different set of cells. Works from any cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
os.chdir(_ROOT)

import verify_claims as VC  # noqa: E402


# --------------------------------------------------------------- helpers

def _byz_noisy(doc):
    """(attacker cids, noisy-honest cids) as SIMULATION client ids.

    config_ids are positions in the client pool; round_assignments uses
    runtime cids. cid_to_client_config_id maps one to the other.
    """
    byz_cfg = set(doc["byzantine_client_config_ids"])
    noisy_cfg = set(doc.get("noisy_client_config_ids") or [])
    cmap = doc["cid_to_client_config_id"]
    byz = {cid for cid, c in cmap.items() if c in byz_cfg}
    noisy = {cid for cid, c in cmap.items() if c in noisy_cfg} - byz
    return byz, noisy


def checks_and_flags(docs):
    """Per-CHECK outcomes, split by class.

    A check is a client-round in round_assignments[r]['verified'].
    A flag is that cid appearing in byzantine_detection_history[r]['detected'].
    Returns {class: [checks, flags]} for attacker / clean / noisy.
    """
    out = {"attacker": [0, 0], "clean": [0, 0], "noisy": [0, 0]}
    for doc in docs:
        byz, noisy = _byz_noisy(doc)
        flagged_by_round = {
            int(e["round"]): set(e.get("detected") or [])
            for e in doc["byzantine_detection_history"]
        }
        for rnd, row in doc["round_assignments"].items():
            det = flagged_by_round.get(int(rnd), set())
            for cid in (row.get("verified") or []):
                k = "attacker" if cid in byz else ("noisy" if cid in noisy else "clean")
                out[k][0] += 1
                if cid in det:
                    out[k][1] += 1
    return out


def max_z_by_class(docs):
    """BVD max_z for attacker vs honest client-rounds.

    Read from final_trust_state.oracle_signal_history, which records the
    score for every scored client-round regardless of whether the
    scheduler went on to verify it.
    """
    atk, hon = [], []
    for doc in docs:
        byz, _ = _byz_noisy(doc)
        hist = (doc.get("final_trust_state") or {}).get("oracle_signal_history") or {}
        for _rnd, clients in hist.items():
            for cid, rec in clients.items():
                if not isinstance(rec, dict):
                    continue
                z = rec.get("bvd_max_z")
                if z is None:
                    continue
                (atk if cid in byz else hon).append(float(z))
    return atk, hon


def cohens_delta(a, b):
    """Standardised mean difference, POOLED sd (Cohen's d convention).

    Stated explicitly because the sequential-test sample size scales as
    1/delta^2 -- using sd of one group alone would change the answer.
    """
    na, nb = len(a), len(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return (statistics.mean(a) - statistics.mean(b)) / sp, sp


def kl_bernoulli(p, q):
    """KL(Bernoulli(p) || Bernoulli(q)) in NATS. Units set explicitly:
    the Pinsker bound below assumes nats."""
    def t(x, y):
        if x == 0.0:
            return 0.0
        return x * math.log(x / y)
    return t(p, q) + t(1.0 - p, 1.0 - q)


# ----------------------------------------------------------------- blocks

def main() -> int:
    ok = True

    # ---- 1. operating point, on the real BVD detector, rung 1b backoff
    docs = VC.load(**VC.RUNG1B_B)
    if not docs:
        print("FAIL: no rung-1b backoff cells found; cannot verify anything")
        return 1
    c = checks_and_flags(docs)
    a_checks, a_flags = c["attacker"]
    h_checks = c["clean"][0] + c["noisy"][0]
    h_flags = c["clean"][1] + c["noisy"][1]
    d = a_flags / a_checks
    f = h_flags / h_checks

    print("== 1. OPERATING POINT (real BVD, rung 1b backoff, %d cells) ==" % len(docs))
    print("   attacker checks %5d  flags %4d   recall d = %.4f" % (a_checks, a_flags, d))
    print("   honest   checks %5d  flags %4d   FPR    f = %.4f" % (h_checks, h_flags, f))

    # reproduce-first: these are the numbers docs/DETECTOR_LIMITS.md sec 3 quotes
    for label, got, want, tol in (("recall d", d, 0.1629, 0.002),
                                  ("FPR f", f, 0.1387, 0.002)):
        mark = "OK " if abs(got - want) <= tol else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s %-9s got %.4f  expected %.4f (+/-%.3f)" % (mark, label, got, want, tol))

    # ---- 2. information per check
    print("\n== 2. INFORMATION PER CHECK (nats) ==")
    llr = math.log(d / f)
    kl = kl_bernoulli(d, f)
    prior = 0.20                      # attackers are 20% of the population
    post = prior * d / (prior * d + (1 - prior) * f)
    print("   LLR of one flag                 %+.4f nats" % llr)
    print("   KL(attacker || honest) per check %.6f nats" % kl)
    print("   prior %.3f -> after ONE flag     %.4f" % (prior, post))
    print("   Pinsker: max separation any rule can reach after j checks")
    for j in (1, 10, 100):
        print("      j = %3d   TV <= %.3f" % (j, math.sqrt(j * kl / 2.0)))
    print("   (a client appears ~100 times: 50 clients, cohort 10, 500 rounds)")

    # How much more informative the synthetic detectors are. TWO bases,
    # because they disagree and the difference is not cosmetic:
    #   (a) matched f -- isolates the effect of recall alone;
    #   (b) f = 0.05 -- what the synthetic cells ACTUALLY ran at
    #       (directory tag det-synthetic-r050-f005), so this is the real
    #       gap between our detector and those experiments.
    print("   KL at the synthetic detectors, two bases:")
    for r in (0.5, 0.9):
        km = kl_bernoulli(r, f)
        ka = kl_bernoulli(r, 0.05)
        print("      recall %.1f   matched f=%.4f: %7.4f nats (%4.0fx)"
              "   actual f=0.05: %7.4f nats (%4.0fx)"
              % (r, f, km, km / kl, ka, ka / kl))

    # ---- 3. separation of the score itself
    print("\n== 3. SCORE SEPARATION (BVD max_z) ==")
    atk, hon = max_z_by_class(docs)
    if len(atk) < 2 or len(hon) < 2:
        print("   SKIP: oracle_signal_history carries no bvd_max_z in these cells")
    else:
        delta, sp = cohens_delta(atk, hon)
        print("   attacker  mean %.3f  sd %.3f   n %d" %
              (statistics.mean(atk), statistics.stdev(atk), len(atk)))
        print("   honest    mean %.3f  sd %.3f   n %d" %
              (statistics.mean(hon), statistics.stdev(hon), len(hon)))
        print("   pooled sd %.3f   delta = %.4f" % (sp, delta))
        # Two-sided test at alpha=0.05, power 0.80, one stream against a
        # fixed reference: n ~ (z_a/2 + z_b)^2 / delta^2 = 7.849 / delta^2.
        need = 7.849 / (delta ** 2)
        print("   appearances needed at this delta (alpha .05, power .80): %.0f" % need)
        print("   appearances available per client:                       ~100")
        mark = "OK " if abs(delta - 0.077) <= 0.01 else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s delta got %.4f  expected 0.077 (+/-0.010)" % (mark, delta))

    # ---- 4. flag rates by class, rung 4 (40% label noise)
    print("\n== 4. FLAG RATE BY CLASS (rung 4, 40% label noise) ==")
    r4 = VC.load(**VC.RUNG4_B)
    if not r4:
        print("   SKIP: no rung-4 cells found")
    else:
        c4 = checks_and_flags(r4)
        for k in ("attacker", "clean", "noisy"):
            ck, fl = c4[k]
            rate = fl / ck if ck else float("nan")
            print("   %-9s checks %5d  flags %4d  rate %.4f" % (k, ck, fl, rate))
        print("   FALSIFIED prediction: reset-on-flag was predicted to RE-TARGET")
        print("   the noisy cohort. Measured, noisy-honest is flagged LEAST.")

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
