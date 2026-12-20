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
     attacker and honest client-rounds, and the number of checks a
     FIXED-SAMPLE test would need at that delta. This is the bound behind
     "no test can rescue the score". Note two things the block prints for
     itself: the score is only recorded where the client was verified, so
     delta is post-selection; and the fixed-sample constant is the most
     generous of the candidates, so a sequential test needs more, not
     less.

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

import verify_claims as VC  # noqa: E402

# Make the result glob absolute rather than chdir-ing. An os.chdir() at
# import time is never restored, so a caller that imports this module
# (pytest from experiments/, a notebook) would silently have its cwd moved
# and would then read the wrong relative paths.
VC.GLOB = os.path.join(_ROOT, VC.GLOB)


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
    """BVD max_z for attacker vs honest client-rounds, plus its COVERAGE.

    IMPORTANT, and the reason coverage is returned: bvd_max_z is NOT
    recorded for every appearance. BVD needs a cohort of verified peers to
    form its leave-one-out median, so the score exists almost only where
    the scheduler already chose to verify. Measured on the 7 rung-1b
    cells: 7,620 of 35,000 scored records carry bvd_max_z (21.8%), and
    7,456 of those are is_verified -- exactly the check count in block 1.

    So the delta computed from these values is a POST-SELECTION
    separation, conditioned on having been checked. The script must say
    so, and must compare the sample-size requirement against the number of
    SCORED appearances, not against all appearances.
    """
    atk, hon = [], []
    scored = total = verified = 0
    for doc in docs:
        byz, _ = _byz_noisy(doc)
        hist = (doc.get("final_trust_state") or {}).get("oracle_signal_history") or {}
        for _rnd, clients in hist.items():
            for cid, rec in clients.items():
                if not isinstance(rec, dict):
                    continue
                total += 1
                z = rec.get("bvd_max_z")
                if z is None:
                    continue
                scored += 1
                if rec.get("is_verified"):
                    verified += 1
                (atk if cid in byz else hon).append(float(z))
    return atk, hon, dict(total=total, scored=scored, verified=verified)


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
    the Pinsker bound below assumes nats.

    q at 0 or 1 is the failure path that matters: a cell set where no
    honest client was ever flagged gives q = 0, and the divergence is then
    genuinely infinite, not a crash. Return inf so a caller sees "this
    detector is perfectly separating" instead of a ZeroDivisionError.
    """
    def t(x, y):
        if x == 0.0:
            return 0.0
        if y == 0.0:
            return math.inf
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
    # KL is per CHECK, so j must be counted in checks, not appearances.
    # Two reference points, both printed because they bracket the answer:
    #   - checks actually delivered per client under this schedule;
    #   - the ceiling, if every appearance were checked (cost 1.0).
    checks_per_client = (a_checks + h_checks) / (len(docs) * 50.0)
    print("   Pinsker: max separation ANY rule can reach after j CHECKS")
    for j in (1, 10, 100):
        print("      j = %3d   TV <= %.3f" % (j, math.sqrt(j * kl / 2.0)))
    print("   checks per client under this schedule: %.1f  -> TV <= %.3f"
          % (checks_per_client, math.sqrt(checks_per_client * kl / 2.0)))
    print("   ceiling, if EVERY appearance were checked (~100): TV <= %.3f"
          % math.sqrt(100 * kl / 2.0))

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
    atk, hon, cov = max_z_by_class(docs)
    if len(atk) < 2 or len(hon) < 2:
        print("   SKIP: oracle_signal_history carries no bvd_max_z in these cells")
    else:
        delta, sp = cohens_delta(atk, hon)
        frac = cov["scored"] / cov["total"]
        print("   COVERAGE: %d of %d scored records carry bvd_max_z (%.1f%%);"
              % (cov["scored"], cov["total"], 100 * frac))
        print("             %d of those are is_verified. The score exists"
              % cov["verified"])
        print("             almost only where the client was CHECKED, so delta")
        print("             below is a POST-SELECTION separation, not the")
        print("             unconditional one.")
        print("   attacker  mean %.3f  sd %.3f   n %d" %
              (statistics.mean(atk), statistics.stdev(atk), len(atk)))
        print("   honest    mean %.3f  sd %.3f   n %d" %
              (statistics.mean(hon), statistics.stdev(hon), len(hon)))
        print("   pooled sd %.3f   delta = %.4f  (Cohen's d, pooled)" % (sp, delta))

        # Fixed-sample, one stream against a fixed reference, two-sided
        # alpha = .05, power = .80:  n = (z_.975 + z_.80)^2 / delta^2
        #                              = (1.96 + 0.8416)^2 / delta^2
        #                              = 7.849 / delta^2.
        # Named as FIXED-SAMPLE deliberately. A genuinely sequential test
        # (SPRT, e-value) has a different constant, and a two-sample
        # comparison needs 15.70/delta^2 PER GROUP. 7.849 is therefore the
        # most generous of the three to the detector: if even the easiest
        # requirement is out of reach, the harder ones are too.
        need = 7.849 / (delta ** 2)
        per_client = 500 * 10 / 50                  # rounds * cohort / clients
        scored_per_client = per_client * frac
        print("   checks needed at this delta (fixed-sample, a .05, pow .80): %.0f" % need)
        print("   appearances per client                                    : %.0f" % per_client)
        print("   of which SCORED (the comparable basis)                     : %.0f"
              % scored_per_client)
        print("   shortfall on the comparable basis: %.0fx" % (need / scored_per_client))
        print("   (a two-sample or sequential test needs MORE, not less)")

        # Consistency check against the separately-reported AUC. For two
        # normals, AUC = Phi(delta/sqrt(2)). The score is a max over blocks
        # of a ratio and is NOT normal, so a gap here is expected -- it is
        # printed so the two effect measures cannot silently disagree.
        auc_implied = 0.5 * (1 + math.erf(delta / 2.0))
        print("   AUC implied by delta under normality: %.4f" % auc_implied)
        print("   (verify_auc.py measures 0.5555 on the ALIE arm -- different")
        print("    cell set and a non-normal score, so these are consistent in")
        print("    direction, not expected to match to 3 places)")

        mark = "OK " if abs(delta - 0.0811) <= 0.005 else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s delta got %.4f  expected 0.0811 (+/-0.005)" % (mark, delta))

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

        # ---- 5. THE SAME OPERATING POINT ON THESE CELLS.
        # Block 1 measures the clean cells (RUNG1B_B, noise = 0.0). The
        # configuration the thesis actually describes has 40% label noise,
        # and the flag statistic is NOT the same there. Reporting only the
        # clean row made the flag look far less informative than it is on
        # the cells the rest of the write-up talks about.
        print("\n== 5. OPERATING POINT ON THE 40%-NOISE CELLS ==")
        a_ck, a_fl = c4["attacker"]
        h_ck = c4["clean"][0] + c4["noisy"][0]
        h_fl = c4["clean"][1] + c4["noisy"][1]
        d4, f4 = a_fl / a_ck, h_fl / h_ck
        kl4 = kl_bernoulli(d4, f4)
        print("   attacker checks %5d  flags %4d   recall d = %.4f" % (a_ck, a_fl, d4))
        print("   honest   checks %5d  flags %4d   FPR    f = %.4f" % (h_ck, h_fl, f4))
        print("   LLR of one flag                  %+.4f nats" % math.log(d4 / f4))
        print("   KL(attacker || honest) per check  %.6f nats" % kl4)
        print("   that is %.2fx the clean-cell KL (%.6f)" % (kl4 / kl, kl))
        print("   Pinsker at j=100 checks: TV <= %.3f" % math.sqrt(100 * kl4 / 2))
        print("   So the flag is MORE informative where the thesis lives, and")
        print("   the clean-cell figure must not be quoted as 'the' operating")
        print("   point.")

        for label, got, want, tol in (("noisy d", d4, 0.0437, 0.0005),
                                      ("noisy f", f4, 0.0211, 0.0005),
                                      ("noisy KL", kl4, 0.009469, 0.00005)):
            mark = "OK " if abs(got - want) <= tol else "FAIL"
            if mark == "FAIL":
                ok = False
            print("   %s %-9s got %.6f  expected %.6f" % (mark, label, got, want))

    # ---- 6. what the Pinsker bound PERMITS, which is the step that was
    # missing when this was wrongly read as an impossibility result.
    print("\n== 6. WHAT THE BOUND PERMITS (the step that was missing) ==")
    print("   Pinsker is an UPPER bound on total variation, so it caps how")
    print("   well any rule can separate -- it does not pin the budget share.")
    print("   A rule with TV separation t can be realised as TPR - FPR = t.")
    print("   Attacker share of the budget = pi*TPR / (pi*TPR + (1-pi)*FPR),")
    print("   with pi = 0.20 the population base rate.")
    tv = math.sqrt(100 * kl / 2.0)
    print("   At the clean cells, TV <= %.3f after 100 checks:" % tv)
    for fpr in (0.05, 0.10, 0.20):
        tpr = min(1.0, fpr + tv)
        share = 0.20 * tpr / (0.20 * tpr + 0.80 * fpr)
        print("      honest flag rate %.2f -> TPR %.3f -> share <= %.1f%%"
              % (fpr, tpr, 100 * share))
    print("   Base rate is 20.0%. The bound therefore PERMITS 2-3x targeting,")
    print("   which is why it cannot support an impossibility claim.")

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
