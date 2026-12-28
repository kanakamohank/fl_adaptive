#!/usr/bin/env python3
r"""Is the monotone "targeting" trend a detection finding, or an artefact?

Short answer: mostly an artefact. This script exists because the trend was
briefly reported as the campaign's strongest surviving result, and it is
not one.

The attacker share of the verification budget rises monotonically with
detector recall (0.1954 -> 0.3445 -> 0.4571 -> 0.5878). That looks like
"better detector, better targeting". Decomposing it by whether the attacker
had ALREADY been flagged when the check happened shows the opposite:

  - the AT-RISK share (checks spent on attackers not yet caught -- the only
    budget that can cause a detection) FALLS: .0564 -> .0291 -> .0147 -> .0082
  - the POST-FLAG share (re-verifying attackers already caught, whose trust
    has collapsed) RISES: .1390 -> .3154 -> .4425 -> .5795

The rise is mechanical: a better detector catches sooner, so less at-risk
time remains and more of the budget lands after the flag. 91.5% of the
recall-0.3 figure is post-detection. **The headline share cannot speak to
detection at all.**

Block 2 then tests the campaign at the SEED level, which is the only
independent unit -- 30 "attackers" are 10 clients x 3 seeds (100 are
10 x 10), so attacker-level p-values are pseudo-replicated and
anti-conservative. Block 5 gives the PRIMARY endpoint (B2) with the
attainable floor beside it; block 6 gives the SECONDARY endpoint (B3,
RMTTD at tau = 100) with its two mandated components.

Figures in this docstring are the n = 10 values for real BVD and recall 0.3
(the recall 0.5 and 0.9 arms remain at n = 3). They were .2001/.3512/.0349/
.3163/.0553/.1448 when both arms were at n = 3.

Block 3 asks whether backoff's early-catch advantage is about trust at all,
by printing P(verified | n-th appearance) for attackers and honest clients
separately in both arms.

Run:  python3 experiments/verify_targeting_decomposition.py
Exit 0 if the anchors reproduce, 1 otherwise.
"""
from __future__ import annotations

import math
import os
import statistics
import sys
import itertools
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import verify_claims as VC  # noqa: E402

VC.GLOB = os.path.join(_ROOT, VC.GLOB)

ARMS = VC.CAMPAIGN_ARMS   # defined once in verify_claims.py

# t critical values, two-sided alpha = .05. Stated, not taken from a library.
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}


def _byz(doc):
    cfg = set(doc["byzantine_client_config_ids"])
    return {c for c, v in doc["cid_to_client_config_id"].items() if v in cfg}


def _first_flag_round(doc):
    first = {}
    for e in doc["byzantine_detection_history"]:
        for cid in (e.get("detected") or []):
            first.setdefault(cid, int(e["round"]))
    return first


def split_share(docs):
    """Attacker share of verified client-rounds, split at the first flag."""
    ar_a = ar_t = pf_a = pf_t = 0
    for doc in docs:
        byz = _byz(doc)
        first = _first_flag_round(doc)
        for rnd, row in doc["round_assignments"].items():
            r = int(rnd)
            for cid in (row.get("verified") or []):
                post = cid in first and r > first[cid]
                if post:
                    pf_t += 1
                    pf_a += cid in byz
                else:
                    ar_t += 1
                    ar_a += cid in byz
    tot = ar_t + pf_t
    return ar_a / tot, pf_a / tot, (ar_a + pf_a) / tot


def exact_sign_flip(diffs):
    """PREREGISTRATION B4's registered test: exact paired sign-flip, two-sided.

    Returns (count, total, p, ties). Enumerates all 2^n sign assignments, so
    it is exact rather than asymptotic. Cost is 2^n: fine to n ~ 20, and the
    campaign's n is 10.

    Ties (diff == 0) are NEUTRAL, not conservative: a tied seed contributes
    0 under either sign, so it doubles the count and the total alike and
    leaves p unchanged. What ties really cost is INFORMATIVE seeds, and the
    smallest p the test can return is 2 / 2^(non-tied seeds). So an arm with
    8 of 10 seeds tied cannot return anything below 0.5 whatever the effect
    size -- use attainable_floor() before reading any 'not significant'.
    """
    # NaN MUST NOT REACH THE COMPARISON. Every `abs(...) >= abs(obs)`
    # is False when obs is nan, so the count is 0 and the test returns
    # p = 0.0000 -- the most significant value there is -- from input it
    # could not score at all. Measured: exact_sign_flip([nan]) returned
    # (0, 2, 0.0, 0) and exact_sign_flip([0.1, nan, 0.2]) returned
    # (0, 8, 0.0, 0). A caller with one unscoreable seed got a maximally
    # significant stratum. Refusing is the only safe behaviour: a silent
    # drop would change n, and therefore the attainable floor, without
    # the caller knowing.
    if any(d != d for d in diffs):
        raise ValueError(
            f"exact_sign_flip received {sum(1 for d in diffs if d != d)} "
            f"NaN difference(s) out of {len(diffs)}. A NaN silently "
            f"yields p = 0.0000 here, so the caller must drop or impute "
            f"those seeds and say so, not pass them in.")
    diffs = [round(d, 9) for d in diffs]
    obs = sum(diffs)
    cnt = sum(1 for sg in itertools.product([1, -1], repeat=len(diffs))
              if abs(sum(x * y for x, y in zip(sg, diffs))) >= abs(obs) - 1e-12)
    total = 2 ** len(diffs)
    return cnt, total, cnt / total, sum(1 for d in diffs if d == 0)


def _seed_of(doc):
    """Seed of a run, accepting either config spelling.

    Written explicitly rather than as `get("seed") or get("random_seed")`
    because seed 0 is falsy: that idiom silently re-keys seed 0 as
    `random_seed` (usually None), and collapses every seed-0 run onto one
    key. The campaign's seeds are 1-10 so no committed result is affected,
    but the idiom is wrong and was present twice in this file.
    """
    cfg = doc["config"]
    seed = cfg.get("seed")
    return cfg.get("random_seed") if seed is None else seed


def rmttd_by_seed(docs, tau=100):
    """PREREGISTRATION B3's secondary endpoint: restricted mean time to
    detection, per seed, in APPEARANCES, with tau fixed at 100.

    tau = 100 is one client lifetime at 500 rounds, cohort 10, 50 clients
    (B3). Never-caught attackers enter at tau rather than being dropped,
    which is what makes this endpoint censoring-honest; a caught attacker
    enters at min(delay, tau).

    Returns {seed: (rmttd, never_caught_rate)} so the caller can split the
    difference into B3's two mandated components without recomputing.
    """
    out = {}
    for doc in docs:
        seed = _seed_of(doc)
        per = list(doc["detection_delay"]["per_client"].values())
        if not per:
            continue  # no attackers scored in this run
        times, never = [], 0
        for v in per:
            if v.get("flagged"):
                d = v.get("delay_appearances")
                # A flagged attacker with no recorded delay cannot be placed
                # on the time axis; treat it as censored at tau rather than
                # silently scoring it as 0 appearances.
                times.append(tau if d is None else min(d, tau))
            else:
                times.append(tau)
                never += 1
        out[seed] = (sum(times) / len(times), never / len(per))
    return out


def rmttd_components(bk, uk, tau=100):
    """Split the paired RMTTD difference into B3's two mandated parts.

    cure   = tau * (never-caught rate difference) -- the part that is just a
             restatement of the PRIMARY endpoint (B2), with the sign supplied
             by it.
    timing = total - cure -- the part that is genuinely about speed.

    B3 requires RMTTD to be reported ALONGSIDE these two, never as
    independent corroboration of B2, precisely because `cure` usually
    dominates and is not new information.
    """
    seeds = sorted(set(bk) & set(uk))
    total = [bk[s][0] - uk[s][0] for s in seeds]
    cure = [tau * (bk[s][1] - uk[s][1]) for s in seeds]
    timing = [t - c for t, c in zip(total, cure)]
    return seeds, total, cure, timing


def attainable_floor(diffs):
    """Smallest two-sided p this seed set could ever return: 2/2^(non-tied).

    A 'not significant' at or above its own floor is uninformative BY
    CONSTRUCTION and must not be read as evidence of no effect.
    """
    informative = sum(1 for d in diffs if round(d, 9) != 0)
    if informative == 0:
        return 1.0
    return min(1.0, 2 / 2 ** informative)


def caught_within_k_by_seed(docs, k=4):
    """Attackers caught within k appearances, per seed.

    k = 4 is `s_max_appearances`, the scheduler's own staleness bound, so it
    is the one cut with a mechanism behind it rather than a chosen one.
    """
    out = {}
    for doc in docs:
        seed = _seed_of(doc)
        per = doc["detection_delay"]["per_client"]
        out[seed] = sum(1 for v in per.values()
                        if v.get("flagged")
                        and (v.get("delay_appearances") or 99) <= k)
    return out


def verified_by_appearance(docs, k=6):
    """P(verified | n-th appearance), attacker vs honest."""
    res = {"attacker": defaultdict(lambda: [0, 0]),
           "honest": defaultdict(lambda: [0, 0])}
    for doc in docs:
        byz = _byz(doc)
        seen = defaultdict(int)
        for rnd in sorted(doc["round_assignments"], key=int):
            row = doc["round_assignments"][rnd]
            ver = set(row.get("verified") or [])
            for cid in (row.get("sampled") or []):
                seen[cid] += 1
                n = seen[cid]
                if n > k:
                    continue
                cls = "attacker" if cid in byz else "honest"
                res[cls][n][1] += 1
                if cid in ver:
                    res[cls][n][0] += 1
    return res


def main() -> int:
    ok = True

    print("== 1. THE TARGETING TREND, DECOMPOSED AT THE FIRST FLAG ==")
    print("   %-11s %10s %11s %10s" % ("detector", "at-risk", "post-flag", "total"))
    got = {}
    for name, b, _u in ARMS:
        a, p, t = split_share(VC.load(**b))
        got[name] = (a, p, t)
        print("   %-11s %10.4f %11.4f %10.4f" % (name, a, p, t))
    print("   at-risk FALLS as the detector improves; post-flag RISES.")
    print("   The headline total is dominated by re-verifying attackers that")
    print("   were ALREADY caught, so it is not a detection result.")
    print("   Share of the recall-0.3 total that is post-flag: %.1f%%"
          % (100 * got["recall 0.3"][1] / got["recall 0.3"][2]))

    print("\n== 2. SEED-LEVEL TEST (the only independent unit) ==")
    print("   30 'attackers' are 10 clients x 3 seeds. Attacker-level")
    print("   p-values are pseudo-replicated; these are not.")
    print("   Endpoint: attackers caught within 4 appearances (= s_max_appearances)")
    sig2 = []
    for name, b, u in ARMS:
        bs = caught_within_k_by_seed(VC.load(**b))
        us = caught_within_k_by_seed(VC.load(**u))
        seeds = sorted(set(bs) & set(us))
        if len(seeds) < 2:
            print("   %-11s n=%d seeds -- too few to test" % (name, len(seeds)))
            continue
        diffs = [bs[s] - us[s] for s in seeds]
        mean = statistics.mean(diffs)
        sd = statistics.stdev(diffs)
        crit = T_CRIT.get(len(diffs) - 1, 2.0)
        # sd == 0 with mean == 0 is 0/0, i.e. UNDEFINED, not infinitely
        # significant: every seed tied, so there is nothing to test. Only a
        # non-zero mean with zero spread is a genuine t = inf.
        if sd:
            t = mean / (sd / math.sqrt(len(diffs)))
        elif mean:
            t = math.inf if mean > 0 else -math.inf
        else:
            t = math.nan
        t_label = ("t n/a" if math.isnan(t)
                   else "t sig" if abs(t) > crit else "t n.s.")
        _c, _n, exact_p, _ties = exact_sign_flip(diffs)
        sig_exact = exact_p <= 0.05
        if sig_exact:
            sig2.append(name)
        print("   %-11s n=%d  diffs=%-22s mean=%+.2f  t=%6s vs crit %.3f (%s)"
              "  exact p=%.4f -> %s"
              % (name, len(diffs), str(diffs), mean,
                 "n/a" if math.isnan(t) else "%.2f" % t, crit,
                 t_label, exact_p,
                 "SIGNIFICANT" if sig_exact else "not significant"))
    print("   Verdict is read off the EXACT column (B4); the t-test is the")
    print("   assumption-bearing version and is shown for reference only.")
    if sig2:
        print("   SIGNIFICANT on this endpoint at the seed level: %s."
              % ", ".join(sig2))
        print("   NOTE: this endpoint is NOT the primary one. B2 chose")
        print("   never-caught precisely because 'caught within k' rewards a")
        print("   schedule for front-loading its own checks. A win here is")
        print("   therefore NOT a registered positive result; see section 5")
        print("   for the primary endpoint.")
    else:
        print("   Nothing is significant on this endpoint at the seed level.")

    print("\n== 3. IS THE EARLY ADVANTAGE ABOUT TRUST? ==")
    print("   P(verified | n-th appearance of that client), recall-0.3 cells:")
    for label, filt in (("backoff", VC.DET3_B), ("uniform", VC.DET3_U)):
        res = verified_by_appearance(VC.load(**filt))
        print("   %s" % label)
        for cls in ("attacker", "honest"):
            cells = []
            for n in range(1, 7):
                hit, tot = res[cls][n]
                cells.append("%d:%.2f" % (n, hit / tot if tot else 0.0))
            print("      %-9s %s" % (cls, " ".join(cells)))
    print("   Two things at once, and they must not be conflated:")
    print("   (a) backoff front-loads checks for EVERYONE, honest clients")
    print("       included -- that part is a schedule artefact, not targeting;")
    print("   (b) under backoff attackers are checked MORE than honest clients")
    print("       in appearances 2-4, while under uniform they are not. That")
    print("       differential is the trust mechanism. It is real and")
    print("       measured, but still confounded: a flag at appearance 1")
    print("       resets the streak, so part of (b) is again post-flag.")

    # ---- 4. endpoint sensitivity and exact tests
    print("\n== 4. DOES THE DIRECTION DEPEND ON THE ENDPOINT? ==")
    print("   Cumulative caught, backoff minus uniform, over k = 1..120.")
    print("   A sign change means the survival curves CROSS, which makes the")
    print("   log-rank test (proportional hazards) the wrong test -- and makes")
    print("   'which arm is ahead' a function of where you look.")

    def _cum(docs, k):
        per = [v for d in docs for v in d["detection_delay"]["per_client"].values()]
        c = sum(1 for v in per
                if v.get("flagged") and (v.get("delay_appearances") or 10**9) <= k)
        return c / len(per)

    for name, b, u in ARMS:
        bb, uu = VC.load(**b), VC.load(**u)
        if not bb or not uu:
            continue
        diffs = [_cum(bb, k) - _cum(uu, k) for k in range(1, 121)]
        nz = [1 if d > 0 else -1 for d in diffs if d != 0]
        changes = sum(1 for i in range(1, len(nz)) if nz[i] != nz[i - 1])
        print("   %-11s max %+0.3f / %+0.3f   sign changes %d  -> %s"
              % (name, max(diffs), min(diffs), changes,
                 "CROSSES" if changes else "NO CROSSING"))
    print("   Recall 0.5 -- the only arm with a significant log-rank p -- is")
    print("   also the ONLY arm whose curves do not cross. So 'crossing")
    print("   invalidates log-rank' does not dispose of that result.")

    print("\n== 5. EXACT TESTS, because n is tiny and ties are common ==")
    def _never_by_seed(docs):
        o = {}
        for d in docs:
            per = list(d["detection_delay"]["per_client"].values())
            o[d["config"].get("seed")] = sum(
                1 for v in per if not v.get("flagged")) / len(per)
        return o

    for name, b, u in ARMS:
        bb, uu = _never_by_seed(VC.load(**b)), _never_by_seed(VC.load(**u))
        ss = sorted(set(bb) & set(uu))
        if len(ss) < 2:
            continue
        diffs = [round(bb[s] - uu[s], 9) for s in ss]
        cnt, total, p, ties = exact_sign_flip(diffs)
        floor = attainable_floor(diffs)
        # Being AT the floor is only uninformative when the floor itself
        # cannot clear alpha. Real BVD attains its floor of 0.0156 -- that
        # is the most extreme outcome available, and it IS significant.
        at_floor = p <= floor + 1e-12
        if at_floor and floor > 0.05:
            note = " -- AT FLOOR and floor > alpha, UNINFORMATIVE"
        elif at_floor:
            note = " -- at floor, i.e. the most extreme outcome available"
        else:
            note = ""
        print("   %-11s never-caught diffs %-28s exact p = %d/%d = %.4f  "
              "(%d ties, floor %.4f%s)"
              % (name, str(diffs), cnt, total, p, ties, floor, note))
    print("   FLOOR ON WHAT n=3 CAN SHOW: the smallest attainable two-sided")
    print("   permutation p at n=3 is 2/2^3 = 0.250. So every 'not significant'")
    print("   at 3 seeds is uninformative BY CONSTRUCTION, not evidence of no")
    print("   effect. At n=7 the floor is 2/2^7 = 0.016.")

    print("\n== 6. SECONDARY ENDPOINT: RMTTD at tau = 100 (B3) ==")
    got_rmttd = {}
    print("   Appearances. Never-caught attackers enter at tau = 100.")
    print("   Positive = backoff takes LONGER = backoff worse.")
    print("   B3 requires the two components beside the total, because")
    print("   'cure' is a restatement of the primary endpoint (B2).")
    for name, b, u in ARMS:
        bk = rmttd_by_seed(VC.load(**b))
        uk = rmttd_by_seed(VC.load(**u))
        seeds, total, cure, timing = rmttd_components(bk, uk)
        if len(seeds) < 2:
            print("   %-11s n=%d seeds -- too few to test" % (name, len(seeds)))
            continue
        _c, _n, p, _t = exact_sign_flip(total)
        floor = attainable_floor(total)
        got_rmttd[name] = (statistics.mean(total), statistics.mean(cure),
                           statistics.mean(timing))
        print("   %-11s n=%-2d total %+7.2f = cure %+7.2f + timing %+7.2f"
              "   exact p=%.4f (floor %.4f)"
              % (name, len(seeds), statistics.mean(total),
                 statistics.mean(cure), statistics.mean(timing), p, floor))
    print("   Read 'timing' as the only part that is about speed; a total")
    print("   driven by 'cure' is the primary endpoint wearing a different")
    print("   unit, and must not be quoted as corroborating it.")

    print("\n== ANCHORS ==")
    for name, want_ar, want_tot in (("real BVD", 0.0564, 0.1954),
                                    # n=10 values; were 0.0349/0.3512 at n=3.
                                    ("recall 0.3", 0.0291, 0.3445),
                                    ("recall 0.5", 0.0147, 0.4571),
                                    ("recall 0.9", 0.0082, 0.5878)):
        a, _p, t = got[name]
        for lbl, g, w in (("at-risk", a, want_ar), ("total", t, want_tot)):
            mark = "OK " if abs(g - w) <= 0.0005 else "FAIL"
            if mark == "FAIL":
                ok = False
            print("   %s %-11s %-8s got %.4f  expected %.4f"
                  % (mark, name, lbl, g, w))

    # B3's endpoint had no committed implementation before 2026-12-22, so
    # these anchor the first reproducible measurement of it. real BVD's
    # (+9.10, +11.00, -1.90) supersedes the "+7.9 / +11.4 / -3.5" quoted in
    # B3 itself, which was measured at a smaller n before the plan existed.
    for name, want in (("real BVD", (9.10, 11.00, -1.90)),
                       ("recall 0.3", (-6.27, 2.00, -8.27)),
                       ("recall 0.5", (-2.60, 0.00, -2.60)),
                       ("recall 0.9", (0.2333, 0.00, 0.2333))):
        if name not in got_rmttd:
            continue
        for lbl, g, w in zip(("rmttd", "cure", "timing"),
                             got_rmttd[name], want):
            mark = "OK " if abs(g - w) <= 0.005 else "FAIL"
            if mark == "FAIL":
                ok = False
            print("   %s %-11s %-8s got %+.2f  expected %+.2f"
                  % (mark, name, lbl, g, w))

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
