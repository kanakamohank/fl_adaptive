#!/usr/bin/env python3
r"""Is the monotone "targeting" trend a detection finding, or an artefact?

Short answer: mostly an artefact. This script exists because the trend was
briefly reported as the campaign's strongest surviving result, and it is
not one.

The attacker share of the verification budget rises monotonically with
detector recall (0.2001 -> 0.3512 -> 0.4571 -> 0.5878). That looks like
"better detector, better targeting". Decomposing it by whether the attacker
had ALREADY been flagged when the check happened shows the opposite:

  - the AT-RISK share (checks spent on attackers not yet caught -- the only
    budget that can cause a detection) FALLS: .0553 -> .0349 -> .0147 -> .0082
  - the POST-FLAG share (re-verifying attackers already caught, whose trust
    has collapsed) RISES: .1448 -> .3163 -> .4425 -> .5795

The rise is mechanical: a better detector catches sooner, so less at-risk
time remains and more of the budget lands after the flag. ~90% of the
recall-0.3 figure is post-detection. **The headline share cannot speak to
detection at all.**

Block 2 then tests the campaign at the SEED level, which is the only
independent unit -- 30 "attackers" are 10 clients x 3 seeds, so
attacker-level p-values are pseudo-replicated and anti-conservative.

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
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import verify_claims as VC  # noqa: E402

VC.GLOB = os.path.join(_ROOT, VC.GLOB)

ARMS = (("real BVD", VC.RUNG1B_B, VC.RUNG1B_U),
        ("recall 0.3", VC.DET3_B, VC.DET3_U),
        ("recall 0.5", VC.DET5_B, VC.DET5_U),
        ("recall 0.9", VC.DET_B, VC.DET_U))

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


def caught_within_k_by_seed(docs, k=4):
    """Attackers caught within k appearances, per seed.

    k = 4 is `s_max_appearances`, the scheduler's own staleness bound, so it
    is the one cut with a mechanism behind it rather than a chosen one.
    """
    out = {}
    for doc in docs:
        seed = doc["config"].get("seed") or doc["config"].get("random_seed")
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
        t = mean / (sd / math.sqrt(len(diffs))) if sd else float("inf")
        crit = T_CRIT.get(len(diffs) - 1, 2.0)
        print("   %-11s n=%d  diffs=%-22s mean=%+.2f  t=%.2f vs crit %.3f  -> %s"
              % (name, len(diffs), str(diffs), mean, t, crit,
                 "SIGNIFICANT" if abs(t) > crit else "not significant"))
    print("   NOTHING in the campaign is significant at the seed level,")
    print("   including the recall-0.5 pair whose attacker-level p is 0.008.")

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

    print("\n== ANCHORS ==")
    for name, want_ar, want_tot in (("real BVD", 0.0553, 0.2001),
                                    ("recall 0.3", 0.0349, 0.3512),
                                    ("recall 0.5", 0.0147, 0.4571),
                                    ("recall 0.9", 0.0082, 0.5878)):
        a, _p, t = got[name]
        for lbl, g, w in (("at-risk", a, want_ar), ("total", t, want_tot)):
            mark = "OK " if abs(g - w) <= 0.0005 else "FAIL"
            if mark == "FAIL":
                ok = False
            print("   %s %-11s %-8s got %.4f  expected %.4f"
                  % (mark, name, lbl, g, w))

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
