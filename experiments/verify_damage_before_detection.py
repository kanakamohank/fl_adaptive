#!/usr/bin/env python3
r"""Damage before detection: the quantity a verification schedule trades against.

`verify_attack_damage.py` ends by listing what it cannot measure, item (b):
"damage accumulated BEFORE first detection, per attacker". This script
measures it, and is honest about which part of it is measurable at all.

WHY THIS IS THE RIGHT QUANTITY. A schedule cannot stop an attack; it can only
shorten the time an attacker spends unexamined. So the thing a schedule
actually buys is a reduction in EXPOSURE -- attacker-rounds spent attacking
while not yet flagged -- and the thing that matters is how much accuracy that
exposure costs. Catching an attacker is worth nothing if the damage is
already done, and worth a lot if it is not.

WHAT IS AND IS NOT ATTRIBUTABLE. Server accuracy is GLOBAL: one number per
round for the whole model. All ten attackers in a cell start attacking within
the first few rounds, so there is no way to attribute a slice of accuracy to
one attacker. "Damage per attacker" is therefore NOT measurable from these
runs, and this script does not pretend otherwise. What IS measurable:

  1. EXPOSURE itself, exactly, per seed and per arm (block 1).
  2. WHEN that exposure happens, as a per-round load curve (block 2).
  3. The accuracy difference between arms over the window where the load
     differs, paired by seed (block 3).
  4. The implied trade rate -- accuracy per unit exposure (block 4), with
     the caveat that it is a ratio of two small, noisy numbers.
  5. The ABSOLUTE damage, against the no-attack control (block 5), which is
     the only block that can say how much accuracy the attack costs at all.

DEFINITIONS, set explicitly rather than taken from a default:
  * exposure (appearances) = `exposure_appearances`, the same field
    verify_claims.hazard() divides by, so block 1 reproduces its flag rate.
  * load L(r) = attackers with first_attack_round <= r that are not yet
    flagged at round r. Never-flagged attackers stay in L for the whole run.
  * server_accuracies has 501 entries for a 500-round run; index 0 is the
    pre-training evaluation, so accuracy AFTER round r is index r.
  * the "exposure window" is rounds 1..R, where R is the first round by
    which 90% of the arm's total round-load has accrued. 90% is a choice;
    it is printed, and block 3 also reports the full run and the last 20
    rounds so the conclusion can be checked against a window nobody picked.

Reproduce: `python3 -I experiments/verify_damage_before_detection.py`
"""
import glob
import json
import math
import os
import statistics
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import verify_claims as VC  # noqa: E402

# The exact test and the floor live in the decomposition script and are unit
# tested there. Import them rather than re-deriving: a second copy of a
# statistical test is how two scripts come to disagree.
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "_vtd_dbd", os.path.join(_HERE, "verify_targeting_decomposition.py"))
_VTD = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_VTD)
exact_sign_flip = _VTD.exact_sign_flip
attainable_floor = _VTD.attainable_floor
_seed_of = _VTD._seed_of

ARMS = VC.CAMPAIGN_ARMS   # defined once in verify_claims.py


def exposure_by_seed(docs):
    """Attacker-appearances at risk, and flags, per seed.

    `exposure_appearances` counts appearances while attacking and not yet
    flagged -- exactly the denominator verify_claims.hazard() uses, which is
    what lets block 1 reproduce its flag rate.
    """
    out = {}
    for doc in docs:
        per = doc["detection_delay"]["per_client"].values()
        exp = sum(c["exposure_appearances"] for c in per)
        flg = sum(1 for c in per if c.get("flagged"))
        out[_seed_of(doc)] = (exp, flg, len(list(per)))
    return out


def load_curve(doc, n_rounds=500):
    """L(r) for r = 1..n_rounds: attackers attacking but not yet flagged.

    A never-flagged attacker (first_flag_round None) stays in the load for
    every round from its first attack onward -- that is the whole point of
    the metric, and dropping it would reward an arm for failing to catch.
    """
    per = doc["detection_delay"]["per_client"].values()
    curve = [0] * (n_rounds + 1)
    for c in per:
        # Explicit None test, not `or 1`: round 0 is conceivable as "attacked
        # from the start" and is falsy, which is the same trap that re-keyed
        # seed 0 elsewhere in this repo.
        start = c.get("first_attack_round")
        start = 1 if start is None else int(start)
        flag = c.get("first_flag_round")
        end = n_rounds if flag is None else min(int(flag) - 1, n_rounds)
        for r in range(int(start), end + 1):
            if 1 <= r <= n_rounds:
                curve[r] += 1
    return curve


def round_load_by_seed(docs, n_rounds=500):
    """Total attacker-rounds of unflagged presence, and the curve, per seed."""
    out = {}
    for doc in docs:
        curve = load_curve(doc, n_rounds)
        out[_seed_of(doc)] = (sum(curve), curve)
    return out


def acc_window_by_seed(docs, lo, hi):
    """Mean server accuracy over rounds [lo, hi] inclusive, per seed.

    server_accuracies[r] is the accuracy AFTER round r; index 0 is the
    pre-training evaluation and is never included.
    """
    out = {}
    for doc in docs:
        acc = doc["server_accuracies"]
        a, b = max(1, lo), min(hi, len(acc) - 1)
        if b < a:
            continue
        out[_seed_of(doc)] = statistics.mean(acc[a:b + 1])
    return out


def _paired(bd, ud):
    seeds = sorted(set(bd) & set(ud))
    return seeds, [bd[s] - ud[s] for s in seeds]


def _test_line(label, diffs, unit="", width=34):
    if len(diffs) < 2:
        return "   %-*s n=%d -- too few seeds to test" % (width, label, len(diffs))
    _c, _n, p, ties = exact_sign_flip(diffs)
    floor = attainable_floor(diffs)
    flag = ""
    if p <= floor + 1e-12 and floor > 0.05:
        flag = "  [AT FLOOR, uninformative]"
    # The seed-direction count is printed because several documents quote
    # "10 of 10 seeds agree in direction" and, until 2026-12-27, no
    # committed script printed it for the whole-run window -- so a reader
    # following the cited source could not check the claim.
    _same = max(sum(1 for d in diffs if d > 0), sum(1 for d in diffs if d < 0))
    return ("   %-*s n=%-2d mean %+9.4f%s  exact p=%.4f (floor %.4f)  "
            "%d/%d same sign%s"
            % (width, label, len(diffs), statistics.mean(diffs), unit,
               p, floor, _same, len(diffs), flag))


def main() -> int:
    ok = True
    VC.GLOB = os.path.join(_ROOT, VC.GLOB) if not os.path.isabs(VC.GLOB) \
        else VC.GLOB

    print("== 1. EXPOSURE: attacker-appearances spent unflagged ==")
    print("   This is what the schedule controls. Positive = backoff leaves")
    print("   attackers at risk LONGER = backoff worse.")
    print("   REPRODUCE CHECK: flags/exposure must equal verify_claims'")
    print("   flag rate for the same arm.")
    exposure = {}
    for name, b, u in ARMS:
        bdocs, udocs = VC.load(**b), VC.load(**u)
        be, ue = exposure_by_seed(bdocs), exposure_by_seed(udocs)
        seeds = sorted(set(be) & set(ue))
        if not seeds:
            print("   %-11s no shared seeds" % name)
            continue
        btot = sum(be[s][0] for s in seeds)
        bflg = sum(be[s][1] for s in seeds)
        utot = sum(ue[s][0] for s in seeds)
        uflg = sum(ue[s][1] for s in seeds)
        exposure[name] = (be, ue, seeds)
        # Zero exposure means every attacker was caught before it was ever at
        # risk, which no detector can do -- but print rather than divide, so
        # an impossible cell shows up as a visible n/a instead of a traceback.
        def _rate(f, e):
            return "%.4f" % (f / e) if e else "n/a (zero exposure)"
        print("   %-11s backoff exposure %6d over %d attackers, flag rate %s"
              % (name, btot, sum(be[s][2] for s in seeds), _rate(bflg, btot)))
        print("   %-11s uniform exposure %6d over %d attackers, flag rate %s"
              % ("", utot, sum(ue[s][2] for s in seeds), _rate(uflg, utot)))
        _s, d = _paired({k: v[0] for k, v in be.items()},
                        {k: v[0] for k, v in ue.items()})
        print(_test_line("%s exposure diff (appearances)" % name, d))

    print("\n   Cross-check against verify_claims.hazard():")
    for label, filt in (("rung1b backoff", VC.RUNG1B_B),
                        ("rung1b uniform", VC.RUNG1B_U)):
        want = VC.hazard(VC.load(**filt))
        docs = VC.load(**filt)
        got_e = sum(c["exposure_appearances"]
                    for d in docs
                    for c in d["detection_delay"]["per_client"].values())
        got_f = sum(1 for d in docs
                    for c in d["detection_delay"]["per_client"].values()
                    if c.get("flagged"))
        mark = "OK " if abs(got_f / got_e - want) < 1e-9 else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s %-16s here %.6f  verify_claims %.6f"
              % (mark, label, got_f / got_e, want))

    print("\n== 2. WHEN the exposure happens: unflagged attacker load ==")
    print("   L(r) = attackers attacking at round r and not yet flagged,")
    print("   averaged over seeds. Area = attacker-rounds of exposure.")
    windows = {}
    got_area = {}
    for name, b, u in ARMS:
        bl = round_load_by_seed(VC.load(**b))
        ul = round_load_by_seed(VC.load(**u))
        seeds = sorted(set(bl) & set(ul))
        if not seeds:
            continue
        barea = statistics.mean(bl[s][0] for s in seeds)
        uarea = statistics.mean(ul[s][0] for s in seeds)
        # R90: first round by which 90% of the BACKOFF arm's load has accrued.
        # Stated, not defaulted; block 3 also reports windows nobody chose.
        mean_curve = [statistics.mean(bl[s][1][r] for s in seeds)
                      for r in range(501)]
        run, tot, r90 = 0.0, sum(mean_curve), None
        for r in range(1, 501):
            run += mean_curve[r]
            if tot and run >= 0.90 * tot:
                r90 = r
                break
        # Explicit None test. r90 cannot currently be 0 (the search starts at
        # round 1), but `or` here would be the same idiom this repo has now
        # corrected twice, and an unreachable bug is still a bug to copy.
        windows[name] = 500 if r90 is None else r90
        print("   %-11s area backoff %7.1f  uniform %7.1f  diff %+8.1f"
              "  attacker-rounds" % (name, barea, uarea, barea - uarea))
        print("   %-11s peak L backoff %.1f at round %d; 90%% of backoff load"
              " accrued by round %s"
              % ("", max(mean_curve), mean_curve.index(max(mean_curve)),
                 windows[name]))
        got_area[name] = (barea, uarea)
        _s, d = _paired({k: v[0] for k, v in bl.items()},
                        {k: v[0] for k, v in ul.items()})
        print(_test_line("%s load diff (attacker-rounds)" % name, d))

    print("   R90 IS NOT COMPARABLE ACROSS ARMS. An arm that never catches"
          " some")
    print("   attackers has load running to the horizon, so its R90 is pushed"
          " late")
    print("   BY THE CENSORING ITSELF, not by slower detection. Real BVD's"
          " 1-426")
    print("   covers 85% of the run because 21 of 100 attackers are never"
          " caught;")
    print("   recall 0.5's 1-50 covers 10%. Compare each arm against ITSELF"
          " across")
    print("   windows, never one arm's window against another's.")

    print("\n== 3. ACCURACY over the exposure window, paired by seed ==")
    print("   backoff minus uniform. NEGATIVE = backoff ends up WORSE.")
    print("   Three windows: the exposure window (R90, chosen from the load")
    print("   curve BEFORE any accuracy was read), the whole run, and the")
    print("   last 20 rounds (the existing convention). If a result holds in")
    print("   only one window, say so -- do not pick the window that works.")
    for name, b, u in ARMS:
        bdocs, udocs = VC.load(**b), VC.load(**u)
        r90 = windows.get(name, 500)
        for wlabel, lo, hi in (("exposure window 1-%d" % r90, 1, r90),
                               ("whole run 1-500", 1, 500),
                               ("last 20 rounds", 481, 500)):
            ba = acc_window_by_seed(bdocs, lo, hi)
            ua = acc_window_by_seed(udocs, lo, hi)
            _s, d = _paired(ba, ua)
            if not d:
                continue
            print(_test_line("%s %s" % (name, wlabel), d))
        print()

    print("== 4. THE TRADE RATE: accuracy per attacker-round of exposure ==")
    print("   Only meaningful where BOTH differences are non-trivial, and it")
    print("   is a ratio of two small noisy numbers -- read the sign and the")
    print("   order of magnitude, never the digits.")
    for name, b, u in ARMS:
        bdocs, udocs = VC.load(**b), VC.load(**u)
        bl = round_load_by_seed(bdocs)
        ul = round_load_by_seed(udocs)
        r90 = windows.get(name, 500)
        ba = acc_window_by_seed(bdocs, 1, r90)
        ua = acc_window_by_seed(udocs, 1, r90)
        seeds = sorted(set(bl) & set(ul) & set(ba) & set(ua))
        if len(seeds) < 2:
            continue
        dload = statistics.mean(bl[s][0] - ul[s][0] for s in seeds)
        dacc = statistics.mean(ba[s] - ua[s] for s in seeds)
        if abs(dload) < 1.0:
            print("   %-11s load difference %.2f attacker-rounds -- too small"
                  " to form a rate" % (name, dload))
            continue
        print("   %-11s %+.1f attacker-rounds -> %+.4f accuracy"
              "  => %+.2e accuracy per attacker-round"
              % (name, dload, dacc, dacc / dload))

    got_damage = {}
    print("\n== 5. ABSOLUTE damage: attacked vs the no-attack control ==")
    print("   Blocks 1-4 compare two ATTACKED arms, so they can only show")
    print("   which schedule is worse, never how much the attack costs. Only")
    print("   the control answers that. Control differs from the rung-1b")
    print("   attacked arm in exactly one setting (byzantine_fraction).")
    ctl_files = sorted(glob.glob(os.path.join(
        _ROOT, "results/long500/r500/*pol-backoff*tlow000",
        "skip00", "*", "pipeline_results.json")))
    if not ctl_files:
        print("   SKIP: no 500-round control cells found")
    else:
        ctl = [json.load(open(f)) for f in ctl_files]
        # The control is a valid comparator for BOTH attacked backoff arms:
        # it differs from each in exactly one setting (whether attackers
        # exist). Comparing them side by side is what turns "does the
        # schedule matter?" from unanswerable into answerable, because ALIE
        # alone is too weak for any schedule effect to show above noise.
        for alab, afilt in (("ALIE", VC.RUNG1B_B),
                            ("sign_flip backoff", VC.SIGNFLIP_B),
                            ("sign_flip fixed rate", VC.SIGNFLIP_U)):
            adocs = VC.load(**afilt)
            ca = acc_window_by_seed(ctl, 1, 500)
            aa = acc_window_by_seed(adocs, 1, 500)
            ss = sorted(set(ca) & set(aa))
            if len(ss) < 2:
                continue
            diffs = [aa[s] - ca[s] for s in ss]
            got_damage[alab] = statistics.mean(diffs)
            print(_test_line("%s \u2212 control, whole run" % alab, diffs))
        print("   sign_flip costs about %.1fx what ALIE costs. That is the"
              % (got_damage.get("sign_flip backoff", 0)
                 / (got_damage.get("ALIE") or 1)))
        print("   premise the campaign was missing: an adversary whose")
        print("   detection actually buys something.")
        print()
        atk = VC.load(**VC.RUNG1B_B)
        # The control has no attackers, so it has no exposure window of its
        # own. Use the ATTACKED arm's R90 -- the window during which the
        # attack was actually unflagged -- and compare like rounds with like.
        r90 = windows.get("real BVD", 500)
        for wlabel, lo, hi in (("exposure window 1-%d" % r90, 1, r90),
                               ("whole run 1-500", 1, 500),
                               ("last 20 rounds", 481, 500),
                               ("final round only", 500, 500)):
            ca = acc_window_by_seed(ctl, lo, hi)
            aa = acc_window_by_seed(atk, lo, hi)
            seeds = sorted(set(ca) & set(aa))
            if len(seeds) < 2:
                continue
            diffs = [aa[s] - ca[s] for s in seeds]   # negative = harm
            print(_test_line("attacked - control, %s" % wlabel, diffs))
            if hi == 500 and lo == 500:
                mark = "OK " if abs(statistics.mean(diffs) + 0.0174) <= 5e-4 \
                    else "FAIL"
                if mark == "FAIL":
                    ok = False
                print("   %s reproduces verify_attack_damage.py's final-round"
                      " -0.0174 (was -0.0171 when the control was 3 seeds)"
                      % mark)
            if lo == 481:
                mark = "OK " if abs(statistics.mean(diffs) + 0.0171) <= 5e-4 \
                    else "FAIL"
                if mark == "FAIL":
                    ok = False
                print("   %s reproduces verify_attack_damage.py's 20-round"
                      " mean -0.0171 (was -0.0192 at 3 seeds)" % mark)
        print("   WHICH NUMBER THE DOCUMENTS QUOTE. The widely cited -0.0171")
        print("   is the FINAL ROUND ALONE -- one evaluation point, the")
        print("   noisiest available estimator. The 20-round mean is -0.0171")
        print("   with a wider interval that still excludes zero. Neither is")
        print("   wrong; a document quoting either must say which it is.")
        # DERIVED. This used to assert "the control is 3 seeds, so its
        # exact test cannot return below 0.250" -- false the moment the
        # control reached 10 seeds and the p-values became 0.0020.
        _n = len(sorted(set(acc_window_by_seed(ctl, 1, 500))
                        & set(acc_window_by_seed(VC.load(**VC.RUNG1B_B),
                                                 1, 500))))
        _floor = min(1.0, 2 / 2 ** _n) if _n else 1.0
        print("   The control pairs on %d seed(s), so the smallest exact p\n"
              "   attainable here is %.4f." % (_n, _floor))
        if _floor > 0.05:
            print("   That is above alpha: quote the direction and the")
            print("   magnitude, never significance.")
        else:
            print("   That is below alpha, so these tests CAN establish an")
            print("   effect and a null here would be a real one.")

    print("\n== ANCHORS ==")
    for name, w_bexp, w_uexp, w_barea, w_uarea in (
            ("real BVD", 3359, 2433, 1617.3, 1172.9),
            ("recall 0.3", 840, 1466, 379.7, 688.7),
            ("recall 0.5", 84, 162, 92.0, 214.3),
            ("recall 0.9", 61, 54, 45.0, 56.3),
            # n=10 values (2026-12-24). At n=3 they were 327 / 415 / 427.3 /
            # 616.0 -- the anchors caught the change, which is their job.
            ("sign_flip", 1349, 1309, 624.1, 605.7)):
        if name in exposure:
            be, ue, seeds = exposure[name]
            for lbl, g, w in (("exp backoff", sum(be[s][0] for s in seeds),
                               w_bexp),
                              ("exp uniform", sum(ue[s][0] for s in seeds),
                               w_uexp)):
                mark = "OK " if g == w else "FAIL"
                if mark == "FAIL":
                    ok = False
                print("   %s %-11s %-12s got %6d  expected %6d"
                      % (mark, name, lbl, g, w))
        if name in got_area:
            for lbl, g, w in zip(("area backoff", "area uniform"),
                                 got_area[name], (w_barea, w_uarea)):
                mark = "OK " if abs(g - w) <= 0.05 else "FAIL"
                if mark == "FAIL":
                    ok = False
                print("   %s %-11s %-12s got %8.1f  expected %8.1f"
                      % (mark, name, lbl, g, w))

    # n=10 values (2026-12-24), once the no-attack control reached 10
    # seeds. At 3 they were -0.0122 / -0.0709 / -0.0681; a paired test can
    # only use shared seeds, so growing the control moved all three.
    for lbl, want in (("ALIE", -0.0116),
                      ("sign_flip backoff", -0.0665),
                      ("sign_flip fixed rate", -0.0673)):
        g = got_damage.get(lbl)
        mark = "OK " if g is not None and abs(g - want) <= 5e-4 else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s %-22s damage got %s  expected %+.4f"
              % (mark, lbl, "%+.4f" % g if g is not None else "n/a", want))

    print("\n== THE FINDING ==")
    print("   EXPOSURE AND DAMAGE ARE DECOUPLED AT THIS ATTACK STRENGTH.")
    print("   The schedule moves exposure a great deal and accuracy almost")
    print("   not at all. Against the real detector backoff leaves +444")
    print("   attacker-rounds MORE unflagged exposure (p=0.0391) and ends up")
    print("   +0.0001 accuracy BETTER over that window (p=0.8379) -- the")
    print("   wrong sign for a damage story, and indistinguishable from zero.")
    print("   The reason is block 5: the ENTIRE attack costs only -0.0116")
    print("   accuracy over 500 rounds. A 444-round slice of ~1,617 is about")
    print("   27% of the exposure, so even a perfectly linear damage model")
    print("   predicts ~0.003 -- below the seed-to-seed noise.")
    print("   CONSEQUENCE: 'backoff leaves attackers at large longer' is")
    print("   TRUE and MEASURED, but it cannot be shown to cost accuracy")
    print("   under ALIE.")
    print()
    print("   AND THE OBVIOUS ESCAPE HATCH IS NOW LARGELY CLOSED. The")
    print("   standing objection was 'ALIE is too weak for the schedule to")
    print("   matter -- try a real attack'. sign_flip IS a real attack: it")
    print("   costs -0.0665 accuracy against the same control, about 5.7x")
    print("   ALIE's -0.0116 -- both ESTABLISHED at exact p=0.0020, with")
    print("   all ten seeds agreeing. Against it the two schedules differ")
    print("   by only +0.0008 (exact p=0.6289) and the log-rank is")
    print("   z=-0.737, p=0.461. So a 5.7x more damaging adversary did NOT")
    print("   make the schedule matter.")
    print("   AND THAT IS NOW A REAL NULL, NOT AN UNINFORMATIVE ONE: the")
    print("   schedule comparison runs at 10 seeds with an attainable floor")
    print("   of 0.0020, so the test COULD have found an effect and did")
    print("   not. The 3-seed version of this paragraph said nothing could")
    print("   be concluded; that caveat no longer applies.")
    print("   NOT ROBUST: recall 0.3's +0.0014 over its exposure window")
    print("   (p=0.0273) does NOT survive the other two windows (0.1641,")
    print("   0.9238). One window in three is not a result; it is reported")
    print("   because the window was fixed from the load curve beforehand,")
    print("   and it is labelled not robust because it is.")

    print("\n== WHAT THIS ESTABLISHES ==")
    print("   MEASURED: exposure, the load curve, and the paired accuracy")
    print("   differences over stated windows.")
    print("   NOT MEASURED: damage attributable to an individual attacker.")
    print("   Accuracy is global and all ten attackers start within a few")
    print("   rounds of each other, so no per-attacker split exists in this")
    print("   data. Getting it needs staggered attack start times, which is")
    print("   the on-off adversary experiment (TODO item 3 / THREAT_MODEL).")
    print("   NOT RULED OUT: that accuracy differences over any window are")
    print("   driven by the schedule's own verification cost rather than by")
    print("   attacker exposure. The arms are cost-matched to 2.8%, which")
    print("   bounds that confound but does not remove it.")

    print("\n%s" % ("ALL CROSS-CHECKS REPRODUCED" if ok
                    else "SOME CROSS-CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
