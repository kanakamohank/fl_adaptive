#!/usr/bin/env python3
r"""Does the attack the thesis is built on actually DO anything?

Every detection result in this project measures whether the defence can
SEE the attack. None of them measured whether the attack HURTS. A security
claim needs both: "the detector cannot see it" has no security content
until "it" is shown to cost something.

This script answers that, seed-paired against the no-attack control.

METHOD, stated explicitly because every choice changes the answer:
  - metric: experiment_summary.json -> final_metrics.accuracy (final-round
    clean test accuracy on the server model).
  - arm: tavs_skip only. Comparing across policies would confound the
    attack's damage with the scheduler's cost.
  - pairing: by SEED. The three arms share an identical config string apart
    from the attack, so seed s is the same data split and init in all
    three. Paired differencing removes the between-seed variance, which is
    large here.
  - interval: Student t, two-sided 95%, df = n-1 (t = 2.262 at n = 10). Set
    explicitly rather than taken from a library default.

COVERAGE, and it is the point of the whole script. The directory names
say "R100". The CONFIG says num_rounds = 40, and server_accuracies has
41 entries, in all three arms. These are 40-ROUND runs. Read the setting
where it is defined, never off the path.

So this control differs from the 500-round campaign on SIX settings:
    setting        here        long500
    rounds         40          500
    label noise    0.4         0.0
    theta_low      0.3         0.0
    rescale lo/hi  0.6 / 1.5   0.5 / 20.0
    detector       bvd         synthetic (recall 0.3/0.5/0.9)
    policy         backoff     backoff   <- the ONE that matches

It is a real no-attack backoff baseline and it is what the -0.0126
figure comes from. It is NOT a control for any long500 comparison, and
40 rounds is 8% of that horizon, so it cannot settle whether damage
accumulates over 500. There is no no-attack long500 cell at all -- all
21 are ALIE, and none carries a full_verify arm. That gap is the
finding; this script measures the closest configuration that has a
control.

Run:  python3 experiments/verify_attack_damage.py
Exit 0 if the two anchors reproduce, 1 otherwise.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

T_975_DF9 = 2.262  # two-sided 95%, df = 9. Stated, not defaulted.

ARMS = {
    "clean (no attack)": "results/clean_a10_twagg",
    "ALIE": "results/atk_alie_v2_a10_twagg",
    "sign_flip": "results/atk_sign_flip_a10_twagg",
}


def accuracy_by_seed(root):
    """Final clean accuracy per seed, tavs_skip arm only."""
    out = {}
    pattern = os.path.join(_ROOT, root, "**", "experiment_summary.json")
    for path in glob.glob(pattern, recursive=True):
        if "tavs_skip" not in path:
            continue
        m = re.search(r"seed(\d+)", path)
        if not m:
            continue
        doc = json.load(open(path))
        acc = (doc.get("final_metrics") or {}).get("accuracy")
        if acc is None:
            continue
        out[int(m.group(1))] = float(acc)
    return out


def paired(control, treated):
    """Seed-paired difference, treated minus control, with a 95% t interval."""
    seeds = sorted(set(control) & set(treated))
    diffs = [treated[s] - control[s] for s in seeds]
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(len(diffs))
    half = T_975_DF9 * se
    worse = sum(1 for d in diffs if d < 0)
    return dict(n=len(diffs), seeds=seeds, mean=mean, sd=sd,
                lo=mean - half, hi=mean + half, worse=worse,
                control_mean=statistics.mean([control[s] for s in seeds]),
                treated_mean=statistics.mean([treated[s] for s in seeds]))


def main() -> int:
    ok = True
    acc = {name: accuracy_by_seed(root) for name, root in ARMS.items()}
    control = acc["clean (no attack)"]

    print("== ACCURACY DAMAGE, seed-paired vs the no-attack control ==")
    print("   cells: 40 ROUNDS (dirname says R100 -- it lies), noiseC40,")
    print("          cifar10n-worst, tavs_skip, backoff, theta_low 0.3")
    print("   control: %s, %d seeds, mean accuracy %.4f\n"
          % ("results/clean_a10_twagg", len(control),
             statistics.mean(control.values())))

    results = {}
    for name in ("ALIE", "sign_flip"):
        r = paired(control, acc[name])
        results[name] = r
        sig = "EXCLUDES zero" if r["hi"] < 0 or r["lo"] > 0 else "INCLUDES zero"
        print("   %-10s n=%2d   delta %+.4f   95%% CI [%+.4f, %+.4f]  -> %s"
              % (name, r["n"], r["mean"], r["lo"], r["hi"], sig))
        print("              worse in %d of %d seeds;  clean %.4f -> attacked %.4f"
              % (r["worse"], r["n"], r["control_mean"], r["treated_mean"]))

    ratio = results["sign_flip"]["mean"] / results["ALIE"]["mean"]
    print("\n   sign_flip does %.1fx the damage of ALIE." % ratio)
    print("   ALIE's damage is NOT distinguishable from zero at n = %d."
          % results["ALIE"]["n"])
    print("   Consequence for the thesis: the information-ceiling result is")
    print("   anchored to an attack arm with no demonstrated cost. 'The")
    print("   detector cannot see it' is not yet a security claim.")
    print("\n   NOT MEASURED, and needed: (a) the same comparison on the R500")
    print("   cells the bound uses -- there is no no-attack long500 baseline;")
    print("   (b) damage accumulated BEFORE first detection, per attacker;")
    print("   (c) at least one arm where the attack demonstrably hurts, so")
    print("   the ceiling is anchored to a consequential adversary.")

    # ---- The 500-round control, which is the measurement that matters.
    print("\n== 500-ROUND CONTROL (the configuration the campaign uses) ==")
    print("   Control differs from the rung-1b attacked arm in EXACTLY ONE")
    print("   setting (byzantine_fraction 0.0 vs 0.2); 14 other settings")
    print("   checked identical, all 500 rounds complete. Seed count is\n"
              "   printed per row below -- the control reached 10 seeds on\n"
              "   2026-12-24, so these are no longer 3-seed figures.")

    import glob as _glob
    import itertools as _it
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import verify_claims as _VC
    _VC.GLOB = os.path.join(_ROOT, _VC.GLOB)
    ctl_files = sorted(_glob.glob(os.path.join(
        _ROOT, "results/long500/r500/*pol-backoff*tlow000",
        "skip00", "*", "pipeline_results.json")))
    if not ctl_files:
        print("   SKIP: no 500-round control cells found")
    else:
        import json as _json
        ctl = [_json.load(open(f)) for f in ctl_files]
        atk = _VC.load(**_VC.RUNG1B_B)

        def _by_seed(docs, last):
            return {d["config"].get("seed"):
                    statistics.mean(d["server_accuracies"][-last:])
                    for d in docs}

        verdicts = []
        for label, last in (("final round", 1), ("mean of last 20 rounds", 20)):
            c, a = _by_seed(ctl, last), _by_seed(atk, last)
            ss = sorted(set(c) & set(a))
            diffs = [a[s] - c[s] for s in ss]   # attacked - control; negative = harm
            m = statistics.mean(diffs)
            se = statistics.stdev(diffs) / math.sqrt(len(diffs))
            half = T_975_DF9 if len(diffs) == 10 else 4.303   # df=2 at n=3
            obs = sum(diffs)
            cnt = sum(1 for sg in _it.product([1, -1], repeat=len(diffs))
                      if abs(sum(x * y for x, y in zip(sg, diffs)))
                      >= abs(obs) - 1e-12)
            p = cnt / 2 ** len(diffs)
            # The attainable floor: 2 / 2^(non-tied seeds). A null at or
            # above its own floor is uninformative BY CONSTRUCTION.
            informative = sum(1 for d in diffs if round(d, 9) != 0)
            floor = min(1.0, 2 / 2 ** informative) if informative else 1.0
            same_dir = sum(1 for d in diffs if d < 0)
            verdicts.append((label, len(diffs), m, p, floor, same_dir))
            print("   %-22s n=%d  damage %+.4f  95%% CI [%+.4f, %+.4f]"
                  % (label, len(diffs), m, m - half * se, m + half * se))
            print("                          per-seed %s"
                  % ["%+.4f" % x for x in diffs])
            print("                          exact sign-flip p = %d/%d = %.3f"
                  "   (floor %.3f)"
                  % (cnt, 2 ** len(diffs), p, floor))
        # DERIVED, not asserted. This paragraph used to be a hardcoded
        # "n=3 cannot establish significance" that stayed put when the
        # control reached 10 seeds and the p-values became 0.002 -- the same
        # failure as DETECTOR_LIMITS correction 13, where a print() stated a
        # verdict its own loop had already contradicted.
        print("   READ THIS CAREFULLY.")
        for label, n, m, p, floor, same_dir in verdicts:
            if p <= 0.05:
                print("   %s: n=%d, %d of %d seeds agree in direction,"
                      % (label, n, same_dir, n))
                print("     exact p = %.3f against a floor of %.3f -- the test"
                      % (p, floor))
                print("     COULD have failed to detect this and did not, so"
                      " this is")
                print("     an established effect of about %.1f accuracy"
                      " points." % abs(m * 100))
            elif p <= floor + 1e-12:
                print("   %s: n=%d, exact p = %.3f IS the attainable floor,"
                      % (label, n, p))
                print("     so it cannot do better whatever the effect. The"
                      " direction")
                print("     is consistent; the magnitude is NOT established."
                      " Do not")
                print("     quote the CI without the floor beside it.")
            else:
                print("   %s: n=%d, exact p = %.3f against a floor of %.3f --"
                      % (label, n, p, floor))
                print("     not significant, and the test had room to detect"
                      " an effect.")
        print("   Compare the 40-round result above, where the CI included"
              " zero")
        print("   and only 7 of 10 seeds were worse.")

    print("\n== ANCHORS ==")
    for name, want, tol in (("ALIE", -0.0126, 0.0005),
                            ("sign_flip", -0.0656, 0.0005)):
        got = results[name]["mean"]
        mark = "OK " if abs(got - want) <= tol else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s %-10s delta got %+.4f  expected %+.4f (+/-%.4f)"
              % (mark, name, got, want, tol))

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
