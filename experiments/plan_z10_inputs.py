#!/usr/bin/env python3
r"""The measurements docs/PLAN_Z10_SCHEDULING_ARM.md is built on.

WHY THIS EXISTS AND NOT A SCRATCH SCRIPT. This project has twice put
numbers into a document from a throwaway script that no repo file
contained, and twice a reviewer could reproduce none of them
(src/tests/test_arm_contrast.py's docstring records the first; the
0.5692 ceiling in NEXT_DETECTOR.md S2.1 is the second, still open). The
z=10 plan turns on ONE measurement -- that the registered primary
endpoint is degenerate at this dose -- so that measurement is committed
code from the start.

Everything here reads cells already on disk through the production
loaders (`verify_claims.load`, `verify_targeting_decomposition`). It runs
no experiment and writes nothing.

Run:  python3 -I experiments/plan_z10_inputs.py
Exit 0 if the plan's premises still hold, 1 if any has changed.
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics as st
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import verify_claims as VC  # noqa: E402
import verify_targeting_decomposition as VTD  # noqa: E402

VC.GLOB = os.path.join(_ROOT, VC.GLOB)

# The arm the missing uniform partner must be cost-matched against.
Z10_REFALL = dict(VC.RUNG1B_B, kets=True, z=10.0, refall=True)
Z10_KETS = dict(VC.RUNG1B_B, kets=True, z=10.0)
Z1_PUBLISHED = dict(VC.RUNG1B_B)
Z1_KETS = dict(VC.RUNG1B_B, kets=True)
Z1_REFALL = dict(VC.RUNG1B_B, refall=True)

# The plan's pre-registered tau, and B3's, so the contrast is visible.
PLAN_TAU = 25
B3_TAU = 100


def cells_by_dose():
    """Every cell under the campaign glob, counted by attack amplitude.

    FULL POPULATION, not a probe. The plan says "only z=1 and z=10 exist";
    an earlier version of that claim rested on testing five candidate
    values, which is not proof of an absolute.
    """
    out = Counter()
    for path in sorted(glob.glob(VC.GLOB, recursive=True)):
        try:
            with open(path) as fh:
                cfg = json.load(fh).get("config", {})
        except (OSError, ValueError):
            continue
        out[float((cfg.get("attack_intensities") or [1.0])[0])] += 1
    return out


def design_space():
    """Which (policy, detector, tlow, dose, kets, refall) cells exist.

    Read from the cell directory name, which is how `verify_claims` itself
    identifies a cell. The point of the table is the EMPTY row: uniform at
    z=10.
    """
    out = Counter()
    for path in sorted(glob.glob(VC.GLOB, recursive=True)):
        parts = os.path.relpath(path, _ROOT).split(os.sep)
        if len(parts) < 4:
            continue
        d = parts[3]
        pol = (re.search(r"_pol-([a-z0-9]+)_", d) or [None, "?"])[1]
        det = "synthetic" if "synth" in d else "bvd"
        tlow = (re.search(r"_tlow(\d+)", d) or [None, ""])[1]
        ai = (re.search(r"_ai-(\d+)", d) or [None, "z1"])[1]
        out[(pol, det, tlow, ai, "kets" if "_kets" in d else "-",
             "refall" if "_refall" in d else "-")] += 1
    return out


def never_caught(filt, tau=B3_TAU):
    """Per-seed never-caught fraction -- PREREGISTRATION B2's endpoint.

    Calls `VTD.rmttd_by_seed`, the production implementation, rather than
    re-deriving the fraction from `detection_delay`.
    """
    r = VTD.rmttd_by_seed(VC.load(**filt), tau=tau)
    return [r[s][1] for s in sorted(r)]


def rmttd_at(filt, tau):
    r = VTD.rmttd_by_seed(VC.load(**filt), tau=tau)
    return [r[s][0] for s in sorted(r)]


def verify_rate(filt):
    """Realised verification rate per seed: sum(verified)/sum(sampled).

    This is the quantity the fixed-rate comparator must be matched to. It
    is a RATE over the whole run, not a per-round average, because the
    budget the comparison matches is the total number of checks.
    """
    out = []
    for doc in VC.load(**filt):
        sh = doc.get("scheduling_history") or []
        nv = sum(int(e.get("num_verified") or 0) for e in sh)
        ns = sum(int(e.get("num_sampled") or e.get("cohort_size") or 10)
                 for e in sh)
        if ns:
            out.append(nv / ns)
    return out


def final_accuracy(filt):
    out = []
    for doc in VC.load(**filt):
        a = doc.get("server_accuracies") or []
        if a:
            out.append(float(a[-1]))
    return out


def _msd(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, min(v), max(v))


def main() -> int:
    ok = True

    def check(label, got, want, tol=0.0005):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print("   %s %-46s got %-10.4f expected %s"
              % ("OK " if good else "FAIL", label, got, want))

    print("PLAN_Z10_SCHEDULING_ARM.md -- the premises, re-measured\n")

    print("[1] every dose on disk (FULL POPULATION, not a probe)")
    by_dose = cells_by_dose()
    for z, n in sorted(by_dose.items()):
        print("    z = %-6g %4d cells" % (z, n))
    if sorted(by_dose) != [1.0, 10.0]:
        print("    CHANGED: the plan's section 2 says exactly z=1 and z=10.")
        ok = False
    else:
        print("    OK  exactly two amplitudes, so z=2/3/5 have no cells")

    print("\n[2] the design space -- the point is the row that is ABSENT")
    for k, n in sorted(design_space().items()):
        print("    %-8s %-9s tlow=%-4s ai=%-4s %-5s %-7s %d cells" % (k + (n,)))
    uni10 = [k for k in design_space() if k[0] == "uniform" and k[3] == "100"]
    if uni10:
        print("    CHANGED: a uniform z=10 arm now exists -- the plan is DONE.")
        ok = False
    else:
        print("    OK  uniform has ZERO cells at z=10: that is the arm to run")

    print("\n[3] BLOCKING FINDING: is B2 (never-caught) degenerate at z=10?")
    for label, filt in (("z=1 published", Z1_PUBLISHED),
                        ("z=1 instrumented", Z1_KETS),
                        ("z=10 instrumented", Z10_KETS)):
        nc = never_caught(filt)
        print("    %-18s %s" % (label, [round(x, 3) for x in nc]))
    nc10 = never_caught(Z10_KETS)
    zeros = sum(1 for x in nc10 if x == 0.0)
    print("    z=10 seeds at exactly zero: %d of %d" % (zeros, len(nc10)))
    if zeros < 9:
        print("    CHANGED: section 3 rests on 9 of 10 seeds at zero.")
        ok = False
    else:
        print("    OK  the backoff arm alone pins the endpoint; B2 cannot "
              "resolve a\n        difference here, exactly as B8a measured "
              "at synthetic recall 0.3")

    print("\n[4] tau sensitivity on the z=10 backoff arm")
    print("    %-5s %9s %7s %7s %8s" % ("tau", "mean", "sd", "min", "max"))
    for tau in (8, 16, PLAN_TAU, 50, B3_TAU):
        m, sd, lo, hi = _msd(rmttd_at(Z10_KETS, tau))
        mark = "  <- plan's primary" if tau == PLAN_TAU else ""
        print("    %-5d %9.2f %7.2f %7.2f %8.2f%s" % (tau, m, sd, lo, hi, mark))
    sd25 = _msd(rmttd_at(Z10_KETS, PLAN_TAU))[1]
    sd100 = _msd(rmttd_at(Z10_KETS, B3_TAU))[1]
    if not sd25 < sd100:
        print("    CHANGED: tau=25 was chosen because its sd is smaller.")
        ok = False
    else:
        print("    OK  sd at tau=%d is %.2f against %.2f at tau=%d"
              % (PLAN_TAU, sd25, sd100, B3_TAU))

    print("\n[5] the cost-matching rate for the missing comparator")
    for label, filt in (("z=1 backoff published", Z1_PUBLISHED),
                        ("z=1 backoff refall", Z1_REFALL),
                        ("z=10 backoff kets", Z10_KETS),
                        ("z=10 backoff kets+refall", Z10_REFALL)):
        m, _sd, lo, hi = _msd(verify_rate(filt))
        print("    %-26s mean %.4f  (min %.4f max %.4f)" % (label, m, lo, hi))
    rate = st.mean(verify_rate(Z10_REFALL))
    print("    -> the plan's --uniform-verify-p is %.3f" % round(rate, 3))

    print("\n[6] room for the co-primary accuracy endpoint")
    for label, filt in (("z=1 published", Z1_PUBLISHED),
                        ("z=10 instrumented", Z10_KETS)):
        m, sd, _lo, _hi = _msd(final_accuracy(filt))
        print("    %-18s final accuracy %.4f (sd %.4f)" % (label, m, sd))

    print("\n== ANCHORS ==")
    check("z=10 kets+refall verification rate", rate, 0.2319)
    check("z=10 RMTTD at tau=100", _msd(rmttd_at(Z10_KETS, B3_TAU))[0], 4.30)
    check("z=10 RMTTD at tau=25", _msd(rmttd_at(Z10_KETS, PLAN_TAU))[0], 2.61)
    check("z=1 published never-caught mean",
          st.mean(never_caught(Z1_PUBLISHED)), 0.21)
    check("z=10 never-caught mean", st.mean(nc10), 0.01)
    check("z=10 final accuracy", st.mean(final_accuracy(Z10_KETS)), 0.3510)
    check("z=1 final accuracy", st.mean(final_accuracy(Z1_PUBLISHED)), 0.5699)

    print("\n%s" % ("ALL PLAN PREMISES HOLD" if ok
                    else "A PREMISE HAS CHANGED -- re-read the plan"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
