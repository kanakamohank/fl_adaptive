#!/usr/bin/env python3
r"""Before extending an arm: does the pinned MATCH_P still name the cells on disk?

WHY THIS EXISTS. Extending an arm with more seeds re-runs the matched uniform
stage. That stage names its output directory from the verification rate:
`unif%04d` of round(p * 1000). If the pinned MATCH_P rounds to a different
integer than the finished cells did, `--skip-completed` stops recognising
them, the stage re-runs them into a SECOND directory, and the arm forks.

That is not hypothetical. It happened once: seeds 4-7 moved a recomputed
rate from 0.2178 to 0.2130, the tag went unif0218 -> unif0213, and three of
eight cells were wasted.

The sign_flip arm makes it worse, because its rate sits EXACTLY on a
rounding boundary: 0.2985 * 1000 = 298.5, and Python's round() is
banker's rounding, so it gives 298, not 299. A value 0.0001 higher tags
unif0299 and forks the arm.

Run this before any seed extension. It needs no GPU and takes a second:

    python3 experiments/preflight_match_p.py 0.2985 sign_flip
    python3 experiments/preflight_match_p.py 0.213          # the ALIE arm

Exit 0 means the tag matches exactly one existing uniform directory for that
attack. Anything else means DO NOT START THE RUN.
"""
import glob
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tag_for(p):
    """The uniform directory segment for a pinned rate.

    Mirrors pilot_skip_comparison.py:284 exactly -- int(round(p * 1000)),
    formatted %04d. Kept as a one-line mirror rather than an import because
    that module pulls in torch, which the preflight must not require.
    """
    return "unif%04d" % int(round(float(p) * 1000))


def rung_of(dirname):
    """The experiment a uniform directory belongs to: its whole name with
    the rate segment removed.

    An attack has many legitimate uniform tags -- one per detector, rung,
    noise level and rescale window. Those are DIFFERENT EXPERIMENTS, not
    forks. Two directories are a fork only when they differ in NOTHING BUT
    the rate, which is exactly what this strips out.
    """
    return re.sub(r"_unif\d{4}", "_unif____", dirname)


def existing_uniform_tags(attack):
    """Uniform cells on disk for this attack.

    Returns {rung: {tag: [seed dirs]}} so a caller can tell a genuine fork
    (two tags inside one rung) from the normal case of one tag per rung.
    """
    pat = os.path.join(_ROOT, "results/long500/r500",
                       "*pol-uniform*atk-%s_*" % attack)
    out = {}
    for d in sorted(glob.glob(pat)):
        base = os.path.basename(d)
        m = re.search(r"_(unif\d{4})_", base)
        if not m:
            continue
        seeds = sorted(os.path.basename(s) for s in
                       glob.glob(os.path.join(d, "skip00", "*seed*")))
        out.setdefault(rung_of(base), {}).setdefault(
            m.group(1), []).extend(seeds)
    return out


def control_dirs():
    """No-attack control directories (backoff, byz = 0) and their seeds.

    A control carries no byz/atk segments in its path, because the tag code
    only adds them when byzantine_fraction > 0. So the control for one rung
    is a single directory, and more than one means the rungs differ in
    something -- noise, rescale, theta_low -- which makes them different
    controls and not one arm.
    """
    out = {}
    for d in sorted(glob.glob(os.path.join(
            _ROOT, "results/long500/r500", "*pol-backoff*"))):
        base = os.path.basename(d)
        if "byz" in base or "atk-" in base:
            continue
        out[base] = sorted(
            os.path.basename(s) for s in
            glob.glob(os.path.join(d, "skip00", "*seed*")))
    return out


def check_control(want_seeds) -> int:
    """Report the control arm: one directory, and which seeds are missing."""
    dirs = control_dirs()
    print("NO-ATTACK CONTROL (backoff, byzantine_fraction = 0)")
    if not dirs:
        print("\nNo control cells on disk at all.")
        return 1
    print("\nControl directories found: %d" % len(dirs))
    for base, seeds in sorted(dirs.items()):
        nums = sorted(int(re.search(r"seed(\d+)", s).group(1))
                      for s in seeds if re.search(r"seed(\d+)", s))
        print("   %s" % base)
        print("      %2d seed(s): %s" % (len(nums), nums))
    if len(dirs) > 1:
        print("\nREFUSE: more than one control directory. These are different")
        print("controls (they differ in noise, rescale or theta_low), not one")
        print("arm -- adding seeds would extend whichever one your settings")
        print("happen to name. Decide which rung you are controlling for.")
        return 1

    base, seeds = next(iter(dirs.items()))
    have = sorted(int(re.search(r"seed(\d+)", s).group(1))
                  for s in seeds if re.search(r"seed(\d+)", s))
    missing = [s for s in want_seeds if s not in have]
    print("\nWanted seeds: %s" % want_seeds)
    if not missing:
        print("OK: every wanted seed is already present. Nothing to run.")
        return 0
    print("MISSING:      %s   <-- the run will add exactly these" % missing)
    print("\nOK: one control directory, so the new seeds land beside the")
    print("existing ones. Re-run this after the run: it must still show ONE")
    print("directory, now holding %d seeds." % len(want_seeds))
    return 0


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    if argv[1] == "--control":
        want = [int(x) for x in argv[2].split(",")] if len(argv) > 2 \
            else list(range(1, 11))
        return check_control(want)
    p = argv[1]
    attack = argv[2] if len(argv) > 2 else "alie"
    want = tag_for(p)

    print("MATCH_P        = %s" % p)
    print("  x 1000       = %r" % (float(p) * 1000))
    print("  round()      = %d   (banker's rounding: .5 goes to EVEN)"
          % int(round(float(p) * 1000)))
    print("  -> tag       = %s" % want)
    print("attack         = %s" % attack)

    rungs = existing_uniform_tags(attack)
    if not rungs:
        print("\nNo uniform cells on disk for attack '%s'." % attack)
        print("This is a NEW arm, so there is no tag to match and no MATCH_P")
        print("to pin yet. Run the BACKOFF_ONLY pass first, read the realised")
        print("cost off long500_gate.py --rates, then come back.")
        return 1

    # An attack has one uniform tag per EXPERIMENT (detector, rung, noise,
    # rescale). Several tags across different rungs is normal; two tags
    # inside one rung is the fork this script exists to prevent.
    hit, forked, rc = [], [], 0
    print("\nUniform cells on disk for this attack, grouped by experiment:")
    for rung, tags in sorted(rungs.items()):
        print("   %s" % rung)
        for tag, seeds in sorted(tags.items()):
            mark = "   <-- MATCH_P names this" if tag == want else ""
            print("      %s  %2d seed(s)%s" % (tag, len(seeds), mark))
            if tag == want:
                hit.append((rung, seeds))
        if len(tags) > 1:
            forked.append(rung)

    if forked:
        # ADVISORY ONLY, deliberately. Two rates under one directory
        # signature is sometimes a genuine fork -- the ALIE rung-1b arm
        # really does carry unif0213 and unif0218 from the incident where
        # three cells were wasted -- but it is also the NORMAL state of a
        # rung swept over several backoff_s values, because the uniform
        # directory name does not record which s it was matched to. This
        # cannot tell those apart, so it reports and does not block.
        print("\nNOTE: these experiments hold more than one rate. That is a")
        print("fork if the rates were meant to be the same comparison, and")
        print("normal if they are matched to different backoff_s values --")
        print("the directory name does not record s, so check before")
        print("treating any of them as one arm:")
        for r in forked:
            print("   %s" % r)

    if not hit:
        print("\nREFUSE: MATCH_P=%s tags %s, which is NOT on disk." % (p, want))
        print("Starting the run would create a SECOND uniform directory and")
        print("fork the arm. Either pin the rate that produces one of the")
        print("tags above, or accept that this is a new arm.")
        n_want = int(round(float(p) * 1000))
        for rung, tags in sorted(rungs.items()):
            for tag in sorted(tags):
                if abs(int(tag[4:]) - n_want) <= 1:
                    print("  NOTE: %s is 1 step away (%s). A rate of %.4f "
                          "tags it." % (tag, rung, int(tag[4:]) / 1000.0))
        return 1

    if len(hit) > 1:
        print("\nREFUSE: %s matches %d different experiments, so MATCH_P "
              "alone does not say which arm you mean:" % (want, len(hit)))
        for rung, _s in hit:
            print("   %s" % rung)
        print("Narrow the run with NOISE / RESCALE / DET_* before starting.")
        return 1

    rung, seeds = hit[0]
    print("\nOK: %s exists in exactly one experiment and holds %d seed(s)."
          % (want, len(seeds)))
    print("   %s" % rung)
    print("--skip-completed will recognise them, so the run adds only the")
    print("missing seeds.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
