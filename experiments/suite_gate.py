#!/usr/bin/env python3
"""Skip the test suite when nothing it depends on has changed.

WHY THIS EXISTS
---------------
The full suite takes about 30 minutes (measured: 1,787 s for 740 tests on
2026-12-28), and most turns change a docstring or a line of prose. Re-running
everything then is 30 minutes spent proving that nothing moved.

But "nothing changed" has to MEAN something, or this becomes a way to ship a
break. So the gate records a STATE KEY of everything the suite reads, and
refuses to skip unless that key is identical to the one stored by the last
green run.

WHAT GOES INTO THE KEY -- and why the obvious version is wrong
--------------------------------------------------------------
The tempting version hashes the source files. That is not enough here,
because many tests in this repo read the REAL results tree
(`results/**/pipeline_results.json`, 1.8 GB, 135 files): the figure anchors,
the cohort table, verify_claims' 26 claims. A new cell landing changes what
those tests assert while every .py file is untouched. A source-only gate
would skip the suite on exactly the change most likely to break it.

So the key covers three things:
  1. every tracked and untracked source file's content hash (git handles this),
  2. the identity of every results file -- path, size and mtime (NOT content:
     hashing 1.8 GB takes longer than the tests it would save),
  3. the Python version and the installed pytest version, because the suite's
     result depends on them and both have changed under this project before.

WHAT IT DELIBERATELY DOES NOT DO
--------------------------------
It does not decide WHICH tests to run. Partial selection by file is a
different tool (`pytest --testmon`), and this project's rule is that a change
landing a new CLAIM carries the whole suite. The gate's only job is the
all-or-nothing question: has anything at all changed since the last green run?

A stale skip is the one failure mode that matters, so the key is built from
cheap, conservative signals: if anything is uncertain (git missing, a results
file unreadable), it returns a key that cannot match and the suite runs.

Usage:
    python3 experiments/suite_gate.py --check     # exit 0 = safe to skip
    python3 experiments/suite_gate.py --record    # store the current key
    python3 experiments/suite_gate.py --explain   # say what changed

Typical:
    python3 experiments/suite_gate.py --check || {
        python3 -m pytest src/tests -q && \
        python3 experiments/suite_gate.py --record
    }
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
STATE = os.path.join(_ROOT, ".suite_state.json")

# The results globs the tests actually read. Kept explicit rather than
# "everything under results/", because the figure PNGs and PDFs live there
# too and are OUTPUTS of the suite -- including them would mean the gate
# never matched after a figure regeneration.
RESULT_GLOBS = ("results/**/pipeline_results.json",)


def _git(*args):
    """Run git, returning stdout, or None if git is unavailable."""
    try:
        out = subprocess.run(("git",) + args, cwd=_ROOT, capture_output=True,
                             text=True, timeout=120)
    except Exception:
        return None
    return out.stdout if out.returncode == 0 else None


def source_key():
    """A hash of every source file git knows about, tracked or not.

    Uses git's own content hashing, which is what git already computed for
    the index -- far cheaper than reading the files here, and it picks up
    untracked and modified files alike.
    """
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "-uall")
    if head is None or status is None:
        return None            # no git -> cannot prove anything -> never skip
    h = hashlib.sha256()
    h.update(head.encode())
    # The porcelain listing names every modified/untracked path but not its
    # CONTENT, so hash the working-tree diff too, and the untracked files.
    diff = _git("diff", "HEAD") or ""
    h.update(diff.encode())
    for line in status.splitlines():
        if not line.startswith("?? "):
            continue
        path = os.path.join(_ROOT, line[3:].strip().strip('"'))
        try:
            with open(path, "rb") as f:
                h.update(hashlib.sha256(f.read()).hexdigest().encode())
        except OSError:
            return None        # unreadable -> cannot prove anything
    h.update(status.encode())
    return h.hexdigest()


def data_key():
    """Identity of the results files: path, size, mtime -- not content.

    Content hashing 1.8 GB costs more than the suite it would save. Size and
    mtime miss a same-size edit that preserves mtime, which does not happen
    to these files: they are written once by a run and never edited.
    """
    import glob
    h = hashlib.sha256()
    n = 0
    for pat in RESULT_GLOBS:
        for path in sorted(glob.glob(os.path.join(_ROOT, pat),
                                     recursive=True)):
            try:
                st = os.stat(path)
            except OSError:
                return None, 0
            rel = os.path.relpath(path, _ROOT)
            h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}".encode())
            n += 1
    return h.hexdigest(), n


# The slow-marked test files, each with every source whose change could
# alter its result: its own file, the experiments module it drives, and the
# modules those import. Listed explicitly because an import closure computed
# at runtime would itself be a thing that can silently go wrong, and a
# reviewer on 2027-01-02 found the first version of this list complete by
# NAME but missing 16 transitively reachable modules.
SLOW_DEPS = {
    "src/tests/test_cell_index.py": [
        "experiments/verify_claims.py", "experiments/cell_identity.py"],
    "src/tests/test_preflight_kets.py": [
        "experiments/preflight_kets.py", "experiments/pilot_skip_comparison.py",
        "experiments/verify_claims.py", "experiments/cell_identity.py"],
    "src/tests/test_arm_contrast_anchors.py": [
        "experiments/verify_detector_cohort.py", "experiments/power_analysis.py",
        "experiments/verify_targeting_decomposition.py",
        "experiments/verify_claims.py", "experiments/cell_identity.py"],
    "src/tests/test_dose_intervals.py": [
        "experiments/verify_auc.py", "experiments/power_analysis.py"],
    "src/tests/test_plan_z10_inputs.py": [
        "experiments/plan_z10_inputs.py", "experiments/verify_claims.py",
        "experiments/verify_targeting_decomposition.py",
        "experiments/cell_identity.py"],
    "src/tests/test_signal_ceiling.py": [
        "experiments/verify_signal_ceiling.py",
        "experiments/verify_detector_cohort.py", "experiments/verify_claims.py",
        "experiments/cell_identity.py", "experiments/power_analysis.py",
        "experiments/verify_targeting_decomposition.py"],
    "src/tests/test_accumulation.py": [
        "experiments/verify_accumulation.py", "experiments/power_analysis.py",
        "experiments/analysis/oracle/_signals.py"],
}


def slow_src_key():
    """{path: sha256} for every source the slow tests depend on.

    CONTENT hashes, not `git diff`. The first version of the fast-path
    guard asked `git diff HEAD`, which cannot see a COMMITTED change -- so
    editing a slow test, committing, and running the fast suite recorded a
    green no slow test stood behind. A missing file is recorded as
    "MISSING" rather than skipped, so a typo in this table shows up as a
    permanent mismatch instead of a permanent no-op.
    """
    out = {}
    for deps in SLOW_DEPS.values():
        for rel in deps:
            if rel in out:
                continue
            path = os.path.join(_ROOT, rel)
            try:
                with open(path, "rb") as f:
                    out[rel] = hashlib.sha256(f.read()).hexdigest()
            except OSError:
                out[rel] = "MISSING"
    for rel in SLOW_DEPS:
        path = os.path.join(_ROOT, rel)
        try:
            with open(path, "rb") as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            out[rel] = "MISSING"
    return out


def changed_slow_files(old, cur):
    """Slow TEST FILES whose own source or any dependency moved.

    Returns None when the comparison cannot be made at all (no recorded
    state, or a state recorded before this field existed), which the caller
    must treat as "run everything" rather than "nothing changed".
    """
    if not old or "slow_src" not in old:
        return None
    o, c = old["slow_src"], cur["slow_src"]
    moved = {k for k in set(o) | set(c) if o.get(k) != c.get(k)}
    if not moved:
        return []
    out = []
    for test, deps in SLOW_DEPS.items():
        if test in moved or any(d in moved for d in deps):
            out.append(test)
    return sorted(out)


def env_key():
    try:
        import pytest
        pv = pytest.__version__
    except Exception:
        pv = "none"
    return f"py{sys.version_info.major}.{sys.version_info.minor}." \
           f"{sys.version_info.micro}-pytest{pv}"


def current():
    src = source_key()
    dat, n = data_key()
    return {"source": src, "data": dat, "result_files": n, "env": env_key(),
            "slow_src": slow_src_key()}


def load_state():
    try:
        with open(STATE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true",
                   help="exit 0 if the suite can be skipped, 1 if it must run")
    g.add_argument("--record", action="store_true",
                   help="store the current state as the last GREEN run")
    g.add_argument("--explain", action="store_true",
                   help="say what changed, and exit 0 either way")
    g.add_argument("--slow-plan", action="store_true",
                   help="print what a FAST run must do before it may record "
                        "a green state. First line is ALL, NONE, or SOME; "
                        "any further lines name slow test files to run. "
                        "Exit 0 always; read the first line.")
    ap.add_argument("--summary", default="",
                    help="with --record: the pytest summary line to store, so "
                         "a later skip can quote what it is standing on")
    a = ap.parse_args()

    cur = current()
    old = load_state()

    if a.slow_plan:
        # ALL  -> the fast path may not record; run everything.
        # NONE -> the fast path may record as-is.
        # SOME -> the fast path may record after running the files listed.
        if cur["data"] is None or cur["slow_src"] is None:
            print("ALL")
            print("# could not read the repository state")
            return 0
        if old is None or "slow_src" not in old:
            print("ALL")
            print("# no green state recorded with slow-dependency hashes")
            return 0
        if old.get("data") != cur["data"]:
            print("ALL")
            print("# the results tree moved (%s -> %s files); every slow "
                  "test reads it" % (old.get("result_files"),
                                     cur["result_files"]))
            return 0
        files = changed_slow_files(old, cur)
        if files is None:
            print("ALL")
            return 0
        if not files:
            print("NONE")
            return 0
        print("SOME")
        for f in files:
            print(f)
        return 0

    if a.record:
        cur["summary"] = a.summary
        cur["recorded_utc"] = __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(timespec="seconds")
        with open(STATE, "w") as f:
            json.dump(cur, f, indent=2, sort_keys=True)
        print(f"recorded green state ({cur['result_files']} result files)")
        if a.summary:
            print(f"  standing on: {a.summary}")
        return 0

    if cur["source"] is None or cur["data"] is None:
        print("RUN THE SUITE: could not read the repository state "
              "(git missing, or a results file unreadable). Refusing to "
              "claim nothing changed.")
        return 0 if a.explain else 1

    if old is None:
        print("RUN THE SUITE: no green state recorded yet.")
        return 0 if a.explain else 1

    changed = [k for k in ("source", "data", "env") if old.get(k) != cur[k]]
    if not changed:
        print(f"SAFE TO SKIP: source, results ({cur['result_files']} files) "
              f"and environment are identical to the last green run.")
        if old.get("summary"):
            print(f"  that run: {old['summary']}")
        if old.get("recorded_utc"):
            print(f"  recorded: {old['recorded_utc']}")
        return 0

    names = {"source": "source files (tracked, modified or untracked)",
             "data": f"results tree ({old.get('result_files')} files -> "
                     f"{cur['result_files']})",
             "env": f"environment ({old.get('env')} -> {cur['env']})"}
    print("RUN THE SUITE. Changed since the last green run:")
    for k in changed:
        print(f"  - {names[k]}")
    return 0 if a.explain else 1


if __name__ == "__main__":
    raise SystemExit(main())
