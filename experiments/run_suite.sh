#!/usr/bin/env bash
# Run the test suite only when something it depends on has changed.
#
# The suite takes ~30 minutes (measured 1,787 s for 740 tests). Most turns
# change prose or a comment. This asks the gate first, runs pytest only if
# the gate says the state moved, and records a new green state ONLY on a
# clean run.
#
# THE RULE THE RECORDING ENFORCES: a green state is recorded only after a
# run that actually passed, in the same invocation. Recording by hand after
# the fact is how a state gets stored that no run stands behind -- which
# happened the first time this was set up: the state was recorded from a
# suite run that predated the gate's own tests.
#
#   ./experiments/run_suite.sh              # gate, then suite if needed
#   ./experiments/run_suite.sh --force      # always run, then record
#   ./experiments/run_suite.sh --explain    # just say what changed
#
# Anything after the flags is passed to pytest, e.g.
#   ./experiments/run_suite.sh -k detector
# NOTE: a filtered run does NOT record a green state. Only the whole suite
# can stand behind one.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python3.13}
GATE="$PY experiments/suite_gate.py"
# Pre-existing environment failures are tolerated by the recorder: scipy and
# flwr are absent in this container and 12 tests cannot run without them.
# The count is pinned so a NEW failure is never mistaken for one of these.
EXPECTED_FAILS=${EXPECTED_FAILS:-12}

case "${1:-}" in
  --explain) exec $GATE --explain ;;
  --force)   shift; FORCE=1 ;;
  --all)     shift; FORCE=1; FORCE_ALL=1 ;;
  *)         FORCE=0 ;;
esac
FORCE_ALL=${FORCE_ALL:-0}

if [ "$FORCE" = "0" ]; then
  if $GATE --check; then
    echo
    echo "Suite skipped. Pass --force to run it anyway."
    exit 0
  fi
fi

echo
# Parallel workers when pytest-xdist is installed, serial when it is not.
# NOT hard-required: the Mac venv that runs the experiments does not have
# it, and a missing dev dependency must not stop the suite from running.
#
# Safe to parallelise only because the cell index now writes a PER-PROCESS
# temp file (verify_claims.py _save_index). With the old fixed ".tmp" path
# four workers published each other's partial files -- see
# src/tests/test_cell_index_concurrency.py.
# SLOW TESTS: excluded by default, run when they could actually break.
#
# Measured 2026-12-31 (pytest --durations=30, 4 cores): the two integration
# files hold 643 of the 928 CPU-seconds profiled -- test_preflight_kets.py
# 333 and test_cell_index.py 310, 282 of the latter in one full-parse test.
# The suite is CPU-bound in aggregate, so excluding them is the only lever
# that moves the wall clock much.
#
# They are NOT optional: they catch cache-correctness and run-config bugs.
# So they run whenever something they guard has changed --
#   * the results tree moved (the cell index is a cache OF that tree), or
#   * their own sources, or the loader/preflight they exercise, changed
# -- and `--all` forces them regardless. Never silently skipped: the run
# prints which branch it took.
SLOW_SRC="src/tests/test_cell_index.py src/tests/test_preflight_kets.py
          src/tests/test_arm_contrast_anchors.py src/tests/test_dose_intervals.py
          src/tests/test_plan_z10_inputs.py experiments/plan_z10_inputs.py
          src/tests/test_signal_ceiling.py experiments/verify_signal_ceiling.py
          src/tests/test_accumulation.py experiments/verify_accumulation.py
          experiments/verify_claims.py experiments/preflight_kets.py
          experiments/verify_detector_cohort.py experiments/verify_auc.py"
RUN_SLOW=${RUN_SLOW:-auto}
if [ "$RUN_SLOW" = auto ]; then
  if [ "$FORCE_ALL" = "1" ]; then
    RUN_SLOW=1
  elif ! $GATE --check >/dev/null 2>&1; then
    # The gate already said the state moved. If what moved touches the
    # results tree or the slow tests' own sources, run them.
    # shellcheck disable=SC2086
    if ! git diff --quiet HEAD -- $SLOW_SRC results/ 2>/dev/null \
       || ! git diff --quiet --cached -- $SLOW_SRC results/ 2>/dev/null; then
      RUN_SLOW=1
    else
      RUN_SLOW=0
    fi
  else
    RUN_SLOW=0
  fi
fi
MARK_ARGS=()
if [ "$RUN_SLOW" = "1" ]; then
  echo "including SLOW integration tests (results tree or their sources changed)"
else
  # AN ARRAY, not a string. `MARK='-m not slow'` used unquoted as $MARK
  # word-splits into -m / not / slow, so pytest reads "slow" as a path.
  # The first attempt at this also failed to reach the command line at all
  # and ran the FULL suite while printing "excluding" -- 893 passed, the
  # same count as a full run, which is how it was caught.
  MARK_ARGS=(-m "not slow")
  echo "excluding SLOW integration tests (~643 CPU-s). RUN_SLOW=1 to force."
fi

XDIST=""
if [ "${NO_XDIST:-0}" != "1" ] && \
   $PY -c "import xdist" >/dev/null 2>&1; then
  WORKERS=${WORKERS:-auto}
  XDIST="-n $WORKERS --dist loadfile"
  echo "running in parallel (-n $WORKERS); set NO_XDIST=1 for a serial run"
else
  echo "running serially (pytest-xdist not installed)"
fi

LOG=$(mktemp)
# shellcheck disable=SC2086
$PY -m pytest src/tests -q --ignore=src/tests/test_phase5_scalability.py \
  "${MARK_ARGS[@]}" $XDIST "$@" 2>&1 | tee "$LOG"
SUMMARY=$(grep -E "[0-9]+ (passed|failed)" "$LOG" | tail -1)
# THE OPTIONAL LEADING GROUP MATTERS. This read
#   s/.*[^0-9]\([0-9]\+\) failed.*/\1/p
# which REQUIRES a non-digit before the count. pytest's summary line
# begins "15 failed, 758 passed, ...", with nothing before the 15, so the
# match failed, FAILED defaulted to 0, and the guard below recorded a
# GREEN STATE on a run with 15 failures -- the exact stale-green this
# gate exists to prevent, on its second real use (2026-12-29).
FAILED=$(sed -n 's/^\(.*[^0-9]\)\?\([0-9]\+\) failed.*/\2/p' <<<"$SUMMARY")
# An EMPTY summary now means "could not tell", not "zero failures". A
# missing count must never read as success.
if [ -z "$SUMMARY" ]; then
  rm -f "$LOG"
  echo
  echo "NOT recording: could not find a pytest summary line to read."
  exit 1
fi
FAILED=${FAILED:-0}
rm -f "$LOG"

if [ "$#" -gt 0 ]; then
  echo
  echo "Filtered run: NOT recording a green state (only the whole suite can)."
  exit 0
fi

if [ "$RUN_SLOW" != "1" ]; then
  echo
  echo "NOT recording a green state: this run EXCLUDED the slow integration"
  echo "tests, so it cannot stand behind one. Use --all."
  exit 0
fi

if [ "$FAILED" -le "$EXPECTED_FAILS" ] && [ -n "$SUMMARY" ]; then
  echo
  $PY experiments/suite_gate.py --record --summary "$SUMMARY"
else
  echo
  echo "NOT recording: $FAILED failures against $EXPECTED_FAILS expected."
  echo "Fix them, or set EXPECTED_FAILS if the environment really changed."
  exit 1
fi
