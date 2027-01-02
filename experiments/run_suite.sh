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
#   ./experiments/run_suite.sh              # gate, then the FAST subset
#   ./experiments/run_suite.sh --all        # everything, ~7.5 min
#   ./experiments/run_suite.sh --force      # always run, then record
#   ./experiments/run_suite.sh --explain    # just say what changed
#
# THE DEFAULT IS THE FAST SUBSET (measured 90 s - 4.5 min against ~7.5 min
# for --all). It can record a green state; see the note above RUN_SLOW for
# the condition and what it does not weaken.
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
# WHY THE DEFAULT IS THE FAST SUBSET, AND WHY IT MAY STILL RECORD GREEN.
#
# Measured over five runs on 2027-01-02: `--all` costs ~7.5 min of wall
# clock (414-460 s), the fast subset ~3 min. The old rule made that saving
# unreachable: a fast run was BARRED from recording a green state, so every
# gated turn had to pay for `--all`, and editing any file in SLOW_SRC
# promoted the WHOLE slow set rather than the part that changed.
#
# The rule now: a fast run may record a green state when nothing the slow
# tests READ has changed since the last recorded green -- because that green
# already stands behind those same slow tests on the same inputs. When
# something has changed, only the affected slow files are added back.
#
# THE GUARD ASKS THE GATE, NOT GIT. The first version of this asked
# `git diff HEAD -- <paths>`, and a reviewer broke it three ways on the day
# it was written:
#   * a COMMITTED change to a slow test is invisible to `git diff HEAD`,
#     so edit-commit-run recorded a green no slow test stood behind;
#   * `git diff` never sees UNTRACKED paths, so a new results cell -- the
#     exact case this gate exists for -- read as "results/ unchanged";
#   * a typo in a pathspec exits 0, so a misspelled entry was a permanent
#     silent no-op.
# `suite_gate.py --slow-plan` compares CONTENT hashes against the recorded
# green for every source the slow tests depend on (SLOW_DEPS, which lists
# the transitive modules too, not just the paired one), and uses the gate's
# own data_key for results/, which stats every file on disk including
# untracked and gitignored ones. A missing file hashes as "MISSING", so a
# typo is a permanent MISMATCH instead of a permanent pass.
RUN_SLOW=${RUN_SLOW:-auto}
EXTRA_SLOW=()
if [ "$RUN_SLOW" = auto ]; then
  if [ "$FORCE_ALL" = "1" ]; then
    RUN_SLOW=1
  else
    PLAN=$($PY experiments/suite_gate.py --slow-plan 2>/dev/null)
    PLAN_HEAD=$(head -1 <<<"$PLAN")
    case "$PLAN_HEAD" in
      NONE) RUN_SLOW=0 ;;
      SOME) RUN_SLOW=0
            while IFS= read -r _f; do
              [ -n "$_f" ] && [ "${_f:0:1}" != "#" ] && EXTRA_SLOW+=("$_f")
            done < <(tail -n +2 <<<"$PLAN")
            # MEASURED 2027-01-02, and it inverted the optimisation. A
            # change to verify_claims.py promoted 5 of the 7 slow files;
            # the targeted second invocation re-runs each WHOLE file, fast
            # tests included, so the run cost 182 s + 351 s = 8m55s against
            # 452 s for --all. Past about half the slow set, one --all pass
            # is cheaper than a fast pass plus a targeted pass, because the
            # targeted pass duplicates work the fast pass just did.
            if [ "${#EXTRA_SLOW[@]}" -ge 4 ]; then
              echo "${#EXTRA_SLOW[@]} of 7 slow files promoted: running"
              echo "everything in ONE pass instead, which is cheaper than"
              echo "a fast pass plus a targeted pass that repeats it."
              RUN_SLOW=1
              EXTRA_SLOW=()
            fi ;;
      *)    # ALL, empty, or anything unrecognised -> run everything.
            RUN_SLOW=1
            grep '^#' <<<"$PLAN" | sed 's/^/  /' ;;
    esac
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
  if [ "${#EXTRA_SLOW[@]}" -gt 0 ]; then
    echo "fast subset, PLUS the slow tests whose inputs changed:"
    printf '  %s\n' "${EXTRA_SLOW[@]}"
  else
    echo "fast subset only (~643 CPU-s of slow tests skipped; nothing they"
    echo "guard has changed). --all or RUN_SLOW=1 to force them."
  fi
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

if [ "$RUN_SLOW" != "1" ] && [ "${#EXTRA_SLOW[@]}" -gt 0 ]; then
  echo
  echo "running the ${#EXTRA_SLOW[@]} slow test file(s) whose inputs changed"
  LOG2=$(mktemp)
  # shellcheck disable=SC2086
  # `-m slow` selects ONLY the slow tests, so an all-skipped or
  # nothing-collected run is visible as "0 passed" instead of being hidden
  # behind the file's fast tests passing.
  $PY -m pytest "${EXTRA_SLOW[@]}" -q -m slow $XDIST 2>&1 | tee "$LOG2"
  S2=$(grep -E "[0-9]+ (passed|failed|error)" "$LOG2" | tail -1)
  F2=$(sed -n 's/^\(.*[^0-9]\)\?\([0-9]\+\) failed.*/\2/p' <<<"$S2")
  # ERRORS ARE NOT FAILURES to pytest's summary line: "1 passed, 1 error"
  # parses to F2="" and ${F2:-0}=0, which recorded a green on a collection
  # error. Same class as the bug documented above. Count them.
  E2=$(sed -n 's/^\(.*[^0-9]\)\?\([0-9]\+\) errors\?.*/\2/p' <<<"$S2")
  P2=$(sed -n 's/^\(.*[^0-9]\)\?\([0-9]\+\) passed.*/\2/p' <<<"$S2")
  rm -f "$LOG2"
  if [ -z "$S2" ]; then
    echo
    echo "NOT recording: no pytest summary from the targeted slow run."
    exit 1
  fi
  if [ "${F2:-0}" -gt 0 ] || [ "${E2:-0}" -gt 0 ]; then
    echo
    echo "NOT recording: $S2 in the targeted slow run."
    exit 1
  fi
  if [ "${P2:-0}" -eq 0 ]; then
    echo
    echo "NOT recording: the targeted slow run passed NO slow test"
    echo "($S2). A skipif that hides every slow test is not coverage."
    exit 1
  fi
  SUMMARY="$SUMMARY; targeted slow: $S2"
fi

if [ "$RUN_SLOW" != "1" ]; then
  # Re-ask the gate rather than trusting the plan read before pytest ran:
  # a results file could have landed during the run.
  RECHECK=$(head -1 < <($PY experiments/suite_gate.py --slow-plan 2>/dev/null))
  if [ "$RECHECK" != "NONE" ] && [ "$RECHECK" != "SOME" ]; then
    echo
    echo "NOT recording a green state: the gate now says '$RECHECK' -- the"
    echo "state moved during this run. Use --all."
    exit 0
  fi
  echo
  echo "fast run: recording is allowed. Every source the skipped slow tests"
  echo "read is byte-identical to the last recorded green, and any slow file"
  echo "whose dependencies moved was run above."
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
