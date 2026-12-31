#!/usr/bin/env bash
# One script to run unattended. Gated, resumable, pushes as it goes.
#
#   ./experiments/run_overnight.sh              # probes, then the arms
#   ./experiments/run_overnight.sh --probe-only # just the determinism pair
#   ./experiments/run_overnight.sh --arms-only  # skip the probe gate
#   ./experiments/run_overnight.sh --dry-run    # print the plan, run nothing
#
# WHAT IT DOES, in order:
#   0. refuse to start from a dirty tree (docs/SESSION_RULES.md rule 7)
#   1. probe pair E/F: two IDENTICAL single-seed runs, same config, same sha
#      (~68 min each -- MEASURED from total_time_seconds, not estimated;
#      do NOT read sum(round_times), which is ~19x larger because it adds
#      up the parallel clients' time rather than wall clock)
#   2. compare them. If they differ, STOP -- there is no point spending 15
#      hours on arms whose noise floor is larger than the effect
#   3. the z=1 repair arm, 10 seeds, into a FRESH directory
#   4. the published partner arm, 10 seeds, into a FRESH directory
#   5. push after every seed, so partial results are analysable
#
# WHY FRESH DIRECTORIES. The verification roll now keys on the partition-id
# instead of the cid (algo1_tavs_scheduler.py:383). That CHANGES the
# verification schedule. Seeds already on disk were produced under the old
# cid-keyed schedule, so resuming into those directories would mix two
# different experiments in one arm. Everything schedule-dependent has to be
# re-run; it cannot be topped up.
#
# Progress is written to results/overnight_status.json after every step, so
# a pull mid-run says exactly where it is.
set -uo pipefail
shopt -s globstar nullglob 2>/dev/null || true
cd "$(dirname "$0")/.."

# GIT MUST NEVER ASK A QUESTION. MEASURED 2026-12-30, and it cost a day.
#
# The first real launch finished probe E at 12:51, then called git push,
# which printed "Username for 'https://github.com':" and waited. A
# background job that reads the terminal is suspended by the shell
# (SIGTTIN), so the run froze there: probe F never started, and the
# status file froze at probe_e/done for 5+ hours while looking, from the
# outside, exactly like a slow run.
#
# With these set, a missing credential makes push FAIL instead of ASK.
# push_results already tolerates a failed push and carries on, so the
# experiment keeps running and the results stay safe on disk.
export GIT_TERMINAL_PROMPT=0
export GIT_ASKPASS=true
export GIT_CONFIG_PARAMETERS="'core.askPass='"

PY=${PY:-.venv/bin/python3}
PUSH_BRANCH=${PUSH_BRANCH:-main}     # where results are pushed; override if needed
SEEDS=${SEEDS:-1,2,3,4,5,6,7,8,9,10}
ALLOW_DIRTY=${ALLOW_DIRTY:-0}
# WHICH DIRECTORIES THE PROBE PAIR WRITES TO.
#
# These were hardcoded to det_probe_e / det_probe_f. On 2026-12-30 the
# runner was relaunched, re-ran probe E into the SAME directory and
# overwrote it -- 598,114 lines replaced. The earlier run survived only
# because git happened to hold it, and it turned out to be the more
# valuable artefact of the two (it gave the first real determinism pair).
# Name the pair per experiment so a relaunch cannot destroy a baseline.
PROBE_A=${PROBE_A:-det_probe_g}
PROBE_B=${PROBE_B:-det_probe_h}
OVERWRITE=${OVERWRITE:-0}
STATUS=results/overnight_status.json
STAMP=$(date -u +%Y%m%dT%H%M%SZ)

MODE=all
case "${1:-}" in
  --probe-only) MODE=probe ;;
  --arms-only)  MODE=arms ;;
  --dry-run)    MODE=dry ;;
  "")           ;;
  *) echo "unknown flag: $1"; exit 2 ;;
esac

# ---- the shared arm definition, written ONCE ------------------------
# Every run below differs from this in exactly the fields named at its
# call site. Keeping one copy is what stops two "identical" probes from
# quietly differing (docs/SESSION_RULES.md rule 6).
common_args() {
  echo "--arms tavs_skip \
--num-clients 50 --clients-per-round 10 --rounds 500 \
--data-split dirichlet --data-alpha 1.0 \
--label-noise-type cifar10n --cifar10n-label-set worst \
--cifar10n-path data/cifar10n/CIFAR-10_human.pt \
--noisy-client-fraction 0.0 --label-noise-rate 0.0 \
--local-epochs 5 --model-type cifar_cnn \
--trust-signal pretrain_loss_var --pretrain-loss-var-rescale 0.5,20 \
--alpha-trust 0.7 --trust-weighted-aggregation \
--byzantine-fraction 0.2 --attack-types alie --attack-intensities 1.0 \
--no-adaptive-evasion --log-oracle-signals \
--verification-policy backoff --backoff-s 1.0 --backoff-p-min 0.05 \
--theta-low 0.0 --deterministic-strict"
}

say() { printf '\n=== %s ===\n' "$*"; }

write_status() {   # write_status <step> <state> <note>
  $PY - "$1" "$2" "$3" "$STATUS" "$STAMP" "$SHA" <<'PYEOF'
import json, sys, os, datetime
step, state, note, path, stamp, sha = sys.argv[1:7]
os.makedirs(os.path.dirname(path), exist_ok=True)
try:
    with open(path) as fh: doc = json.load(fh)
except Exception:
    doc = {"run": stamp, "git_sha": sha, "steps": []}
doc["git_sha"] = sha
doc["updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
doc["steps"] = [s for s in doc.get("steps", []) if s["step"] != step]
doc["steps"].append({"step": step, "state": state, "note": note,
                     "at": doc["updated"]})
doc["steps"].sort(key=lambda s: s["at"])
with open(path, "w") as fh: json.dump(doc, fh, indent=2)
print(f"[status] {step}: {state} -- {note}")
PYEOF
}

push_results() {   # push_results <message>
  # NO_PUSH still COMMITS. The commit is what makes the results
  # recoverable; the push is only delivery. Separating them means a
  # credential problem costs a manual `git push` later, not a re-run.
  git add -A results/ 2>/dev/null
  if git diff --cached --quiet; then
    echo "[push] nothing new to push"
    return 0
  fi
  git commit -q -m "$1" || return 1
  if [ "${NO_PUSH:-0}" = "1" ]; then
    echo "[push] NO_PUSH=1: committed locally, not pushed"
    return 0
  fi
  for attempt in 1 2 3 4; do
    if git push origin "HEAD:$PUSH_BRANCH"; then
      echo "[push] ok"
      return 0
    fi
    # A rejected push usually means $PUSH_BRANCH moved while this run was
    # going (another session pushed). Retrying the same push forever would
    # never clear that, so merge the remote in and try again. NEVER a
    # force-push: the commits already there may be this run's own earlier
    # seeds, or someone else's work.
    echo "[push] attempt $attempt failed; fetching $PUSH_BRANCH and merging"
    if git fetch origin "$PUSH_BRANCH" && git merge --no-edit FETCH_HEAD; then
      echo "[push] merged remote $PUSH_BRANCH; retrying"
    else
      echo "[push] merge failed -- resolve by hand; results are committed"
      git merge --abort 2>/dev/null
      return 1
    fi
    sleep $((attempt * 15))
  done
  echo "[push] FAILED after 4 attempts -- results are committed locally,"
  echo "[push] nothing is lost; push by hand when convenient"
  return 1
}

# ---- 0. clean tree, pinned sha --------------------------------------
if [ "$ALLOW_DIRTY" != "1" ] && [ -n "$(git status --porcelain -- ':!results')" ]; then
  echo "REFUSING TO START: the working tree is dirty outside results/."
  echo "All four earlier probes recorded git_dirty=true, so their sha"
  echo "pinned nothing (docs/SESSION_RULES.md rule 7)."
  echo
  git status --porcelain -- ':!results'
  echo
  echo "Pick one:"
  echo "  git stash -u                 # set it aside; 'git stash pop' later"
  echo "  mv <file> ~/                  # a scratch file that is not repo work"
  echo "  git add -A && git commit      # it IS repo work"
  echo "  ALLOW_DIRTY=1 $0 ${1:-}       # run anyway, sha pins nothing"
  echo
  echo "A '??' line is an UNTRACKED file. It usually cannot change the run --"
  echo "but a .py at the repo root can shadow a module of the same name, so"
  echo "this does not auto-pass it. Check nothing imports it, then stash."
  exit 1
fi
SHA=$(git rev-parse HEAD)
say "starting at $SHA (branch $(git rev-parse --abbrev-ref HEAD)), pushing results to $PUSH_BRANCH"

# ---- 0b. can we actually push? ASK NOW, not in 68 minutes -----------
# A --dry-run push authenticates against the remote and changes nothing.
# Without this the first real push is 68 minutes in, which is where the
# 2026-12-30 run died. Finding out at minute 0 costs two seconds.
NO_PUSH=${NO_PUSH:-0}
# --dry-run runs nothing and pushes nothing, so it must not need a
# credential to print the plan. Checking it there made `--dry-run`
# unusable for anyone who cannot push, which is the one audience most
# likely to want to read the plan first.
if [ "$MODE" = dry ]; then
  # REPORT, do not block. --dry-run runs nothing, so a missing credential
  # must not stop it printing the plan -- but skipping the check outright
  # (the first version of this) removed the one cheap way to find out
  # whether the push will work, which is the single thing most likely to
  # stop the real run. Two seconds, no side effects, no exit.
  if git push --dry-run origin "HEAD:$PUSH_BRANCH" >/dev/null 2>&1; then
    say "push credentials OK -- the real run will push to $PUSH_BRANCH"
  else
    say "PUSH CREDENTIALS NOT WORKING -- the real run would commit locally
     but fail to push. Fix with 'gh auth login && gh auth setup-git', or
     run with NO_PUSH=1 and push by hand afterwards. Prompts are
     disabled, so it fails fast rather than hanging."
  fi
elif [ "$NO_PUSH" != "1" ]; then
  if git push --dry-run origin "HEAD:$PUSH_BRANCH" >/dev/null 2>&1; then
    say "push credentials OK (dry-run against origin/$PUSH_BRANCH)"
  else
    echo
    echo "CANNOT PUSH to origin/$PUSH_BRANCH. git would normally ASK for a"
    echo "username here, and a background job that is asked anything gets"
    echo "suspended by the shell -- which is exactly how the 2026-12-30 run"
    echo "froze after probe E. Prompts are disabled, so it fails instead."
    echo
    echo "Fix the credential, then relaunch:"
    echo "  gh auth login && gh auth setup-git     # if you use the gh CLI"
    echo "  git remote set-url origin git@github.com:<owner>/<repo>.git"
    echo "                                         # if you have an SSH key"
    echo
    echo "Or run WITHOUT pushing -- results stay on this machine and you"
    echo "push them yourself afterwards:"
    echo "  NO_PUSH=1 $0 ${1:-}"
    exit 1
  fi
else
  say "NO_PUSH=1: results stay local, nothing will be pushed"
fi

if [ "$MODE" = dry ]; then
  echo "PLAN:"
  echo "  1. probe A  -> results/$PROBE_A   (1 seed,  ~68 min)"
  echo "  2. probe B  -> results/$PROBE_B   (1 seed,  ~68 min)"
  echo "  3. compare them; stop unless identical"
  echo "  4. BOTH arms, seed by seed, interleaved:"
  echo "       results/z1_repair_$STAMP      (--bvd-reference-all-sampled)"
  echo "       results/z1_published_$STAMP   (same, without that flag)"
  echo "     A complete PAIR lands every ~2.3 h, so after 2 seeds (~4.5 h)"
  echo "     there are 2 paired differences to look at. Stop early if they"
  echo "     are large -- see experiments/power_analysis.py."
  echo "  total ~25 h  (68.2 min/cell measured: total_time_seconds over"
  echo "               152 long500 cells, median 67.5, min 64.3, max 77.2)"
  echo
  echo "common args:"; common_args | tr ' ' '\n' | sed 's/^/    /' | grep -v '^    $'
  exit 0
fi

# ---- 1-2. the probe pair --------------------------------------------
run_one() {        # run_one <results-dir> <extra args...>
  local dir="$1"; shift
  # REFUSE to write into a directory that already holds a finished cell.
  # The runner does NOT skip completed cells -- it re-runs and overwrites
  # them. Measured 2026-12-30: a relaunch replaced probe E's
  # pipeline_results.json, 598,114 lines, and it survived only because git
  # held the old copy. An overwritten result is worse than no result: it
  # looks like data.
  if [ "$OVERWRITE" != "1" ] && \
     compgen -G "$dir/**/pipeline_results.json" >/dev/null 2>&1; then
    echo
    echo "REFUSING: $dir already holds a finished cell."
    echo "The runner OVERWRITES rather than skipping, so this would"
    echo "destroy it. Use a different name:"
    echo "  PROBE_A=det_probe_i PROBE_B=det_probe_j $0 ${1:-}"
    echo "or OVERWRITE=1 if you really mean to replace it."
    return 1
  fi
  say "running -> $dir"
  # shellcheck disable=SC2046
  PYTHONPATH=. $PY experiments/pilot_skip_comparison.py \
    $(common_args) --bvd-reference-all-sampled \
    --seeds 1 --results-dir "$dir" "$@"
}

if [ "$MODE" = probe ] || [ "$MODE" = all ]; then
  write_status "$PROBE_A" running "single seed, refall, strict"
  run_one "results/$PROBE_A" && write_status "$PROBE_A" done "" \
    || { write_status "$PROBE_A" failed "runner exited nonzero"; exit 1; }
  push_results "Determinism probe $PROBE_A at $SHA"

  write_status "$PROBE_B" running "identical to $PROBE_A"
  run_one "results/$PROBE_B" && write_status "$PROBE_B" done "" \
    || { write_status "$PROBE_B" failed "runner exited nonzero"; exit 1; }
  push_results "Determinism probe $PROBE_B at $SHA"

  say "comparing $PROBE_A against $PROBE_B"
  if $PY experiments/verify_detector_cohort.py \
        --score-path "results/$PROBE_A/**/pipeline_results.json" \
        --score-path "results/$PROBE_B/**/pipeline_results.json"; then
    write_status probe_compare identical "$PROBE_A and $PROBE_B agree; arms may proceed"
  else
    write_status probe_compare DIVERGED \
      "$PROBE_A and $PROBE_B differ -- arms NOT started"
    push_results "Probe comparison: diverged, at $SHA"
    say "STOPPING. Two identical runs still disagree."
    say "Running the 15-hour arms now would measure noise. See"
    say "docs/REPRODUCIBILITY_REGISTER.md for the sites still open."
    exit 1
  fi
  push_results "Probe comparison: identical, at $SHA"
  [ "$MODE" = probe ] && { say "probe-only: done"; exit 0; }
fi

# ---- 3-4. the arms, PAIRED, one seed at a time ----------------------
#
# INTERLEAVED, not arm-by-arm. The first version ran all 10 seeds of the
# repair arm and then all 10 of the published arm, so the first COMPLETE
# PAIR did not exist until 11.3 h in -- by which point you have spent half
# the budget with nothing comparable to look at.
#
# The comparison is paired: for each seed, repaired minus published. So
# run both arms of seed 1, then both arms of seed 2, and a usable pair
# lands every ~2.3 h. After two seeds (4.5 h) there are two paired
# differences, which is enough to KILL the run if they are large -- see
# experiments/power_analysis.py for why two is a screen and not a verdict:
# at n=2 the 95% interval for the true sd runs 0.45x to 31.91x the
# measured one, so a small reading proves nothing while a large one still
# rules the effect out.
#
# Nothing is wasted either way: these seeds ARE the first seeds of the
# full run, not a throwaway pilot.
run_cell() {       # run_cell <label> <dir> <seed> <extra args...>
  local label="$1" dir="$2" sd="$3"; shift 3
  write_status "${label}_seed${sd}" running ""
  # shellcheck disable=SC2046
  if PYTHONPATH=. $PY experiments/pilot_skip_comparison.py \
       $(common_args) "$@" --seeds "$sd" --results-dir "$dir"; then
    write_status "${label}_seed${sd}" done ""
    push_results "$label seed $sd at $SHA"
    return 0
  fi
  write_status "${label}_seed${sd}" failed "runner exited nonzero"
  push_results "$label seed $sd FAILED at $SHA"
  say "$label seed $sd failed; continuing"
  return 1
}

REPAIR_DIR="results/z1_repair_$STAMP"
PUBLISHED_DIR="results/z1_published_$STAMP"
IFS=',' read -ra _seeds <<< "$SEEDS"
_done_pairs=0
for sd in "${_seeds[@]}"; do
  say "seed $sd: both arms"
  run_cell z1_repair    "$REPAIR_DIR"    "$sd" --bvd-reference-all-sampled
  run_cell z1_published "$PUBLISHED_DIR" "$sd"
  _done_pairs=$((_done_pairs + 1))
  write_status "pair_seed${sd}" done "$_done_pairs complete pair(s) so far"
  push_results "Seed $sd pair complete at $SHA"
done

write_status all done "every seed attempted; see per-seed states above"
push_results "Overnight run complete at $SHA"
say "DONE. results/overnight_status.json has the per-step record."
