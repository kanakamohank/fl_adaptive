#!/bin/bash
# The whole 500-round campaign in one command, for an overnight run.
#
#   nohup bash experiments/run_long500_all.sh > long500.log 2>&1 &
#   tail -f long500.log
#
# HOW LONG IT REALLY TAKES. Measured from the three cells already on disk
# (their own total_time_seconds): 68.0 minutes per cell, 8.1 s/round. The full
# matrix below is 15 remaining cells, so about 17 HOURS -- more than one night.
# This script therefore works through a priority queue under a time budget and
# stops cleanly when the budget will not fit another cell. Re-run it the next
# night and it carries on: every cell passes --skip-completed, so finished
# cells are skipped, never repeated.
#
#   HOURS=10 bash experiments/run_long500_all.sh     # default budget: 10 h
#   HOURS=24 bash experiments/run_long500_all.sh     # run the lot
#
# PRIORITY ORDER is by what the thesis needs first, not by tidiness. s=1.0 is
# where the predicted effect is largest, so its paired comparison comes first;
# a night that only gets through stage 1 and 2 still yields a complete,
# publishable comparison at one s.
#
#   1. backoff s=1.0 seeds 2,3        -> intervals for the headline cell
#   2. uniform  matched to s=1.0, seeds 1,2,3  -> the paired comparator
#   2b. uniform + trust floor, matched to s=1.0, seeds 1,2,3
#       -> the DE-CONFOUNDED comparator. Stage 2's fixed rate has no
#          theta_low floor while backoff takes ~78% of its checks from one,
#          so stage 2 matches the budget but not what it is spent on.
#          This stage makes the arms differ only in the schedule.
#   3. backoff s=0.5  seeds 2,3
#   4. uniform  matched to s=0.5,  seeds 1,2,3
#   5. backoff s=0.25 seeds 2,3
#   6. uniform  matched to s=0.25, seeds 1,2,3
#
# The uniform stages run AFTER their backoff stage on purpose: the fixed rate
# must equal the cost the backoff cells actually spent, and that is read from
# the finished runs, never typed in.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"

HOURS="${HOURS:-10}"
# Label-noise clients are what keep the trust floor firing: they sit below
# theta_low for 86.9% of their appearances, so at the default 0.4 the floor
# decides 58% of client-rounds and backoff only 41%. NOISE=0.0 removes that
# source and isolates the schedule. Byzantine fraction is deliberately NOT
# parameterised here: attackers are the events the statistics are built from,
# so halving them roughly doubles the seeds needed.
# Rescale window for the pretrain_loss_var trust signal. The behaviour score
# is 1 - clip((raw - lo)/(hi - lo), 0, 1) and the streak resets at score
# <= streak_score_cutoff, i.e. at raw >= lo + 0.2*(hi - lo). The shipped
# (0.6, 1.5) puts that threshold at 0.780 while the signal's own median is
# ~2.5, so the score pins near 0 and the streak resets on ~88% of checks --
# the mechanism never runs. Predict any new value with
#   python3 -I experiments/schedule_dryrun.py --rescale lo,hi --clean --theta-low 0.0
# before spending a night on it.
RESCALE="${RESCALE:-0.6,1.5}"
# Strong-detector pair (DETECTOR_PAIR=1). Defined here with the other config
# so the startup banner can print them: set -u makes a forward reference
# fatal, and the banner runs long before the stage functions.
# DET_RECALLS is a space-separated LIST, run as complete pairs in the order
# given. Order matters when the budget runs out part way: a finished pair at
# one recall is a usable result, half a pair at two recalls is not.
DET_RECALLS="${DET_RECALLS:-${DET_RECALL:-0.9}}"
DET_FPR="${DET_FPR:-0.05}"
FAILS=0
MAX_FAILS="${MAX_FAILS:-3}"
# Seeds for the two PLAIN stages, space-separated. Separate from SEEDS
# (comma-separated, passed to --seeds for one cell) because these are
# iterated a cell at a time so the time budget is checked per cell.
# --skip-completed means adding seeds re-runs nothing already finished:
#   PLAIN_SEEDS="1 2 3 4 5 6 7"
PLAIN_SEEDS="${PLAIN_SEEDS:-1 2 3}"
NOISE="${NOISE:-0.4}"
# The pilot rejects a half-zero noise config on purpose
# (pilot_skip_comparison.py:104-113): one knob at zero would produce no flips
# while the directory name still advertised noise. So NOISE=0 must take the
# rate to 0 with it, or every cell dies at argument-check time.
if [ "$(awk -v n="$NOISE" 'BEGIN{print (n>0)?1:0}')" = "1" ]; then
  NOISE_RATE="${NOISE_RATE:-1.0}"
else
  NOISE="0"; NOISE_RATE="0"
fi
# Attack vs no-attack. BYZ=0 produces the NO-ATTACK CONTROL: the attack flags
# are dropped entirely rather than passed as zero, because
# pilot_skip_comparison._config_tag only appends the byz/atk segments when
# byzantine_fraction > 0 -- so a control lands in its own directory and cannot
# collide with an attacked cell. Everything else (rounds, rescale, theta_low,
# noise, detector, policy) stays identical, which is the whole point of a
# control: it must differ in exactly one setting.
#
# Why this is an env var and not a second script: the control has to run
# through the SAME code path as the arms it controls for. A hand-made copy
# would be a different experiment wearing the same name.
# Repair the detector's reference set: compute BVD's centre from every
# SAMPLED client instead of only the verified ones. OFF by default because it
# CHANGES THE DETECTOR -- a campaign must not mix runs with and without it,
# and tau_z was calibrated on the old sigma scale. The output directory gets
# a "refall" segment (pilot_skip_comparison._config_tag), so a repaired cell
# cannot be mistaken for an unrepaired one by --skip-completed.
REFALL_FLAGS=""
if [ "${REFALL:-0}" = "1" ]; then
  REFALL_FLAGS="--bvd-reference-all-sampled"
  # The gate filters matched rates on this, so a repaired cell's cost is
  # never averaged into an unrepaired arm.
  export LONG500_REFALL=1
fi

BYZ="${BYZ:-0.2}"
# Numeric-safe: a typo'd BYZ must be refused, not silently treated as
# attacked by a string comparison against "0".
case "$BYZ" in
  ''|*[!0-9.]*|*.*.*) echo "ERROR: BYZ must be a number, got '$BYZ'" >&2; exit 2 ;;
esac
byz_positive () { [ "$(awk -v n="$BYZ" 'BEGIN{print (n > 0)}')" = "1" ]; }
# Checked HERE, beside the other argument checks, so a wrong BYZ is refused
# before the interpreter probe, the CIFAR-10N check and the preflight run.
if [ "${CLEAN_CONTROL:-0}" = "1" ] && byz_positive; then
  echo "ERROR: CLEAN_CONTROL=1 forces BYZ=0; got BYZ=$BYZ." >&2
  echo "Refusing to run an attacked campaign under a control name." >&2
  exit 2
fi
# WHICH ATTACK. Was hardcoded to alie, which made the sign_flip arm
# unrunnable without editing this file. ALIE is too weak for attacker
# exposure to cost measurable accuracy (verify_damage_before_detection.py:
# +444 attacker-rounds of exposure -> +0.0001 accuracy, p=0.84), so an arm
# with a real cost is the next experiment. sign_flip loses -0.0656 with an
# interval excluding zero.
ATTACK_TYPES="${ATTACK_TYPES:-alie}"
# Validated against pilot_skip_comparison.py's own list (it refuses unknown
# names at line 1374, but only AFTER the cell has started, which wastes the
# slot). Comma-separated, no spaces, as --attack-types expects.
case "$ATTACK_TYPES" in
  ''|*' '*) echo "ERROR: ATTACK_TYPES must be comma-separated with no spaces, got '$ATTACK_TYPES'" >&2; exit 2 ;;
esac
# The list below is pilot_skip_comparison.py's _KNOWN_ATTACKS (line 1372):
# {"null_space","layerwise","distributed"} | PROJECTION_INDEPENDENT_ATTACKS,
# where that set is {"alie","gaussian","scaling","sign_flip"}. It is repeated
# here rather than imported because PY is not resolved until line ~181 and
# this check must fire BEFORE the preflight, not after a wasted slot.
# KEEP IN SYNC: src/tests/test_attack_type_plumbing.py fails if this list and
# the Python set ever differ, so neither can drift silently.
for _at in $(printf '%s' "$ATTACK_TYPES" | tr ',' ' '); do
  case "$_at" in
    alie|distributed|gaussian|layerwise|null_space|scaling|sign_flip) ;;
    *) echo "ERROR: ATTACK_TYPES: unknown attack '$_at'." >&2
       echo "Known to pilot_skip_comparison.py --attack-types:" >&2
       echo "  alie distributed gaussian layerwise null_space scaling sign_flip" >&2
       exit 2 ;;
  esac
done
if byz_positive; then
  ATTACK_FLAGS="--byzantine-fraction $BYZ --attack-types $ATTACK_TYPES --attack-intensities 1.0"
  # The matched-rate lookup must not average an ALIE cell's cost into a
  # sign_flip arm. The gate defaults to alie, so tell it which arm this is.
  export LONG500_ATK="$ATTACK_TYPES"
else
  ATTACK_FLAGS="--byzantine-fraction 0"
  # No attackers means no attack, which is how cell_identity.attack_tag()
  # keys a control regardless of the CLI's null_space default.
  export LONG500_ATK="none"
fi

MIN_PER_CELL="${MIN_PER_CELL:-68}"      # measured, not assumed
# awk, not bc: bc is not guaranteed everywhere, and HOURS may be fractional
# (HOURS=0.01 is how the budget-exhausted path is tested).
DEADLINE=$(awk -v h="$HOURS" -v now="$(date +%s)" 'BEGIN{printf "%d", now + h*3600}')
# The log follows RESULTS_DIR. It used to be hardcoded to the main campaign
# directory, so a side run such as the machine-check control wrote its
# output into the real campaign's log -- confusing to read and easy to
# mistake for campaign progress.
LOG="${RESULTS_DIR:-results/long500}/campaign.log"
mkdir -p "${RESULTS_DIR:-results/long500}"

say () { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

pick_python () {
  local c
  for c in "${PY:-}" ./venv/bin/python3 ./.venv/bin/python3 ./env/bin/python3 python3; do
    [ -n "$c" ] || continue
    command -v "$c" >/dev/null 2>&1 || [ -x "$c" ] || continue
    if "$c" -c "import torch" >/dev/null 2>&1; then echo "$c"; return 0; fi
  done
  return 1
}
if ! PY="$(pick_python)"; then
  echo "ERROR: no python3 here can import torch, so nothing was run." >&2
  echo "  Activate your env (e.g. source .venv/bin/activate) and re-run," >&2
  echo "  or: PY=.venv/bin/python3 bash experiments/run_long500_all.sh" >&2
  exit 1
fi
[ -f data/cifar10n/CIFAR-10_human.pt ] || {
  echo "ERROR: data/cifar10n/CIFAR-10_human.pt is missing." >&2; exit 1; }
# Refuse to start a 7-hour campaign on an interpreter that cannot run a
# Flower simulation. See experiments/_sim_preflight.py for why.
"$PY" experiments/_sim_preflight.py || exit 1

say "rescale window $RESCALE; plain seeds: $PLAIN_SEEDS"
[ "${DETECTOR_PAIR:-0}" = "1" ] && say "DETECTOR PAIR mode: synthetic recalls [$DET_RECALLS] fpr $DET_FPR"
say "noise: fraction $NOISE rate $NOISE_RATE (0.4/1.0 default; 0/0 isolates the schedule)"
if [ -n "$REFALL_FLAGS" ]; then
  say "DETECTOR REPAIRED: reference centre from all SAMPLED clients (refall)."
  say "  Not comparable with unrepaired cells. tau_z=5.0 was calibrated on"
  say "  the old sigma scale -- check the max_z distribution, not just AUC."
else
  say "detector: stock (reference centre from VERIFIED clients only)"
fi
say "campaign start -- budget ${HOURS}h, $MIN_PER_CELL min/cell (measured), interpreter $PY"
"$PY" -c 'import torch;print("  device:", "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))' | tee -a "$LOG"

# Does the budget have room for another cell? Checked before each cell rather
# than mid-run: a cell killed part-way writes nothing and is wasted entirely.
have_time () {
  local need=$(( MIN_PER_CELL * 60 ))
  local left=$(( DEADLINE - $(date +%s) ))
  if [ "$left" -lt "$need" ]; then
    say "STOPPING: $(( left / 60 )) min left, a cell needs ~$MIN_PER_CELL min."
    say "Re-run this script to continue; finished cells are skipped."
    return 1
  fi
  return 0
}

common () {
  echo "--arms tavs_skip --num-clients 50 --clients-per-round 10 --rounds 500 \
--data-split dirichlet --data-alpha 1.0 --label-noise-type cifar10n \
--cifar10n-label-set worst --cifar10n-path data/cifar10n/CIFAR-10_human.pt \
--noisy-client-fraction $NOISE --label-noise-rate $NOISE_RATE --local-epochs 5 \
--model-type cifar_cnn --trust-signal pretrain_loss_var \
--pretrain-loss-var-rescale $RESCALE --alpha-trust 0.7 \
--trust-weighted-aggregation $ATTACK_FLAGS --no-adaptive-evasion \
--log-oracle-signals $REFALL_FLAGS \
--results-dir ${RESULTS_DIR:-results/long500} --skip-completed"
}

# One seed at a time, so the budget check happens per cell and an interrupted
# night loses at most one cell rather than a whole multi-seed invocation.
run_cell () {   # $1 = description, $2 = seed, $3... = policy flags
  local desc="$1" seed="$2"; shift 2
  have_time || return 1
  say "RUN $desc seed=$seed"
  local t0=$(date +%s)
  # shellcheck disable=SC2046,SC2086
  "$PY" experiments/pilot_skip_comparison.py --seeds "$seed" $(common) "$@" \
    >> "$LOG" 2>&1
  local rc=$?
  local mins=$(( ( $(date +%s) - t0 ) / 60 ))
  say "DONE $desc seed=$seed exit=$rc  $mins min"
  if [ "$rc" -eq 0 ]; then
    FAILS=0
  else
    FAILS=$((FAILS + 1))
    say "  WARNING: that cell failed after $mins min (failure $FAILS of $MAX_FAILS)."
    # A cell that dies in under a minute did not train: it is almost always
    # the environment, not this configuration, and every later cell will die
    # the same way. Marching through the whole queue just buries the real
    # error thousands of lines up the log.
    if [ "$FAILS" -ge "$MAX_FAILS" ]; then
      say "ABORTING: $FAILS cells failed in a row. This is an environment"
      say "  problem, not a per-cell one. The error is above; fix it and"
      say "  re-run (finished cells are skipped)."
      return 1
    fi
  fi
  return 0
}

# STRONG-DETECTOR PAIR. The real detector (BVD) flags ALIE attackers 17.8%
# of the time and honest clients 14.4% -- 3.4 points of separation, which is
# almost no discriminative power. So when backoff loses at matched cost we
# cannot tell whether the SCHEDULE is a bad idea or whether no schedule can
# help on a detector this weak. This stage substitutes a synthetic detector
# of known quality (default recall 0.9, false-positive rate 0.05) and runs
# the same backoff-vs-fixed-rate comparison, which separates the two.
#
# The synthetic detector reads ground truth, so it is an experimental
# CONTROL and not a deployable system; the claim it supports is conditional
# -- "at detector quality d, backoff wins or loses" -- which is the same
# shape as the analytical result. Runs are tagged det-synthetic-rNNN-fNNN,
# so they cannot collide with the BVD cells.
det_backoff_stage () {   # $1 = s, $2 = recall, $3... = seeds
  local s="$1" rec="$2"; shift 2
  for seed in "$@"; do
    run_cell "DET backoff s=$s (recall $rec fpr $DET_FPR)" "$seed" \
      --verification-policy backoff --backoff-s "$s" --backoff-p-min 0.05 \
      --theta-low 0.0 --detector synthetic \
      --detector-recall "$rec" --detector-fpr "$DET_FPR" || return 1
  done
}

det_uniform_stage () {   # $1 = s matched, $2 = recall, $3... = seeds
  local s="$1" rec="$2"; shift 2
  local p
  # Match on the DET backoff cells only: same theta_low, noise, rescale AND
  # detector. A cell run against a different detector is a different
  # experiment and its cost must not be averaged in.
  if [ -n "${MATCH_P:-}" ]; then
    p="$MATCH_P"
    say "matched rate PINNED to $p"
  else
    p=$(LONG500_GLOB="${RESULTS_DIR:-results/long500}/**/pipeline_results.json" \
        LONG500_THETA_LOW=0.0 LONG500_NOISE="$NOISE" LONG500_RESCALE="$RESCALE" \
        LONG500_DETECTOR="synthetic" \
        LONG500_DET_RECALL="$rec" LONG500_DET_FPR="$DET_FPR" \
        "$PY" -I experiments/long500_gate.py --rates 2>/dev/null \
        | awk -v s="$s" '$1 == s {print $2}')
  fi
  if [ -z "${p:-}" ]; then
    say "SKIP DET uniform: no DET backoff results to match against yet."
    return 0
  fi
  say "DET uniform matched to DET backoff s=$s recall=$rec at p=$p"
  for seed in "$@"; do
    run_cell "DET uniform p=$p (recall $rec fpr $DET_FPR)" "$seed" \
      --verification-policy uniform --uniform-verify-p "$p" \
      --detector synthetic --detector-recall "$rec" \
      --detector-fpr "$DET_FPR" || return 1
  done
}

# PLAIN BACKOFF: theta_low=0, so the floor is off and the backoff rule decides
# every client-round that is not a first appearance. Measured at the default
# floor of 0.3, the floor decides 57-58% of client-rounds and backoff only
# 41-42%, because label-noise clients sit below it for 86.9% of their
# appearances. This stage is the only one that measures the mechanism itself.
plain_backoff_stage () {   # $1 = s, $2... = seeds
  local s="$1"; shift
  for seed in "$@"; do
    run_cell "PLAIN backoff s=$s (no trust floor)" "$seed" \
      --verification-policy backoff --backoff-s "$s" --backoff-p-min 0.05 \
      --theta-low 0.0 || return 1
  done
}

# Its matched comparator. Neither arm has a floor, so the fixed rate is set
# to the plain-backoff cells' realised cost directly -- no floor solve needed.
plain_uniform_stage () {   # $1 = s matched, $2... = seeds
  local s="$1"; shift
  local p
  # MATCH_P pins the fixed rate. Without it the rate is recomputed from
  # whatever backoff cells exist, so ADDING BACKOFF SEEDS MOVES IT: seeds
  # 4-7 shifted the mean from 0.2178 to 0.2130, the tag changed from
  # unif0218 to unif0213, --skip-completed no longer recognised the finished
  # uniform cells, and three of them were re-run into a second directory.
  # The arm forked and 3 of 8 cells were wasted. Pin it when extending an
  # existing comparison:  MATCH_P=0.213
  if [ -n "${MATCH_P:-}" ]; then
    p="$MATCH_P"
    say "matched rate PINNED to $p (MATCH_P set), not recomputed"
  else
  p=$(LONG500_GLOB="${RESULTS_DIR:-results/long500}/**/pipeline_results.json" \
      LONG500_THETA_LOW=0.0 LONG500_NOISE="$NOISE" \
      LONG500_RESCALE="$RESCALE" \
      "$PY" -I experiments/long500_gate.py --rates 2>/dev/null \
      | awk -v s="$s" '$1 == s {print $2}')
  fi
  if [ -z "${p:-}" ]; then
    say "SKIP plain uniform: no PLAIN backoff results (theta_low=0,"
    say "  noise=$NOISE) to match against yet."
    return 0
  fi
  for seed in "$@"; do
    run_cell "PLAIN uniform p=$p (no floor, vs s=$s)" "$seed" \
      --verification-policy uniform --uniform-verify-p "$p" || return 1
  done
}

backoff_stage () {   # $1 = s, $2... = seeds
  local s="$1"; shift
  for seed in "$@"; do
    run_cell "backoff s=$s" "$seed" \
      --verification-policy backoff --backoff-s "$s" --backoff-p-min 0.05 \
      || return 1
  done
}

# De-confounded fixed-rate arm: SAME trust floor as backoff, so the two arms
# differ only in the schedule. Without --uniform-apply-trust-floor the fixed
# rate has no theta_low floor at all while backoff takes ~78% of its checks
# from one (algo1_tavs_scheduler.py:547-549), so "matched cost" matches the
# budget but not what the budget is spent on. This is the stage that makes
# the headline comparison mean what it says.
uniform_floor_stage () {   # $1 = s to match, $2... = seeds
  local s="$1"; shift
  local p
  # --floor-rates, NOT --rates. The floor fires before the roll and
  # `continue`s, so forced checks add ON TOP of the roll rate: total =
  # f + (1-f)*p. Passing backoff's total rate here would overshoot the cost
  # this stage exists to match. --floor-rates solves for p instead.
  p=$(LONG500_THETA_LOW=0.3 LONG500_NOISE="$NOISE" LONG500_RESCALE="$RESCALE" \
      "$PY" -I experiments/long500_gate.py --floor-rates 2>/dev/null \
      | awk -v s="$s" '$1 == s {print $2}')
  if [ -z "${p:-}" ]; then
    say "SKIP uniform+floor matched to s=$s: no backoff results yet."
    return 0
  fi
  say "de-confounded uniform arm matched to backoff s=$s: roll p=$p plus the"
  say "  theta_low floor, solved so TOTAL cost matches. Verify the realised"
  say "  cost afterwards -- the floor population can differ between arms."
  for seed in "$@"; do
    run_cell "uniform+floor p=$p (matches s=$s)" "$seed" \
      --verification-policy uniform --uniform-verify-p "$p" \
      --uniform-apply-trust-floor || return 1
  done
}

uniform_stage () {   # $1 = s to match, $2... = seeds
  local s="$1"; shift
  local p
  p=$(LONG500_THETA_LOW=0.3 LONG500_NOISE="$NOISE" LONG500_RESCALE="$RESCALE" \
      "$PY" -I experiments/long500_gate.py --rates 2>/dev/null \
      | awk -v s="$s" '$1 == s {print $2}')
  if [ -z "${p:-}" ]; then
    say "SKIP uniform matched to s=$s: no backoff results to match against yet."
    return 0
  fi
  say "uniform arm matched to backoff s=$s at p=$p (read from the runs)"
  for seed in "$@"; do
    run_cell "uniform p=$p (matches s=$s)" "$seed" \
      --verification-policy uniform --uniform-verify-p "$p" || return 1
  done
}

# NO-ATTACK CONTROL. Runs ONLY the plain-backoff stage, with BYZ forced to 0,
# so the result differs from the rung-1b backoff arm in exactly one setting:
# whether attackers exist. That is what makes it a control.
#
# It deliberately skips long500_gate.py. The gate asserts
# attack_execution.executed > 0 and attackers_at_risk > 0, which a clean run
# cannot satisfy by construction -- running it here would report a failure
# that means "this run had no attackers", which is the intent, not a fault.
if [ "${CLEAN_CONTROL:-0}" = "1" ]; then
  # BYZ is already validated above, beside the other argument checks.
  say "NO-ATTACK CONTROL: plain backoff s=1.0, byz=0, noise=$NOISE,"
  say "rescale=$RESCALE, theta_low=0, seeds $PLAIN_SEEDS"
  say "detector: common() passes no --detector, so pilot_skip_comparison's"
  say "default (bvd) applies -- matching the rung-1b arm this controls for."
  # Do NOT discard the return value. A cell that dies, or a budget that runs
  # out, must not exit 0 under a log line saying "complete": that would leave
  # a 1-cell control silently compared against a 3-seed arm.
  if plain_backoff_stage 1.0 $PLAIN_SEEDS; then
    say "----- control COMPLETE: every seed written (gate skipped: no attackers by design) -----"
    exit 0
  fi
  say "----- control INCOMPLETE: a cell failed or the budget ran out -----"
  say "    count the seeds on disk before comparing anything against it."
  exit 1
fi

if [ "${DETECTOR_PAIR:-0}" = "1" ]; then
  # Only the detector pair; the BVD stages below are a different experiment
  # and would silently consume the budget.
  for _rec in $DET_RECALLS; do
    det_backoff_stage 1.0 "$_rec" $PLAIN_SEEDS || break
    det_uniform_stage 1.0 "$_rec" $PLAIN_SEEDS || break
  done
  say "----- detector pair stopped or complete -----"
  "$PY" -I experiments/analyse_long500.py 2>&1 | tee -a "$LOG" | tail -30
  exit 0
fi

# PLAIN_ONLY: run just the two rung-1b stages and stop. Use it to ADD SEEDS
# to an existing rung-1b arm. Without it the chain continues into the
# theta_low=0.3 / rung-4 stages, which under NOISE=0.0 RESCALE=0.5,20.0
# describe configs that are NOT on disk -- so --skip-completed would not skip
# them and the job would start cells nobody asked for. Bounding the work with
# HOURS instead is fragile: MIN_PER_CELL=68 is a median, and one slow cell
# would push the LAST wanted cell past the budget check and silently drop it.
if [ "${PLAIN_ONLY:-0}" = "1" ]; then
  say "PLAIN_ONLY=1: rung-1b backoff + matched uniform, seeds $PLAIN_SEEDS, then stop."
  # BACKOFF_ONLY: skip the matched uniform stage. Used when the measurement
  # is WITHIN a backoff cell -- AUC, recall, FPR and the cohort distribution
  # all are -- so a uniform comparator would be 68 min per seed for nothing.
  # MATCH_P is then irrelevant, because nothing recomputes a matched rate.
  if [ "${BACKOFF_ONLY:-0}" = "1" ]; then
    say "BACKOFF_ONLY=1: no matched uniform stage (within-cell measurement)."
    if plain_backoff_stage 1.0 $PLAIN_SEEDS; then
      say "----- BACKOFF_ONLY COMPLETE: every seed written -----"
      exit 0
    fi
    say "----- BACKOFF_ONLY INCOMPLETE: a cell failed or the budget ran out -----"
    say "    count the seeds on disk before analysing."
    exit 1
  fi
  if [ -z "${MATCH_P:-}" ]; then
    say "REFUSING: PLAIN_ONLY needs MATCH_P pinned. Adding backoff seeds moves"
    say "  the recomputed matched rate, which changes the uniform tag, so"
    say "  --skip-completed stops recognising the finished uniform cells and"
    say "  the arm forks. Seeds 4-7 already did this once and wasted 3 cells."
    say "  Pass MATCH_P=0.213 to match the committed unif0213 cells."
    exit 2
  fi
  _plain_rc=0
  if plain_backoff_stage 1.0 $PLAIN_SEEDS && plain_uniform_stage 1.0 $PLAIN_SEEDS; then
    say "----- PLAIN_ONLY COMPLETE: every seed written -----"
  else
    say "----- PLAIN_ONLY INCOMPLETE: a cell failed or the budget ran out -----"
    say "    count the seeds on disk before analysing."
    _plain_rc=1
  fi
  "$PY" -I experiments/analyse_long500.py 2>&1 | tee -a "$LOG" | tail -30
  # Exit non-zero on an incomplete arm. Exiting 0 regardless hid a missing
  # cell from anything chaining off this -- you would discover a 5-seed arm
  # only when analysing it. CLEAN_CONTROL already behaves this way.
  exit "$_plain_rc"
fi

plain_backoff_stage 1.0  $PLAIN_SEEDS   && \
plain_uniform_stage 1.0  $PLAIN_SEEDS   && \
backoff_stage 1.0  2 3           && \
uniform_stage 1.0  1 2 3         && \
uniform_floor_stage 1.0  1 2 3   && \
backoff_stage 0.5  2 3        && \
uniform_stage 0.5  1 2 3      && \
backoff_stage 0.25 2 3        && \
uniform_stage 0.25 1 2 3

say "----- campaign stopped or complete; gate and analysis follow -----"
"$PY" -I experiments/long500_gate.py 2>&1 | tee -a "$LOG" | tail -8
say "----- analysis -----"
"$PY" -I experiments/analyse_long500.py 2>&1 | tee -a "$LOG" | tail -45
say "full log: $LOG"
