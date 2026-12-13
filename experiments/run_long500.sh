#!/bin/bash
# 500-round frontier runs (P2 campaign, review item 5).
#
# WHY 500 ROUNDS: the cost law T^(1/(1+s)) and the (1+s) delay penalty are
# asymptotic claims. At 40 rounds each client is sampled ~8 times, which is
# far too few appearances for the backoff streak to grow enough for s to
# separate. 50 clients / 10 per round / 500 rounds gives ~100 appearances
# per client, which is past where the predicted curves diverge.
#
# WHY NOT FEWER CLIENTS: there is no per-client data cap, so cutting the
# population to 20 gives each client 2500 samples instead of 1000 and costs
# 2.5x MORE, not less. Keep 50 so results stay comparable with the runs
# already on disk.
#
# DEVICE: selected automatically (src/utils/config_manager.py:239-249).
# On Apple Silicon 'auto' resolves to MPS; no flag needed.
#
# RESTARTS: every cell passes --skip-completed, so re-running this script
# after an interruption resumes instead of redoing finished cells.
#
# Usage:  bash experiments/run_long500.sh            # all three backoff cells
#         bash experiments/run_long500.sh 0.5        # one cell only
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
PY="${PY:-python3}"

cell () {   # $1 = backoff s, $2... = extra flags
  local S="$1"; shift
  echo "=== s=$S $* start $(date -u +%H:%M:%S) ==="
  "$PY" experiments/pilot_skip_comparison.py \
    --arms tavs_skip --seeds 1 \
    --num-clients 50 --clients-per-round 10 --rounds 500 \
    --data-split dirichlet --data-alpha 1.0 \
    --label-noise-type cifar10n --cifar10n-label-set worst \
    --cifar10n-path data/cifar10n/CIFAR-10_human.pt \
    --noisy-client-fraction 0.4 --label-noise-rate 1.0 \
    --local-epochs 5 --model-type cifar_cnn \
    --trust-signal pretrain_loss_var --pretrain-loss-var-rescale 0.6,1.5 \
    --alpha-trust 0.7 --trust-weighted-aggregation \
    --verification-policy backoff --backoff-s "$S" --backoff-p-min 0.05 \
    --byzantine-fraction 0.2 --attack-types alie --attack-intensities 1.0 \
    --no-adaptive-evasion --log-oracle-signals "$@" \
    --results-dir results/long500 --skip-completed
  echo "=== s=$S done $(date -u +%H:%M:%S) ==="
}

if [ "$#" -ge 1 ]; then
  cell "$1"
else
  # Run s=1.0 first: it is also the gate. If it comes back with zero attacks
  # executed, or with every detection delay censored, stop and say so rather
  # than spend hours on the other cells.
  cell 1.0
  "$PY" -I experiments/long500_gate.py || {
    echo "=== GATE FAILED after s=1.0 -- remaining cells NOT launched ==="; exit 1; }
  cell 0.5
  cell 0.25
fi

# The matched-cost fixed-rate baseline is NOT in this script on purpose.
# Its --uniform-verify-p has to be set to the verification rate the backoff
# cells actually measured, which is unknown until they finish. After the
# cells land, long500_gate.py prints the rate to use, then run:
#
#   python3 experiments/pilot_skip_comparison.py ... \
#     --verification-policy uniform --uniform-verify-p <measured rate> \
#     --results-dir results/long500 --skip-completed
#
# (same flags as above, with --verification-policy/--backoff-* replaced).
