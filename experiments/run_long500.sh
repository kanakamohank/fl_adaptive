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
#         bash experiments/run_long500.sh 1.0 2,3    # extra seeds for intervals
#         SEEDS=1,2,3 bash experiments/run_long500.sh  # all cells, 3 seeds
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
SEEDS="${SEEDS:-1}"   # default seed set; override per call or via the env

# Pick an interpreter that can actually import torch. A bare `python3` is
# often the system Python with no torch, which fails one second into a cell
# and (because the gate then sees no results) looks like the campaign failed
# rather than never started. Checked here, once, before anything long runs.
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
  cat >&2 <<'MSG'
ERROR: no python3 on this machine can import torch, so nothing was run.

Activate the environment you used for the earlier runs, then re-run, e.g.
    conda activate <your-env>     # or: source venv/bin/activate
    bash experiments/run_long500.sh

Or point the script straight at the interpreter:
    PY=/path/to/python3 bash experiments/run_long500.sh

To check which one is right:
    /path/to/python3 -c "import torch, flwr; print(torch.__version__)"
MSG
  exit 1
fi
echo "interpreter: $PY  ($("$PY" -c 'import torch,sys;print("torch",torch.__version__,"py",sys.version.split()[0])'))"

# Fail fast on the other two things that would otherwise kill a cell after it
# has already started: the CIFAR-10N label file, and the device actually in use.
if [ ! -f data/cifar10n/CIFAR-10_human.pt ]; then
  echo "ERROR: data/cifar10n/CIFAR-10_human.pt is missing -- every cell needs it." >&2
  exit 1
fi
"$PY" - <<'MSG'
import torch
mps = torch.backends.mps.is_available()
print(f"device auto-select will pick: {'mps' if mps else ('cuda' if torch.cuda.is_available() else 'cpu')}")
if not mps and not torch.cuda.is_available():
    print("  NOTE: CPU only. A 500-round cell will take considerably longer.")
MSG

cell () {   # $1 = backoff s, $2 = comma-separated seeds
  local S="$1"; local SD="${2:-$SEEDS}"
  echo "=== s=$S seeds=$SD start $(date -u +%H:%M:%S) ==="
  "$PY" experiments/pilot_skip_comparison.py \
    --arms tavs_skip --seeds "$SD" \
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
    --no-adaptive-evasion --log-oracle-signals \
    --results-dir results/long500 --skip-completed
  local rc=$?
  echo "=== s=$S seeds=$SD exit=$rc $(date -u +%H:%M:%S) ==="
  return $rc
}

if [ "$#" -ge 1 ]; then
  cell "$1" "${2:-$SEEDS}"
else
  # Run s=1.0 first: it is also the gate. If it comes back with zero attacks
  # executed, or with every detection delay censored, stop and say so rather
  # than spend hours on the other cells.
  cell 1.0 || {
    echo "=== s=1.0 DID NOT COMPLETE -- remaining cells NOT launched." >&2
    echo "    This is a run failure, not a gate failure: fix the error above" >&2
    echo "    and re-run (finished cells are skipped)." >&2; exit 1; }
  "$PY" -I experiments/long500_gate.py; g=$?
  if [ "$g" -eq 2 ]; then
    echo "=== s=1.0 wrote no results -- remaining cells NOT launched. ===" >&2; exit 1
  elif [ "$g" -ne 0 ]; then
    echo "=== GATE FAILED on the s=1.0 results -- remaining cells NOT launched. ===" >&2
    echo "    The cell ran, but the mechanism was not exercised (see checks above)." >&2; exit 1
  fi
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
