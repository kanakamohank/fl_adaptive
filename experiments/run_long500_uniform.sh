#!/bin/bash
# The matched-cost fixed-rate arm for the 500-round campaign, plus extra seeds.
#
# WHY THIS ARM EXISTS: every number in Result 4 so far is backoff's own cost.
# The thesis claim is about backoff *versus a fixed rate at the same cost*, and
# that comparator has never been run at 500 rounds. Without it the delay half
# of the comparison is unmeasured.
#
# WHY THE RATE IS NOT A ROUND NUMBER: "matched cost" means the fixed rate must
# equal the verification rate the backoff cell actually spent -- 0.7680 at
# s=1.0, 0.8390 at s=0.5, 0.9092 at s=0.25. Those come from the runs
# themselves via `long500_gate.py --rates`, never typed in by hand, and each
# uniform cell is matched to its OWN s. One averaged rate would match no cell.
#
# Usage:
#   bash experiments/run_long500_uniform.sh              # seeds 2,3 (default)
#   bash experiments/run_long500_uniform.sh 1,2,3        # include seed 1
#   bash experiments/run_long500_uniform.sh 2,3 0.5      # one s only
#
# NOTE ON SEEDS: seed 1 is the only seed the backoff cells have. A paired
# comparison therefore needs the uniform arm at seed 1 too, and intervals need
# backoff at seeds 2,3 -- fill those with:
#     bash experiments/run_long500.sh 1.0 2,3
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"

SEEDS="${1:-2,3}"
ONLY_S="${2:-}"

# Same interpreter check as run_long500.sh: a bare python3 is often the system
# Python with no torch, which fails one second into a cell.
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
  echo "  or: PY=.venv/bin/python3 bash experiments/run_long500_uniform.sh" >&2
  exit 1
fi
echo "interpreter: $PY  ($("$PY" -c 'import torch,sys;print("torch",torch.__version__,"py",sys.version.split()[0])'))"
[ -f data/cifar10n/CIFAR-10_human.pt ] || {
  echo "ERROR: data/cifar10n/CIFAR-10_human.pt is missing." >&2; exit 1; }

RATES="$("$PY" -I experiments/long500_gate.py --rates)" || {
  echo "ERROR: no backoff results to match against. Run" >&2
  echo "       bash experiments/run_long500.sh first." >&2; exit 1; }
echo "matched rates read from the backoff runs:"; echo "$RATES" | sed 's/^/  s=/'
echo "seeds: $SEEDS"

rc_all=0
while read -r S P; do
  [ -n "${S:-}" ] || continue
  if [ -n "$ONLY_S" ] && [ "$S" != "$ONLY_S" ]; then continue; fi
  echo "=== uniform p=$P (matched to backoff s=$S) seeds=$SEEDS start $(date -u +%H:%M:%S) ==="
  "$PY" experiments/pilot_skip_comparison.py \
    --arms tavs_skip --seeds "$SEEDS" \
    --num-clients 50 --clients-per-round 10 --rounds 500 \
    --data-split dirichlet --data-alpha 1.0 \
    --label-noise-type cifar10n --cifar10n-label-set worst \
    --cifar10n-path data/cifar10n/CIFAR-10_human.pt \
    --noisy-client-fraction 0.4 --label-noise-rate 1.0 \
    --local-epochs 5 --model-type cifar_cnn \
    --trust-signal pretrain_loss_var --pretrain-loss-var-rescale 0.6,1.5 \
    --alpha-trust 0.7 --trust-weighted-aggregation \
    --verification-policy uniform --uniform-verify-p "$P" \
    --byzantine-fraction 0.2 --attack-types alie --attack-intensities 1.0 \
    --no-adaptive-evasion --log-oracle-signals \
    --results-dir results/long500 --skip-completed
  rc=$?
  echo "=== uniform p=$P exit=$rc $(date -u +%H:%M:%S) ==="
  [ "$rc" -eq 0 ] || rc_all=$rc
done <<< "$RATES"

if [ "$rc_all" -ne 0 ]; then
  echo "=== at least one uniform cell FAILED (see errors above). Finished" >&2
  echo "    cells are kept; re-run to resume." >&2
  exit "$rc_all"
fi
echo "=== uniform arm done $(date -u +%H:%M:%S) -- now analyse with:"
echo "      python3 -I experiments/analyse_long500.py"
