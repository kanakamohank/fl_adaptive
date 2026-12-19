#!/bin/bash
# Show the CURRENT campaign run, not the whole log.
#
# campaign.log is append-only and now over half a million lines spanning a
# dozen runs. `head` shows the OLDEST run, which has twice been mistaken for
# the one just started -- a run from days earlier, with different settings,
# looks exactly like a run going wrong now. This prints only the lines after
# the last "campaign start", plus a one-line progress summary.
#
#   bash experiments/campaign_status.sh            # default results/long500
#   bash experiments/campaign_status.sh results/streak_diag
set -u
cd "$(dirname "$0")/.."
LOG="${1:-results/long500}/campaign.log"
[ -f "$LOG" ] || { echo "no log at $LOG"; exit 1; }

START=$(grep -n "campaign start" "$LOG" | tail -1 | cut -d: -f1)
[ -n "${START:-}" ] || { echo "no 'campaign start' line in $LOG"; exit 1; }
# A couple of lines before it carry the settings banner (rescale, noise,
# detector mode), which is what tells you WHICH experiment is running.
FROM=$(( START > 3 ? START - 3 : 1 ))

echo "=== settings and progress for the latest run in $LOG ==="
sed -n "${FROM},\$p" "$LOG" | grep -E "^\[|^  (device|simulation)" | tail -25
echo
RUNNING=$(pgrep -f pilot_skip_comparison | wc -l | tr -d ' ')
echo "pilot processes running now: $RUNNING"
if [ "$RUNNING" = "0" ]; then
  echo "  (nothing training -- the run has finished, stopped, or died)"
fi
LAST=$(sed -n "${FROM},\$p" "$LOG" | grep -c "ROUND ")
echo "rounds logged since this run started: $LAST"
