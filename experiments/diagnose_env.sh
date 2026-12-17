#!/bin/bash
# Why did every cell die with flwr exit 701 ("extra dependencies for
# simulation are missing")?
#
# 701 is a GENERIC code: flwr reports it whenever its simulation backend
# fails to come up, which is not only a missing package. Ray installed but
# failing to import, a stale Ray session, and a full disk all land on the
# same code. This prints the actual import error instead of the summary, so
# the cause is read rather than guessed.
#
#   bash experiments/diagnose_env.sh
set -u
cd "$(dirname "$0")/.."

pick_python () {
  local c
  for c in "${PY:-}" ./venv/bin/python3 ./.venv/bin/python3 ./env/bin/python3 python3; do
    [ -n "$c" ] || continue
    command -v "$c" >/dev/null 2>&1 || [ -x "$c" ] || continue
    if "$c" -c "import torch" >/dev/null 2>&1; then echo "$c"; return 0; fi
  done
  return 1
}
PY="$(pick_python)" || { echo "no interpreter with torch"; exit 1; }
echo "interpreter: $PY"
echo

echo "--- 1. versions (the campaign log recorded flwr 1.46) ---"
"$PY" - <<'EOF'
import importlib
for name in ("flwr", "ray", "torch"):
    try:
        m = importlib.import_module(name)
        print(f"  {name:6} {getattr(m, '__version__', '?'):<12} {m.__file__}")
    except Exception as e:
        print(f"  {name:6} IMPORT FAILED: {type(e).__name__}: {e}")
EOF
echo

echo "--- 2. the real error behind exit 701 ---"
echo "    flwr hides this; here it is raised directly."
"$PY" - <<'EOF'
try:
    import flwr.simulation  # noqa: F401
    print("  flwr.simulation imported OK")
except Exception as e:
    import traceback
    print(f"  FAILED: {type(e).__name__}: {e}")
    traceback.print_exc()
EOF
echo

echo "--- 3. can Ray actually start? (the other common 701) ---"
"$PY" - <<'EOF'
try:
    import ray
    ray.init(ignore_reinit_error=True, include_dashboard=False,
             num_cpus=1, logging_level="ERROR")
    print("  ray.init OK:", ray.cluster_resources())
    ray.shutdown()
except Exception as e:
    print(f"  ray.init FAILED: {type(e).__name__}: {e}")
EOF
echo

echo "--- 4. disk (Ray fails to start when /tmp is full) ---"
df -h . /tmp 2>/dev/null | sed 's/^/  /'
echo "  results/ size: $(du -sh results 2>/dev/null | cut -f1)"
echo

echo "--- 5. stale Ray sessions from the two concurrent runs ---"
ls -d /tmp/ray/session_* 2>/dev/null | tail -5 | sed 's/^/  /' || echo "  none"
pgrep -af "raylet|gcs_server" 2>/dev/null | head -3 | sed 's/^/  /' || echo "  no ray processes running"
echo

echo "--- 6. did rung 1b actually produce results that are merely unpushed? ---"
n=$(find results/long500 -path '*pv-rescale-05-200*' -name pipeline_results.json 2>/dev/null | wc -l | tr -d ' ')
echo "  rung 1b cells on disk: $n"
if [ "$n" != "0" ]; then
  echo "  -> they exist. Nothing is wrong with the run; they are just not"
  echo "     committed. Run: git add results/long500 && git commit -m 'rung 1b' && git push"
fi
echo "  git sees these untracked under results/:"
git status --porcelain results/ 2>/dev/null | head -5 | sed 's/^/    /' || true
