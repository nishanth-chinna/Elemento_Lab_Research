#!/bin/bash
# Periodically copy last.ckpt aside, tagged by global_step, so a long run has a TRAJECTORY.
#
# state/tx/utils/__init__.py hardcodes save_top_k=1, so a run only ever keeps best/last/final
# however many steps it does. Without this, a 100k-step run that is still collapsed tells you
# nothing about whether it was improving.
#
#   nohup snapshot_ckpts.sh <run_dir> [interval_s] [max_s] &
set -euo pipefail
RUN=${1:?usage: snapshot_ckpts.sh <run_dir holding checkpoints/> [interval_s] [max_s]}
INT=${2:-7200}
MAX=${3:-180000}
PY=${PROJECT_ROOT}/envs/state_conda/bin/python
OUT="$RUN/_snapshots"
mkdir -p "$OUT"
t=0
while [ "$t" -lt "$MAX" ]; do
  C="$RUN/checkpoints/last.ckpt"
  if [ -f "$C" ]; then
    S=$("$PY" - "$C" <<'EOF' 2>/dev/null || echo ""
import sys, torch
try:
    print(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("global_step", ""))
except Exception:
    print("")
EOF
)
    if [ -n "$S" ] && [ ! -f "$OUT/step${S}.ckpt" ]; then
      cp "$C" "$OUT/step${S}.ckpt.tmp" && mv "$OUT/step${S}.ckpt.tmp" "$OUT/step${S}.ckpt"
      echo "$(date +%H:%M:%S) snapshot step $S -> $OUT/step${S}.ckpt"
    fi
  fi
  sleep "$INT"
  t=$((t + INT))
done
echo "snapshotter done after ${t}s"
