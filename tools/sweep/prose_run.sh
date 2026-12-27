#!/bin/bash
# Normal-text sweep in silent mode. Usage: prose_run.sh ONLY_REGEX NAME
# Puts the previous power mode back when it ends and writes logs/sweep/prose-NAME.done.
export PATH="$HOME/.local/bin:$PATH"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO" || exit 1
LOGS=/mnt/ai_models/airig-engines/logs/sweep; DONE="$LOGS/prose-$2.done"; rm -f "$DONE"
PREV=$(powermode status | sed -n 's/^mode: *//p')
if [ ! -e ~/.config/powermode/lock ] && [ "$PREV" != silent ]; then
    powermode silent && trap 'powermode "$PREV"' EXIT
fi
uv run --with pyyaml python tools/sweep/make_prose_cells.py
flock /mnt/ai_models/airig-engines/gpu.lock uv run --with pyyaml python tools/sweep/run_sweep.py \
    --cells tools/sweep/cells-prose.yaml --only "$1" --reps 5 --out data/seed/2026-12-16-prose.jsonl \
    > "$LOGS/prose-$2.log" 2>&1
echo $? > "$DONE"
