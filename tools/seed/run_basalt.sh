#!/usr/bin/env bash
# Basalt 0.6.2 seed run, first stage of the overnight GPU chain (tools/extract/run_overnight.sh).
# Uses the engine's own basalt-bench:
#   gpu0 / gpu1  --community preset (same JSON shape as data/parsed/basalt.jsonl). One card per run:
#                CUDA_VISIBLE_DEVICES=0 or 1; the bench sees the card it is given as GPU 0.
#   split        plain run on both cards (--gpu 0,1 --gpu-mode split). --community refuses GPU flags, so
#                this cell is kept raw: its row has status "unparsed" and points at out.json.
# Packs: Inkling-2-Mini and the official jesdga Qwen4-35B-A3B (not the uncensored one).
# Resumable: a cell whose .rc file holds 0 is skipped. Done file: logs/basalt.done (0 = every cell ran ok).
# Stops only the Basalt processes it started (trap EXIT). If a Basalt server is already running (the owner's),
# it does not touch it: it exits 3 without writing the done file, so the next run retries.
# The script does not take the GPU lock; run_overnight.sh calls it under flock gpu.lock.
#
# Run:      bash tools/seed/run_basalt.sh
# Dry run:  DRY_RUN=1 bash tools/seed/run_basalt.sh   (prints the planned commands, no GPU, no writes)
set -u

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH=/mnt/ai_models/llm-bench/engines/basalt-0.6.2/basalt-v0.6.2-linux-x64/bin/basalt-bench
LOGS=/mnt/ai_models/airig-engines/logs/basalt
DONE=/mnt/ai_models/airig-engines/logs/basalt.done
OUT="$REPO/data/seed/2026-12-16-basalt.jsonl"
DRY_RUN="${DRY_RUN:-0}"
PACKS="inkling=$HOME/ai-models/basalt/Inkling-2-Mini-NVFP4-MX8.basalt qwen4=$HOME/ai-models/qwen4/jesdga-2026-12-08/Qwen4-35B-A3B-NVFP4.basalt"
CONFIGS="gpu0 gpu1 split"

busy_basalt() {
  pgrep -fa basalt 2>/dev/null | grep -v -e run_basalt -e grep -e pgrep \
    | grep -E '/bin/basalt|basalt serve|basalt-bench|engines/basalt' || true
}

# Kill a process and its descendants (only the ones this script started).
kill_tree() {
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done
  kill -TERM "$1" 2>/dev/null || true
}

cleanup() {
  local c
  for c in $(pgrep -P $$ 2>/dev/null); do kill_tree "$c"; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

normalise() { # cell cfg model dir rc -> dir/rows.jsonl
  python3 -I - "$@" <<'PY'
import glob, json, os, sys
cell, cfg, model, d, rc = sys.argv[1:6]
rc = int(rc)
devices = {"gpu0": [0], "gpu1": [1], "split": [0, 1]}[cfg]
base = {"engine": "basalt 0.6.2", "engine_version": "0.6.2", "bench": "basalt-bench",
        "model_file": os.path.basename(model),
        "file_bytes": os.path.getsize(model) if os.path.exists(model) else None,
        "quant": "NVFP4", "quant_format": "nvfp4", "config": cfg, "gpu_config": cfg,
        "devices": devices, "tp_size": 1, "split_mode": "split" if cfg == "split" else None,
        "concurrency": 1, "log": os.path.join(d, "bench.log"), "return_code": rc, "cell": cell}
TESTS = [("decode_conv", None, "decode_conv_tps"), ("decode_struct", None, "decode_struct_tps"),
         ("decode_prose", None, "decode_prose_tps"), ("decode_weighted", None, "decode_tps"),
         ("pp16384", 16384, "prefill_16k_tps"), ("pp65536", 65536, "prefill_64k_tps")]
found = sorted(glob.glob(os.path.join(d, "community", "runs", "*", "*.json")))
rows = []
if cfg != "split" and rc == 0 and found:
    obj = json.load(open(found[0]))
    dr = obj.get("draft") or {}
    gpus = obj.get("gpus") or [{}]
    common = {**base, "drafter": bool(dr["on"]) if "on" in dr else None, "date": obj.get("date"),
              "gpu_name": gpus[0].get("name"), "gpus": gpus, "cpu": obj.get("cpu"),
              "ram_gib": obj.get("ram_gib"), "kv": obj.get("kv"), "engine_args": obj.get("engine_args"),
              "engine_version_bench": obj.get("engine_version"), "commit": obj.get("commit"),
              "preset": obj.get("preset"), "community_file": found[0]}
    for test, depth, key in TESTS:
        v = obj.get(key)
        rows.append({**common, "test": test, "depth": depth, "tps": v,
                     "status": "ok" if v is not None else "missing"})
else:
    status = "unparsed" if (cfg == "split" and rc == 0) else "failed"
    rows.append({**base, "drafter": None, "test": "split-raw" if cfg == "split" else "community",
                 "depth": None, "tps": None, "status": status, "raw": os.path.join(d, "out.json")})
for r in rows:
    print(json.dumps(r))
PY
}

run_cell() { # pack cfg model
  local pack=$1 cfg=$2 model=$3 cell="$1-$2" dir cvd rc
  dir="$LOGS/$cell"
  case $cfg in gpu0) cvd=0 ;; gpu1) cvd=1 ;; split) cvd=0,1 ;; esac
  local -a cmd
  if [ "$cfg" = split ]; then
    cmd=("$BENCH" --model "$model" --gpu 0,1 --gpu-mode split -o json --logs "$dir")
  else
    cmd=("$BENCH" --community --model "$model" --submitter airig-seed --community-dir "$dir/community")
  fi
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: [$cell] env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$cvd \$(ai-resources prefix) ${cmd[*]} > $dir/out.json 2> $dir/bench.log"
    return 0
  fi
  if [ -f "$LOGS/$cell.rc" ] && [ "$(cat "$LOGS/$cell.rc")" = 0 ]; then
    echo "skip $cell (done)"
    return 0
  fi
  mkdir -p "$dir"
  echo "$(date -Is) start $cell"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$cvd" $(ai-resources prefix) "${cmd[@]}" \
    > "$dir/out.json" 2> "$dir/bench.log"
  rc=$?
  echo "$rc" > "$LOGS/$cell.rc"
  # leave no Basalt process of ours behind between cells
  for c in $(pgrep -P $$ 2>/dev/null); do kill_tree "$c"; done
  normalise "$cell" "$cfg" "$model" "$dir" "$rc" > "$dir/rows.jsonl"
  echo "$(date -Is) end $cell rc=$rc"
  return "$rc"
}

main() {
  if [ "$DRY_RUN" != 1 ]; then
    local busy
    busy=$(busy_basalt)
    if [ -n "$busy" ]; then
      echo "run_basalt: a Basalt process is already running; not stopping it. Skipped; the next run retries." >&2
      echo "$busy" | head -3 >&2
      exit 3
    fi
    mkdir -p "$LOGS"
  fi
  local fail=0 entry pack path cfg
  for entry in $PACKS; do
    pack=${entry%%=*}; path=${entry#*=}
    for cfg in $CONFIGS; do
      run_cell "$pack" "$cfg" "$path" || fail=1
    done
  done
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: would write $OUT and $DONE ($fail planned failures: none)"
    exit 0
  fi
  local tmp="$OUT.tmp"
  : > "$tmp"
  for entry in $PACKS; do
    for cfg in $CONFIGS; do
      pack=${entry%%=*}
      [ -f "$LOGS/$pack-$cfg/rows.jsonl" ] && cat "$LOGS/$pack-$cfg/rows.jsonl" >> "$tmp"
    done
  done
  mv "$tmp" "$OUT"
  echo "$fail" > "$DONE"
  echo "$(date -Is) basalt stage rc=$fail rows=$(wc -l < "$OUT")"
  exit "$fail"
}

main "$@"
