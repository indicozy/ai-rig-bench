#!/usr/bin/env bash
# power_compare.sh: llama-bench at powermode silent (150 W) vs default (180 W),
# plus a silent repeat (pass 3) to check drift and heat.
# Output: data/seed/2026-12-16-power.jsonl (one row per mode/pass/model/config/test/depth).
set -uo pipefail
trap 'powermode silent' EXIT

REPO=/home/user/Documents/projects/proga/ai-rig-bench
ENG=/mnt/ai_models/airig-engines
BENCH=$ENG/llama.cpp-b13335/llama-b13335/llama-bench
MODELS=/mnt/ai_models/airig-seed/models
LOGDIR=$ENG/logs/power
OUT=$REPO/data/seed/2026-12-16-power.jsonl
LOCK=$ENG/gpu.lock

if [ -e "$HOME/.config/powermode/lock" ]; then
  echo "powermode lock exists, refusing to run" >&2
  exit 3
fi

# Hold the GPU lock for the whole run (fd 9 stays open until exit).
exec 9>>"$LOCK"
flock 9

mkdir -p "$LOGDIR"
: > "$OUT"

# run_cfg MODE PASS MODEL_LABEL CFG DEVS MODEL_PATH [extra llama-bench args...]
run_cfg() {
  local mode=$1 pass=$2 label=$3 cfg=$4 devs=$5 path=$6
  shift 6
  local base="$LOGDIR/p${pass}_${mode}_${label}_${cfg}"
  nvidia-smi --query-gpu=index,power.draw,clocks.sm,clocks.mem,temperature.gpu,power.limit \
    --format=csv,noheader -lms 500 > "$base.smi.csv" 2>/dev/null &
  local smi_pid=$!
  $(ai-resources prefix) env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$devs" \
    "$BENCH" -m "$path" -p 512 -n 128 -r 3 -fa 1 -o jsonl "$@" \
    > "$base.jsonl" 2> "$base.err"
  local rc=$?
  kill "$smi_pid" 2>/dev/null
  wait "$smi_pid" 2>/dev/null
  echo "rc=$rc $label $cfg mode=$mode pass=$pass $(date +%T)"
  python3 -I - "$mode" "$pass" "$label" "$cfg" "$devs" "$base.jsonl" "$base.smi.csv" "$OUT" "$rc" <<'PY'
import sys, json, re, datetime
mode, pss, label, cfg, devs, jl, smi, out, rc = sys.argv[1:10]
gpus = set(devs.split(','))
num_re = re.compile(r'[-+]?\d*\.?\d+')

def num(s):
    m = num_re.search(s)
    return float(m.group(0)) if m else None

pw, clk, tmp, lim = [], [], [], []
n = 0
for line in open(smi):
    f = [x.strip() for x in line.split(',')]
    if len(f) < 6 or f[0] not in gpus:
        continue
    vals = [num(x) for x in f[1:6]]
    if None in vals:
        continue
    n += 1
    pw.append(vals[0]); clk.append(vals[1]); tmp.append(vals[3]); lim.append(vals[4])

def mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else None

stats = dict(
    power_limit_w=mean(lim),
    mean_power_w=mean(pw),
    max_power_w=max(pw) if pw else None,
    mean_sm_clock_mhz=mean(clk),
    temp_max=max(tmp) if tmp else None,
    n_samples=n,
)

rows = []
for line in open(jl):
    line = line.strip()
    if not line.startswith('{'):
        continue
    rows.append(json.loads(line))
if not rows:
    print(f"WARNING no bench rows for {label} {cfg} {mode} pass {pss} rc={rc}", file=sys.stderr)

now = datetime.datetime.now().isoformat(timespec='seconds')
with open(out, 'a') as fo:
    for r in rows:
        test = f"pp{r['n_prompt']}" if r.get('n_gen', 0) == 0 else f"tg{r['n_gen']}"
        rec = dict(
            ts=now, mode=mode, pass_=int(pss), model=label, config=cfg, gpus=devs,
            test=test, depth=r.get('n_depth', 0), tps=round(r['avg_ts'], 2),
            stddev_ts=round(r.get('stddev_ts', 0.0), 2), rc=int(rc), **stats,
        )
        rec['pass'] = rec.pop('pass_')
        fo.write(json.dumps(rec) + '\n')
        print(f"  {label} {cfg} {test} d{rec['depth']} tps={rec['tps']} "
              f"P={stats['mean_power_w']} max={stats['max_power_w']} clk={stats['mean_sm_clock_mhz']}")
PY
}

run_pass() {
  local mode=$1 pass=$2
  powermode "$mode" || echo "powermode $mode failed" >&2
  sleep 10
  echo "== pass $pass mode=$mode $(date +%T) :: $(powermode status | head -1)"
  run_cfg "$mode" "$pass" 8B  gpu0 0   "$MODELS/Qwen3-8B-Q4_K_M.gguf"      -d 0,4096
  run_cfg "$mode" "$pass" 14B gpu0 0   "$MODELS/Qwen3-14B-Q4_K_M.gguf"     -d 0,4096
  run_cfg "$mode" "$pass" 14B gpu1 1   "$MODELS/Qwen3-14B-Q4_K_M.gguf"     -d 0,4096
  run_cfg "$mode" "$pass" 30B-A3B both 0,1 "$MODELS/Qwen3-30B-A3B-Q4_K_M.gguf" -d 0 -sm layer
}

run_pass silent  1
run_pass default 2

# Pass 3 is the drift check. Drop it if we are running late (deadline 01:50).
if [ "$((10#$(date +%H%M)))" -lt 1340 ]; then
  run_pass silent 3
else
  echo "skipping pass 3, too late: $(date +%T)"
fi

echo "all passes done $(date +%T)"
