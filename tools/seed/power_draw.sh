#!/bin/bash
# Sustained draw and speed per GPU in the current powermode (both cards loaded at once).
# Run: flock /mnt/ai_models/airig-engines/gpu.lock bash tools/seed/power_draw.sh
S=$(mktemp -d); trap 'rm -rf "$S"' EXIT
B=/mnt/ai_models/airig-engines/llama.cpp-b13335/llama-b13335/llama-bench
M=/mnt/ai_models/airig-seed/models
for model in Qwen3-8B Qwen3-14B; do
 for t in "prefill:-p 4096 -n 0 -b 2048 -ub 512 -r 12" "decode:-p 0 -n 256 -r 5"; do
  name=${t%%:*}; args=${t#*:}
  nvidia-smi --query-gpu=index,power.draw.instant,clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms 200 > $S/s.csv & SP=$!
  for g in 0 1; do
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g $(ai-resources prefix) $B -m $M/$model-Q4_K_M.gguf -ngl 99 -fa 1 $args -o jsonl > $S/b$g.json 2>$S/b$g.err & P[$g]=$!
  done
  wait ${P[0]} ${P[1]}; kill $SP
  python3 -I - "$S" "$model" "$name" <<'PY'
import sys,json
S,m,n=sys.argv[1:]
rows=[[float(x) for x in l.split(',')] for l in open(S+'/s.csv') if l.count(',')==4 and 'N/A' not in l]
for g in (0,1):
    r=[x for x in rows if x[0]==g and x[4]>=90]
    p=sorted(x[1] for x in r)
    try: tps=json.loads(open(f'{S}/b{g}.json').readline())['avg_ts']
    except Exception as e: tps=float('nan')
    if p: print(f"{m:9} {n:7} gpu{g} tps={tps:7.1f} busy_samples={len(p)} mean={sum(p)/len(p):5.1f}W p95={p[int(.95*(len(p)-1))]:5.1f}W max={p[-1]:5.1f}W clock mean={sum(x[2] for x in r)/len(r):.0f} max={max(x[2] for x in r):.0f} temp={max(x[3] for x in r):.0f}C")
    else: print(m,n,g,'no busy samples',tps)
PY
 done
done
rm -f $S/s.csv $S/b?.json $S/b?.err
