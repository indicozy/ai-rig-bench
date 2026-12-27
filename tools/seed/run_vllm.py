#!/usr/bin/env python3
"""vLLM seed harness (offline Python API), AWQ 4-bit Qwen3 models.

Per (model, config) one worker process loads the model and measures:
  - pp512: prefill tok/s for a 512-token prompt (ttft_ms = prefill wall time)
  - tg128 at depth 0/4096/16384: decode tok/s after a prompt of exactly `depth` tokens
    (depth 0 uses a 1-token prompt, vLLM does not accept empty prompts).
    decode tok/s = 127 / (t(gen 128) - t(gen 1)), both measured after a warmup, prefix caching off.
Rows follow the llama.cpp seed shape (data/seed/2026-12-15-llm.jsonl) plus engine fields.

Parent (system python, stdlib only, imports run_seed helpers):
  flock /mnt/ai_models/airig-engines/gpu.lock python3 tools/seed/run_vllm.py \
      --models Qwen/Qwen3-8B-AWQ --configs gpu1 --depths 0 --out <file>
Worker (vLLM venv, started by the parent):
  <vllm-venv>/bin/python tools/seed/run_vllm.py --worker <cfg.json>
"""
import argparse
import datetime
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_seed as rs  # noqa: E402  (helpers: samplers, conditions, gpus_allowed, mode_info, ...)

ENGINES = Path("/mnt/ai_models/airig-engines")
MODELS_DIR = ENGINES / "models"
HF_HOME = ENGINES / "hf"
LOG_DIR = ENGINES / "logs"
VLLM_PY = ENGINES / "vllm" / "bin" / "python"
OOM_PATTERNS = tuple(rs.OOM_PATTERNS) + (
    "no available memory for the cache blocks", "free memory on device",
    "not enough memory", "insufficient memory",
    "is larger than the available kv cache memory")

# repo id -> (base model, revision sha at download time)
CATALOG = {
    "Qwen/Qwen3-8B-AWQ": ("Qwen/Qwen3-8B", "4da05a8edb55c6046cce958586c33b61da07bb79"),
    "Qwen/Qwen3-14B-AWQ": ("Qwen/Qwen3-14B", "31c69efc29464b6bb0aee1398b5a7b50a99340c3"),
    "QuixiAI/Qwen3-30B-A3B-AWQ": ("Qwen/Qwen3-30B-A3B", "1ba5586ace54cc9de85addac384eb88576f94598"),
}
# config -> (gpu indices, tensor_parallel_size)
CONFIGS = {"gpu0": ([0], 1), "gpu1": ([1], 1), "split": ([0, 1], 2)}
DEPTHS = [0, 4096, 16384]
PREFILL_N = 512
GEN_N = 128
REPS = 3
MAX_MODEL_LEN = 16384 + GEN_N + 256


# ----------------------------------------------------------------- worker (vLLM venv)
def worker(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    t_load = time.perf_counter()
    llm = LLM(model=cfg["model_path"], dtype="float16", tensor_parallel_size=cfg["tp"],
              max_model_len=cfg.get("max_model_len", MAX_MODEL_LEN), gpu_memory_utilization=0.90,
              enable_prefix_caching=False, seed=0, disable_log_stats=True)
    load_s = round(time.perf_counter() - t_load, 1)
    tok = llm.get_tokenizer()
    filler = " ".join(f"item {i} is the number {i} in the list." for i in range(4000))
    base = tok.encode(filler)

    def ids(n):
        return (base * (n // len(base) + 1))[:n]

    def gen(prompt, max_tokens):
        sp = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True, seed=0)
        t = time.perf_counter()
        out = llm.generate([{"prompt_token_ids": prompt}], sp, use_tqdm=False)
        dt = time.perf_counter() - t
        o = out[0]
        assert len(o.prompt_token_ids) == len(prompt), "prompt length mismatch"
        assert len(o.outputs[0].token_ids) == max_tokens, "generated length mismatch"
        return dt

    results = {"engine_version": f"vllm {vllm.__version__}", "torch": torch.__version__,
               "cuda": torch.version.cuda, "load_s": load_s, "tests": []}

    # prefill 512
    p = ids(PREFILL_N)
    gen(p, 1)  # warmup
    pre = [gen(p, 1) for _ in range(REPS)]
    results["tests"].append({"test": "pp512", "depth": 0, "prompt_len": PREFILL_N,
                             "tps_reps": [PREFILL_N / d for d in pre],
                             "ttft_ms": round(statistics.mean(pre) * 1000, 2)})
    # decode at depths
    for depth in cfg["depths"]:
        prompt = ids(max(depth, 1))
        gen(prompt, GEN_N)  # warmup
        t1 = statistics.mean(gen(prompt, 1) for _ in range(REPS))
        tfull = [gen(prompt, GEN_N) for _ in range(REPS)]
        tps = [(GEN_N - 1) / max(t - t1, 1e-6) for t in tfull]
        results["tests"].append({"test": f"tg{GEN_N}", "depth": depth, "prompt_len": len(prompt),
                                 "tps_reps": tps, "ttft_ms": round(t1 * 1000, 2)})
        print(f"[worker] depth={depth} tg={statistics.mean(tps):.2f} ttft_ms={t1*1000:.1f}",
              file=sys.stderr, flush=True)
    Path(cfg["result_path"]).write_text(json.dumps(results, indent=1))


# ----------------------------------------------------------------- parent
def model_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*.safetensors"))


def skipped_row(base_row, reason, allowed):
    return {**base_row, "status": "skipped", "reason": reason, "ai_resources_gpus": allowed}


def run_cell(repo, config, depths, stamp, prefix, all_gpus, env_base, engine_version, driver):
    base, sha = CATALOG[repo]
    gpus, tp = CONFIGS[config]
    model_path = MODELS_DIR / repo
    tag = f"{stamp}_{repo.replace('/', '_')}_{config}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = LOG_DIR / f"{tag}.cfg.json"
    result_path = LOG_DIR / f"{tag}.result.json"
    log_path = LOG_DIR / f"{tag}.log"
    max_len = max(depths) + GEN_N + 640  # per-cell: one engine per depth, sized to that depth
    cfg_path.write_text(json.dumps({"model_path": str(model_path), "tp": tp, "depths": depths,
                                    "max_model_len": max_len, "result_path": str(result_path)}))
    result_path.unlink(missing_ok=True)
    env = dict(env_base)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    env["HF_HOME"] = str(HF_HOME)
    env["HF_HUB_OFFLINE"] = "1"
    # FlashInfer sampler JIT fails with host gcc > 15 (nvcc rejects it); torch sampler is used instead.
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    cmd = prefix + [str(VLLM_PY), str(Path(__file__).resolve()), "--worker", str(cfg_path)]

    baseline_raw = rs.smi_query("index,memory.used")
    baseline = {g: rs.num(baseline_raw[g][0]) or 0.0 for g in all_gpus if g in baseline_raw}
    governor, load = rs.cpu_governor(), rs.loadavg_1m()
    pre = rs.smi_conditions(gpus)
    sampler = rs.Sampler(all_gpus)
    cond_sampler = rs.ConditionSampler(gpus)
    sampler.start()
    cond_sampler.start()
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        rc, out, err = p.returncode, p.stdout, p.stderr
    finally:
        mon = sampler.finish()
        cond_run, cond_err = cond_sampler.finish()
    post = rs.smi_conditions(gpus)
    conditions = rs.build_conditions(gpus, pre, post, cond_run, cond_err, governor, load)
    wall = round(time.time() - t0, 1)
    log_path.write_text(f"$ {' '.join(shlex.quote(c) for c in cmd)}\nCUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}\n"
                        f"--- stdout ---\n{out}\n--- stderr ---\n{err}\n")
    low = err.lower()
    result = json.loads(result_path.read_text()) if (rc == 0 and result_path.exists()) else None
    if result:
        status = "ok"
    elif any(pat in low for pat in OOM_PATTERNS):
        status = "oom"
    else:
        status = "crash"
    peak_vram = {str(g): round(max(0.0, mon["peak_mem_mb"][str(g)] - baseline.get(g, 0.0)), 1)
                 for g in all_gpus}
    common = {
        "engine": "vllm", "engine_version": engine_version, "flashinfer_sampler": False, "max_model_len": max_len,
        "third_party_quant": not repo.startswith("Qwen/"), "hf_id": base, "repo": repo,
        "revision": sha, "quant": "AWQ-4bit", "quant_format": "awq",
        "file_bytes": model_bytes(model_path) if model_path.exists() else None,
        "config": config, "gpu_config": config, "devices": gpus, "tp_size": tp, "concurrency": 1,
        "split_mode": "tensor_parallel" if tp > 1 else None,
        "return_code": rc, "wall_s": wall, "load_s": result["load_s"] if result else None,
        "baseline_mem_mb": {str(g): baseline.get(g) for g in all_gpus},
        "cuda_devices_seen": [l.strip() for l in err.splitlines() if rs.re.match(r"\s*Device \d+:", l)],
        "peak_vram_mb": peak_vram, "avg_power_w": mon["avg_power_w"],
        "pcie_link": mon["pcie_link"], "sampler_samples": mon["samples"],
        "sampler_error": mon["sampler_error"], "conditions": conditions, "driver": driver,
        "date": stamp, "log": str(log_path), **rs.MODE,
    }
    rows = []
    if status != "ok":
        tail = "\n".join(err.strip().splitlines()[-8:])
        for depth in depths:
            rows.append({**common, "depth": depth, "status": status, "test": None, "tps": None,
                         "stddev_ts": None, "ttft_ms": None, "stderr_tail": tail})
        # the prefill row
        rows.insert(0, {**common, "depth": 0, "status": status, "test": f"pp{PREFILL_N}",
                        "tps": None, "stddev_ts": None, "ttft_ms": None, "stderr_tail": tail})
        return rows
    for t in result["tests"]:
        reps = t["tps_reps"]
        rows.append({**common, "depth": t["depth"], "status": "ok", "test": t["test"],
                     "tps": round(statistics.mean(reps), 6),
                     "stddev_ts": round(statistics.stdev(reps), 6) if len(reps) > 1 else 0.0,
                     "ttft_ms": t["ttft_ms"], "prompt_len": t["prompt_len"],
                     "bench": {"reps": reps, "reps_n": len(reps), "gen_n": GEN_N if t["test"].startswith("tg") else 0,
                               "warmup": 1, "prefix_caching": False,
                               "torch": result["torch"], "cuda": result["cuda"]}})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--models", help="comma list of repo ids from CATALOG")
    ap.add_argument("--configs", default="gpu0,gpu1,split")
    ap.add_argument("--depths", default="0,4096,16384")
    ap.add_argument("--out", help="JSONL output (absolute, or relative to repo root)")
    args = ap.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.models or not args.out:
        ap.error("--models and --out are required")
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c}")
    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = rs.REPO / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    all_gpus = sorted(rs.smi_query("index").keys())
    driver = rs.driver_version()
    engine_version = subprocess.run([str(VLLM_PY), "-c", "import vllm;print('vllm '+vllm.__version__)"],
                                    capture_output=True, text=True, check=True).stdout.strip()
    env_base = dict(os.environ)
    prefix = shlex.split(subprocess.run(["ai-resources", "prefix"], capture_output=True,
                                        text=True, check=True).stdout.strip())
    print(f"[vllm-seed] {engine_version}; driver {driver}; prefix {prefix}", file=sys.stderr)
    with out_path.open("a") as out_f:
        for repo in [s.strip() for s in args.models.split(",") if s.strip()]:
            if repo not in CATALOG:
                raise SystemExit(f"unknown repo {repo}")
            base, sha = CATALOG[repo]
            allowed = rs.gpus_allowed()
            rs.MODE = rs.mode_info()
            print(f"[vllm-seed] {repo}: ai-resources gpus = {allowed}; {rs.MODE}", file=sys.stderr)
            for config in configs:
                gpus, tp = CONFIGS[config]
                base_row = {"engine": "vllm", "engine_version": engine_version, "hf_id": base,
                            "repo": repo, "revision": sha, "quant": "AWQ-4bit", "quant_format": "awq",
                            "config": config, "gpu_config": config, "devices": gpus, "tp_size": tp,
                            "concurrency": 1, "date": stamp, "third_party_quant": not repo.startswith("Qwen/"), **rs.MODE}
                if not set(gpus) <= set(allowed):
                    msg = f"{repo} config={config} skipped: GPUs {gpus} not in ai-resources gpus {allowed}"
                    print(f"[vllm-seed] {msg}", file=sys.stderr)
                    out_f.write(json.dumps(skipped_row({**base_row, "depth": None, "test": None, "tps": None},
                                                       msg, allowed)) + "\n")
                    out_f.flush()
                    continue
                print(f"[vllm-seed] run {repo} {config} depths={depths}", file=sys.stderr)
                rs.MODE = rs.mode_info()
                cell_rows = [row for depth in depths for row in run_cell(
                    repo, config, [depth], stamp, prefix, all_gpus, env_base, engine_version, driver)
                    if row["test"] != "pp512" or depth == 0]  # pp512 is measured once, in the depth-0 engine
                for row in cell_rows:
                    row["ai_resources_gpus"] = allowed
                    out_f.write(json.dumps(row) + "\n")
                    out_f.flush()
                    print(f"[vllm-seed]   {row['test']} d{row['depth']} {row['status']} tps={row['tps']}",
                          file=sys.stderr)


if __name__ == "__main__":
    main()
