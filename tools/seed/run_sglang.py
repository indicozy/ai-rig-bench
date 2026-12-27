#!/usr/bin/env python3
"""SGLang seed runs (protocol: /mnt/ai_models/airig-engines/PROTOCOL.md).

Parent mode (system python, stdlib + run_seed helpers): for each AWQ model and config
(gpu0, gpu1, split=tp2) run one worker subprocess in the SGLang venv, sampling nvidia-smi
around it. Worker mode (--worker): load sgl.Engine once, then measure
  - pp512: prefill throughput of an exact 512-token prompt (batch 1), TTFT = time of a 1-token generate
  - tg128 at depth D in {0, 4096, 16384}: decode tok/s = 127 / (t(128 new tokens) - t(1 new token)),
    prompt of exactly D tokens (depth 0 uses a 1-token prompt, the smallest SGLang accepts).
Prompts are fixed random token ids (seeded), radix cache disabled so repeats never hit a prefix cache,
temperature 0, ignore_eos so every run produces exactly the requested number of tokens.
Rows go to data/seed/<date>-sglang.jsonl, same shape as the llama.cpp seed rows where they overlap.
"""
import argparse
import datetime
import glob
import json
import os
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "seed"))
import run_seed as rs  # noqa: E402  (helpers: Sampler, ConditionSampler, smi_conditions, gpus_allowed, ...)

ENGINE_ROOT = Path("/mnt/ai_models/airig-engines")
SGLANG_PY = ENGINE_ROOT / "sglang" / "bin" / "python"
HF_HOME = ENGINE_ROOT / "hf"
MODELS_DIR = ENGINE_ROOT / "models"
LOG_DIR = ENGINE_ROOT / "logs"
rs.LOG_DIR = LOG_DIR  # keep sglang logs next to the engine logs, not in the llama.cpp seed root

CONFIGS = {"gpu0": ([0], 1), "gpu1": ([1], 1), "split": ([0, 1], 2)}  # name -> (GPUs, tp_size)
DEFAULT_MODELS = "Qwen/Qwen3-8B-AWQ,Qwen/Qwen3-14B-AWQ,QuixiAI/Qwen3-30B-A3B-AWQ"
PREFILL_LEN = 512
DEPTHS = [0, 4096, 16384]
GEN = 128
REPS = 3
CONTEXT_LEN = 18432  # >= 16384 + 128 with headroom
WORKER_TIMEOUT = 2400


def resolve_model(repo_id):
    """Return (local_dir, commit sha) for a vLLM-agent download at models/<repo>/; refuse partial ones."""
    d = MODELS_DIR / repo_id
    if not (d / "config.json").exists():
        raise SystemExit(f"{repo_id}: no config.json under {d} (download not finished?)")
    partial = list(d.rglob("*.incomplete"))
    if partial:
        raise SystemExit(f"{repo_id}: {len(partial)} *.incomplete files, still downloading")
    sha = None
    for meta in sorted((d / ".cache" / "huggingface" / "download").glob("*.metadata")):
        first = meta.read_text().split("\n", 1)[0].strip()
        if re.fullmatch(r"[0-9a-f]{40}", first):
            sha = first
            break
    if sha is None:
        raise SystemExit(f"{repo_id}: no commit sha found in download metadata")
    return str(d), sha


def base_row(hf_id, sha, config, devices, tp, stamp, engine_version, mode, allowed):
    return {"date": stamp, "engine": "sglang", "engine_version": engine_version,
            "hf_id": hf_id, "revision": sha, "quant": "AWQ", "quant_format": "AWQ-4bit",
            "config": config, "gpu_config": config, "devices": devices, "tp_size": tp,
            "concurrency": 1, "ai_resources_gpus": allowed, "driver": rs.driver_version(),
            # QuixiAI repacks are not the Qwen-published AWQ checkpoint: flag them as third-party.
            "third_party_quant": hf_id.startswith("QuixiAI/"), **mode}


# ---------------------------------------------------------------- worker (SGLang venv)
def worker(args):
    import sglang as sgl
    from sglang import __version__ as sgl_ver
    import torch

    res = {"engine_version": f"sglang {sgl_ver}; torch {torch.__version__}; cuda {torch.version.cuda}",
           "cells": {}, "load_error": None, "timing": {}}
    out_path = Path(args.result)

    def save():
        out_path.write_text(json.dumps(res))

    def ids_for(n, seed):
        rng = random.Random(seed)
        return [rng.randrange(1000, 100000) for _ in range(n)]

    def timed(engine, ids, n):
        sp = {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True}
        t0 = time.perf_counter()
        out = engine.generate(input_ids=ids, sampling_params=sp)
        dt = time.perf_counter() - t0
        got = out["meta_info"]["completion_tokens"]
        if got != n:
            raise RuntimeError(f"expected {n} completion tokens, got {got}")
        return dt

    def measure(engine, plen, seed, decode):
        ids = ids_for(plen, seed)
        timed(engine, ids, 1)  # warm-up
        t1s, tfs = [], []
        for _ in range(REPS):
            t1s.append(timed(engine, ids, 1))
            if decode:
                tfs.append(timed(engine, ids, GEN))
        return t1s, tfs

    try:
        engine = sgl.Engine(model_path=args.model, tp_size=args.tp, context_length=CONTEXT_LEN,
                            disable_radix_cache=True, log_level="error", random_seed=0)
    except Exception as e:  # load failure: every cell of this config fails the same way
        res["load_error"] = f"{type(e).__name__}: {e}"[-2000:]
        save()
        return

    cells = [("pp512", PREFILL_LEN, 7, False)] + [(f"tg{GEN}@{d}", max(d, 1), 100 + d, True) for d in DEPTHS]
    for name, plen, seed, decode in cells:
        try:
            t1s, tfs = measure(engine, plen, seed, decode)
            t1 = statistics.median(t1s)
            cell = {"status": "ok", "prompt_len": plen, "ttft_ms": round(t1 * 1000, 2),
                    "t1_samples_s": [round(x, 4) for x in t1s]}
            if decode:
                dec = [(tf - t1s[i]) for i, tf in enumerate(tfs)]
                tps = [(GEN - 1) / x for x in dec]
                cell.update({"tps": round(statistics.median(tps), 3), "stddev_ts": round(statistics.pstdev(tps), 3),
                             "decode_samples_tps": [round(x, 3) for x in tps]})
            else:
                cell.update({"tps": round(plen / t1, 3), "stddev_ts": round(statistics.pstdev([plen / x for x in t1s]), 3)})
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            low = msg.lower()
            status = "oom" if any(p in low for p in rs.OOM_PATTERNS) else "crash"
            cell = {"status": status, "error": msg[-1500:]}
        res["cells"][name] = cell
        save()
    try:
        engine.shutdown()
    except Exception:
        pass
    save()


# ---------------------------------------------------------------- parent
def run_worker(model_dir, tp, gpus, result_path, log_path):
    env = dict(os.environ)
    env["HF_HOME"] = str(HF_HOME)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    env["SGLANG_DISABLE_CUDNN_CHECK"] = "1"
    # gcc 16 host compiler is newer than this nvcc accepts; the JIT kernels (awq_marlin_repack) need the override.
    # User-space GCC 14 (conda-forge, no root) as the JIT host compiler: nvcc 13.2 cannot parse gcc 16 headers.
    gcc14 = "/mnt/ai_models/airig-engines/gcc14/bin"
    env["PATH"] = gcc14 + os.pathsep + env.get("PATH", "")
    env["CC"] = f"{gcc14}/gcc"
    env["CXX"] = f"{gcc14}/g++"
    env["CUDAHOSTCXX"] = f"{gcc14}/g++"
    env["NVCC_APPEND_FLAGS"] = f"-allow-unsupported-compiler -ccbin {gcc14}/g++"
    cmd = rs_prefix() + [str(SGLANG_PY), str(Path(__file__).resolve()), "--worker",
                         "--model", model_dir, "--tp", str(tp), "--result", result_path]
    t0 = time.time()
    with open(log_path, "w") as lf:
        lf.write(f"$ {' '.join(shlex.quote(c) for c in cmd)}\nCUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            rc = p.wait(timeout=WORKER_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            rc = -9
            p.wait()
    # Kill any leftover children of this worker session (SGLang spawns scheduler processes).
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return rc, round(time.time() - t0, 1)


def rs_prefix():
    return shlex.split(subprocess.run(["ai-resources", "prefix"], capture_output=True,
                                      text=True, check=True).stdout.strip())


def engine_version():
    out = subprocess.run([str(SGLANG_PY), "-c", "import sglang;print(sglang.__version__)"],
                         capture_output=True, text=True, env={**os.environ, "HF_HOME": str(HF_HOME)})
    return out.stdout.strip() or None


def parent(args):
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c}")
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    all_gpus = sorted(rs.smi_query("index").keys())
    ever = engine_version()
    print(f"[sglang] engine {ever}; driver {rs.driver_version()}", file=sys.stderr)
    depths_wanted = [int(d) for d in args.depths.split(",") if d.strip()]
    if depths_wanted != DEPTHS:
        raise SystemExit(f"this harness measures depths {DEPTHS}")
    scratch = Path(tempfile.mkdtemp(prefix="sglang-seed-", dir=str(LOG_DIR)))  # not /tmp
    with out_path.open("a") as f:
        for hf_id in [m.strip() for m in args.models.split(",") if m.strip()]:
            model_dir, sha = resolve_model(hf_id)
            for config in configs:
                gpus, tp = CONFIGS[config]
                allowed = rs.gpus_allowed()
                mode = rs.mode_info()
                base = base_row(hf_id, sha, config, gpus, tp, stamp, ever, mode, allowed)
                if not set(gpus) <= set(allowed):
                    row = {**base, "test": None, "status": "skipped", "depth": None,
                           "reason": f"GPUs {gpus} not in ai-resources gpus {allowed}"}
                    f.write(json.dumps(row) + "\n"); f.flush()
                    print(f"[sglang] {hf_id} {config} skipped", file=sys.stderr)
                    continue
                tag = f"{stamp}_sglang_{hf_id.replace('/', '_')}_{config}"
                result_path = str(scratch / f"{tag}.json")
                log_path = LOG_DIR / f"{tag}.log"
                print(f"[sglang] run {hf_id} {config} gpus={gpus} tp={tp}", file=sys.stderr)
                governor, load = rs.cpu_governor(), rs.loadavg_1m()
                pre = rs.smi_conditions(gpus)
                sampler = rs.Sampler(all_gpus)
                cond = rs.ConditionSampler(gpus)
                baseline_raw = rs.smi_query("index,memory.used")
                baseline = {g: rs.num(baseline_raw[g][0]) or 0.0 for g in all_gpus if g in baseline_raw}
                sampler.start(); cond.start()
                try:
                    rc, wall = run_worker(model_dir, tp, gpus, result_path, log_path)
                finally:
                    mon = sampler.finish()
                    cond_run, cond_err = cond.finish()
                post = rs.smi_conditions(gpus)
                conditions = rs.build_conditions(gpus, pre, post, cond_run, cond_err, governor, load)
                peak = {str(g): round(max(0.0, mon["peak_mem_mb"][str(g)] - baseline.get(g, 0.0)), 1)
                        for g in all_gpus}
                common = {**base, "return_code": rc, "wall_s": wall, "model_dir": model_dir,
                          "peak_vram_mb": peak, "avg_power_w": mon["avg_power_w"],
                          "pcie_link": mon["pcie_link"], "sampler_error": mon["sampler_error"],
                          "conditions": conditions, "log": str(log_path),
                          "baseline_mem_mb": {str(g): baseline.get(g) for g in all_gpus}}
                try:
                    res = json.loads(Path(result_path).read_text())
                except (OSError, json.JSONDecodeError):
                    res = {"load_error": f"worker wrote no result (rc {rc})", "cells": {}}
                rows = []
                if res.get("load_error"):
                    st = "oom" if any(p in res["load_error"].lower() for p in rs.OOM_PATTERNS) else "crash"
                    for name in ["pp512"] + [f"tg{GEN}@{d}" for d in DEPTHS]:
                        rows.append({**common, "engine_version": res.get("engine_version") or ever,
                                     "test": name.split("@")[0], "depth": int(name.split("@")[1]) if "@" in name else 0,
                                     "status": st, "tps": None, "error": res["load_error"][-1500:]})
                else:
                    for name in ["pp512"] + [f"tg{GEN}@{d}" for d in DEPTHS]:
                        c = res["cells"].get(name, {"status": "crash", "error": "not measured"})
                        test, _, dep = name.partition("@")
                        row = {**common, "engine_version": res.get("engine_version") or ever,
                               "test": test, "depth": int(dep) if dep else 0,
                               "prompt_len": c.get("prompt_len"), "status": c["status"],
                               "tps": c.get("tps"), "stddev_ts": c.get("stddev_ts"),
                               "ttft_ms": c.get("ttft_ms"), "t1_samples_s": c.get("t1_samples_s")}
                        if c["status"] != "ok":
                            row["error"] = c.get("error")
                        rows.append(row)
                for row in rows:
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[sglang]   rc={rc} " + " ".join(f"{r['test']}@{r['depth']}={r['status']}:{r['tps']}"
                                                       for r in rows), file=sys.stderr)
    print(f"[sglang] wrote {out_path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model"); ap.add_argument("--tp", type=int, default=1); ap.add_argument("--result")
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--configs", default="gpu0,gpu1,split")
    ap.add_argument("--depths", default="0,4096,16384")
    ap.add_argument("--out", default="data/seed/2026-12-15-sglang.jsonl")
    args = ap.parse_args()
    if args.worker:
        worker(args)
    else:
        parent(args)


if __name__ == "__main__":
    main()
