#!/usr/bin/env python3
"""Seed-run harness: ExLlamaV3 (EXL3 4.0 bpw) decode/prefill on this PC's GPUs.

Uses exllamav3's own Model/Cache/Generator API. Per (model, config):
  - pp512: 512-token prompt, 1 new token, prefill tok/s = 512 / time_prefill
  - tg128 at depth d in {0, 4096, 16384}: d-token prompt, 128 new tokens (min = max),
    decode tok/s = 127 / (time_generate - time_prefill)
Each test is repeated -r 3 times with a unique cache_salt so the prompt cache cannot
reuse earlier prefixes. Helpers (samplers, conditions, OOM patterns, ai-resources gating)
come from run_seed.py by import.

Configs: gpu0 / gpu1 (one visible GPU, layer-free single device) and split
(both GPUs, tensor-parallel via Model.load(tensor_p=True)).

Parent mode runs every (model, config) in a child process with CUDA_VISIBLE_DEVICES set,
so each load starts clean. Run the parent under the GPU lock:
  flock /mnt/ai_models/airig-engines/gpu.lock $(ai-resources prefix) python tools/seed/run_exl3.py \
      --models Qwen/Qwen3-8B --configs gpu1 --depths 0 --out <path>
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "seed"))
import run_seed as rs  # noqa: E402  (helpers: samplers, conditions, OOM patterns, gating)

ENGINE_ROOT = Path("/mnt/ai_models/airig-engines")
rs.LOG_DIR = ENGINE_ROOT / "logs"
MODELS_DIR = ENGINE_ROOT / "models"
ENGINE_VERSION = "1.7.4"
REPS = 3
GEN_TOKENS = 128
PREFILL_TOKENS = 512
CACHE_TOKENS = 17408  # covers depth 16384 + 128 generated, with slack
MODELS = {
    "Qwen/Qwen3-8B": {"repo": "turboderp/Qwen3-8B-exl3",
                      "revision": "1fd66d10f8fbdf071a0ff35842a2d1bf0df94b45"},
    # No turboderp EXL3 build of Qwen3-14B exists; async0x42 publishes a 4.0bpw EXL3 quant.
    "Qwen/Qwen3-14B": {"repo": "async0x42/Qwen3-14B-exl3_4.0bpw",
                       "revision": "87661e96d18480ca71dc0383dab17dc4cc70a3ab",
                       "third_party_quant": True},
    "Qwen/Qwen3-30B-A3B": {"repo": "turboderp/Qwen3-30B-A3B-exl3",
                           "revision": "0b83e92c6d3b5a868ecd5a5fbb3bcc1920e388ef"},
    # Third-party EXL3 build of Qwen4 MoE (single bpw variant in the repo). Qwen4MoeModel is registered in exllamav3 1.7.4.
    "Qwen/Qwen4-35B-A3B": {"repo": "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB",
                           "revision": "550992c508ec102309bb4e80b0c2bc3053c1a780",
                           "third_party_quant": True},
    "Qwen/Qwen3.5-9B": {"repo": "turboderp/Qwen3.5-9B-exl3", "revision": "4.00bpw",
                        "path": "~/ai-models/airig-dense/9b-exl3"},
    "Qwen/Qwen3.8-27B": {"repo": "turboderp/Qwen3.8-27B-exl3", "revision": "4.00bpw",
                         "path": "~/ai-models/airig-dense/27b-exl3"},
}
# config -> (visible GPU indices, tensor_parallel)
CONFIG_GPUS = {"gpu0": ([0], False), "gpu1": ([1], False), "split": ([0, 1], True)}
TESTS = [("pp512", 0)] + [(f"tg{GEN_TOKENS}", d) for d in (0, 4096, 16384)]
FILLER = "The quick brown fox jumps over the lazy dog while the engine measures decode speed. "


def model_dir(hf_id):
    if MODELS[hf_id].get("path"):
        return Path(MODELS[hf_id]["path"]).expanduser()
    return MODELS_DIR / MODELS[hf_id]["repo"]


def file_bytes(path):
    return sum(p.stat().st_size for p in path.glob("*.safetensors"))


def engine_version():
    import exllamav3  # noqa: WPS433
    return getattr(exllamav3, "__version__", ENGINE_VERSION)


def run_job(generator, Job, ArgmaxSampler, ids, max_new, salt):
    job = Job(input_ids=ids, max_new_tokens=max_new, min_new_tokens=max_new,
              sampler=ArgmaxSampler(), cache_salt=salt)
    generator.enqueue(job)
    done = None
    while generator.num_remaining_jobs():
        for r in generator.iterate():
            if r.get("eos"):
                done = r
    if done is None:
        raise RuntimeError("generator returned no finished job")
    return done


def child(args):
    """Load one (model, config) and measure every test. Writes rows to args.out."""
    import torch
    from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
    from exllamav3.generator.sampler import ArgmaxSampler

    hf_id, config = args.model, args.config
    depths = {int(x) for x in args.depths.split(",")}
    cells = [(t, d) for t, d in TESTS if d in depths]
    gpus, tp = CONFIG_GPUS[config]
    mdir = model_dir(hf_id)
    tag = f"{time.strftime('%Y%m%dT%H%M%S')}_{hf_id.replace('/', '_')}_exl3_{config}"
    log_path = rs.LOG_DIR / f"{tag}.log"
    rs.LOG_DIR.mkdir(parents=True, exist_ok=True)
    all_gpus = [0, 1]
    governor, load = rs.cpu_governor(), rs.loadavg_1m()
    base_raw = rs.smi_query("index,memory.used")
    baseline = {g: rs.num(base_raw[g][0]) or 0.0 for g in all_gpus if g in base_raw}
    rows, log = [], []

    def emit(test, depth, status, **extra):
        rows.append({"hf_id": hf_id, "quant": "EXL3 4.0bpw", "quant_format": "exl3",
                     "repo": MODELS[hf_id]["repo"], "revision": MODELS[hf_id]["revision"],
                     "third_party_quant": MODELS[hf_id].get("third_party_quant", False),
                     "file": None, "file_bytes": file_bytes(mdir) if mdir.exists() else None,
                     "engine": "exllamav3", "engine_version": args.engine_version,
                     "config": config, "gpu_config": config, "devices": gpus,
                     "tp_size": len(gpus) if tp else 1,
                     "split_mode": "tensor_p" if tp else None, "concurrency": 1,
                     "depth": depth, "test": test, "status": status,
                     "driver": rs.DRIVER, "date": tag.split("_")[0], "log": str(log_path),
                     **rs.MODE, **extra})

    # Load (sampled for VRAM peak during the load itself).
    env_note = f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    load_sampler = rs.Sampler(all_gpus)
    load_sampler.start()
    t_load = time.time()
    model = cache = None
    try:
        config_obj = Config.from_directory(str(mdir))
        model = Model.from_config(config_obj)
        cache = Cache(model, max_num_tokens=CACHE_TOKENS)
        if tp:
            model.load(tensor_p=True, progressbar=False)
        else:
            model.load(progressbar=False)
        load_err = None
    except Exception as e:  # OOM or load failure: record per cell, exit cleanly
        load_err = f"{type(e).__name__}: {e}"
    finally:
        load_mon = load_sampler.finish()
    load_s = round(time.time() - t_load, 1)
    load_peak = {str(g): round(max(0.0, load_mon["peak_mem_mb"][str(g)] - baseline.get(g, 0.0)), 1)
                 for g in all_gpus}
    if load_err is not None:
        low = load_err.lower()
        status = "oom" if (any(p in low for p in rs.OOM_PATTERNS) or "insufficient vram" in low) else "crash"
        for test, depth in cells:
            emit(test, depth, status, return_code=1, load_s=load_s, load_error=load_err[:500],
                 baseline_mem_mb={str(g): baseline.get(g) for g in all_gpus},
                 peak_vram_mb=load_peak, tps=None, ttft_ms=None, stddev_ts=None, reps=None)
        log.append(f"load {status}: {load_err}")
    else:
        tok = Tokenizer.from_config(config_obj)
        generator = Generator(model=model, cache=cache, tokenizer=tok)
        full = tok.encode(FILLER * 1200, add_bos=False)  # long enough for depth 16384
        full = full.reshape(1, -1)
        assert full.shape[1] >= 16384 + GEN_TOKENS, full.shape
        # warmup (not recorded): one short job so kernels/allocator are warm
        run_job(generator, Job, ArgmaxSampler, full[:, :64], 8, f"warm-{tag}")
        for test, depth in cells:
            n_prompt = PREFILL_TOKENS if test.startswith("pp") else max(depth, 1)
            max_new = 1 if test.startswith("pp") else GEN_TOKENS
            ids = full[:, :n_prompt].contiguous()
            base_raw = rs.smi_query("index,memory.used")
            cell_base = {g: rs.num(base_raw[g][0]) or 0.0 for g in all_gpus if g in base_raw}
            pre = rs.smi_conditions(gpus)
            smp, csmp = rs.Sampler(all_gpus), rs.ConditionSampler(gpus)
            smp.start(); csmp.start()
            t0 = time.time()
            try:
                vals, ttfts = [], []
                # per-cell warmup (not recorded): first run pays kernel JIT/autotune
                run_job(generator, Job, ArgmaxSampler, ids, max_new, f"{tag}-{test}-d{depth}-warm")
                for rep in range(REPS):
                    r = run_job(generator, Job, ArgmaxSampler, ids, max_new,
                                f"{tag}-{test}-d{depth}-r{rep}")
                    pf = r["time_prefill"]
                    ttfts.append(pf * 1000.0)
                    if test.startswith("pp"):
                        vals.append(n_prompt / pf)
                    else:
                        # time_generate is first-token -> last-token (prefill excluded)
                        vals.append((r["new_tokens"] - 1) / r["time_generate"])
                err = None
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            finally:
                mon = smp.finish()
                cond_run, cond_err = csmp.finish()
            post = rs.smi_conditions(gpus)
            conditions = rs.build_conditions(gpus, pre, post, cond_run, cond_err, governor, load)
            wall = round(time.time() - t0, 1)
            if err is not None:
                low = err.lower()
                status = "oom" if (any(p in low for p in rs.OOM_PATTERNS) or "insufficient vram" in low) else "crash"
                emit(test, depth, status, return_code=1, wall_s=wall, load_s=load_s,
                     load_peak_vram_mb=load_peak, error=err[:500], tps=None, ttft_ms=None,
                     stddev_ts=None, reps=None, conditions=conditions)
                log.append(f"{test} d{depth} {status}: {err}")
                break
            peak = {str(g): round(max(0.0, mon["peak_mem_mb"][str(g)] - cell_base.get(g, 0.0)), 1)
                    for g in all_gpus}
            emit(test, depth, "ok", return_code=0, wall_s=wall, load_s=load_s,
                 load_peak_vram_mb=load_peak, baseline_mem_mb={str(g): cell_base.get(g) for g in all_gpus},
                 peak_vram_mb=peak, avg_power_w=mon["avg_power_w"], pcie_link=mon["pcie_link"],
                 sampler_samples=mon["samples"], sampler_error=mon["sampler_error"],
                 conditions=conditions, tps=round(statistics.mean(vals), 3),
                 stddev_ts=round(statistics.pstdev(vals), 3), reps=[round(v, 3) for v in vals],
                 ttft_ms=round(statistics.mean(ttfts), 2))
            log.append(f"{test} d{depth} ok: tps={statistics.mean(vals):.2f} "
                       f"ttft_ms={statistics.mean(ttfts):.1f}")
    log_path.write_text(f"{env_note}\nmodel={mdir} tp={tp}\n" + "\n".join(log) + "\n")
    with open(args.out, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"[exl3] {hf_id} {config}: {len(rows)} rows; " + "; ".join(
        f"{r['test']}/d{r['depth']}={r['status']}" for r in rows), file=sys.stderr)


def parent(args):
    rs.DRIVER = rs.driver_version()
    rs.MODE = rs.mode_info()
    allowed = rs.gpus_allowed()
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")
    version = engine_version_safe()
    for hf_id in args.models.split(","):
        hf_id = hf_id.strip()
        if hf_id not in MODELS:
            raise SystemExit(f"unknown model {hf_id}")
        for config in args.configs.split(","):
            config = config.strip()
            gpus, _ = CONFIG_GPUS[config]
            if not set(gpus) <= set(allowed):
                msg = f"ai-resources gpus = {allowed}; config {config} needs {gpus}"
                rows = [{"hf_id": hf_id, "quant": "EXL3 4.0bpw", "engine": "exllamav3",
                         "config": config, "gpu_config": config, "depth": d, "test": t,
                         "status": "skipped", "reason": msg, "ai_resources_gpus": allowed,
                         **rs.MODE} for t, d in TESTS]
                with out.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(f"[exl3] {hf_id} {config}: skipped ({msg})", file=sys.stderr)
                continue
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus))
            cmd = [sys.executable, __file__, "--child", "--model", hf_id, "--config", config,
                   "--out", str(out), "--engine-version", version, "--depths", args.depths]
            print(f"[exl3] running {hf_id} {config}", file=sys.stderr)
            rc = subprocess.run(cmd, env=env).returncode
            if rc != 0:
                print(f"[exl3] child exited {rc} for {hf_id} {config}", file=sys.stderr)


def engine_version_safe():
    try:
        return subprocess.run([sys.executable, "-c", "import exllamav3;print(exllamav3.__version__)"],
                              capture_output=True, text=True, timeout=120).stdout.strip() or ENGINE_VERSION
    except Exception:
        return ENGINE_VERSION


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--configs", default="gpu0,gpu1,split")
    ap.add_argument("--depths", default="0,4096,16384", help="subset of 0,4096,16384 to run")
    ap.add_argument("--out", required=False)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", help=argparse.SUPPRESS)
    ap.add_argument("--config", help=argparse.SUPPRESS)
    ap.add_argument("--engine-version", default=ENGINE_VERSION, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        child(args)
        return
    if not args.out:
        ap.error("--out is required")
    parent(args)


if __name__ == "__main__":
    main()
