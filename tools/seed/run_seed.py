#!/usr/bin/env python3
"""Seed-run harness: benchmark GGUF models with llama-bench on this PC's GPUs.

For every model x config x depth it runs llama-bench (JSON lines output), samples
nvidia-smi during the run and appends one JSONL row per llama-bench test:
speed (tg/pp tok/s), peak VRAM per GPU (minus the idle baseline), average power,
PCIe link, driver, powermode / ai-resources mode, and run status (ok|oom|crash|skipped).

Usage:
  python3 -I tools/seed/run_seed.py --models Qwen/Qwen3-8B:Q4_K_M \
      --configs gpu0,gpu1,split --depths 0,4096,16384 --out data/seed/<date>.jsonl
  python3 -I tools/seed/run_seed.py --dry-conditions   # print one conditions object, no bench

Big files (GGUF models, raw logs) live under /mnt/ai_models/airig-seed/.
"""
import argparse
import datetime
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEED_ROOT = Path("/mnt/ai_models/airig-seed")
MODELS_DIR = SEED_ROOT / "models"
LOG_DIR = SEED_ROOT / "logs"
LLAMA_BENCH = Path("/mnt/ai_models/llm-bench/engines/llama.cpp/build/bin/llama-bench")
UA = "airig-seed-harness/1.0"
OOM_PATTERNS = ("out of memory", "outofmemory", "cudaerrormemoryallocation",
                "cudamalloc failed", "failed to allocate")

# config name -> (GPU indices, extra llama-bench args)
CONFIGS = {
    "gpu0": ([0], []),
    "gpu1": ([1], []),
    "split": ([0, 1], ["-sm", "layer"]),
}


def run(cmd, env=None, timeout=60):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def load_catalog_entry(hf_id, quant):
    cat = json.loads((REPO / "catalog" / "models.json").read_text())
    for m in cat["models"]:
        if m["hf_id"] == hf_id:
            q = m.get("gguf", {}).get("quants", {}).get(quant)
            if not q:
                raise SystemExit(f"no {quant} GGUF entry for {hf_id} in catalog")
            if q.get("shards", 1) != 1:
                raise SystemExit(f"{hf_id} {quant} is sharded; not supported here")
            return {"hf_id": hf_id, "quant": quant, "repo": m["gguf"]["repo"],
                    "file": q["file"], "bytes": q["bytes"]}
    raise SystemExit(f"{hf_id} not in catalog/models.json")


def ensure_model(entry):
    """Download the GGUF into MODELS_DIR (resumable) and verify its size."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / entry["file"]
    if dest.exists() and dest.stat().st_size == entry["bytes"]:
        return dest
    if dest.exists():  # wrong size: discard and fetch again
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > entry["bytes"]:
        part.unlink()
        have = 0
    if have != entry["bytes"]:
        url = f"https://huggingface.co/{entry['repo']}/resolve/main/{entry['file']}"
        print(f"[seed] downloading {url} (resume at {have} bytes)", file=sys.stderr)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        if have:
            req.add_header("Range", f"bytes={have}-")
        with urllib.request.urlopen(req, timeout=60) as r:
            # 200 means the server ignored Range: start over instead of appending.
            mode = "ab" if (have and r.status == 206) else "wb"
            with open(part, mode) as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
    got = part.stat().st_size
    if got != entry["bytes"]:
        raise SystemExit(f"size mismatch for {dest.name}: got {got}, catalog {entry['bytes']}")
    part.rename(dest)
    return dest


def gpus_allowed():
    """GPU indices ai-resources currently allows (never changes the mode)."""
    rc, out, err = run(["ai-resources", "gpus"])
    if rc != 0:
        raise SystemExit(f"ai-resources gpus failed: {err.strip()}")
    return [int(x) for x in out.strip().split(",") if x.strip()]


def mode_info():
    _, pm, _ = run(["powermode", "status"])
    _, am, _ = run(["ai-resources", "mode"])
    return {"powermode": "; ".join(pm.split("\n")).strip(), "ai_resources_mode": am.strip()}


def smi_query(fields):
    rc, out, err = run(["nvidia-smi", f"--query-gpu={fields}",
                        "--format=csv,noheader,nounits"])
    if rc != 0:
        raise RuntimeError(f"nvidia-smi failed: {err.strip()}")
    rows = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        rows[int(parts[0])] = parts[1:]
    return rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


class Sampler(threading.Thread):
    """Polls nvidia-smi every 200 ms; keeps per-GPU peak memory.used, power, PCIe link."""

    FIELDS = "index,memory.used,power.draw,pcie.link.gen.current,pcie.link.width.current"

    def __init__(self, gpus):
        super().__init__(daemon=True)
        self.gpus = gpus
        self.stop_ev = threading.Event()
        self.peak = {g: 0.0 for g in gpus}
        self.power = {g: [] for g in gpus}
        self.pcie = {g: set() for g in gpus}
        self.samples = 0
        self.error = None

    def run(self):
        while not self.stop_ev.is_set():
            try:
                rows = smi_query(self.FIELDS)
            except Exception as e:  # keep sampling; record the failure
                self.error = str(e)
                rows = {}
            for g in self.gpus:
                if g not in rows:
                    continue
                mem, pwr, gen, width = rows[g]
                if num(mem) is not None:
                    self.peak[g] = max(self.peak[g], num(mem))
                if num(pwr) is not None:
                    self.power[g].append(num(pwr))
                self.pcie[g].add(f"gen{gen}x{width}")
            self.samples += 1
            self.stop_ev.wait(0.2)

    def finish(self):
        self.stop_ev.set()
        self.join(timeout=10)
        return {
            "samples": self.samples,
            "sampler_error": self.error,
            "peak_mem_mb": {str(g): self.peak[g] for g in self.gpus},
            "avg_power_w": {str(g): (round(sum(v) / len(v), 2) if v else None)
                            for g, v in self.power.items()},
            "pcie_link": {str(g): sorted(v) for g, v in self.pcie.items()},
        }


# Run-condition fields (decision D20). Keys are the nvidia-smi query names.
COND_FIELDS = ["clocks.sm", "clocks.mem", "clocks.max.sm", "temperature.gpu", "power.draw",
               "power.limit", "enforced.power.limit", "pstate", "clocks_throttle_reasons.active"]
COND_TEXT = {"pstate", "clocks_throttle_reasons.active"}
GOV_PATH = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")


def _cell(name, raw):
    if raw is None or raw in ("", "[N/A]", "[Not Supported]", "N/A"):
        return None
    return raw if name in COND_TEXT else num(raw)


def smi_conditions(gpus):
    """Point-in-time condition fields per GPU; any failure or missing value -> null."""
    err = None
    try:
        rows = smi_query("index," + ",".join(COND_FIELDS))
    except Exception as e:  # never crash the run over telemetry
        rows, err = {}, str(e)[:300]
    out = {}
    for g in gpus:
        vals = rows.get(g, [])
        d = {n: _cell(n, vals[i] if i < len(vals) else None) for i, n in enumerate(COND_FIELDS)}
        if err:
            d["error"] = err
        out[str(g)] = d
    return out


class ConditionSampler(threading.Thread):
    """1 s polling loop during a run: per-GPU max temperature, SM clock and power."""

    FIELDS = "index,clocks.sm,temperature.gpu,power.draw"
    INTERVAL = 1.0

    def __init__(self, gpus):
        super().__init__(daemon=True)
        self.gpus = gpus
        self.stop_ev = threading.Event()
        self.sm = {g: [] for g in gpus}
        self.temp = {g: [] for g in gpus}
        self.pwr = {g: [] for g in gpus}
        self.samples = 0
        self.error = None

    def run(self):
        while not self.stop_ev.is_set():
            try:
                rows = smi_query(self.FIELDS)
            except Exception as e:
                self.error = str(e)[:300]
                rows = {}
            for g in self.gpus:
                vals = rows.get(g)
                if not vals:
                    continue
                for lst, i in ((self.sm[g], 0), (self.temp[g], 1), (self.pwr[g], 2)):
                    v = num(vals[i]) if i < len(vals) else None
                    if v is not None:
                        lst.append(v)
            self.samples += 1
            self.stop_ev.wait(self.INTERVAL)

    def finish(self):
        self.stop_ev.set()
        self.join(timeout=10)
        out = {}
        for g in self.gpus:
            sm, t, p = self.sm[g], self.temp[g], self.pwr[g]
            out[str(g)] = {
                "samples": self.samples,
                "max_temp_c": max(t) if t else None,
                "mean_sm_clock_mhz": round(sum(sm) / len(sm), 1) if sm else None,
                "max_sm_clock_mhz": max(sm) if sm else None,
                "mean_power_w": round(sum(p) / len(p), 2) if p else None,
            }
        return out, self.error


def cpu_governor():
    try:
        return GOV_PATH.read_text().strip()
    except OSError:
        return None


def loadavg_1m():
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return None


def build_conditions(gpus, pre, post, summary, sampler_error, governor, load):
    """conditions = {"cpu_governor", "loadavg_1m", "sampler_error", "<gpu>": {pre, post, run stats}}."""
    cond = {"cpu_governor": governor, "loadavg_1m": load, "sampler_error": sampler_error}
    for g in gpus:
        s = str(g)
        cond[s] = {"pre": pre.get(s), "post": post.get(s), **summary.get(s, {})}
    return cond


def llama_bench_version():
    _, out, err = run([str(LLAMA_BENCH), "--version"])
    lines = [l.strip() for l in (out + err).splitlines()
             if l.strip().startswith(("version:", "built with"))]
    return " | ".join(lines)


def driver_version():
    rc, out, _ = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return out.strip().splitlines()[0] if rc == 0 and out.strip() else None


def bench_one(model_path, entry, config, depth, gpus, extra, stamp, env_base, prefix, all_gpus):
    tag = f"{stamp}_{entry['hf_id'].replace('/', '_')}_{entry['quant']}_{config}_d{depth}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{tag}.log"
    env = dict(env_base)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    cmd = prefix + [str(LLAMA_BENCH), "-m", str(model_path), "-p", "512", "-n", "128",
                    "-d", str(depth), "-fa", "1", "-ngl", "99", "-r", "3", "-o", "jsonl"] + extra
    # Sample every GPU, not only the configured ones, so a wrong pinning shows up as
    # VRAM on the other card (the gpu0 run must show ~0 on GPU 1, and so on).
    baseline_raw = smi_query("index,memory.used")
    baseline = {g: num(baseline_raw[g][0]) or 0.0 for g in all_gpus if g in baseline_raw}
    governor, load = cpu_governor(), loadavg_1m()
    pre = smi_conditions(gpus)
    sampler = Sampler(all_gpus)
    cond_sampler = ConditionSampler(gpus)
    sampler.start()
    cond_sampler.start()
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        rc, out, err = p.returncode, p.stdout, p.stderr
    finally:
        mon = sampler.finish()
        cond_run, cond_err = cond_sampler.finish()
    post = smi_conditions(gpus)
    conditions = build_conditions(gpus, pre, post, cond_run, cond_err, governor, load)
    wall = round(time.time() - t0, 1)
    log_path.write_text(f"$ {' '.join(shlex.quote(c) for c in cmd)}\nCUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}\n"
                        f"--- stdout ---\n{out}\n--- stderr ---\n{err}\n")
    bench_rows = []
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                bench_rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    low = err.lower()
    if rc == 0 and bench_rows:
        status = "ok"
    elif any(pat in low for pat in OOM_PATTERNS):
        status = "oom"
    else:
        status = "crash"
    peak_vram = {str(g): round(max(0.0, mon["peak_mem_mb"][str(g)] - baseline.get(g, 0.0)), 1)
                 for g in all_gpus}
    common = {
        "hf_id": entry["hf_id"], "quant": entry["quant"], "file": entry["file"],
        "file_bytes": entry["bytes"], "config": config, "devices": gpus,
        "split_mode": "layer" if extra else None, "depth": depth, "status": status,
        "return_code": rc, "wall_s": wall,
        "baseline_mem_mb": {str(g): baseline.get(g) for g in all_gpus},
        "cuda_devices_seen": [l.strip() for l in err.splitlines() if re.match(r"\s*Device \d+:", l)],
        "peak_vram_mb": peak_vram, "avg_power_w": mon["avg_power_w"],
        "pcie_link": mon["pcie_link"], "sampler_samples": mon["samples"],
        "sampler_error": mon["sampler_error"], "conditions": conditions, "driver": DRIVER,
        "llama_bench": str(LLAMA_BENCH), "llama_bench_version": LLAMA_BENCH_VERSION,
        "date": stamp, "log": str(log_path), **MODE,
    }
    if status != "ok":
        return [{**common, "test": None, "tps": None, "bench": None,
                 "stderr_tail": "\n".join(err.strip().splitlines()[-8:])}]
    rows = []
    for b in bench_rows:
        test = f"pp{b['n_prompt']}" if b.get("n_prompt") else f"tg{b['n_gen']}"
        rows.append({**common, "test": test, "tps": b.get("avg_ts"),
                     "stddev_ts": b.get("stddev_ts"), "bench": b})
    return rows


def dry_run_conditions(seconds=3.0):
    """--dry-conditions: one conditions object from a short window; no llama-bench, no model."""
    gpus = sorted(smi_query("index").keys())
    governor, load = cpu_governor(), loadavg_1m()
    pre = smi_conditions(gpus)
    sampler = ConditionSampler(gpus)
    sampler.start()
    time.sleep(seconds)
    summary, err = sampler.finish()
    post = smi_conditions(gpus)
    print(json.dumps(build_conditions(gpus, pre, post, summary, err, governor, load), indent=2))


def main():
    global DRIVER, LLAMA_BENCH_VERSION, MODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma list of hf_repo:quant (required unless --dry-conditions)")
    ap.add_argument("--configs", default="gpu0,gpu1,split")
    ap.add_argument("--depths", default="0,4096,16384")
    ap.add_argument("--out", help="JSONL output (relative to repo root; required unless --dry-conditions)")
    ap.add_argument("--dry-conditions", action="store_true",
                    help="print one conditions object after 3 s of sampling and exit (no llama-bench)")
    args = ap.parse_args()
    if args.dry_conditions:
        dry_run_conditions()
        return
    if not args.models or not args.out:
        ap.error("--models and --out are required (unless --dry-conditions)")

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c}")
    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not LLAMA_BENCH.exists():
        raise SystemExit(f"llama-bench missing: {LLAMA_BENCH}")

    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    all_gpus = sorted(smi_query("index").keys())
    DRIVER = driver_version()
    LLAMA_BENCH_VERSION = llama_bench_version()
    env_base = dict(os.environ)
    prefix = shlex.split(subprocess.run(["ai-resources", "prefix"], capture_output=True,
                                        text=True, check=True).stdout.strip())
    print(f"[seed] llama-bench: {LLAMA_BENCH_VERSION}; driver {DRIVER}; prefix {prefix}", file=sys.stderr)

    with out_path.open("a") as out_f:
        for spec in [s.strip() for s in args.models.split(",") if s.strip()]:
            hf_id, _, quant = spec.rpartition(":")
            entry = load_catalog_entry(hf_id, quant)
            model_path = ensure_model(entry)
            allowed = gpus_allowed()
            MODE = mode_info()
            print(f"[seed] {hf_id} {quant}: ai-resources gpus = {allowed}; {MODE}", file=sys.stderr)
            for config in configs:
                gpus, extra = CONFIGS[config]
                if not set(gpus) <= set(allowed):
                    msg = f"{hf_id} {quant} config={config} skipped: GPUs {gpus} not in ai-resources gpus {allowed}"
                    print(f"[seed] {msg}", file=sys.stderr)
                    row = {"date": stamp, "hf_id": hf_id, "quant": quant, "file": entry["file"],
                           "file_bytes": entry["bytes"], "config": config, "devices": gpus,
                           "status": "skipped", "reason": msg, "ai_resources_gpus": allowed, **MODE}
                    out_f.write(json.dumps(row) + "\n")
                    out_f.flush()
                    continue
                for depth in depths:
                    MODE = mode_info()
                    print(f"[seed] run {hf_id} {quant} {config} depth={depth}", file=sys.stderr)
                    for row in bench_one(model_path, entry, config, depth, gpus, extra,
                                         stamp, env_base, prefix, all_gpus):
                        row["ai_resources_gpus"] = allowed
                        out_f.write(json.dumps(row) + "\n")
                        out_f.flush()
                        print(f"[seed]   {row['status']} {row['test']} tps={row['tps']} "
                              f"peak_vram_mb={row['peak_vram_mb']}", file=sys.stderr)
    print(f"[seed] wrote {out_path}", file=sys.stderr)


DRIVER = None
LLAMA_BENCH_VERSION = None
MODE = {}

if __name__ == "__main__":
    main()
