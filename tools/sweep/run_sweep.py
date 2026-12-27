#!/usr/bin/env python3
"""Engine sweep: benchmark every enabled cell in cells.yaml through the shared OpenAI-API client.

Per cell: check GPUs (ai-resources allowed, no foreign compute processes), launch the server
under `ai-resources prefix` with CUDA_DEVICE_ORDER=PCI_BUS_ID, wait for ready_url, run
client.bench_cell, then kill the whole process group and wait for VRAM to drop. Peak VRAM,
clocks, power and temperature come from the nvidia-smi samplers in run_seed.py.
Rows append to data/seed/2026-12-16-sweep.jsonl; cells already ok/oom are skipped.

The GPU lock is NOT taken here: the caller holds it (tools/extract/run_overnight.sh runs this
under `flock /mnt/ai_models/airig-engines/gpu.lock`). Taking it again would deadlock.

Usage (from any cwd; all paths resolve from this file's location):
  uv run --with pyyaml python tools/sweep/run_sweep.py [--only REGEX] [--dry-run]
         [--max-hours 4.5] [--done-file PATH]
Lanes: one per allowed GPU (ai-resources gpus). Single-card cells (config: single, gpus: any) run
on whichever lane is free; both_cards (default true) runs one copy per card (rows config gpu0/gpu1).
Exclusive cells (tp2/pp2/split/peer, or any CPU/expert offload) run alone after both lanes drain.
Each lane's server gets port --port-base + GPU index; launch/ready_url use the {port} placeholder.
Test-only: --no-gpu-probe skips ai-resources/nvidia-smi checks (no GPU needed; lanes 0 and 1).
"""
import argparse
import datetime
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools" / "seed"))

import yaml  # noqa: E402  (provided by `uv run --with pyyaml`)

import client  # noqa: E402
import run_seed as rs  # noqa: E402  (samplers, smi helpers, OOM patterns)

DEFAULT_CELLS = HERE / "cells.yaml"
DEFAULT_OUT = REPO / "data" / "seed" / "2026-12-16-sweep.jsonl"
DEFAULT_LOG_DIR = Path("/mnt/ai_models/airig-engines/logs/sweep")
CELL_CAP_S = 900
GCC14 = Path("/mnt/ai_models/airig-engines/gcc14/bin")
DONE_STATUSES = {"ok", "oom"}  # "unsupported" is retried: the label is a text match and can be wrong
UNSUPPORTED_PATTERNS = ("unsupported", "not supported", "unrecognized arguments", "unknown argument",
                        "unknown option", "no such option", "not implemented", "no kernel image")
REQUIRED = ("engine", "engine_version", "model_label", "format", "ready_url", "api_model_name")
DEFAULTS = {
    "config": "gpu0", "cuda_visible": "0", "env": {}, "launch": "", "startup_timeout_s": 600,
    "enabled": False, "notes": "", "bench_cmd": None, "parser": "jsonl",
    "prefix_cache": "on", "ignore_eos": True, "depths": [0, 4096, 16384],
    "workload": "filler", "drafting": None,
}
PARSERS = ("jsonl",)
MULTI_CONFIGS = {"tp2", "pp2", "split", "layer-split", "row-split", "peer", "expert-offload"}
OFFLOAD_RE = re.compile(r"(?:^|\s)(?:-ot|--override-tensor|--n-cpu-moe|--cpu-moe|--cpu-offload)\b")
DEFAULT_PORT_BASE = 8100


# ----------------------------------------------------------------- cells

def load_cells(path):
    data = yaml.safe_load(Path(path).read_text()) or {}
    cells = []
    for raw in data.get("cells") or []:
        cell = {**DEFAULTS, **raw}
        cell["id"] = str(cell.get("id") or f"{cell.get('engine')}-{cell.get('config')}")
        missing = [k for k in REQUIRED if not cell.get(k)]
        if cell.get("bench_cmd") is None and not cell.get("launch"):
            missing.append("launch")
        if missing:
            raise SystemExit(f"cell {cell['id']}: missing {missing}")
        if cell["parser"] not in PARSERS:
            raise SystemExit(f"cell {cell['id']}: unknown parser {cell['parser']}")
        if cell["prefix_cache"] not in ("on", "off"):
            raise SystemExit(f"cell {cell['id']}: prefix_cache must be on|off")
        resolve_placement(cell)
        cells.append(cell)
    ids = [c["id"] for c in cells]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate cell ids: {sorted(dup)}")
    return cells


def resolve_placement(cell):
    """Fill exclusive, offload, gpus ('any' or a single GPU index) and both_cards."""
    raw_multi = cell["config"] in MULTI_CONFIGS or (cell["config"] != "single" and len(gpu_list(cell)) > 1)
    cell["offload"] = (bool(cell.get("offload")) or cell["config"] == "expert-offload"
                       or bool(OFFLOAD_RE.search(str(cell.get("launch") or ""))))
    if "exclusive" in cell:
        cell["exclusive"] = bool(cell["exclusive"])
    else:
        cell["exclusive"] = bool(raw_multi or cell["offload"])
    if cell["exclusive"]:
        cell["gpus"], cell["both_cards"] = "all", False
        return
    if cell["config"] == "single":
        cell["gpus"] = "any"
        cell["both_cards"] = bool(cell.get("both_cards", True))
        if cell.get("bench_cmd") is None and not all("{port}" in str(cell.get(k) or "") for k in ("launch", "ready_url")):
            raise SystemExit(f"cell {cell['id']}: gpus any needs {{port}} in launch and ready_url")
        return
    gpus = gpu_list(cell)
    if len(gpus) != 1:
        raise SystemExit(f"cell {cell['id']}: non-exclusive cell needs exactly one GPU, got {gpus}")
    cell["gpus"], cell["both_cards"] = str(gpus[0]), False


def gpu_list(cell):
    return [int(x) for x in str(cell["cuda_visible"]).split(",") if x.strip()]


def read_done_ids(out_path):
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") in DONE_STATUSES:
                done.add(row.get("cell"))
    return done


# ----------------------------------------------------------------- environment helpers

def ai_prefix():
    """Output of `ai-resources prefix` (e.g. 'ai-run nice -n 19'), or '' if unavailable."""
    try:
        rc, out, _ = rs.run(["ai-resources", "prefix"], timeout=20)
    except (FileNotFoundError, OSError):
        return ""
    return out.strip() if rc == 0 else ""


def foreign_procs(gpus):
    """Compute processes already on any of the GPUs (indices in nvidia-smi PCI order)."""
    rc, out, err = rs.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
    if rc != 0:
        raise RuntimeError(f"nvidia-smi failed: {err.strip()}")
    bus_to_idx = {}
    for line in out.strip().splitlines():
        idx, bus = [p.strip() for p in line.split(",")[:2]]
        bus_to_idx[bus] = int(idx)
    rc, out, err = rs.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name",
                           "--format=csv,noheader"])
    if rc != 0:
        raise RuntimeError(f"nvidia-smi failed: {err.strip()}")
    found = []
    for line in out.strip().splitlines():
        if not line.strip() or "No running" in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        idx = bus_to_idx.get(parts[0])
        if idx in gpus:
            found.append(line.strip())
    return found


def lanes_for(no_probe):
    """GPU indices that get a lane. Respects ai-resources gpus; test-only runs use 0 and 1."""
    if no_probe:
        return [0, 1]
    lanes = sorted(set(rs.gpus_allowed()))
    if not lanes:
        raise SystemExit("ai-resources allows no GPU")
    return lanes


def check_gpus(gpus):
    """Return None when the cell may run on these GPUs, else a skip reason."""
    allowed = rs.gpus_allowed()
    not_allowed = [g for g in gpus if g not in allowed]
    if not_allowed:
        return f"GPUs {not_allowed} not allowed by ai-resources (allowed {allowed})"
    busy = foreign_procs(gpus)
    if busy:
        return f"foreign compute processes on GPUs {gpus}: {busy[0]}"
    return None


def wait_vram_drop(gpus, baseline, timeout=120):
    """Poll nvidia-smi until each GPU is back within 256 MiB of its pre-run baseline."""
    t_end = time.monotonic() + timeout
    while True:
        try:
            cur = rs.smi_query("index,memory.used")
            now = {g: rs.num(cur[g][0]) or 0.0 for g in gpus if g in cur}
        except RuntimeError:
            return None
        if all(now.get(g, 0) <= baseline.get(g, 0) + 256 for g in gpus) or time.monotonic() > t_end:
            return now
        time.sleep(2)


def classify_failure(text):
    low = text.lower()
    if any(p in low for p in rs.OOM_PATTERNS):
        return "oom"
    if any(p in low for p in UNSUPPORTED_PATTERNS):
        return "unsupported"
    return "crash"


def tail(path, n=12):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


# ----------------------------------------------------------------- server lifecycle

def wait_ready(proc, ready_url, timeout_s):
    """'ready' | 'exited' | 'timeout'."""
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
        if proc.poll() is not None:
            return "exited"
        try:
            with urllib.request.urlopen(ready_url, timeout=3) as resp:
                if resp.status == 200:
                    return "ready"
        except OSError:
            pass
        time.sleep(2)
    return "timeout"


BENCH_SLICE = "ai-bench.slice"  # child of ai.slice; its memory limit covers every engine and JIT build together
BENCH_MEM = ("MemoryMax=20G", "MemorySwapMax=2G")


def limit_memory(prefix):
    """Put engines in BENCH_SLICE with a hard RAM limit. Raises when the limit is not in force."""
    if not prefix.startswith("ai-run "):
        raise RuntimeError(f"expected an ai-run prefix, got {prefix!r}")
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", BENCH_SLICE, *BENCH_MEM], check=True)
    got = subprocess.run(["systemctl", "--user", "show", BENCH_SLICE, "-p", "MemoryMax", "--value"],
                         capture_output=True, text=True, check=True).stdout.strip()
    if got != str(20 * 1024**3):
        raise RuntimeError(f"{BENCH_SLICE} MemoryMax is {got!r}, not 20G")
    return prefix.replace("ai-run ", f"systemd-run --user --scope --quiet --collect --slice={BENCH_SLICE} -- ", 1)


def slice_oom_kills():
    """Kernel OOM kills inside BENCH_SLICE so far."""
    for p in Path("/sys/fs/cgroup").glob(f"user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/ai.slice/{BENCH_SLICE}/memory.events"):
        for line in p.read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    return 0


ACTIVE = set()  # running server processes, killed if the sweep itself is terminated


def kill_active():
    for proc in list(ACTIVE):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def on_sigterm(signum, frame):
    print(f"[sweep] signal {signum}: stopping engines", file=sys.stderr, flush=True)
    kill_active()
    os._exit(128 + signum)


def host_memory_low():
    """True when RAM and swap are both nearly used up, before earlyoom acts (6% RAM and 15% swap)."""
    m = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0])
    return m["MemAvailable"] < 2_500_000 and m["SwapFree"] < 0.5 * max(1, m["SwapTotal"])


def memory_guard(proc, stop, hit):
    """Kill the engine when the host runs out of memory, so the desktop and other jobs survive."""
    while not stop.wait(1.0):
        if host_memory_low():
            hit.set()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return


def wait_port_free(port, timeout_s=90):
    """Wait until PORT can be bound without SO_REUSEADDR: ik_llama refuses a port still in TIME_WAIT."""
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return True
            except OSError:
                pass
        time.sleep(2)
    return False


def served_model(base, wanted):
    """WANTED when the server lists it (or lists nothing), else the first model id it reports."""
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as resp:
            ids = [m.get("id") for m in json.loads(resp.read()).get("data") or [] if m.get("id")]
    except (OSError, ValueError, AttributeError):
        return wanted
    return wanted if not ids or wanted in ids else ids[0]


def kill_group(proc, grace=30):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    # Reap stragglers in the group (the launch shell may have exited before its children).
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def parse_bench_output(parser, out):
    rows = []
    if parser == "jsonl":
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "test" in obj:
                    rows.append(obj)
    return rows


# ----------------------------------------------------------------- one cell

def run_cell(cell, args, stamp, ctx):
    """Run one job end to end. ctx: id, gpus, cuda_visible, port, config (set by the lane scheduler).
    Returns a list of output rows, or None when skipped for GPU reasons."""
    t0 = time.monotonic()
    deadline = t0 + args.cell_cap_s
    gpus = ctx["gpus"]
    job_id = ctx["id"]
    log_path = Path(args.log_dir) / f"{job_id}.log"

    def sub(text):
        return str(text).replace("{port}", str(ctx["port"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w")

    def log(msg):
        line = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(f"[sweep] {job_id}: {msg}", file=sys.stderr, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if not args.no_gpu_probe:
        reason = check_gpus(gpus)
        if reason:
            log(f"skipped: {reason}")
            logf.close()
            return None

    prefix = ai_prefix()
    if not args.no_gpu_probe:
        prefix = limit_memory(prefix)
    kills0 = slice_oom_kills()
    log(f"prefix='{prefix}' cuda_visible={ctx['cuda_visible']} config={ctx['config']} port={ctx['port']}")
    env = os.environ.copy()
    if GCC14.is_dir():  # JIT host compiler for vLLM/SGLang/flashinfer: nvcc 13.2 rejects the system GCC 16
        env.update(PATH=f"{GCC14}{os.pathsep}{env.get('PATH', '')}", CC=f"{GCC14}/gcc", CXX=f"{GCC14}/g++",
                   CUDAHOSTCXX=f"{GCC14}/g++", NVCC_APPEND_FLAGS=f"-allow-unsupported-compiler -ccbin {GCC14}/g++")
    env.setdefault("MAX_JOBS", "2")  # flashinfer JIT: an nvcc job can need 4 GB+ RAM; the default is one per core
    env.update({str(k): str(v) for k, v in (cell.get("env") or {}).items()})
    env["CUDA_VISIBLE_DEVICES"] = str(ctx["cuda_visible"])
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    baseline, sampler, cond_sampler, pre = {}, None, None, {}
    if not args.no_gpu_probe:
        baseline = {g: rs.num(v[0]) or 0.0 for g, v in rs.smi_query("index,memory.used").items()}
        sampler = rs.Sampler(gpus)
        cond_sampler = rs.ConditionSampler(gpus)
        pre = rs.smi_conditions(gpus)
        sampler.start()
        cond_sampler.start()

    status, rc, results, proc = "crash", None, [], None
    guard_stop, guard_hit = threading.Event(), threading.Event()
    stderr_text = ""
    try:
        if cell.get("bench_cmd"):
            cmd = f"{prefix} {sub(cell['bench_cmd'])}"
            log(f"bench_cmd: {cmd}")
            try:
                r = subprocess.run(["bash", "-c", cmd], env=env, cwd=str(REPO), capture_output=True,
                                   text=True, timeout=max(1, deadline - time.monotonic()))
                rc, out, stderr_text = r.returncode, r.stdout, r.stderr
                logf.write(f"--- stdout ---\n{out}\n--- stderr ---\n{stderr_text}\n")
                parsed = parse_bench_output(cell["parser"], out)
                if rc == 0 and parsed:
                    status = "ok"
                    results = [{"test": p["test"], "depth": p.get("depth"), "tps": p.get("tps"),
                                "ttft_ms": p.get("ttft_ms"), "prompt_tokens": p.get("prompt_tokens"),
                                "tokens_estimated": p.get("tokens_estimated", False)} for p in parsed]
                else:
                    status = classify_failure(stderr_text + out)
            except subprocess.TimeoutExpired:
                status = "timeout"
        else:
            cmd = f"{prefix} {sub(cell['launch'])}".strip()
            log(f"launch: {cmd}")
            if cell["engine"].startswith(("ik_llama", "Ollama")) and not wait_port_free(ctx["port"]):
                log(f"port {ctx['port']} still busy after 90 s")
            proc = subprocess.Popen(["bash", "-c", cmd], env=env, cwd=str(REPO), stdout=logf,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            ACTIVE.add(proc)
            threading.Thread(target=memory_guard, args=(proc, guard_stop, guard_hit), daemon=True).start()
            startup = min(cell["startup_timeout_s"], max(1, deadline - time.monotonic()))
            state = wait_ready(proc, sub(cell["ready_url"]), startup)
            log(f"ready state: {state}")
            if state == "timeout":
                status = "load_timeout"
            elif state == "exited":
                status = classify_failure(tail(log_path, 200))
            else:
                base = client.base_from_url(sub(cell["ready_url"]))
                try:
                    results = client.bench_cell(
                        base, served_model(base, cell["api_model_name"]),
                        prefix_cache_on=cell["prefix_cache"] == "on",
                        ignore_eos=bool(cell["ignore_eos"]), reps=args.reps,
                        depths=tuple(cell["depths"]),
                        deadline=deadline, run_id=job_id, log=log, workload=cell["workload"])
                    status = "ok"
                except client.BenchTimeout:
                    status = "timeout"
                except client.ServerError as e:
                    log(f"server error: {e}")
                    status = classify_failure(e.body + str(e))
                except OSError as e:
                    log(f"connection error: {e}")
                    status = classify_failure(tail(log_path, 200)) if proc.poll() is not None else "crash"
            rc = proc.poll()
    finally:
        mon = sampler.finish() if sampler else {}
        cond_run, cond_err = cond_sampler.finish() if cond_sampler else ({}, None)
        guard_stop.set()
        if proc is not None:
            kill_group(proc)
            ACTIVE.discard(proc)
            rc = proc.returncode
            if guard_hit.is_set():
                status, results = "host_oom", []
                log("host memory guard: engine killed, RAM and swap nearly full")
            log(f"server group stopped rc={rc}")
        vram_after = wait_vram_drop(gpus, baseline) if baseline else None

    if status == "ok" and any(r["test"].startswith("tg") and not r.get("tps") for r in results):
        status, results = "no_output", []  # the server answered but generated nothing: its timings mean nothing
        log("a decode test returned no tokens: results dropped")
    if rc is None and status == "ok":
        rc = 0
    if status != "ok" and slice_oom_kills() > kills0:
        status = "host_oom"
        log(f"host RAM limit hit: {BENCH_MEM[0]} on {BENCH_SLICE}")
    peak = {str(g): round(max(0.0, mon["peak_mem_mb"][str(g)] - baseline.get(g, 0.0)), 1)
            for g in gpus if mon and str(g) in mon.get("peak_mem_mb", {})} if mon else {}
    post = rs.smi_conditions(gpus) if baseline else {}
    conditions = rs.build_conditions(gpus, pre, post, cond_run, cond_err, rs.cpu_governor(), rs.loadavg_1m())
    common = {
        "date": stamp, "cell": job_id, "engine": cell["engine"],
        "engine_version": cell["engine_version"], "model_label": cell["model_label"],
        "format": cell["format"], "config": ctx["config"], "cuda_visible": str(ctx["cuda_visible"]),
        "devices": gpus, "api_model_name": cell["api_model_name"], "prefix_cache": cell["prefix_cache"],
        "ignore_eos": bool(cell["ignore_eos"]), "workload": cell["workload"], "drafting": cell["drafting"],
        "status": status, "return_code": rc,
        "wall_s": round(time.monotonic() - t0, 1), "peak_vram_mib": peak,
        "vram_after_stop_mib": vram_after, "avg_power_w": mon.get("avg_power_w"),
        "pcie_link": mon.get("pcie_link"), "conditions": conditions, "driver": rs.DRIVER,
        "sampler_error": mon.get("sampler_error"), "log": str(log_path), "notes": cell.get("notes", ""),
        "stderr_tail": "\n".join(stderr_text.strip().splitlines()[-8:]) if stderr_text else None,
        **({"powermode": None, "ai_resources_mode": None} if args.no_gpu_probe else rs.mode_info()),
    }
    log(f"status={status} tests={len(results)} wall_s={common['wall_s']}")
    logf.close()
    if status != "ok" or not results:
        return [{**common, "test": None, "depth": None, "tps": None, "ttft_ms": None,
                 "tokens_estimated": None, "reps": None}]
    rows = []
    for r in results:
        rows.append({**common, **{k: r.get(k) for k in ("test", "depth", "tps", "ttft_ms",
                                                         "prompt_tokens", "tokens_estimated", "reps", "gen_tokens")}})
    return rows


# ----------------------------------------------------------------- lanes and plan

def make_jobs(cell, lanes):
    """Jobs for one cell. gpu None = any free lane; exclusive jobs use the whole machine."""
    cid = cell["id"]
    if cell["exclusive"]:
        return [{"cell": cell, "id": cid, "gpu": None, "exclusive": True}]
    if cell["gpus"] == "any":
        if cell["both_cards"]:
            return [{"cell": cell, "id": f"{cid}-gpu{g}", "gpu": g, "exclusive": False} for g in lanes]
        return [{"cell": cell, "id": cid, "gpu": None, "exclusive": False}]
    return [{"cell": cell, "id": cid, "gpu": int(cell["gpus"]), "exclusive": False}]


def plan(cells, only, done_ids, lanes):
    """List of (job, action, reason) in file order."""
    out = []
    for c in cells:
        if only and not re.search(only, c["id"]):
            continue
        if not c["enabled"]:
            out.append(({"cell": c, "id": c["id"], "gpu": None, "exclusive": c["exclusive"]}, "skip", "disabled"))
            continue
        for job in make_jobs(c, lanes):
            if job["id"] in done_ids:
                out.append((job, "skip", "already done (resume)"))
            elif job["gpu"] is not None and job["gpu"] not in lanes:
                out.append((job, "skip", f"GPU {job['gpu']} not in lanes {lanes}"))
            else:
                out.append((job, "run", ""))
    return out


def lane_label(job, lanes, port_base):
    if job["exclusive"]:
        return f"exclusive port={port_base}"
    if job["gpu"] is None:
        return f"lane=any({'|'.join(f'gpu{g}' for g in lanes)}) port={port_base}+lane"
    return f"lane=gpu{job['gpu']} port={port_base + job['gpu']}"


def print_plan(entries, prefix_text, lanes, port_base):
    print(f"[plan] prefix='{prefix_text}' lanes={['gpu%d' % g for g in lanes]} jobs={len(entries)}")
    for job, action, reason in entries:
        c = job["cell"]
        suffix = f" ({reason})" if reason else ""
        print(f"[plan] {action:4s} {job['id']:<34} {c['engine']} {c['engine_version']} "
              f"{c['model_label']} {c['format']} {c['config']} cuda={c['cuda_visible']} "
              f"{lane_label(job, lanes, port_base)}{suffix}")


class Timeline:
    """Wall-clock spans of jobs, used to tag rows whose run overlapped another job."""

    def __init__(self):
        self.lock = threading.Lock()
        self.spans = {}

    def start(self, job_id):
        with self.lock:
            self.spans[job_id] = [time.time(), None]

    def discard(self, job_id):
        with self.lock:
            self.spans.pop(job_id, None)

    def finish(self, job_id):
        """Close the span. Returns (t_start, t_end, sorted ids of jobs that overlapped it)."""
        with self.lock:
            t0 = self.spans[job_id][0]
            t1 = self.spans[job_id][1] = time.time()
            over = [k for k, (a, b) in self.spans.items()
                    if k != job_id and a < t1 and (b is None or b > t0)]
            return t0, t1, sorted(over)


def write_rows(out_path, rows, out_lock):
    text = "".join(json.dumps(row) + "\n" for row in rows)
    with out_lock:
        with out_path.open("a") as f:
            f.write(text)


def run_job(job, lane, args, stamp, out_path, timeline, out_lock):
    """Run one job (lane = GPU index, or None when exclusive) and append its rows."""
    cell = job["cell"]
    if job["exclusive"]:
        ctx = {"id": cell["id"], "gpus": gpu_list(cell), "cuda_visible": str(cell["cuda_visible"]),
               "port": args.port_base, "config": cell["config"]}
    else:
        ctx = {"id": job["id"], "gpus": [lane], "cuda_visible": str(lane),
               "port": args.port_base + lane, "config": f"gpu{lane}"}
    jid = ctx["id"]
    timeline.start(jid)
    try:
        rows = run_cell(cell, args, stamp, ctx)
    except BaseException:
        timeline.discard(jid)
        raise
    if rows is None:
        timeline.discard(jid)
        return
    t0, t1, others = timeline.finish(jid)
    for row in rows:
        row.update({"lane": lane, "port": ctx["port"], "t_start": round(t0, 3),
                    "t_end": round(t1, 3), "concurrent": bool(others)})
        if others:
            row["concurrent_with"] = others
    write_rows(out_path, rows, out_lock)
    print(f"[sweep] wrote {len(rows)} row(s) for {jid}", file=sys.stderr)


def run_plan(entries, lanes, args, stamp, out_path):
    """Phase 1: non-exclusive jobs, one queue pulled by whichever lane is free.
    Phase 2: exclusive jobs, run alone once both lanes are idle."""
    t_start = time.monotonic()
    timeline, out_lock = Timeline(), threading.Lock()

    def guarded(job, lane):
        if args.max_hours is not None and time.monotonic() - t_start > args.max_hours * 3600:
            print(f"[sweep] --max-hours reached; not starting {job['id']}", file=sys.stderr)
            return
        run_job(job, lane, args, stamp, out_path, timeline, out_lock)

    lane_jobs, excl_jobs = [], []
    for job, action, reason in entries:
        if action != "run":
            print(f"[sweep] {job['id']}: {reason}", file=sys.stderr)
        elif job["exclusive"]:
            excl_jobs.append(job)
        else:
            lane_jobs.append(job)

    queue, qlock, errors = list(lane_jobs), threading.Lock(), []

    def take(lane):
        with qlock:
            for i, job in enumerate(queue):
                if job["gpu"] in (None, lane):
                    return queue.pop(i)
        return None

    def lane_worker(lane):
        try:
            while True:
                job = take(lane)
                if job is None:
                    return
                guarded(job, lane)
        except BaseException as e:  # re-raised in the main thread after the join
            errors.append(e)

    threads = [threading.Thread(target=lane_worker, args=(g,), name=f"lane-gpu{g}") for g in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for job in excl_jobs:
        guarded(job, None)


# ----------------------------------------------------------------- main

def main(argv=None):
    signal.signal(signal.SIGTERM, on_sigterm)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", default=str(DEFAULT_CELLS))
    ap.add_argument("--only", default=None, help="regex on cell id")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="do not start a new cell after this many hours")
    ap.add_argument("--done-file", default=None, help="write the exit code here when finished")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    ap.add_argument("--cell-cap-s", type=float, default=CELL_CAP_S)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port-base", type=int, default=DEFAULT_PORT_BASE,
                    help="lane on GPU N serves on port-base+N; exclusive cells use port-base")
    ap.add_argument("--no-gpu-probe", action="store_true", help="test-only: skip GPU checks")
    args = ap.parse_args(argv)

    rc = 0
    try:
        cells = load_cells(args.cells)
        out_path = Path(args.out)
        done_ids = read_done_ids(out_path)
        lanes = lanes_for(args.no_gpu_probe)
        entries = plan(cells, args.only, done_ids, lanes)
        if args.dry_run:
            print_plan(entries, ai_prefix(), lanes, args.port_base)
            return 0
        stamp = datetime.datetime.now().isoformat(timespec="seconds")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rs.DRIVER = rs.driver_version() if not args.no_gpu_probe else None
        run_plan(entries, lanes, args, stamp, out_path)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        print(e, file=sys.stderr)
    except Exception as e:  # keep the done-file honest on unexpected errors
        rc = 1
        print(f"[sweep] error: {e!r}", file=sys.stderr)
    finally:
        if args.done_file:
            Path(args.done_file).parent.mkdir(parents=True, exist_ok=True)
            Path(args.done_file).write_text(f"{rc}\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
