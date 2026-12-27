#!/usr/bin/env python3
"""Why Basalt 0.7.0+ reads short prompts slower than 0.6.0 (Qwen3.8-27B split over two cards, 2026-12-16).

Times the first token for several prompt lengths on both versions, with the conversation checkpoints on (default) and
off (--prompt-cache 0). If the checkpoint placement is the cause, turning it off removes the gap.
Usage: basalt_prompt_delay.py MODEL.basalt OUT.jsonl
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import client

E = Path("/mnt/ai_models/airig-engines")
URL = "http://127.0.0.1:8177/v1/"
LENGTHS = (128, 512, 1500, 3000, 6000, 14000)
REPS = 7


def ask(prompt):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0, "ignore_eos": True}
    req = urllib.request.Request(URL + "chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return (time.perf_counter() - t) * 1000, r["usage"]["prompt_tokens"]


def main(model, out):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1"}
    for version, cache in (("0.6.0", None), ("0.7.0", None), ("0.6.0", "0"), ("0.7.0", "0"), ("0.6.0", None), ("0.7.0", None)):
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--slice=ai-bench.slice", "nice", "-n", "19",
               str(E / f"basalt-versions/{version}/basalt-v{version}-linux-x64/bin/basalt"), "serve", model,
               "--python", str(E / "basalt-0.8.0/venv/bin/python"), "--max-context", "17408", "--gpu", "0,1", "--gpu-mode", "split",
               "--alias", "m", "--spec", "0", "--host", "127.0.0.1", "--port", "8177"]
        cmd += ["--prompt-cache", cache] if cache else []
        with open(E / "logs/sweep/prompt-delay.log", "w") as log:
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(URL + "models", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            ask("warm up")
            for length in LENGTHS:
                ms = []
                for i in range(REPS + 1):   # the first one warms this length up
                    t, n = ask(client.make_prose_prompt(length, f"{time.time_ns()}", 1))
                    ms.append(t)
                row = {"version": version, "prompt_cache": cache or "default", "prompt_tokens": n,
                       "ms_median": round(statistics.median(ms[1:]), 1), "ms": [round(x, 1) for x in ms[1:]]}
                print(version, row["prompt_cache"], n, row["ms_median"], flush=True)
                with open(out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
        finally:
            os.killpg(p.pid, 15)
            p.wait(60)
            time.sleep(4)


# ---- mode `fold`: the local build with the prompt tail folded into the first decode window (BASALT_FOLD_TAIL) ----
# Usage: basalt_prompt_delay.py MODEL.basalt OUT.jsonl fold
# Per drafting setting (--spec 0, default drafting) the same binary runs with BASALT_FOLD_TAIL 0, 1, 0, 1 (a server
# each): TTFT per length (as `main`), greedy 256-token replies for 5 prompts, and a second turn after a ~6000-token
# first turn (cached tokens from the done line's pp=N/Mc, streamed time to the first token).
FOLD_BIN = E / "basalt-9b/src/bin/basalt"
FOLD_PY = E / "basalt-0.8.0/venv/bin/python"
FOLD_LOG = E / "logs/sweep/prompt-fold.log"
FOLD_RUNS = (0, 1, 0, 1)   # BASALT_FOLD_TAIL per server, in order
FOLD_SPECS = ("0", "default")   # --spec 0, or the default drafting
GREEDY_PROMPTS = 5
GREEDY_TOKENS = 256
LONG_TURN_TOKENS = 6000


def chat(messages, max_tokens, stream=False, timeout=900):
    """One chat completion. stream: (ms to the first chunk, the text); else the reply's content."""
    body = {"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if stream:
        body["stream"] = True
    req = urllib.request.Request(URL + "chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    resp = urllib.request.urlopen(req, timeout=timeout)
    if not stream:
        r = json.load(resp)
        return r["choices"][0]["message"].get("content") or ""
    first, parts = None, []
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                ev = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ch.get("text")
                if piece:
                    if first is None:
                        first = (time.perf_counter() - t) * 1000
                    parts.append(piece)
    return first, "".join(parts)  # the reasoning, when the model streams it, counts as text


def log_size():
    return FOLD_LOG.stat().st_size if FOLD_LOG.exists() else 0


def done_pp(offset):
    """The last done line's (prompt tokens, cached tokens) in the server log after `offset`."""
    with open(FOLD_LOG, "rb") as fh:
        fh.seek(offset)
        lines = fh.read().decode("utf-8", "replace").splitlines()
    hits = [m for m in (re.search(r"pp=(\d+)/(\d+)c", ln) for ln in lines) if m]
    return (int(hits[-1].group(1)), int(hits[-1].group(2))) if hits else (None, None)


def start_fold_server(model, spec, fold):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1", "BASALT_FOLD_TAIL": str(fold)}
    cmd = [str(FOLD_BIN), "serve", model, "--python", str(FOLD_PY), "--max-context", "17408", "--gpu", "0,1",
           "--gpu-mode", "split", "--alias", "m", "--host", "127.0.0.1", "--port", "8177"]
    if spec == "0":
        cmd += ["--spec", "0"]   # the default drafting: no --spec flag
    FOLD_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(FOLD_LOG, "a") as log:
        log.write(f"=== fold run spec={spec} BASALT_FOLD_TAIL={fold}\n")
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
    for _ in range(900):
        try:
            urllib.request.urlopen(URL + "models", timeout=2)
            return p
        except OSError:
            if p.poll() is not None:
                break
            time.sleep(1)
    stop_server(p)
    raise RuntimeError(f"server did not start (spec={spec} fold={fold}); see {FOLD_LOG}")


def stop_server(p):
    try:
        os.killpg(p.pid, 15)
        p.wait(60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    time.sleep(4)


def fold_run(model, out, spec, fold, run_no):
    """One server (spec, fold): rows for the TTFT lengths, the greedy replies, and the second turn."""
    rows = []
    def emit(row):
        row = {"mode": "fold", "spec": spec, "fold_tail": fold, "run": run_no, **row}
        rows.append(row)
        print(json.dumps(row)[:300], flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    p = start_fold_server(model, spec, fold)
    try:
        ask("warm up")
        for length in LENGTHS:
            ms = []
            for i in range(REPS + 1):   # the first one warms this length up
                t, n = ask(client.make_prose_prompt(length, f"{time.time_ns()}", 1))
                ms.append(t)
            emit({"kind": "ttft", "target_tokens": length, "prompt_tokens": n, "ms_median": round(statistics.median(ms[1:]), 1),
                  "ms": [round(x, 1) for x in ms[1:]]})
        for i in range(GREEDY_PROMPTS):
            text = chat([{"role": "user", "content": client.make_prose_prompt(300, f"fold-greedy-{i}", i)}], GREEDY_TOKENS)
            emit({"kind": "greedy", "prompt": i, "text": text})
        long = client.make_prose_prompt(LONG_TURN_TOKENS, f"fold-turn-{time.time_ns()}", 0)
        a1 = chat([{"role": "user", "content": long}], 48)
        msgs = [{"role": "user", "content": long}, {"role": "assistant", "content": a1},
                {"role": "user", "content": "In one word, what is the passage about?"}]
        off = log_size()
        ttft, reply = chat(msgs, 16, stream=True)
        time.sleep(3)   # the done line follows the reply
        prompt_total, cached = done_pp(off)
        emit({"kind": "second_turn", "ttft_ms": round(ttft, 1), "prompt_tokens": prompt_total, "cached_tokens": cached,
              "reply": reply})
    finally:
        stop_server(p)
    return rows


def fold_main(model, out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: move it away first")   # a rerun appends otherwise
    for spec in FOLD_SPECS:
        for run_no, fold in enumerate(FOLD_RUNS):
            fold_run(model, out, spec, fold, run_no)
    rows = [json.loads(ln) for ln in open(out)]
    for spec in FOLD_SPECS:
        for i in range(GREEDY_PROMPTS):
            per = {run: [r for r in rows if r["spec"] == spec and r["kind"] == "greedy" and r["run"] == run][i]["text"]
                   for run in range(len(FOLD_RUNS))}
            cmp = {}
            for a, b, name in ((0, 1, "fold0_vs_fold1"), (0, 2, "fold0_vs_fold0_repeat"), (1, 3, "fold1_vs_fold1_repeat")):
                ta, tb = per[a], per[b]
                k = next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
                if k is None and len(ta) != len(tb):
                    k = min(len(ta), len(tb))
                cmp[name] = {"identical": k is None, "first_diff_char": k}
            row = {"mode": "fold", "spec": spec, "kind": "greedy_compare", "prompt": i, "compare": cmp,
                   "head150_fold0": per[0][:150], "head150_fold1": per[1][:150]}
            print(json.dumps(row, ensure_ascii=False)[:600], flush=True)
            with open(out, "a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3] == "fold":
        fold_main(sys.argv[1], sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2])
