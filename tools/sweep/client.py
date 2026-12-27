#!/usr/bin/env python3
"""One shared OpenAI-API streaming client for the engine sweep (stdlib only).

Every engine is measured through /v1/chat/completions with stream=true, temperature 0:
  prefill  pp512  = prompt_tokens / TTFT for a ~512-token prompt (max_tokens=1)
  decode   tg128  = (generated_tokens - 1) / (time of last token - time of first token)
                    at depth 0, 4096 and 16384 (prompt of that size, 128 generated tokens)
Each test runs 1 warmup + N reps; the reported value is the median of the reps.

Prefix caching: when the engine's cache is ON (cell prefix_cache: on, the default), every
request gets a unique nonce at the start of the prompt so no rep can hit the cache.
When the cell says prefix_cache: off (the launch command disabled it), prompts are identical
across reps, which is what we want.

Token counts come from the server's usage.prompt_tokens / completion_tokens. If usage is missing,
the tokenize endpoint is tried; otherwise the count is estimated and flagged tokens_estimated.
"""
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

FILLER = "The quick brown fox jumps over the lazy dog while the engine keeps measuring. "
TOKENS_PER_WORD = 1.3  # sizing estimate only; reported counts come from the server
PREFILL_TOKENS = 512
DEPTHS = (0, 4096, 16384)
GEN_TOKENS = 128
PROSE_GEN_TOKENS = 256
PROSE_FILE = Path(__file__).with_name("text") / "time-machine.txt"  # H. G. Wells, 1895, public domain
PROSE_TASKS = (  # one per rep (rep 0 is the warmup): drafting speed depends on the text, so average over several
    "Explain how a refrigerator keeps food cold.",
    "Write a short story about a lighthouse keeper who finds a locked box on the beach.",
    "Write a Python function that parses a CSV file of orders and returns the total per customer, then explain it.",
    "Compare living in a big city with living in a small village. Give arguments for both sides.",
    "Explain why the sky is blue and why sunsets are red, for a curious teenager.",
    "Plan a three-day trip to Rome for two people who love food and history.",
)
PROSE_QUESTION = "\n\nRead the passage above. Describe in your own words what happens in it, and what the narrator seems to feel."


class BenchTimeout(Exception):
    """The per-cell wall-clock cap was reached mid-bench."""


class ServerError(Exception):
    """HTTP error from the server; body is kept so the caller can classify it."""

    def __init__(self, code, body):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code = code
        self.body = body


def base_from_url(url):
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}"


def make_prompt(target_tokens, nonce):
    """Fixed filler text sized to roughly target_tokens, prefixed with a nonce."""
    words = FILLER.split()
    n = max(1, int(target_tokens / TOKENS_PER_WORD))
    body = " ".join((words * (n // len(words) + 1))[:n])
    return f"[{nonce}] {body}"


def make_prose_prompt(target_tokens, nonce, i):
    """Real text: a question alone (target 0), or a passage of about target_tokens, different for each rep, and a question."""
    if not target_tokens:
        return f"[{nonce}] {PROSE_TASKS[i % len(PROSE_TASKS)]}"
    words = PROSE_FILE.read_text().split(" ")
    n = int(target_tokens / TOKENS_PER_WORD)
    start = (i * 2500) % max(1, len(words) - n)
    return f"[{nonce}] " + " ".join(words[start:start + n]) + PROSE_QUESTION


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() > deadline:
        raise BenchTimeout()


def stream_chat(base, model, prompt, max_tokens, ignore_eos, deadline=None, timeout=600):
    """POST a streaming chat completion; return timing of each content chunk plus usage."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,  # honoured by vLLM/SGLang-style servers, ignored elsewhere
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    _check_deadline(deadline)
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    times, usage = [], None
    t0 = time.monotonic()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise ServerError(e.code, e.read().decode("utf-8", "replace")) from None
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                         or ch.get("text"))
                if piece:
                    times.append(time.monotonic())
            _check_deadline(deadline)
    return {"t0": t0, "times": times, "t_end": time.monotonic(), "usage": usage}


def resolve_prompt_tokens(base, model, prompt, usage):
    """(count, estimated?) from usage, else the tokenize endpoint, else a word estimate."""
    if usage and usage.get("prompt_tokens") is not None:
        return int(usage["prompt_tokens"]), False
    body = json.dumps({"model": model, "prompt": prompt, "content": prompt}).encode()
    for path in ("/tokenize", "/v1/tokenize"):
        try:
            req = urllib.request.Request(base + path, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                obj = json.loads(resp.read().decode("utf-8", "replace"))
            if isinstance(obj.get("tokens"), list):
                return len(obj["tokens"]), False
            if isinstance(obj.get("count"), int):
                return obj["count"], False
        except (urllib.error.URLError, ValueError, OSError):
            continue
    return int(len(prompt.split()) * TOKENS_PER_WORD), True


def measure_prefill(base, model, nonce, ignore_eos, deadline, prompt=None):
    prompt = prompt or make_prompt(PREFILL_TOKENS, nonce)
    r = stream_chat(base, model, prompt, 1, ignore_eos, deadline)
    ttft = (r["times"][0] if r["times"] else r["t_end"]) - r["t0"]
    n, est = resolve_prompt_tokens(base, model, prompt, r["usage"])
    tps = n / ttft if ttft > 0 else None
    return {"tps": tps, "ttft_ms": ttft * 1000.0, "prompt_tokens": n, "estimated": est}


def measure_decode(base, model, nonce, depth, ignore_eos, deadline, prompt=None, gen_tokens=GEN_TOKENS):
    prompt = prompt or (make_prompt(depth, nonce) if depth else f"[{nonce}] Write a short story.")
    r = stream_chat(base, model, prompt, gen_tokens, ignore_eos, deadline)
    times = r["times"]
    usage = r["usage"] or {}
    n_gen = int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else len(times)
    ttft = (times[0] if times else r["t_end"]) - r["t0"]
    tps = (n_gen - 1) / (times[-1] - times[0]) if len(times) >= 2 and times[-1] > times[0] else None
    n_prompt, est = resolve_prompt_tokens(base, model, prompt, usage or None)
    return {"tps": tps, "ttft_ms": ttft * 1000.0, "prompt_tokens": n_prompt,
            "gen_tokens": n_gen, "estimated": est}


def _median_row(test, depth, samples):
    """Median over reps; samples are dicts from measure_*; warmup already dropped."""
    tps_vals = [s["tps"] for s in samples if s["tps"] is not None]
    out = {
        "test": test, "depth": depth,
        "tps": round(statistics.median(tps_vals), 3) if tps_vals else None,
        "ttft_ms": round(statistics.median(s["ttft_ms"] for s in samples), 2),
        "prompt_tokens": samples[-1]["prompt_tokens"],
        "tokens_estimated": any(s["estimated"] for s in samples),
        "reps": [round(v, 3) if v is not None else None for v in (s["tps"] for s in samples)],
    }
    if "gen_tokens" in samples[-1]:
        out["gen_tokens"] = samples[-1]["gen_tokens"]
    return out


def bench_cell(base, model, prefix_cache_on=True, ignore_eos=True, depths=DEPTHS, reps=3,
               deadline=None, run_id="run", log=None, workload="filler"):
    """Run every test: 1 warmup + reps measured, median reported. Returns a list of result dicts.
    workload: filler (one repeated sentence) or prose (real text and varied tasks; needed for drafting engines)."""
    prose = workload == "prose"
    gen = PROSE_GEN_TOKENS if prose else GEN_TOKENS
    def nonce_for(test, depth, i):
        # Cache on: unique per request. Cache off: stable, so identical prompts are fine.
        return f"{run_id}-{test}-{depth}-{i}-{time.time_ns()}" if prefix_cache_on else f"{run_id}-{test}-{depth}"

    results = []
    tests = [("pp512", 0, measure_prefill)]
    tests += [(f"tg{gen}", d, measure_decode) for d in depths]
    for test, depth, fn in tests:
        samples = []
        for i in range(reps + 1):  # i == 0 is the warmup and is discarded
            nonce = nonce_for(test, depth, i)
            if fn is measure_prefill:
                s = fn(base, model, nonce, ignore_eos, deadline,
                       make_prose_prompt(PREFILL_TOKENS, nonce, i) if prose else None)
            else:
                s = fn(base, model, nonce, depth, ignore_eos, deadline,
                       make_prose_prompt(depth, nonce, i) if prose else None, gen)
            if i:
                samples.append(s)
            if log:
                log(f"[bench] {test} depth={depth} rep={i} tps={s['tps']} ttft_ms={round(s['ttft_ms'], 1)}")
        results.append(_median_row(test, depth, samples))
    return results
