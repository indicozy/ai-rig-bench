"""LLM extraction of benchmark rows from GitHub issues (pilot).

One LLM call per issue (data/raw/issues/*.json, written by fetch_issues.py). The local llama-server
(Qwen3, port 8091, see extract_llm.py) returns a list of benchmark rows. Gates per row:

- evidence: the row's evidence string must appear verbatim (whitespace-normalised) in the text the
  LLM saw; every number in the row (tps_low, tps_high, context) must appear in that text.
- gpu: gpu_name must resolve through the catalog (resolve.match_catalog).
- model: the row must name a model.
Status per row: evidence_fail > unresolved_gpu > incomplete (missing required fields) > ok.
Required for ok: engine, model, gpu_name, gpu_count, metric, tps_low, concurrency. Quant, version and
mode may be missing. Gate rules 1-6 (speed unit, range, metric, concurrency, gpu_count, quant) are in
the functions above gate_row.

Output: data/parsed/issues-pilot.jsonl (one line per issue). Report: docs/model/issues-pilot-report.md.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
from collections import Counter
from pathlib import Path

from airig_model.extract_llm import MODEL_ID, call_llm
from airig_model.fetch_issues import SOURCES
from airig_model.gpu_match import CATALOG, Matcher, load_catalog
from airig_model.resolve import match_catalog

REPO = Path(__file__).resolve().parents[2]
RAW_ISSUES = REPO / "data" / "raw" / "issues"
OUT = REPO / "data" / "parsed" / "issues-pilot.jsonl"
REPORT = REPO / "docs" / "model" / "issues-pilot-report.md"

PROMPT_VERSION = "issues-v2"
GATE_VERSION = "gates-v3"  # v2 gates + thousands/.0 numbers, normalised evidence, context nulling, prefill labels, engine list
MAX_CHARS = 72000  # ~24k tokens at ~3 chars/token; prose is cut first, code fences are kept
# gpu_count and concurrency have their own rules (not the number-in-text gate): an unstated gpu_count is
# "incomplete", concurrency is checked against the words of the evidence.
NUMERIC = ("tps_low", "tps_high", "context_or_input_len")
REQUIRED = ("engine", "model", "gpu_name", "gpu_count", "metric", "tps_low", "concurrency")
OPTIONAL = ("engine_version", "quant_or_precision", "context_or_input_len", "mode")
STR_FIELDS = ("engine", "engine_version", "model", "quant_or_precision", "gpu_name", "evidence")
METRICS = ["decode", "prefill", "throughput"]
MODES = ["gpu_only", "partial_offload"]

_ROW_PROPS = {
    "engine": {"type": ["string", "null"]},
    "engine_version": {"type": ["string", "null"]},
    "model": {"type": ["string", "null"]},
    "quant_or_precision": {"type": ["string", "null"]},
    "gpu_name": {"type": ["string", "null"]},
    "gpu_count": {"type": ["integer", "null"]},
    "metric": {"type": ["string", "null"], "enum": METRICS + [None]},
    "tps_low": {"type": ["number", "null"]},
    "tps_high": {"type": ["number", "null"]},
    "range": {"type": "boolean"},
    "concurrency": {"type": ["integer", "null"]},
    "mode": {"type": ["string", "null"], "enum": MODES + [None]},
    "context_or_input_len": {"type": ["integer", "null"]},
    "evidence": {"type": ["string", "null"]},
}
SCHEMA = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _ROW_PROPS,
                "required": list(_ROW_PROPS),
            },
        },
    },
    "required": ["rows"],
}

SYSTEM = (
    "You extract benchmark results from a GitHub issue about a local LLM inference engine (Ollama, "
    "vLLM or ExLlamaV3). Reply only with JSON. Output one row per measured configuration that has a "
    "tokens-per-second number. engine: the engine name as written. engine_version: the version stated, "
    "else null. model: the model named (e.g. 'Qwen3-30B-A3B'), else null. quant_or_precision: the quant "
    "or precision stated (e.g. 'Q4_K_M', '4.0bpw', 'FP8'), else null. gpu_name: the GPU name exactly as "
    "written in the text, else null. gpu_count: number of those GPUs used, ONLY if the text states it "
    "(e.g. '2x', 'dual', 'two GPUs', '-ts 2'), else null, never a guess. metric: 'decode' for generated "
    "tokens per second (eval rate, decode t/s, output throughput for one stream), 'prefill' for prompt "
    "processing speed, 'throughput' for aggregate serving throughput. tps_low and tps_high: the number "
    "as written; for one value put it in both and set range false; for a range such as '200-300 tok/s' "
    "put 200 and 300 in ONE row with range true. concurrency: the number of concurrent streams or requests "
    "of that measurement, 1 for a single stream (from 'c=N', 'N streams', 'batch N', 'concurrency N'). "
    "mode: 'partial_offload' if some layers run on the CPU, 'gpu_only' if the whole model is on the GPU, "
    "else null. context_or_input_len: input or context length in tokens, else null. evidence: a SHORT "
    "VERBATIM quote copied from the text that contains the tps number and its unit. Never guess and never "
    "copy a number that is not in the text. Skip rows for a GPU or model that the text does not name, and "
    "skip rows of other machines mentioned in passing."
)


def trim(text: str, limit: int = MAX_CHARS) -> tuple[str, bool]:
    """Cut text to `limit` characters. Lines inside ``` fences are kept first; prose lines are kept in
    order until the budget is spent. Returns (text, was_trimmed)."""
    if len(text) <= limit:
        return text, False
    lines = text.split("\n")
    fenced, in_fence = [], False
    for ln in lines:
        if ln.lstrip().startswith("```"):
            in_fence = not in_fence
            fenced.append(True)
        else:
            fenced.append(in_fence)
    fence_len = sum(len(ln) + 1 for ln, f in zip(lines, fenced) if f)
    if fence_len >= limit:
        return text[:limit] + "\n[...trimmed]", True
    budget = limit - fence_len
    keep, cut = [], False
    for ln, f in zip(lines, fenced):
        if f:
            keep.append(ln)
            continue
        if not cut and len(ln) + 1 <= budget:
            keep.append(ln)
            budget -= len(ln) + 1
        else:
            cut = True
            keep.append(None)
    out, prev_cut = [], False
    for ln in keep:
        if ln is None:
            if not prev_cut:
                out.append("[...trimmed]")
            prev_cut = True
        else:
            out.append(ln)
            prev_cut = False
    return "\n".join(out), True


def issue_text(rec: dict) -> str:
    """Title, body and every comment, labelled, in the order GitHub returns them."""
    parts = [f"TITLE: {rec['title']}", f"BODY:\n{rec['body']}"]
    for i, c in enumerate(rec["comments"], 1):
        parts.append(f"COMMENT {i} by {c.get('user')}:\n{c['body']}")
    return "\n\n".join(parts)


def build_messages(text: str) -> list[dict]:
    user = (
        "/no_think\n"
        f"ISSUE TEXT:\n<<<\n{text}\n>>>\n\n"
        "Return the JSON object with the rows."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _num_forms(v) -> set[str]:
    if isinstance(v, float) and v.is_integer():
        return {str(int(v)), str(v)}
    return {str(v)}


def numbers_in_text(text: str) -> str:
    """Text with thousands separators removed (1,024 -> 1024) and trailing zero decimals dropped (77.0 -> 77).
    Applied to both sides of every number comparison, so "3,326" == "3326" and "77.0" == "77"."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"(?<=\d)\.0+(?!\d)", "", text)


DASHES = re.compile(r"[–—‐‑‒−]")


def norm_ev(text: str | None, unify_x: bool = True) -> str:
    """Normalised form used for the verbatim check: markdown stripped, dashes unified to '-',
    '×' unified to 'x' (unless unify_x is False, which keeps '×' for the ratio checks), whitespace collapsed.
    Applied to evidence and to the source alike."""
    t = (text or "").replace("**", "").replace("*", "").replace("`", "").replace("|", " ")
    t = DASHES.sub("-", t)
    if unify_x:
        t = t.replace("×", "x")
    return re.sub(r"\s+", " ", t).strip()


ENGINE_PATTERNS = [(re.compile(p, re.I), name) for p, name in [
    (r"ik[ _-]?llama(?:[ _-]?\.?cpp)?", "ik_llama.cpp"),  # before llama.cpp
    (r"llama[ _.-]?\.?cpp", "llama.cpp"),
    (r"\bollama\b", "ollama"),
    (r"\bvllm\b", "vllm"),
    (r"\bsglang\b", "sglang"),
    (r"exl(?:lama)?[ _-]?v?2(?![\d.])", "exllamav2"),
    (r"exl(?:lama)?[ _-]?v?3(?![\d.])", "exllamav3"),
    (r"tensor[ _-]?rt[ _-]?llm|\btrt[ _-]?llm\b", "tensorrt-llm"),
    (r"\bmlx\b", "mlx"),
    (r"lm[ _-]?studio", "lm-studio"),
    (r"kobold[ _.-]?cpp", "koboldcpp"),
]]
ENGINES = [name for _, name in ENGINE_PATTERNS] + ["other"]


def normalise_engine(raw: str | None) -> tuple[str | None, str | None]:
    """Map a free-text engine string onto the fixed ENGINES list. Whatever is left of the string
    (versions, backend names, unknown engines) goes to engine_note. Versions come from engine_version only."""
    if not raw or not raw.strip():
        return None, None
    for rx, name in ENGINE_PATTERNS:
        m = rx.search(raw)
        if m:
            rest = (raw[:m.start()] + " " + raw[m.end():]).strip(" ,;:-_/")
            return name, re.sub(r"\s+", " ", rest) or None
    return "other", raw.strip() or None


PROCESS_LABEL_RE = re.compile(r"\b(process|prompt|generate|decode|gen)\b", re.I)


def prefill_label_fails(metric: str | None, ev: str, values: list[float]) -> list[str]:
    """Rule 6: a speed number whose nearest preceding label is 'Process' or 'prompt' (e.g.
    'Process: 0 cached tokens and 1021 new tokens at 358.25 T/s') is prefill, never decode."""
    if metric != "decode":
        return []
    for v in values:
        for s, _ in _occurrences(v, ev):
            labels = list(PROCESS_LABEL_RE.finditer(ev[max(0, s - 60): s]))
            if labels and labels[-1].group(1).lower() in ("process", "prompt"):
                return ["metric_mismatch:prefill"]
    return []


WORD_NUM = "one|two|three|four|five|six|seven|eight|single|dual|double|triple|quad"
# Each pattern states a GPU count: "2 GPUs", "2x RTX 3090", "2x3090", "dual 3090", "x2", "-ts 2", "GPUs: 2".
GPU_COUNT_RES = [
    # Bounded separators: issue text is untrusted, and two unbounded [\s-]* runs backtrack quadratically.
    re.compile(rf"\b(?:\d+|{WORD_NUM})(?:[\s-]{{0,3}}[x×])?[\s-]{{0,3}}(?:nvidia\s{{1,3}})?(?:gpus?|cards?)\b", re.I),
    re.compile(r"\b\d+\s*[x×]\s*(?=\S*\d{3,4}\b|rtx|geforce|tesla|nvidia|radeon|instinct|a\d{2,4}\b|h\d{2,3}\b|mi\d{3}\b)", re.I),
    re.compile(r"(?:×|\bx)\s*\d\b", re.I),
    re.compile(r"\b(?:dual|double|triple|quad)\b", re.I),
    re.compile(r"(?:tensor[-_ ]parallel[-_ ]size|tensor[-_ ]parallel|--tp|-tp|-ts)\s*[=: ]?\s*\d", re.I),
    re.compile(r"\bgpus?\s*(?:count)?\s*[:=]\s*\d", re.I),
]
QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:IQ\d\w*|Q\d\w*|\d+(?:\.\d+)?bpw|fp8|bf16|fp16|w\d+a\d+|awq|gptq|mxfp4|nvfp4|"
    r"int4|int8)(?![A-Za-z0-9])",
    re.I,
)
SPEED_UNIT = re.compile(r"\b(?:tok(?:ens?)?\s*/\s*s(?:ec(?:ond)?s?)?|t/s|tps|tokens?\s+per\s+sec(?:ond)?s?)\b", re.I)
RATIO_AFTER = re.compile(r"\s*(?:%|/|×|x(?![A-Za-z]))")
RANGE_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:–|—|-|to)\s*(\d+(?:\.\d+)?)(?![\w]|\.\d)")
PREFILL_RE = re.compile(r"prefill|prompt|\bpp\d*\b", re.I)
DECODE_RE = re.compile(r"eval rate|\bdecode\b|\bgen(?:eration)?\b|\btg\d*\b", re.I)
CONC_NUM_RES = [re.compile(p, re.I) for p in (
    r"\bc\s*=\s*(\d+)",
    r"\b(\d+)\s+(?:concurrent\s+)?(?:streams?|parallel)\b",
    r"\b(?:concurrency|concurrent\s+requests?|batch(?:\s+size)?)\s*[=:]?\s*(\d+)",
)]
CONC_WORD_RE = re.compile(r"\b(?:aggregate|concurrency|concurrent)\b", re.I)
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")


def gpu_count_stated(text: str) -> bool:
    """Rule 5: the issue text states a GPU count somewhere."""
    return any(rx.search(text) for rx in GPU_COUNT_RES)


def quant_known(quant: str) -> bool:
    """Rule 6: the quant string contains a known quant or precision pattern."""
    return bool(QUANT_RE.search(quant))


def table_header(raw_text: str, evidence: str) -> str | None:
    """The header line of the markdown table that holds the evidence line, if the evidence sits in a table."""
    key = norm_ev(evidence)[:60]
    if not key:
        return None
    lines = raw_text.split("\n")
    for i, ln in enumerate(lines):
        if key in norm_ev(ln):
            j = i
            while j > 0 and lines[j - 1].strip().startswith("|"):
                j -= 1
            if j < i and lines[j].strip().startswith("|") and j + 1 < len(lines) and TABLE_SEP.match(lines[j + 1]):
                return lines[j]
            return None
    return None


def _occurrences(num: float, ev: str) -> list[tuple[int, int]]:
    spans = []
    for form in _num_forms(num):
        spans += [m.span() for m in re.finditer(r"(?<![\w.])" + re.escape(form) + r"(?![\w]|\.\d)", ev)]
    return spans


def speed_unit_fails(low: float, high: float | None, ev: str, header: str | None) -> list[str]:
    """Rule 1: every tps number in the evidence sits next to a speed unit (or its table header names one)
    and is not followed by %, /, x or ×."""
    fails = []
    for v in sorted({x for x in (low, high) if x is not None}):
        spans = _occurrences(v, ev)
        if not spans:
            fails.append(f"tps_not_in_evidence:{v}")
            continue
        for s, e in spans:
            if RATIO_AFTER.match(ev, e):
                fails.append(f"tps_followed_by_ratio_or_percent:{v}")
            window = ev[max(0, s - 25): e + 25]
            if not SPEED_UNIT.search(window) and not (header and SPEED_UNIT.search(header)):
                fails.append(f"no_speed_unit:{v}")
    return list(dict.fromkeys(fails))


def range_fails(low: float, high: float | None, is_range: bool, ev: str) -> list[str]:
    """Rule 2: a range is one row with range true and both ends in the evidence; a single value is not split."""
    pairs = [tuple(sorted((float(a), float(b)))) for a, b in RANGE_RE.findall(ev)]
    if is_range:
        if high is None:
            return ["range_missing_high"]
        if high <= low:
            return ["range_not_increasing"]
        return [] if (low, high) in pairs else ["range_not_in_evidence"]
    if high is not None and high != low:
        return ["range_single_with_two_values"]
    if any(low in p and p[0] != p[1] for p in pairs):
        return ["range_split"]
    return []


def phase(text: str | None) -> str | None:
    """'prefill' or 'decode' named in the text; prefill wins so that 'prompt eval rate' is prefill."""
    if not text:
        return None
    if PREFILL_RE.search(text):
        return "prefill"
    if DECODE_RE.search(text):
        return "decode"
    return None


def concurrency_fails(conc: int, metric: str | None, ctx: str) -> list[str]:
    """Rule 4: c=N / N streams / batch N / concurrency N / aggregate set concurrency and metric throughput."""
    fails = []
    nums = [int(m) for rx in CONC_NUM_RES for m in rx.findall(ctx)]
    worded = bool(CONC_WORD_RE.search(ctx))
    if nums and conc != max(nums):
        fails.append(f"concurrency_mismatch:{max(nums)}")
    if not nums and worded and conc <= 1:
        fails.append("aggregate_without_concurrency")
    needs_throughput = conc > 1 or max(nums, default=1) > 1 or (worded and not nums)
    if needs_throughput and metric != "throughput":
        fails.append("concurrent_metric_not_throughput")
    return fails


def gate_row(row: dict, text: str, matcher: Matcher) -> dict:
    """Gate one LLM row. `text` is the trimmed text the LLM saw. Returns the row with status + reasons."""
    src = numbers_in_text(norm_ev(text))
    nums_src = numbers_in_text(text)
    row = dict(row)
    row["engine"], row["engine_note"] = normalise_engine(row.get("engine"))
    row["context_nulled"] = None
    fails = []
    raw_ev = row.get("evidence") or ""
    ev =numbers_in_text(norm_ev(raw_ev, unify_x=False))
    if not ev:
        fails.append("evidence_empty")
    elif numbers_in_text(norm_ev(raw_ev)) not in src:
        fails.append("evidence_not_verbatim")
    low, high = row.get("tps_low"), row.get("tps_high")
    is_range = bool(row.get("range"))
    if low is not None and high is None and not is_range:
        high = low
    row["tps_high"] = high
    for f in NUMERIC:
        v = row.get(f)
        if v is None:
            continue
        if not any(re.search(r"(?<![\w.])" + re.escape(s) + r"(?![\w]|\.\d)", nums_src)
                   for s in _num_forms(v)):
            if f == "context_or_input_len":  # optional: drop the value, keep the row
                row["context_nulled"], row[f] = v, None
            else:
                fails.append(f"number_not_in_text:{f}")
    header = table_header(text, raw_ev) if ev else None
    if ev and low is not None:
        fails += speed_unit_fails(low, high, ev, header)
        fails += range_fails(low, high, is_range, ev)
        fails += prefill_label_fails(row.get("metric"), ev, [x for x in (low, high) if x is not None])
    conc, metric = row.get("concurrency"), row.get("metric")
    if ev and conc is not None:
        fails += concurrency_fails(conc, metric, ev + " " + (header or ""))
        if conc == 1:
            kind = phase(ev) or phase(header)
            if kind and metric != kind:
                fails.append(f"metric_mismatch:{kind}")
    quant_nulled = None
    if row.get("quant_or_precision") and not quant_known(row["quant_or_precision"]):
        quant_nulled, row["quant_or_precision"] = row["quant_or_precision"], None
    stated = gpu_count_stated(text)
    gpu = None
    gpu_name = row.get("gpu_name")
    if gpu_name:
        entry = match_catalog(gpu_name, matcher)
        gpu = entry["canonical_id"] if entry else None
    missing = [f for f in REQUIRED if row.get(f) in (None, "")]
    if not stated and "gpu_count" not in missing:
        missing.append("gpu_count")
    if low is not None:
        row["tps"] = round((low + high) / 2, 4) if high is not None else low
    else:
        row["tps"] = None
    if fails:
        status = "evidence_fail"
    elif gpu_name and gpu is None:
        status = "unresolved_gpu"
    elif missing:
        status = "incomplete"
    else:
        status = "ok"
    return {
        **row,
        "status": status,
        "gpu": gpu,
        "missing": missing if status == "incomplete" else [],
        "fails": fails,
        "ok_missing_optional": [f for f in OPTIONAL if row.get(f) in (None, "")] if status == "ok" else [],
        "quant_nulled": quant_nulled,
        "gpu_count_unstated": (not stated) and row.get("gpu_count") is not None,
    }


def gate_issue(llm: dict, text: str, matcher: Matcher) -> list[dict]:
    return [gate_row(r, text, matcher) for r in (llm.get("rows") or [])]


def load_issue(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def issue_paths() -> list[Path]:
    return sorted(RAW_ISSUES.glob("*.json"))


def done_keys(out_path: Path) -> set[tuple[str, int]]:
    """(repo, number) already in a run output, so a restart skips them."""
    if not out_path.exists():
        return set()
    recs = [json.loads(line) for line in out_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    return {(r["repo"], r["number"]) for r in recs}


def run(limit: int | None, out_path: Path = OUT, paths: list[Path] | None = None) -> Counter:
    """Resumable: appends to out_path and skips issues already there. A server/connection failure is fatal
    (nothing is written for that issue); only model-output errors become llm_error records."""
    matcher = Matcher(load_catalog(CATALOG))
    paths = issue_paths() if paths is None else paths
    if limit:
        paths = paths[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    seen = done_keys(out_path)
    stats["skipped_done"] = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for p in paths:
            rec = load_issue(p)
            if (rec["repo"], rec["number"]) in seen:
                stats["skipped_done"] += 1
                continue
            text, trimmed = trim(issue_text(rec))
            t0 = time.time()
            llm, err, rows = None, None, []
            try:
                resp = call_llm(build_messages(text), schema=SCHEMA, max_tokens=4096)
                llm = json.loads(resp["choices"][0]["message"]["content"])
                rows = gate_issue(llm, text, matcher)
            except urllib.error.HTTPError as exc:  # server answered with an error for this request
                err = repr(exc)
                stats["llm_error"] += 1
            except (urllib.error.URLError, OSError):  # server down, refused or timed out: stop, resume later
                raise
            except Exception as exc:  # noqa: BLE001 - malformed model output: record and continue
                err = repr(exc)
                stats["llm_error"] += 1
            secs = round(time.time() - t0, 2)
            out = {
                "repo": rec["repo"], "number": rec["number"], "url": rec["url"], "title": rec["title"],
                "search": rec["search"], "trimmed": trimmed, "chars": len(text), "llm_seconds": secs,
                "prompt_version": PROMPT_VERSION, "model": MODEL_ID, "error": err,
                "rows": rows,
            }
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            stats["issues"] += 1
            stats["rows"] += len(rows)
            for r in rows:
                stats[r["status"]] += 1
            print(f"{rec['repo']}#{rec['number']} rows={len(rows)} secs={secs} err={err is not None}", flush=True)
    return stats


def load_results(path: Path = OUT) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


_GATE_KEYS = {"status", "gpu", "missing", "fails", "ok_missing_optional", "quant_nulled",
              "gpu_count_unstated", "tps", "context_nulled", "engine_note"}


def stored_llm_row(row: dict) -> dict:
    """Undo the in-place edits of an earlier gate run, so the LLM's own row is gated again."""
    llm = {k: v for k, v in row.items() if k not in _GATE_KEYS}
    if row.get("quant_nulled") is not None:
        llm["quant_or_precision"] = row["quant_nulled"]
    if row.get("context_nulled") is not None:
        llm["context_or_input_len"] = row["context_nulled"]
    return llm


def regate(src: Path, out_path: Path = OUT) -> Counter:
    """Re-apply the current gates to stored LLM rows. No LLM call: the stored rows and the raw issue text are enough."""
    matcher = Matcher(load_catalog(CATALOG))
    raw = {(r["repo"], r["number"]): r for r in map(load_issue, issue_paths())}
    stats = Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for line in src.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            rec = json.loads(line)
            issue = raw.get((rec["repo"], rec["number"]))
            if issue is None:
                stats["raw_missing"] += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            text, trimmed = trim(issue_text(issue))
            if len(text) != rec["chars"] or trimmed != rec["trimmed"]:
                stats["text_mismatch"] += 1
            rows = [gate_row(stored_llm_row(r), text, matcher) for r in rec.get("rows") or []]
            out = {**rec, "rows": rows, "gate_version": GATE_VERSION, "regated_from": src.name}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            stats["issues"] += 1
            stats["rows"] += len(rows)
            for r in rows:
                stats[r["status"]] += 1
    return stats


def _snip(text: str, n: int = 80) -> str:
    s = re.sub(r"\s+", " ", text or "").replace("|", "\\|").strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def write_report(records: list[dict], path: Path = REPORT) -> None:
    repos = [short for short, _ in SOURCES.values()]
    by_repo = {short: [x for x in records if x["repo"] == full] for full, (short, _) in SOURCES.items()}
    lines = [
        "# Issue benchmark-row extraction: pilot",
        "",
        f"Prompt `{PROMPT_VERSION}`, model `{MODEL_ID}` (llama-server, temperature 0, json_schema). "
        "Input: issue title, body and all comments, trimmed to "
        f"{MAX_CHARS} characters (prose cut first, code fences kept). Issues: 17 ollama, 17 vllm, "
        "16 exllamav3 (newest matches of `in:body,comments` searches, see fetch_issues.py).",
        "",
        "Gates per row: evidence verbatim in the text the LLM saw; every number (tps, context) "
        "in that text (thousands separators removed); gpu_name resolves through the catalog; model "
        "named. Status: evidence_fail > unresolved_gpu > incomplete (required: engine, model, gpu_name, "
        "gpu_count stated, metric, tps, concurrency) > ok. Quant and engine version may be missing in an ok row.",
        "",
        "Known weakness: the number gate only checks that the digits occur in the text, so a small value "
        "can pass by coincidence (e.g. tps 1 from '1/1 successful requests'). Hand check should drop those.",
        "",
        "## Per repo",
        "",
        "| repo | issues read | trimmed | LLM errors | rows proposed | ok | incomplete | evidence_fail | unresolved_gpu | LLM seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    tot = Counter()
    for r in repos:
        xs = by_repo[r]
        rows = [row for x in xs for row in x["rows"]]
        c = Counter(row["status"] for row in rows)
        secs = sum(x["llm_seconds"] for x in xs)
        vals = [len(xs), sum(x["trimmed"] for x in xs), sum(1 for x in xs if x["error"]), len(rows),
                c["ok"], c["incomplete"], c["evidence_fail"], c["unresolved_gpu"], round(secs, 1)]
        tot.update({"issues": vals[0], "trimmed": vals[1], "err": vals[2], "rows": vals[3], "ok": vals[4],
                    "inc": vals[5], "ev": vals[6], "gpu": vals[7]})
        tot["secs"] += secs
        lines.append(f"| {r} | " + " | ".join(str(v) for v in vals) + " |")
    lines.append(f"| total | {tot['issues']} | {tot['trimmed']} | {tot['err']} | {tot['rows']} | {tot['ok']} | "
                 f"{tot['inc']} | {tot['ev']} | {tot['gpu']} | {round(tot['secs'], 1)} |")
    ok_rows = [(x, row) for x in records for row in x["rows"] if row["status"] == "ok"]
    miss = sum(1 for _, row in ok_rows if row.get("quant_or_precision") in (None, "")
               or row.get("engine_version") in (None, ""))
    share = (100.0 * miss / len(ok_rows)) if ok_rows else 0.0
    n = max(1, len(records))
    lines += [
        "",
        f"- Ok rows missing quant or engine version: {miss} of {len(ok_rows)} ({share:.0f}%).",
        f"- LLM time: {tot['secs']:.1f} s total, {tot['secs'] / n:.1f} s per issue.",
        "",
        "## Ok rows (for hand check)",
        "",
        "| issue | engine | model | quant | GPU (canonical) | tps | metric | evidence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x, row in ok_rows:
        label = f"[{x['repo']}#{x['number']}]({x['url']})"
        gpu = f"{row.get('gpu_name')} ({row.get('gpu')})"
        lines.append(f"| {label} | {row.get('engine')} | {row.get('model')} | {row.get('quant_or_precision') or '-'} | "
                     f"{gpu} | {row.get('tps')} | {row.get('metric')} | {_snip(row.get('evidence'))} |")
    if not ok_rows:
        lines.append("| - | - | - | - | - | - | - | none |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--manifest", type=Path, help="file of raw issue names (one per line) to extract")
    ap.add_argument("--regate", type=Path, help="stored JSONL: re-apply gates offline (no LLM call)")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.regate:
        stats = regate(args.regate, args.out)
        print(json.dumps(dict(stats), sort_keys=True))
        print(f"regated seconds {time.time() - t0:.1f} -> {args.out}")
        return
    paths = None
    if args.manifest:
        paths = [RAW_ISSUES / n for n in args.manifest.read_text().split()]
    stats = run(args.limit or None, args.out, paths)
    print(json.dumps(dict(stats), sort_keys=True))
    print(f"total seconds {time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
