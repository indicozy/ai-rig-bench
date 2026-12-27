"""Load parsed llama-bench rows and attach resolved GPU, normalised model and setting buckets."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

from airig_model.normalise import normalise_model
from airig_model.resolve import Resolution, device_count, resolve_row, vendor_of

REPO = Path(__file__).resolve().parents[2]
LLM_HW = REPO / "data" / "parsed" / "llm-hw.jsonl"

REFERENCE_MODEL_ID = "llama-7b"
REFERENCE_QUANT = "Q4_0"
REFERENCE_TOKENS = {"tg": 128, "pp": 512}
REFERENCE_GIB = 3.56  # size of llama 7B Q4_0 in the corpus; centres the size term


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def depth_bucket(depth) -> int:
    """Nearest power of two; no depth (or 0) -> 0."""
    if depth is None or (isinstance(depth, float) and math.isnan(depth)) or not depth:
        return 0
    return int(2 ** round(math.log2(float(depth))))


def fa_label(fa) -> str:
    s = "" if fa is None else str(fa).strip().lower()
    if s in ("1", "on", "true", "1.0"):
        return "1"
    if s in ("0", "off", "false", "0.0"):
        return "0"
    return "unknown"


@lru_cache(maxsize=None)
def _llm_ok(path: str) -> dict:
    """comment_id -> {"gpu": catalog canonical_id, "count": devices} for llm-hw rows with status ok."""
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        # Non-ok lines (llm_error) can be truncated JSON: skip them before parsing.
        # The top-level status marker cannot match inside the raw answer, whose quotes are escaped.
        if '"status": "ok"' not in line:
            continue
        d = json.loads(line)
        if d.get("status") == "ok" and d.get("gpu"):
            count = (d.get("gates") or {}).get("total_count") or 1
            out[d["comment_id"]] = {"gpu": d["gpu"], "count": int(count)}
    return out


def prepare(rows: list[dict], llm_ok: dict | None = None) -> pd.DataFrame:
    """One output row per input row. Unusable rows are kept with `drop_reason` set.

    `llm_ok` (default: data/parsed/llm-hw.jsonl, status ok only) gives a GPU for comments the rule path
    could not resolve (`unresolved_gpu`). Those rows get resolve_rule `llm`; the device count must
    agree with the row's device list when it has one. All other rules run first, as before."""
    if llm_ok is None:
        llm_ok = _llm_ok(str(LLM_HW))
    out = []
    for r in rows:
        res = resolve_row(r.get("backend"), r.get("dev"), r.get("sm"), r.get("hardware_mentions"))
        hit = llm_ok.get(r.get("comment_id"))
        if res.gpu_config is None and hit is not None:
            row_n = device_count(r.get("dev"))
            if row_n in (None, hit["count"]):
                cfg = hit["gpu"] if hit["count"] == 1 else f"{hit['count']}x {hit['gpu']}"
                res = Resolution(hit["gpu"], cfg, "llm", hit["count"], res.api)
        nm = normalise_model(r.get("model"))
        reason = None
        if res.gpu_config is None:
            reason = "unresolved_gpu"
        elif res.api is None:
            reason = "no_backend"
        elif nm.model_id is None:
            reason = "no_model"
        elif nm.quant is None:
            reason = "no_quant"
        elif r.get("size_gib") is None:
            reason = "no_size"
        elif r.get("tps_mean") is None:
            reason = "no_tps"
        out.append({
            "comment_id": r["comment_id"],
            "source_url": r["source_url"],
            "created_at": r["created_at"],
            "build_number": r.get("build_number"),
            "test_kind": r["test_kind"],
            "tokens": int(r["tokens"]),
            "depth_b": depth_bucket(r.get("depth")),
            "fa": fa_label(r.get("fa")),
            "tps": r.get("tps_mean"),
            "size_gib": r.get("size_gib"),
            "model_raw": r.get("model"),
            "model_id": nm.model_id,
            "family": nm.family,
            "size": nm.size,
            "quant": nm.quant,
            "backend_raw": r.get("backend"),
            "api": res.api,
            "gpu": res.gpu,
            "gpu_config": res.gpu_config,
            "gpu_vendor": vendor_of(res.gpu) if res.gpu else None,
            "resolve_rule": res.rule,
            "n_devices": res.n_devices,
            "drop_reason": reason,
        })
    df = pd.DataFrame(out)
    df["usable"] = df["drop_reason"].isna()
    return df
