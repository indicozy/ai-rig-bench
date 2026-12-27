"""Seed rows (our own llama-bench runs on this rig) mapped to the llama-style row shape used by the corpus.

Only status "ok" rows are used. Single-GPU rows (gpu0, gpu1) enter the fit and the cells; split rows
(config "split", both GPUs) enter the cells only, as "2x <gpu>" configs. All seed rows share one comment_id,
so they form one fold and one weight group. Seed build numbers are local build counts (llama.cpp build 30,
commit 969d733), not upstream build numbers, so build_number is None and the build era is unknown.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATALOG_MODELS = REPO / "catalog" / "models.json"
SEED_FILE = REPO / "data/seed/2026-12-15-llm.jsonl"
SEED_COMMENT_ID = "SEED-2026-12-15-llm"
SEED_SOURCE = "data/seed/2026-12-15-llm.jsonl"
GIB = 2 ** 30


def _catalog_models(path: Path = CATALOG_MODELS) -> dict[str, dict]:
    return {m["hf_id"]: m for m in json.loads(path.read_text(encoding="utf-8"))["models"]}


def _created_at(date: str) -> str:
    """'20261215T055423' -> '2026-12-15T05:54:23Z'."""
    return dt.datetime.strptime(date, "%Y%m%dT%H%M%S").strftime("%Y-%m-%dT%H:%M:%SZ")


def _mentions(gpu_info: str) -> list[str]:
    """llama-bench gpu_info is one device name, or the names joined by ", " for a split run
    ("NVIDIA GeForce RTX 5060 Ti, NVIDIA GeForce RTX 5060 Ti"). One mention per device, duplicates kept
    out, so the matcher sees the same single GPU as the single-GPU rows."""
    out: list[str] = []
    for part in (gpu_info or "").split(","):
        part = part.strip()
        if part and part not in out:
            out.append(part)
    return out


def map_row(r: dict, models: dict[str, dict]) -> dict | None:
    """One ok seed row -> llama-style raw row. None when the row is not usable as a seed row."""
    if r.get("status") != "ok" or not r.get("bench") or r.get("tps") is None:
        return None
    b = r["bench"]
    test = r["test"]
    test_kind = "pp" if test.startswith("pp") else "tg"
    devices = r["devices"]
    split = r["config"] == "split"
    cat = models.get(r["hf_id"], {})
    return {
        "source_url": SEED_SOURCE,
        "comment_id": SEED_COMMENT_ID,
        "created_at": _created_at(r["date"]),
        "model": b["model_type"],
        "size_gib": r["file_bytes"] / GIB,
        "params_b": b["model_n_params"] / 1e9,
        "backend": "CUDA",
        "dev": "/".join(f"CUDA{i}" for i in devices),
        "sm": r.get("split_mode") if split else "none",
        "hardware_mentions": _mentions(b["gpu_info"]),
        "fa": b.get("flash_attn"),
        "test": test,
        "test_kind": test_kind,
        "tokens": int(b["n_prompt"] if test_kind == "pp" else b["n_gen"]),
        "depth": r.get("depth") or None,
        "tps_mean": r["tps"],
        "tps_stddev": r.get("stddev_ts"),
        "build_number": None,
        "build_hash": None,
        "moe": cat.get("num_experts") is not None,
        "seed_hf_id": r["hf_id"],
        "seed_quant": r["quant"],
        "seed_config": r["config"],
    }


def load_seed(path: Path = SEED_FILE) -> list[dict]:
    models = _catalog_models()
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = map_row(json.loads(line), models)
        if m is not None:
            out.append(m)
    return out
