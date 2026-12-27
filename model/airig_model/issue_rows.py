"""Approved GitHub-issue benchmark rows (data/review/issue-rows-reviewed.jsonl) mapped to the llama-style raw row shape.

Only rows with review == "approved", mode "gpu_only", gpu_count 1 and not drafted are used. Ollama's "Q4" is
taken as Q4_K_M; the model size comes from the catalog's Q4_K_M file bytes. Rows without a quant, without a
mapped catalog model, or without a catalog size are skipped, and the reasons are counted. A missing input file
gives no rows and no error.

Each issue becomes one comment_id, so its rows fall in one CV fold. Decode rows are tg128, prefill rows pp512.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REVIEW_FILE = REPO / "data/review/issue-rows-reviewed.jsonl"
CATALOG_MODELS = REPO / "catalog" / "models.json"
GIB = 2 ** 30

# Ollama tag (as written in the issue) -> (catalog hf_id, model string the v1.1 family/size parser reads).
OLLAMA_MODELS = {
    "Gemma3:4B": ("google/gemma-3-4b-it", "gemma3 4B"),
    "Gemma3:12B": ("google/gemma-3-12b-it", "gemma3 12B"),
    "Gemma3:27B": ("google/gemma-3-27b-it", "gemma3 27B"),
    "Qwen2.5:14B": ("Qwen/Qwen2.5-14B-Instruct", "qwen2 14B"),
    "Qwen2.5:32B": ("Qwen/Qwen2.5-32B-Instruct", "qwen2 32B"),
    "DeepSeek-R1:32B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "r1-distill-qwen 32B"),
    "Mistral-Small:24B": ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "mistral3 24B"),
}
OLLAMA_QUANT = {"Q4": "Q4_K_M"}


def _catalog(path: Path = CATALOG_MODELS) -> dict[str, dict]:
    return {m["hf_id"]: m for m in json.loads(path.read_text(encoding="utf-8"))["models"]}


def load_issue_rows(path: Path = REVIEW_FILE, catalog_path: Path = CATALOG_MODELS) -> tuple[list[dict], Counter]:
    """(raw rows, counts). counts has "read", "accepted" and one key per skip reason."""
    counts: Counter = Counter()
    if not path.exists():
        return [], counts
    catalog = _catalog(catalog_path)
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        counts["read"] += 1
        if r.get("review") != "approved":
            counts["not_approved"] += 1
            continue
        if r.get("mode") != "gpu_only" or r.get("gpu_count") != 1:
            counts["not_gpu_only_single"] += 1
            continue
        if r.get("drafted"):
            counts["drafted"] += 1
            continue
        if r.get("quant_or_precision") is None:
            counts["no_quant"] += 1
            continue
        ollama = r.get("engine") == "ollama"
        quant = OLLAMA_QUANT.get(r["quant_or_precision"]) if ollama else None
        if quant is None:
            counts["quant_unmapped"] += 1
            continue
        hf_id, model_str = OLLAMA_MODELS.get(r.get("model") or "", (None, None))
        cat = catalog.get(hf_id) if hf_id else None
        if cat is None:
            counts["no_catalog_model"] += 1
            continue
        qentry = (cat.get("gguf") or {}).get("quants", {}).get(quant) or {}
        if not qentry.get("bytes"):
            counts["no_catalog_size"] += 1
            continue
        decode = r.get("metric") == "decode"
        comment = f"ISSUE-{r['repo']}#{r['number']}"
        rows.append({
            "source_url": r["url"],
            "comment_id": comment,
            "created_at": None,
            "engine": r["engine"],
            "issue": True,
            "model": f"{model_str} {quant}",
            "size_gib": qentry["bytes"] / GIB,
            "params_b": cat["params_b"],
            "backend": "CUDA",
            "dev": "CUDA0",
            "sm": "none",
            "hardware_mentions": [r["gpu_name"]],
            "fa": None,
            "test": "tg128" if decode else "pp512",
            "test_kind": "tg" if decode else "pp",
            "tokens": 128 if decode else 512,
            "depth": None,
            "tps_mean": r["tps"],
            "tps_stddev": None,
            "build_number": None,
            "build_hash": None,
            "type_k": None,
            "type_v": None,
            "moe": False,
            "issue_gpu": r.get("gpu"),
        })
        counts["accepted"] += 1
    return rows, counts
