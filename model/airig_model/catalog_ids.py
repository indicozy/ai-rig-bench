"""Pack v1.1 `catalog_model_ids`: catalog hf_id -> the pack model_id strings its measured cells carry.

A cell's model_id is `normalise_model(model).model_id` ("gpt-oss-20b", "qwen3-8b"), which is not the id
rig-list builds from a catalog entry. Corpus rows reach a catalog entry through `resolve_arch` (family alias +
params within PARAMS_TOL); the row's resolved arch is therefore read back here. Seed rows already carry their
catalog hf_id (`seed_hf_id`), which is used directly. Only ids that occur in the pack's cells are listed.
"""
from __future__ import annotations

import json

import pandas as pd

from airig_model.arch import CATALOG_PATH


def catalog_hf_ids(catalog_path=CATALOG_PATH) -> set[str]:
    return {m["hf_id"] for m in json.loads(catalog_path.read_text(encoding="utf-8"))["models"]}


def catalog_model_ids(raw: list[dict], df: pd.DataFrame, cell_model_ids: set[str],
                      catalog_ids: set[str]) -> dict[str, list[str]]:
    """`raw` and `df` are index-aligned (prepare keeps one output row per input row). Rows count when they are
    usable, not outliers and their model_id occurs in the cells. The llama-2-7b reference arch has no catalog
    entry, so it is skipped. Returns {hf_id: sorted model_ids}, only for hf_ids with at least one id."""
    found: dict[str, set[str]] = {}
    usable = df["usable"].tolist()
    outlier = df["is_outlier"].tolist()
    model_ids = df["model_id"].tolist()
    archs = df["arch"].tolist()
    for i, r in enumerate(raw):
        mid = model_ids[i]
        if not usable[i] or outlier[i] or mid is None or mid not in cell_model_ids:
            continue
        hf = r.get("seed_hf_id") if r.get("seed_hf_id") else (archs[i] or {}).get("hf_id")
        if hf in catalog_ids:
            found.setdefault(hf, set()).add(mid)
    return {hf: sorted(ids) for hf, ids in sorted(found.items())}
