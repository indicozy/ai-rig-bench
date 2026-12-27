"""catalog_model_ids: catalog hf_id -> the pack model_id strings its cells carry, on a mini input."""
import json

import pandas as pd

from airig_model.catalog_ids import catalog_hf_ids, catalog_model_ids

QWEN8 = {"hf_id": "Qwen/Qwen3-8B", "family": "qwen3", "params_b": 8.2}
QWEN30 = {"hf_id": "Qwen/Qwen3-30B-A3B", "family": "qwen3_moe", "params_b": 30.5}
REF = {"hf_id": "meta-llama/Llama-2-7b-hf", "family": "llama", "params_b": 6.738}
CATALOG = {"Qwen/Qwen3-8B", "Qwen/Qwen3-30B-A3B"}


def _df(rows):
    return pd.DataFrame(rows)


def test_corpus_spellings_group_under_their_resolved_catalog_entry():
    raw = [{"model": "qwen3 8B Q4_K - Medium"}, {"model": "qwen3 ?B Q8_0"}, {"model": "qwen3 8B Q5_K_M"},
           {"model": "llama 7B Q4_0"}]
    df = _df([
        {"usable": True, "is_outlier": False, "model_id": "qwen3-8b", "arch": QWEN8},
        {"usable": True, "is_outlier": False, "model_id": "qwen3-unknown", "arch": QWEN8},
        {"usable": True, "is_outlier": False, "model_id": "qwen3-8b", "arch": QWEN8},
        {"usable": True, "is_outlier": False, "model_id": "llama-7b", "arch": REF},
    ])
    out = catalog_model_ids(raw, df, {"qwen3-8b", "qwen3-unknown", "llama-7b"}, CATALOG)
    assert out == {"Qwen/Qwen3-8B": ["qwen3-8b", "qwen3-unknown"]}


def test_seed_rows_use_seed_hf_id_and_moe_ids_are_kept():
    raw = [{"model": "qwen3moe 30B.A3B Q4_K - Medium", "seed_hf_id": "Qwen/Qwen3-30B-A3B"},
           {"model": "qwen3 8B Q4_K - Medium", "seed_hf_id": "Qwen/Qwen3-8B"}]
    df = _df([
        {"usable": True, "is_outlier": False, "model_id": "qwen3moe-30b-a3b", "arch": None},
        {"usable": True, "is_outlier": False, "model_id": "qwen3-8b", "arch": None},
    ])
    out = catalog_model_ids(raw, df, {"qwen3moe-30b-a3b", "qwen3-8b"}, CATALOG)
    assert out == {"Qwen/Qwen3-30B-A3B": ["qwen3moe-30b-a3b"], "Qwen/Qwen3-8B": ["qwen3-8b"]}


def test_only_ids_in_cells_and_usable_inlier_rows_count():
    raw = [{"model": "qwen3 8B"}, {"model": "qwen3 8B"}, {"model": "qwen3 14B"}]
    df = _df([
        {"usable": False, "is_outlier": False, "model_id": "qwen3-8b", "arch": QWEN8},  # unusable
        {"usable": True, "is_outlier": True, "model_id": "qwen3-8b", "arch": QWEN8},    # outlier
        {"usable": True, "is_outlier": False, "model_id": "qwen3-14b", "arch": QWEN8},  # not in cells
    ])
    assert catalog_model_ids(raw, df, {"qwen3-8b"}, CATALOG) == {}


def test_catalog_hf_ids_reads_models_json(tmp_path):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"models": [{"hf_id": "a/b"}, {"hf_id": "c/d"}]}))
    assert catalog_hf_ids(p) == {"a/b", "c/d"}


def test_real_catalog_contains_the_checked_entries():
    ids = catalog_hf_ids()
    assert {"openai/gpt-oss-20b", "Qwen/Qwen3-8B", "Qwen/Qwen3-30B-A3B"} <= ids
