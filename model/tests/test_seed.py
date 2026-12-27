"""Pack v1 step d1: seed rows enter the cells and the fit (single GPU), split rows enter cells only."""

import pandas as pd

from airig_model.gpu_match import Matcher, load_catalog
from airig_model.physics import fit_base, prepare_v1
from airig_model.seed import SEED_COMMENT_ID, map_row, load_seed, _catalog_models

ENTRIES = load_catalog()
CATALOG = {e["canonical_id"]: e for e in ENTRIES}
MATCHER = Matcher(ENTRIES)
MODELS = _catalog_models()


def _seed_row(config, test="tg128", hf_id="Qwen/Qwen3-8B", status="ok"):
    devices = {"gpu0": [0], "gpu1": [1], "split": [0, 1]}[config]
    return {
        "hf_id": hf_id, "quant": "Q4_K_M", "file_bytes": 5027784512, "config": config, "devices": devices,
        "split_mode": "layer" if config == "split" else None, "depth": 0, "status": status,
        "tps": 60.0, "stddev_ts": 0.5, "test": test, "date": "20261215T055423",
        "bench": {"build_number": 30, "model_type": "qwen3 8B Q4_K - Medium", "model_n_params": 8190735360,
                  "n_prompt": 512 if test.startswith("pp") else 0, "n_gen": 128 if test.startswith("tg") else 0,
                  "gpu_info": "NVIDIA GeForce RTX 5060 Ti", "flash_attn": 1},
    }


def test_oom_rows_are_skipped():
    assert map_row(_seed_row("gpu0", status="oom"), MODELS) is None


def test_single_gpu_row_maps_to_16gb_entry():
    raw = map_row(_seed_row("gpu1"), MODELS)
    assert raw["comment_id"] == SEED_COMMENT_ID
    assert raw["build_number"] is None
    assert raw["dev"] == "CUDA1"
    df = prepare_v1([raw], MATCHER, CATALOG)
    assert df.loc[0, "gpu"] == "nvidia-rtx-5060-ti-16gb"
    assert df.loc[0, "gpu_config"] == "nvidia-rtx-5060-ti-16gb"
    assert bool(df.loc[0, "usable"])
    assert bool(df.loc[0, "moe"]) is False


def test_split_row_is_multi_gpu_config_and_not_in_fit():
    raw = map_row(_seed_row("split"), MODELS)
    df = prepare_v1([raw], MATCHER, CATALOG)
    assert df.loc[0, "gpu_config"] == "2x nvidia-rtx-5060-ti-16gb"
    df["is_outlier"] = False
    assert len(fit_base(df)) == 0


def test_moe_flag_comes_from_catalog():
    raw = map_row(_seed_row("gpu0", hf_id="openai/gpt-oss-20b"), MODELS)
    assert raw["moe"] is True
    df = prepare_v1([raw], MATCHER, CATALOG)
    assert bool(df.loc[0, "moe"]) is True


def test_seed_file_counts():
    rows = load_seed()
    assert len(rows) == 140
    configs = pd.Series([r["seed_config"] for r in rows]).value_counts().to_dict()
    assert configs == {"gpu0": 40, "gpu1": 40, "split": 60}
