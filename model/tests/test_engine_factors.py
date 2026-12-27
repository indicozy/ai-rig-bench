import json

import pytest

from airig_model import engine_factors as ef


def row(engine, tps, model="qwen3-14b", test="tg128", depth=0, card=0, version="1", fmt="awq", **extra):
    if engine == "llama.cpp":
        version, fmt = "b13335", "q4_k_m"
    return {"engine": engine, "engine_version": version, "format": fmt, "model_label": model, "config": f"gpu{card}",
            "devices": [card], "test": test, "depth": depth, "tps": tps, "status": "ok", **extra}


def build(tmp_path, sweep, prose=()):
    for name, rows in zip(ef.SEED_FILES, (sweep, prose), strict=False):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows))
    return ef.build_engine_factors(tmp_path)["rows"]


def test_pairs_by_card_and_takes_geometric_mean_over_models(tmp_path):
    rows = build(tmp_path, [row("llama.cpp", 10), row("llama.cpp", 20, card=1), row("X", 20), row("X", 40, card=1)],
                 [row("llama.cpp", 10, model="qwen3.5-9b", test="tg256", drafting="off"), row("X", 5, model="qwen3.5-9b", drafting="off")])
    assert rows[0]["tg"] == [{"depth": 0, "factor": 1.0, "min": 0.5, "max": 2.0, "n_models": 2}]


def test_missing_depth_is_left_out_and_unpaired_rows_are_dropped(tmp_path):
    rows = build(tmp_path, [row("llama.cpp", 10), row("X", 10), row("X", 10, depth=4096), row("Y", 9, card=1)])
    assert [r["engine"] for r in rows] == ["X"]
    assert [t["depth"] for t in rows[0]["tg"]] == [0] and rows[0]["pp512"] is None


def test_dev_versions_and_failed_runs_are_skipped(tmp_path):
    assert build(tmp_path, [row("llama.cpp", 10), row("X", 9, version="0.36.0rc1.dev4"), row("X", 9, status="crash")]) == []


def test_drafting_goes_to_its_own_list_against_the_plain_baseline(tmp_path):
    rows = build(tmp_path, [row("llama.cpp", 10), row("X", 11, drafting="off"), row("X", 30, drafting="on")])
    assert rows[0]["tg"][0]["factor"] == 1.1 and rows[0]["tg_drafting"][0]["factor"] == 3.0


def test_two_cards_pair_with_the_layer_split_and_keep_the_split_kinds_apart(tmp_path):
    two = {"devices": [0, 1], "drafting": "off"}
    rows = build(tmp_path, [], [row("llama.cpp", 10) | two | {"config": "layer-split"}, row("llama.cpp", 99),
                                row("X", 9) | two | {"config": "layer-split"}, row("X", 15) | two | {"config": "tp2"}])
    assert [(r["setup"], r["split"], r["tg"][0]["factor"]) for r in rows] == [("two_gpus", "layer", 0.9), ("two_gpus", "tensor", 1.5)]


def test_moe_and_dense_stay_apart_and_unknown_drafting_is_skipped(tmp_path):
    moe = {"model": "qwen4-35b-a3b"}
    assert build(tmp_path, [row("llama.cpp", 10, **moe), row("X", 20, **moe)]) == []
    rows = build(tmp_path, [], [row("llama.cpp", 10, drafting="off", **moe), row("X", 20, drafting="off", **moe),
                                row("llama.cpp", 10), row("X", 11)])
    assert [(r["kind"], r["tg"][0]["factor"]) for r in rows] == [("dense", 1.1), ("moe", 2.0)]


def test_llama_cpp_is_listed_only_with_drafting(tmp_path):
    rows = build(tmp_path, [], [row("llama.cpp", 10, drafting="off"), row("llama.cpp", 20, drafting="on")])
    assert [(r["engine"], r["tg"][0]["factor"], r["tg_drafting"][0]["factor"]) for r in rows] == [("llama.cpp", 1.0, 2.0)]


def test_real_runs():
    rows = ef.build_engine_factors()["rows"]
    assert {(r["setup"], r["kind"]) for r in rows} >= {("one_gpu", "dense"), ("two_gpus", "dense"), ("two_gpus", "moe"),
                                                       ("gpu_ram", "moe")}
    ollama = next(r for r in rows if (r["engine"], r["setup"], r["kind"]) == ("Ollama", "one_gpu", "dense"))
    assert ollama["tg"][0]["factor"] == pytest.approx(1.0, abs=0.05)
    assert all(t["min"] <= t["factor"] <= t["max"] for r in rows for t in r["tg"] + r["tg_drafting"])
