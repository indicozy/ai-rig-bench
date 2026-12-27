"""Basalt importer on synthetic run objects (no /mnt, no data/, no network)."""

import json

from airig_model.import_basalt import load_rows, parse_run
from airig_model.import_common import make_matcher

MATCHER = make_matcher()


def run(**over):
    obj = {
        "submitter": "someone",
        "date": "2026-12-02",
        "commit": "9085245e02",
        "preset": "community-1",
        "model": "Demo-Model",
        "gpus": [{"name": "RTX 5070 Ti", "vram_gib": 16, "power_w": 300, "pcie": "3.0 x16", "h2d_gbps": 13.8}],
        "ram_gib": 187,
        "cpu": "Intel Xeon Gold 6252, 48 cores",
        "ram_gbps": 164.4,
        "os": "Linux",
        "quant": "IQ1_M",
        "kv": "fp8+fp4",
        "prefill_16k_tps": 957.2,
        "prefill_64k_tps": 1186.9,
        "decode_tps": 47.2,
        "decode_conv_tps": 35.6,
        "decode_struct_tps": 51.8,
        "decode_prose_tps": 34.9,
        "accept_conv_pct": 71.0,
        "accept_struct_pct": 97.7,
        "accept_prose_pct": 63.3,
        "draft_len_conv": 1.2,
        "draft_len_struct": 5.3,
        "draft_len_prose": 0.9,
        "engine_args": "--gpu 0 --kv fp8",
        "notes": "free text",
    }
    obj.update(over)
    return obj


def parse(obj):
    return parse_run(obj, model_dir="demo-model", stem="abc123", matcher=MATCHER)


def test_single_card_resolves_and_drops_private_fields():
    row = parse(run())
    assert row["status"] == "resolved"
    assert row["gpu_slug"] == "nvidia-rtx-5070-ti-16gb"
    assert row["gpus"][0]["count"] == 1
    assert "submitter" not in row and "notes" not in row
    assert "someone" not in json.dumps(row)
    assert row["prefill_tps"] == 957.2
    assert row["source_url"].endswith("/docs/community/runs/demo-model/abc123.json")
    assert row["draft"]["on"] is True
    assert row["draft"]["accept_pct"]["struct"] == 97.7


def test_missing_accept_and_engine_args_are_null():
    obj = run()
    for k in [k for k in obj if k.startswith(("accept_", "draft_len_"))] + ["engine_args", "engine_version"]:
        obj.pop(k, None)
    row = parse(obj)
    assert row["draft"] == {"on": False, "accept_pct": None, "draft_len": None}
    assert row["engine_args"] is None
    assert row["engine_version"] is None


def test_two_identical_cards_group_and_stay_resolved():
    gpu = {"name": "RTX 5060 Ti", "vram_gib": 16, "power_w": 180, "pcie": "4.0 x8"}
    row = parse(run(gpus=[gpu, dict(gpu)]))
    assert row["status"] == "resolved"
    assert len(row["gpus"]) == 1 and row["gpus"][0]["count"] == 2
    assert row["gpu_slug"] == "nvidia-rtx-5060-ti-16gb"


def test_mixed_rig_keeps_both_cards_with_null_slug():
    row = parse(run(gpus=[
        {"name": "RTX 5060 Ti", "vram_gib": 16},
        {"name": "RTX 5090", "vram_gib": 32},
    ]))
    assert row["status"] == "mixed"
    assert row["gpu_slug"] is None
    assert [g["name"] for g in row["gpus"]] == ["RTX 5060 Ti", "RTX 5090"]
    assert all(g["slug"] for g in row["gpus"])


def test_unknown_card_is_unresolved():
    row = parse(run(gpus=[{"name": "Imaginary Card 9000", "vram_gib": 8}]))
    assert row["status"] == "unresolved"
    assert row["gpu_slug"] is None
    assert row["gpus"][0]["slug"] is None


def test_no_gpus_is_unresolved_not_a_crash():
    row = parse(run(gpus=[]))
    assert row["status"] == "unresolved" and row["gpus"] == []


def test_load_rows_counts_invalid_json(tmp_path):
    runs = tmp_path / "docs" / "community" / "runs" / "demo-model"
    runs.mkdir(parents=True)
    (runs / "ok.json").write_text(json.dumps(run()), encoding="utf-8")
    (runs / "bad.json").write_text("{not json", encoding="utf-8")
    rows, counts = load_rows(tmp_path, MATCHER)
    assert counts == {"files": 2, "invalid_json": 1}
    assert [r["id"] for r in rows] == ["demo-model/ok"]
