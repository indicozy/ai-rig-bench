"""catalog/gpu-overrides.json: the fill-only-where-null step in tools/catalog/fetch_gpus.py."""
import importlib.util
import json

import pytest

from airig_model import gpu_match


def _tool_module():
    spec = importlib.util.spec_from_file_location(
        "fetch_gpus", gpu_match.REPO / "tools" / "catalog" / "fetch_gpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entries():
    return [
        {"canonical_id": "x-null", "bandwidth_gbs": None, "bus_width_bits": None},
        {"canonical_id": "x-bus", "bandwidth_gbs": None, "bus_width_bits": 256.0},
        {"canonical_id": "x-set", "bandwidth_gbs": 100.0, "bus_width_bits": 128.0},
    ]


def _ov(cid, bw=192, rate=12, bus=128):
    return {"canonical_id": cid, "bandwidth_gbs": bw, "data_rate_gbps": rate, "bus_width_bits": bus,
            "source_url": None, "note": ""}


def test_fills_only_null_and_leaves_set_values_alone():
    tool = _tool_module()
    entries = _entries()
    filled = tool.apply_overrides(entries, [_ov("x-null"), _ov("x-bus"), _ov("x-set")])
    by = {e["canonical_id"]: e for e in entries}
    assert filled == ["x-null", "x-bus"]
    assert by["x-null"]["bandwidth_gbs"] == 192.0 and by["x-null"]["bus_width_bits"] == 128.0
    assert by["x-bus"]["bandwidth_gbs"] == 192.0 and by["x-bus"]["bus_width_bits"] == 256.0  # kept, not overwritten
    assert by["x-set"]["bandwidth_gbs"] == 100.0 and by["x-set"]["bus_width_bits"] == 128.0


def test_unknown_id_raises():
    tool = _tool_module()
    with pytest.raises(ValueError, match="unknown canonical_id"):
        tool.apply_overrides(_entries(), [_ov("no-such-gpu")])


def test_inconsistent_rate_bus_bandwidth_raises():
    tool = _tool_module()
    with pytest.raises(ValueError, match="!="):
        tool.apply_overrides(_entries(), [_ov("x-null", bw=300, rate=12, bus=128)])


def test_real_catalog_has_override_values_and_mx_stays_null():
    catalog = json.loads((gpu_match.REPO / "catalog" / "gpus.json").read_text(encoding="utf-8"))["entries"]
    overrides = json.loads((gpu_match.REPO / "catalog" / "gpu-overrides.json").read_text(encoding="utf-8"))
    by = {}
    for e in catalog:
        by.setdefault(e["canonical_id"], []).append(e)
    for o in overrides:
        for e in by[o["canonical_id"]]:
            assert e["bandwidth_gbs"] == o["bandwidth_gbs"], o["canonical_id"]
            if o["data_rate_gbps"] is not None:
                assert abs(o["bandwidth_gbs"] - o["data_rate_gbps"] * o["bus_width_bits"] / 8) <= 0.005 * o["bandwidth_gbs"]
    for cid in ("nvidia-mx110-2gb", "nvidia-mx130-2gb"):
        assert all(e["bandwidth_gbs"] is None for e in by[cid]), cid
