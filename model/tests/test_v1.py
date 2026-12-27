"""Pack v1: matcher wiring, efficiency transform, D19 sanity rules."""

import importlib.util
import math

import numpy as np
import pytest

from airig_model import gpu_match
from airig_model.gpu_match import Matcher, load_catalog, match_key, mention_vendor
from airig_model.physics import GIB, efficiency, sanity, tps_from_efficiency, is_moe
from airig_model.resolve import resolve_gpu_v1

ENTRIES = load_catalog()
MATCHER = Matcher(ENTRIES)


def _tool_matcher_module():
    spec = importlib.util.spec_from_file_location(
        "fetch_gpus", gpu_match.REPO / "tools" / "catalog" / "fetch_gpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_copied_matcher_agrees_with_tool():
    tool = _tool_matcher_module()
    for s in ["RTX 5060 Ti", "GeForce RTX 3090", "Radeon RX 7900 XTX", "M2 Max", "RTX 4070 Ti SUPER 16 GB"]:
        assert match_key(s) == tool.match_key(s)
        assert mention_vendor(s) == tool.mention_vendor(s)
        ours, theirs = MATCHER.match(s, vendor=mention_vendor(s)), tool.Matcher(ENTRIES).match(s, vendor=tool.mention_vendor(s))
        assert (ours or {}).get("canonical_id") == (theirs or {}).get("canonical_id")


def test_bare_name_takes_largest_memory_and_sized_name_is_exact():
    assert MATCHER.match("RTX 5060 Ti")["canonical_id"] == "nvidia-rtx-5060-ti-16gb"
    assert MATCHER.match("RTX 5060 Ti 8 GB")["canonical_id"] == "nvidia-rtx-5060-ti-8gb"


def test_resolver_uses_canonical_ids_and_vendor_narrowing():
    r = resolve_gpu_v1("CUDA", None, "none", ["RTX 5060 Ti"], MATCHER)
    assert r.gpu == "nvidia-rtx-5060-ti-16gb" and r.rule == "mention" and r.gpu_config == r.gpu
    # two GPUs mentioned, CUDA narrows to the NVIDIA one
    r = resolve_gpu_v1("CUDA", None, "none", ["RX 7900 XTX", "RTX 4090"], MATCHER)
    assert r.gpu and r.rule == "backend_vendor" and r.gpu.startswith("nvidia")
    r = resolve_gpu_v1("CUDA", None, "none", [], MATCHER)
    assert r.gpu is None and r.rule == "no_mention"
    r = resolve_gpu_v1("CPU", None, "none", ["RTX 4090"], MATCHER)
    assert r.gpu_config == "CPU"


def test_efficiency_round_trip_and_definition():
    tps, size, bw = 40.0, 3.56, 448.0
    eff = efficiency(tps, size, bw)
    assert eff == pytest.approx(tps * size * GIB / (bw * 1e9))
    assert tps_from_efficiency(eff, size, bw) == pytest.approx(tps)
    assert math.log(eff) == pytest.approx(math.log(tps) + math.log(size * GIB) - math.log(bw * 1e9))
    # more bandwidth at the same speed -> lower efficiency
    assert efficiency(tps, size, 2 * bw) == pytest.approx(eff / 2)


def test_moe_detection():
    assert is_moe("qwen35moe 35B.A3B Q5_K - Medium")
    assert not is_moe("llama 7B Q4_0")


def _row(**kw):
    base = {"model": "llama 7B Q4_0", "tps_mean": 50.0, "tps_stddev": 1.0, "params_b": 6.7}
    base.update(kw)
    return base


def test_sanity_tg_over_bandwidth():
    # 1000 tps of a 3.56 GiB model needs 3.56 GiB/token * 1000 = ~3800 GB/s
    reason, flag, ratio = sanity(_row(tps_mean=1000.0), "tg", 448.0, None, 3.56)
    assert reason == "tg_over_bandwidth" and ratio > 1
    assert sanity(_row(tps_mean=50.0), "tg", 448.0, None, 3.56)[0] is None


def test_sanity_pp_over_fp16():
    # 2 * 6.7e9 flops/token * tps > 10 TFLOPS when tps > ~745
    reason, _, ratio = sanity(_row(tps_mean=5000.0), "pp", None, 10.0, 3.56)
    assert reason == "pp_over_fp16" and ratio > 1
    assert sanity(_row(tps_mean=100.0), "pp", None, 10.0, 3.56)[0] is None


def test_sanity_pp_threshold_is_four_times_shader_fp16():
    # Catalog fp16 is the shader rate; tensor/WMMA/XMX pp runs several times faster, so only > 4x fires.
    # params 1.0B, fp16 10 TFLOPS: ratio = tps * 2e9 / 1e13 = tps * 2e-4
    assert sanity(_row(tps_mean=19500.0, params_b=1.0), "pp", None, 10.0, 3.56) == (None, None, pytest.approx(3.9))
    reason, _, ratio = sanity(_row(tps_mean=20500.0, params_b=1.0), "pp", None, 10.0, 3.56)
    assert reason == "pp_over_fp16" and ratio == pytest.approx(4.1)


def test_ridge_selection_keeps_dense_gpu_own_efficiency():
    import pandas as pd
    from airig_model.physics import fit_physics, predict_physics, select_lambda_gpu, LAMBDA_GRID
    rng = np.random.default_rng(1)
    rows = []
    def add(gpu, eff, n):
        for _ in range(n):
            tps = eff * 448e9 / (3.56 * GIB) * math.exp(rng.normal(0, 0.05))
            rows.append({"comment_id": len(rows), "gpu": gpu, "gpu_vendor": "nvidia", "api": "CUDA",
                         "depth_b": "0", "fa": "1", "size_gib": 3.56, "bw_gbs": 448.0, "tps": tps})
    add("dense", 0.90, 60)                       # many rows: should keep its own efficiency
    for i in range(20):
        add(f"sparse{i}", 0.50, 3)               # few rows: should shrink to the vendor|api mean
    df = pd.DataFrame(rows)
    best, curve = select_lambda_gpu(df, grid=LAMBDA_GRID, folds=5)
    assert set(curve) == set(float(x) for x in LAMBDA_GRID)
    assert best <= 1.0 and curve[best] == min(curve.values())
    truth = math.log(0.90 / 0.50)
    term = fit_physics(df, lam_gpu=best)["gpu"]["dense"]
    assert abs(term - truth) < 0.15
    assert fit_physics(df, lam_gpu=100.0)["gpu"]["dense"] < 0.5 * truth   # the old fixed lambda shrinks it
    m = fit_physics(df, lam_gpu=best)
    tps_dense = predict_physics(m, {"gpu": "dense", "gpu_vendor": "nvidia", "api": "CUDA", "depth_b": "0",
                                    "fa": "1", "size_gib": 3.56, "bw_gbs": 448.0})
    assert tps_dense == pytest.approx(0.90 * 448e9 / (3.56 * GIB), rel=0.1)


def test_sanity_bad_tps():
    assert sanity(_row(tps_mean=0.0), "tg", 448.0, None, 3.56)[0] == "bad_tps"
    assert sanity(_row(tps_mean=float("nan")), "tg", 448.0, None, 3.56)[0] == "bad_tps"
    assert sanity(_row(tps_mean=10.0, tps_stddev=12.0), "tg", 448.0, None, 3.56)[0] == "bad_tps"


def test_sanity_unchecked_and_moe_are_kept():
    assert sanity(_row(tps_mean=1000.0), "tg", None, None, 3.56) == (None, "unchecked", None)
    assert sanity(_row(tps_mean=1000.0, model="qwen35moe 35B.A3B Q5_K"), "tg", 448.0, None, 3.56)[0] is None
    assert sanity(_row(tps_mean=1000.0), "pp", None, None, 3.56) == (None, "unchecked", None)
