"""Pack v1.1: bytes-per-token with KV depth, one MoE multiplier, and the arch-less fallback to v1."""
import math

import numpy as np
import pandas as pd
import pytest

from airig_model.arch import kv_bytes_per_token
from airig_model.physics import (GIB, fit_physics, fit_v1_1, predict_pack_v1_1, predict_physics,
                                 predict_v1_1, v11_terms)
from airig_model.prepare import REFERENCE_GIB

TRUE_CONST = 0.1
TRUE_SLOPE = 0.6
TRUE_MOE = 0.7
GPUS = {"g1": ("nvidia", "CUDA", 400.0), "g2": ("nvidia", "CUDA", 800.0), "g3": ("amd", "Vulkan", 300.0)}
GPU_TERM = {"g1": 0.0, "g2": 0.3, "g3": -0.4}
DENSE = {"head_dim": 128, "num_key_value_heads": 8, "num_hidden_layers": 32, "params_b": 8.0, "num_experts": None}
MOE = {"head_dim": 128, "num_key_value_heads": 8, "num_hidden_layers": 32, "params_b": 8.0,
       "active_params_b": 2.0, "num_experts": 8, "num_experts_per_tok": 2}
KV_F16_PER_TOKEN = 32 * 8 * 128 * 4  # bytes per token of context, f16 K and V


def _row(gpu, size, bpt, moe, fa="fa on", depth=0):
    vendor, api, bw = GPUS[gpu]
    return {"comment_id": 0, "gpu": gpu, "gpu_vendor": vendor, "api": api, "bw_gbs": bw, "size_gib": size,
            "fa": fa, "moe": moe, "bpt": bpt, "depth": depth}


def synth(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n):
        gpu = ["g1", "g2", "g3"][c % 3]
        moe = (c // 3) % 2 == 1
        size = float(rng.uniform(1.0, 8.0))
        depth = [0, 2048, 8192][c % 3] if c % 2 == 0 else 0
        arch = MOE if moe else DENSE
        share, kv, bpt = v11_terms(arch, moe, depth, size)
        eff = math.exp(TRUE_CONST + TRUE_SLOPE * math.log(size / REFERENCE_GIB) + GPU_TERM[gpu]
                       + (math.log(TRUE_MOE) if moe else 0.0))
        bw = GPUS[gpu][2]
        r = _row(gpu, size, bpt, moe, depth=depth)
        r["comment_id"] = c
        r["tps"] = eff * bw * 1e9 / bpt
        rows.append(r)
    return pd.DataFrame(rows)


def test_v11_round_trip_recovers_slope_moe_and_predictions():
    df = synth()
    m = fit_v1_1(df, lam_gpu=1e-9, lam_va=1e-9)
    assert m["moe_multiplier"] == pytest.approx(TRUE_MOE, rel=1e-6)
    assert m["log_size_slope"] == pytest.approx(TRUE_SLOPE, rel=1e-6)
    for r in df.to_dict("records"):
        assert predict_v1_1(m, r) == pytest.approx(r["tps"], rel=1e-6)


def test_v11_depth_lowers_tps_as_bw_over_weights_plus_kv():
    df = synth()
    m = fit_v1_1(df, lam_gpu=1e-9, lam_va=1e-9)
    size = 4.0
    w = size * GIB
    base = None
    for depth in (0, 4096, 8192):
        kv = kv_bytes_per_token(DENSE, depth) if depth else 0.0
        assert kv == pytest.approx(KV_F16_PER_TOKEN * depth)
        terms = v11_terms(DENSE, False, depth, size)
        assert terms[2] == pytest.approx(w + kv)
        tps = predict_v1_1(m, {**_row("g1", size, terms[2], False), "bpt": terms[2]})
        if base is None:
            base = tps
        assert tps == pytest.approx(base * w / (w + kv), rel=1e-9)
    assert predict_v1_1(m, {**_row("g1", size, 0, False), "bpt": v11_terms(DENSE, False, 8192, size)[2]}) < base


def test_arch_less_depth_positive_row_uses_fallback_v1_block():
    # v1 fallback block: dense rows at depth bucket 0 and 4096 (fit_physics needs depth_b, fa, va, gpu).
    rng = np.random.default_rng(1)
    rows = []
    for c in range(40):
        gpu = ["g1", "g2", "g3"][c % 3]
        vendor, api, bw = GPUS[gpu]
        size = float(rng.uniform(1.0, 8.0))
        db = 4096 if c % 2 else 0
        tps = 0.5 * bw * 1e9 / (size * GIB) * (0.8 if db else 1.0)
        rows.append({"comment_id": c, "gpu": gpu, "gpu_vendor": vendor, "api": api, "bw_gbs": bw,
                     "size_gib": size, "depth_b": db, "fa": "fa on", "tps": tps})
    fb = fit_physics(pd.DataFrame(rows), lam_gpu=1e-6, lam_va=1e-6)
    model = {"fallback_v1": fb}

    # Arch-less and depth > 0: no v1.1 terms, so the row is predicted by the embedded v1 block.
    assert v11_terms(None, False, 4096, 4.0) is None
    probe = {"gpu": "g1", "gpu_vendor": "nvidia", "api": "CUDA", "bw_gbs": 400.0, "size_gib": 4.0,
             "fa": "fa on", "depth": 4096, "depth_b": 4096, "moe": False, "arch": None}
    assert predict_pack_v1_1(model, probe) == pytest.approx(predict_physics(fb, probe))
    assert predict_pack_v1_1(model, probe) is not None

    # Arch-less dense depth 0 stays on the v1.1 route with share 1 and no KV.
    share, kv, bpt = v11_terms(None, False, 0, 4.0)
    assert (share, kv) == (1.0, 0.0)
    assert bpt == pytest.approx(4.0 * GIB)
