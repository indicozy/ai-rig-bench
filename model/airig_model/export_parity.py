"""Writes crates/rig-pack/tests/parity.json for the Rust reader.

The file holds a self-contained mini-pack (synthetic fixture values, same shape as data/pack/pack-v0.json)
and query cases whose expected answers come from the Python code: canon_gpu / canon_api (resolve.py),
depth_bucket (prepare.py) and predict (fit.py). The lookup, gate and interval rules that the Rust side must
copy are defined here; docs/model/pack-schema.md describes them in prose.

Run: cd model && uv run python -m airig_model.export_parity            (parity.json, parity_v1.json)
     cd model && uv run python -m airig_model.export_parity --formula v1.1  (parity_v11.json)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from airig_model.fit import predict
from airig_model.gpu_match import match_key
from airig_model.physics import predict_pack_v1_1, predict_physics, v11_terms
from airig_model.prepare import REFERENCE_GIB, depth_bucket
from airig_model.resolve import canon_api, canon_gpu

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "crates" / "rig-pack" / "tests" / "parity.json"
OUT_V1 = REPO / "crates" / "rig-pack" / "tests" / "parity_v1.json"
OUT_V11 = REPO / "crates" / "rig-pack" / "tests" / "parity_v11.json"

GIB = 2**30
GATE = 0.35  # hide threshold on max(MdAPE by test kind, MdAPE by api)
DEFAULT_TOKENS = {"tg": 128, "pp": 512}
FIXED_TS = "2026-12-01T00:00:00+00:00"  # fixed so the file is byte-stable


def _cell(gpu, api, model_id, quant, kind, tokens, depth_b, fa, median, p25, p75, n_comments, n_rows,
          newest_date, newest_build=None):
    return {
        "gpu_config": gpu, "api": api, "model_id": model_id, "quant": quant, "test_kind": kind,
        "tokens": tokens, "depth_b": depth_b, "fa": fa,
        "tps_median": median, "tps_p25": p25, "tps_p75": p75,
        "n_comments": n_comments, "n_rows": n_rows, "newest_date": newest_date,
        "newest_build": newest_build,
        "sources": [f"https://example.invalid/fixture/{gpu.replace(' ', '-')}-{api}-{model_id}-{kind}-{fa}"],
        "n_outliers": 0,
    }


def _coef(kind, intercept, slope, terms, levels):
    refs = {"gpu_config": "RX 7900 XTX", "api": "CUDA", "depth_b": "0", "fa": "1"}
    return {
        "test_kind": kind,
        "method": "fixture: Huber M-estimate (IRLS, c=1.345) on log(tps), weights 1/rows-per-comment",
        "design_columns": 1 + 1 + sum(len(v) for v in levels.values()),
        "design_rank": 1 + 1 + sum(len(v) for v in levels.values()),
        "intercept": intercept,
        "log_size_slope": slope,
        "reference_size_gib": REFERENCE_GIB,
        "references": refs,
        "scale_log": 0.12,
        "n_rows": 40,
        "n_comments": 20,
        "terms": terms,
        "levels": levels,
    }


def _ape(group, n_heldout, n_predicted, mdape, p90):
    return {"group": group, "n_heldout": n_heldout, "n_predicted": n_predicted,
            "coverage": round(n_predicted / n_heldout, 3) if n_heldout else None,
            "mdape": mdape, "p90_ape": p90}


def build_mini_pack() -> dict:
    cells = [
        # fa 1 and fa 0 for the same key: fa None must pick fa 1
        _cell("RTX 5060 Ti", "CUDA", "llama-7b", "Q4_0", "tg", 128, 0, "1", 94.7, 93.1, 96.2, 3, 5, "2026-10-02", 6101),
        _cell("RTX 5060 Ti", "CUDA", "llama-7b", "Q4_0", "tg", 128, 0, "0", 92.52, 91.0, 93.9, 2, 2, "2026-09-11"),
        _cell("RTX 5060 Ti", "CUDA", "llama-7b", "Q4_0", "pp", 512, 0, "1", 3120.4, 3090.0, 3150.0, 3, 6, "2026-10-02"),
        _cell("RTX 5060 Ti", "CUDA", "llama-7b", "Q4_0", "tg", 128, 4096, "1", 71.3, 70.2, 72.5, 1, 1, "2026-08-30"),
        # only fa 0 exists: fa None falls back to fa 0
        _cell("RX 7900 XTX", "CUDA", "llama-7b", "Q4_0", "tg", 128, 0, "0", 118.0, 116.4, 119.1, 2, 3, "2026-07-14"),
        # only fa unknown exists: fa None falls back to any
        _cell("RTX 5060 Ti", "Vulkan", "llama-7b", "Q4_0", "tg", 128, 0, "unknown", 81.48, 80.1, 82.7, 2, 2, "2026-06-20"),
    ]
    tg_coef = _coef(
        "tg", 4.6, -0.66,
        {"gpu_config=RTX 5060 Ti": 0.12, "api=Vulkan": -0.15, "depth_b=4096": -0.5,
         "fa=0": -0.03, "fa=unknown": -0.1},
        {"gpu_config": ["RTX 5060 Ti"], "api": ["Vulkan"], "depth_b": ["4096"], "fa": ["0", "unknown"]},
    )
    pp_coef = _coef(
        "pp", 7.9, -0.9,
        {"gpu_config=RTX 5060 Ti": 0.2, "api=Vulkan": -0.25, "depth_b=4096": -0.6,
         "fa=0": -0.05, "fa=unknown": -0.12},
        {"gpu_config": ["RTX 5060 Ti"], "api": ["Vulkan"], "depth_b": ["4096"], "fa": ["0", "unknown"]},
    )
    by_kind = [_ape("test_kind=pp", 300, 260, 0.2658, 1.5327), _ape("test_kind=tg", 320, 275, 0.1327, 0.7131)]
    # Vulkan 0.42 is above the gate, CUDA 0.2 is below it.
    by_api = [_ape("api=CUDA", 210, 180, 0.2, 0.9), _ape("api=Vulkan", 150, 120, 0.42, 1.1)]
    overall = _ape("overall", 620, 535, 0.2, 1.2)
    return {
        "version": "v0",
        "generated_at": FIXED_TS,
        "input": {"file": "fixture", "rows": 0, "sha256": None},
        "fixture": True,
        "cells": cells,
        "coefficients": {"tg": tg_coef, "pp": pp_coef},
        "gpus": [
            {"name": "RTX 5060 Ti", "vendor": "NVIDIA", "n_comments": 5, "n_rows": 9, "n_comments_usable": 5},
            {"name": "RX 7900 XTX", "vendor": "AMD", "n_comments": 2, "n_rows": 3, "n_comments_usable": 2},
        ],
        "backtest": {
            "method": "fixture: grouped 10-fold by comment (seed 0); MdAPE = median |pred - measured| / measured",
            "folds": 10,
            "regression": {"overall": overall, "by_api": by_api, "by_test_kind": by_kind},
            "reference_scaling": {"overall": _ape("overall", 620, 300, 0.45, 1.9),
                                  "by_api": [_ape("api=CUDA", 210, 120, 0.4, 1.7)],
                                  "by_test_kind": [_ape("test_kind=tg", 320, 150, 0.4, 1.8),
                                                   _ape("test_kind=pp", 300, 150, 0.5, 2.0)]},
        },
        "resolution": {"unresolved_rows": 0, "unresolved_comments": 0, "drop_reasons": {}},
    }


def _size_label(params_b: float) -> str:
    return f"{params_b:g}".replace(".", "p") + "b"


def query_to_row(q: dict) -> dict:
    """Maps a query (raw nvidia-smi name, backend string, model family/params, bytes) to pack keys."""
    kind = q["test_kind"]
    fa = None if q["fa"] is None else ("1" if q["fa"] else "0")
    return {
        "gpu_config": canon_gpu(q["gpu"]),
        "api": canon_api(q["backend"]),
        "model_id": f"{q['model_family'].lower()}-{_size_label(q['params_b'])}",
        "quant": q["quant"].upper(),
        "test_kind": kind,
        "tokens": q["tokens"] if q["tokens"] is not None else DEFAULT_TOKENS[kind],
        "depth_b": depth_bucket(q["depth"]),
        "fa": fa,
        "size_gib": q["model_bytes"] / GIB,
    }


_FA_PREFERENCE = ("1", "0")


def lookup_cell(pack: dict, row: dict) -> dict | None:
    keys = ("gpu_config", "api", "model_id", "quant", "test_kind", "tokens", "depth_b")
    hits = [c for c in pack["cells"] if all(c[k] == row[k] for k in keys)]
    if row["fa"] is not None:
        exact = [c for c in hits if c["fa"] == row["fa"]]
        return exact[0] if exact else None
    for fa in _FA_PREFERENCE:
        for c in hits:
            if c["fa"] == fa:
                return c
    if not hits:
        return None
    return sorted(hits, key=lambda c: (-c["n_comments"], c["fa"]))[0]


def _mdape(rows: list[dict], group: str) -> float | None:
    for r in rows:
        if r["group"] == group:
            return r["mdape"]
    return None


def predict_query(pack: dict, query: dict) -> dict | None:
    row = query_to_row(query)
    cell = lookup_cell(pack, row)
    if cell is not None:
        return {"tps": cell["tps_median"], "low": cell["tps_p25"], "high": cell["tps_p75"], "tier": "measured"}
    kind = row["test_kind"]
    reg = pack["backtest"]["regression"]
    m_kind = _mdape(reg["by_test_kind"], f"test_kind={kind}")
    m_api = _mdape(reg["by_api"], f"api={row['api']}")
    if m_kind is None or m_api is None or max(m_kind, m_api) > GATE:
        return None
    model_row = dict(row, fa=row["fa"] if row["fa"] is not None else "unknown")
    tps = predict(pack["coefficients"][kind], model_row)
    if tps is None:
        return None
    return {"tps": tps, "low": tps / (1 + m_kind), "high": tps * (1 + m_kind), "tier": "estimated"}


def _q(gpu, backend, family, params_b, model_bytes, quant, kind, depth, fa, tokens=None):
    return {"gpu": gpu, "backend": backend, "model_family": family, "params_b": params_b,
            "model_bytes": model_bytes, "quant": quant, "test_kind": kind, "depth": depth,
            "fa": fa, "tokens": tokens}


LLAMA7_BYTES = round(3.56 * GIB)
LLAMA13_BYTES = round(6.9 * GIB)

QUERIES = [
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True),           # exact cell, fa 1
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None),           # fa None prefers fa 1
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, False),          # exact cell, fa 0
    _q("RX 7900 XTX", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None),           # only fa 0 exists
    _q("RTX 5060 Ti", "Vulkan", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None),         # only fa unknown exists
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "pp", 0, True),           # pp default 512
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True, 256),      # tokens 256: no cell
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 3000, True),        # depth 3000 -> 4096
    _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_BYTES, "Q4_0", "tg", 0, True),         # regression tg
    _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_BYTES, "Q4_0", "pp", 0, True),         # regression pp
    _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_BYTES, "Q4_0", "tg", 4000, True),      # regression, depth 4096
    _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_BYTES, "Q4_0", "tg", 8192, True),      # depth 8192 unseen -> null
    _q("RX 7900 XTX", "CUDA", "llama", 13.0, LLAMA13_BYTES, "Q4_0", "tg", 0, None),         # regression, fa unknown term
    _q("RTX 4090", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True),              # unseen GPU -> null
    _q("RX 7900 XTX", "Vulkan", "llama", 13.0, LLAMA13_BYTES, "Q4_0", "tg", 0, True),       # Vulkan MdAPE 0.42 gated -> null
    _q("RTX 5060 Ti", "Vulkan", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None),         # gate does not apply to cells
    _q("NVIDIA GeForce RTX 5060 Ti", "cuda", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True),  # canonicalised name
    _q("Radeon RX 7900 XTX", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True),    # regression on reference GPU
    _q("RTX 5060 Ti", "RPC,Vulkan", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None),     # backend list -> Vulkan
    _q("RTX 5060 Ti", "CPU", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True),            # CPU not in pack -> null
    _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "pp", 0, None, 2048),     # pp tokens 2048: regression
]


def build_cases(pack: dict) -> list[dict]:
    return [{"query": q, "expected": predict_query(pack, q)} for q in QUERIES]


def build_parity() -> dict:
    pack = build_mini_pack()
    return {"pack": pack, "cases": build_cases(pack)}


def build_text() -> str:
    return json.dumps(build_parity(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# ---------- pack v1: measured, then Near (GPU seen), then Rough (GPU unseen) ----------

# Model constants copied from the real pack-v1 `model` block and backtest (aggregates, no rows).
V1_MODEL = {
    "intercept": -0.580852957611478,
    "log_size_slope": 0.03658335391330539,
    "reference_size_gib": 3.56,
    "references": {"depth_b": "0", "fa": "1"},
    "depth": {"8192": -0.4502803041352907, "16384": -0.09672919637165751},
    "fa": {"0": -0.016566549989743648, "unknown": -0.04316778873435394},
}
V1_MDAPE_CV10 = 0.119  # Near interval
V1_MDAPE_LOGO = 0.1831  # Rough interval
GPU_A, GPU_B, GPU_C = "fixture-gpu-a", "fixture-gpu-b", "fixture-gpu-c"


def _ape_v1(mdape):
    return {"group": "", "n_heldout": 620, "n_predicted": 615, "coverage": 0.992, "mdape": mdape,
            "p90_ape": 0.37}


def build_mini_pack_v1() -> dict:
    flat = [
        _cell(GPU_A, "CUDA", "llama-7b", "Q4_0", "tg", 128, 0, "1", 94.7, 93.1, 96.2, 3, 5, "2026-10-02", 6101),
        _cell(GPU_A, "CUDA", "llama-7b", "Q4_0", "tg", 128, 0, "0", 92.52, 91.0, 93.9, 2, 2, "2026-09-11"),
        _cell(GPU_A, "CUDA", "llama-7b", "Q4_0", "pp", 512, 0, "1", 3120.4, 3090.0, 3150.0, 3, 6, "2026-10-02"),
        _cell(GPU_A, "Vulkan", "llama-7b", "Q4_0", "tg", 128, 0, "unknown", 81.48, 80.1, 82.7, 2, 2, "2026-06-20"),
        _cell(GPU_B, "ROCm", "llama-7b", "Q4_0", "pp", 512, 0, "1", 1400.0, 1390.0, 1410.0, 2, 3, "2026-07-14"),
    ]
    cells: dict[str, list] = {}
    for c in flat:
        cells.setdefault(c.pop("gpu_config"), []).append(c)
    return {
        "version": "v1",
        "generated_at": FIXED_TS,
        "input": {"file": "fixture", "rows": 0, "sha256": None},
        "fixture": True,
        "model": dict(V1_MODEL),
        "vendor_api_means": {
            "nvidia|CUDA": {"efficiency_mean": 0.5612, "rows": 120},
            "nvidia|Vulkan": {"efficiency_mean": 0.4731, "rows": 30},
            "amd|ROCm": {"efficiency_mean": 0.5352, "rows": 40},
        },
        "gpus": [
            {"canonical_id": GPU_A, "name": "Fixture GPU A", "vendor": "nvidia", "vram_gb": 8.0,
             "bandwidth_gbs": 448.0, "n": 9, "efficiency_term": 0.12},
            {"canonical_id": GPU_B, "name": "Fixture GPU B", "vendor": "amd", "vram_gb": 24.0,
             "bandwidth_gbs": 960.0, "n": 4, "efficiency_term": -0.2},
            {"canonical_id": GPU_C, "name": "Fixture GPU C", "vendor": "nvidia", "vram_gb": 12.0,
             "bandwidth_gbs": 360.0, "n": 0, "efficiency_term": None},
        ],
        "aliases": {"fixturegpua": GPU_A, "rtx5060ti": GPU_A, "fixturegpub": GPU_B,
                    "rx7900xtx": GPU_B, "radeonrx7900xtx": GPU_B, "fixturegpuc": GPU_C},
        "cells": cells,
        "backtest": {
            "folds": 10,
            "cv10": {"overall": {"pred1": _ape_v1(V1_MDAPE_CV10)}},
            "logo": {"overall": {"pred1": _ape_v1(V1_MDAPE_LOGO)}},
        },
    }


def _physics_model_v1(pack: dict) -> dict:
    """The regression in the form predict_physics reads: vendor|api and per-GPU log terms."""
    m = dict(pack["model"])
    m["va"] = {k: math.log(v["efficiency_mean"]) - m["intercept"] for k, v in pack["vendor_api_means"].items()}
    m["gpu"] = {g["canonical_id"]: g["efficiency_term"] for g in pack["gpus"] if g["efficiency_term"] is not None}
    return m


def predict_v1(pack: dict, query: dict, spec: dict | None) -> dict | None:
    """Hybrid rule: measured cell, then Near (GPU seen with a term), then Rough (GPU unseen, catalog bw)."""
    row = query_to_row(query)
    cid = pack["aliases"].get(match_key(query["gpu"]))
    if cid is not None:
        cells = [dict(c, gpu_config=cid) for c in pack["cells"].get(cid, [])]
        cell = lookup_cell({"cells": cells}, dict(row, gpu_config=cid))
        if cell is not None:
            return {"tps": cell["tps_median"], "low": cell["tps_p25"], "high": cell["tps_p75"], "tier": "measured"}
    if spec is None:
        return None
    term = next((g["efficiency_term"] for g in pack["gpus"] if g["canonical_id"] == cid), None) if cid else None
    seen = term is not None
    m = V1_MDAPE_CV10 if seen else V1_MDAPE_LOGO
    if m > GATE:
        return None
    phys = {
        "gpu": cid if seen else None,
        "gpu_vendor": spec["vendor"].lower(),
        "api": row["api"],
        "depth_b": row["depth_b"],
        "fa": row["fa"] if row["fa"] is not None else "unknown",
        "size_gib": row["size_gib"],
        "bw_gbs": spec["bandwidth_gbs"],
    }
    tps = predict_physics(_physics_model_v1(pack), phys)
    if tps is None:
        return None
    return {"tps": tps, "low": tps / (1 + m), "high": tps * (1 + m), "tier": "near" if seen else "rough"}


def _spec(name, bw, vendor="nvidia"):
    return {"name": name, "vendor": vendor, "bandwidth_gbs": bw}


SPEC_A = _spec("NVIDIA GeForce RTX 5060 Ti", 448.0)
SPEC_B = _spec("Radeon RX 7900 XTX", 960.0, "amd")
SPEC_X = _spec("NVIDIA GeForce RTX 4090", 1008.0)
SPEC_C = _spec("Fixture GPU C", 360.0)
LLAMA13 = round(6.9 * GIB)

V1_QUERIES = [
    # measured cells (no spec needed)
    (_q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, False), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "pp", 0, None), SPEC_A),
    (_q("RTX 5060 Ti", "Vulkan", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None), SPEC_A),
    (_q("NVIDIA GeForce RTX 5060 Ti", "cuda", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_A),
    (_q("Radeon RX 7900 XTX", "ROCm", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "pp", 0, True), SPEC_B),
    (_q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), None),
    # Near: GPU seen, own term
    (_q("nvidia geforce rtx 5060ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 0, True), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 0, None), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "pp", 0, False), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True, 256), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 8192, True), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 16000, True), SPEC_A),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 4000, True), SPEC_A),
    (_q("Radeon RX 7900 XTX", "ROCm", "llama", 13.0, LLAMA13, "Q4_0", "tg", 0, None), SPEC_B),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 0, True), None),
    # Rough: GPU unseen (no alias, or alias with a null term)
    (_q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_X),
    (_q("NVIDIA GeForce RTX 4090", "Vulkan", "llama", 13.0, LLAMA13, "Q4_0", "pp", 0, None), SPEC_X),
    (_q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 8192, None), SPEC_X),
    (_q("Fixture GPU C", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None), SPEC_C),
    # null: unknown vendor, unknown API, no spec for an unseen GPU, unseen depth level
    (_q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True),
     _spec("Intel Arc", 448.0, "intel")),
    (_q("NVIDIA GeForce RTX 4090", "CPU", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_X),
    (_q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), None),
    (_q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13, "Q4_0", "tg", 4000, True), SPEC_A),
]


def build_cases_v1(pack: dict) -> list[dict]:
    return [{"query": q, "spec": s, "expected": predict_v1(pack, q, s)} for q, s in V1_QUERIES]


def build_parity_v1() -> dict:
    pack = build_mini_pack_v1()
    return {"pack": pack, "cases": build_cases_v1(pack)}


def build_text_v1() -> str:
    return json.dumps(build_parity_v1(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# ---- v1.1: pack "formula": "v1.1" (pack "version" stays "v1") ----
# Routing, tiers and gate are described in docs/model/pack-schema.md ("## v1.1").
V11_MODEL = {
    "intercept": -0.4894130665802213,
    "log_size_slope": 0.08645735935427341,
    "moe_multiplier": 0.3224595009532036,
    "reference_size_gib": 3.56,
    "references": {"fa": "1"},
    "fa": {"0": -0.016301571727517603, "unknown": -0.02108836980353468},
}
V11_GPU_TERMS = {GPU_A: 0.09, GPU_B: -0.15}  # v1.1 per-GPU terms; differ from the fallback_v1 terms on purpose
V11_MDAPE_CV10 = 0.1268  # v1.1 Near interval
V11_MDAPE_LOGO = 0.1845  # v1.1 Rough interval
V11_MOE_MDAPE_CV10 = 0.3407  # v1.1 cv10 MdAPE on MoE rows: the Rough interval for every MoE row (pack "moe_mdape")
V1_MDAPE_FB_CV10 = 0.1275  # fallback_v1 rows use the v1 MdAPEs
V1_MDAPE_FB_LOGO = 0.1909

ARCH_DENSE = {"num_hidden_layers": 40, "num_key_value_heads": 8, "head_dim": 128, "params_b": 13.0}
ARCH_SWA = {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 256, "params_b": 12.0,
            "sliding_window": 1024, "layer_types_count": {"full_attention": 6, "sliding_attention": 30}}
ARCH_SWA_NO_LT = {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 256, "params_b": 12.0,
                  "sliding_window": 1024}
ARCH_MOE_ACTIVE = {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128, "params_b": 30.0,
                   "active_params_b": 3.0, "num_experts": 128, "num_experts_per_tok": 8}
ARCH_MOE_SHAPE = {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128, "params_b": 30.0,
                  "num_experts": 128, "num_experts_per_tok": 8, "hidden_size": 2048,
                  "moe_intermediate_size": 768}
ARCH_MOE_NO_SOURCE = {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128, "params_b": 30.0,
                      "num_experts": 128, "num_experts_per_tok": 8}
ARCH_HEAD_DIM_NULL = {"num_hidden_layers": 40, "num_key_value_heads": 8, "head_dim": None, "params_b": 13.0}
LLAMA13_GIB_BYTES = round(6.9 * GIB)
MOE30_BYTES = round(17.0 * GIB)
# moe_bytes (GGUF header split): share = (dense + expert * k/n) / file_bytes, and it wins over active_params_b
MOE_BYTES_A = {"dense_bytes": round(2.0 * GIB), "expert_bytes": MOE30_BYTES - round(2.0 * GIB),
               "file_bytes": MOE30_BYTES}  # quant file == query size: scale 1
MOE_BYTES_B = {"dense_bytes": round(2.0 * GIB), "expert_bytes": MOE30_BYTES - round(2.0 * GIB),
               "file_bytes": round(20.0 * GIB)}  # other quant file size: share = 2.94 GiB / 20 GiB
ARCH_MOE_BYTES_A = {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128, "params_b": 30.0,
                    "active_params_b": 3.0, "num_experts": 128, "num_experts_per_tok": 8, "moe_bytes": MOE_BYTES_A}
ARCH_MOE_BYTES_B = dict(ARCH_MOE_BYTES_A, moe_bytes=MOE_BYTES_B)


def build_mini_pack_v11() -> dict:
    base = build_mini_pack_v1()
    gpus = [dict(g, efficiency_term=V11_GPU_TERMS.get(g["canonical_id"], g["efficiency_term"])) for g in base["gpus"]]
    return {
        "version": "v1",
        "formula": "v1.1",
        "generated_at": FIXED_TS,
        "input": {"file": "fixture", "rows": 0, "sha256": None},
        "fixture": True,
        "moe_mdape": V11_MOE_MDAPE_CV10,
        "model": {**V11_MODEL, "fallback_v1": _physics_model_v1(base)},  # real layout: model.fallback_v1
        "vendor_api_means": base["vendor_api_means"],
        "gpus": gpus,
        "aliases": base["aliases"],
        "cells": base["cells"],
        "backtest": {
            "folds": 10,
            "cv10": {"all": {"v1_1": {"mdape": V11_MDAPE_CV10}, "v1": {"mdape": V1_MDAPE_FB_CV10}}},
            "logo": {"all": {"v1_1": {"mdape": V11_MDAPE_LOGO}, "v1": {"mdape": V1_MDAPE_FB_LOGO}}},
        },
    }


def v11_model(pack: dict) -> dict:
    """The v1.1 model as the Rust reader derives it: va = ln(vendor|api mean) - intercept; gpu = v1.1 log terms."""
    m = dict(pack["model"])
    m["va"] = {k: math.log(v["efficiency_mean"]) - m["intercept"] for k, v in pack["vendor_api_means"].items()}
    m["gpu"] = {g["canonical_id"]: g["efficiency_term"] for g in pack["gpus"] if g["efficiency_term"] is not None}
    return m


def predict_v11(pack: dict, query: dict, spec: dict | None, arch: dict | None = None,
                type_k: str | None = None, type_v: str | None = None) -> dict | None:
    """Measured cell, then the v1.1 route (or the fallback_v1 route), then the gate. Tier: Measured | Near | Rough.
    MoE rows are always Rough, with the interval from pack["moe_mdape"]; the 35% gate does not apply to them."""
    row = query_to_row(query)
    cid = pack["aliases"].get(match_key(query["gpu"]))
    if cid is not None:
        cells = [dict(c, gpu_config=cid) for c in pack["cells"].get(cid, [])]
        cell = lookup_cell({"cells": cells}, dict(row, gpu_config=cid))
        if cell is not None:
            return {"tps": cell["tps_median"], "low": cell["tps_p25"], "high": cell["tps_p75"], "tier": "measured",
                    "route": "cell", "bytes_per_token": None, "active_share": None, "kv_bytes": None}
    if spec is None:
        return None
    term = next((g["efficiency_term"] for g in pack["gpus"] if g["canonical_id"] == cid), None) if cid else None
    seen = term is not None
    moe = bool(query["moe"])
    size_gib = row["size_gib"]
    terms = v11_terms(arch, moe, query["depth"], size_gib, type_k, type_v)
    route = "v1.1" if terms is not None else "fallback"
    if moe:
        m = pack["moe_mdape"]
    else:
        if route == "v1.1":
            m = V11_MDAPE_CV10 if seen else V11_MDAPE_LOGO
        else:
            m = V1_MDAPE_FB_CV10 if seen else V1_MDAPE_FB_LOGO
        if m > GATE:
            return None
    phys = {
        "gpu": cid if seen else None,
        "gpu_vendor": spec["vendor"].lower(),
        "api": row["api"],
        "depth": query["depth"],
        "depth_b": row["depth_b"],
        "fa": row["fa"] if row["fa"] is not None else "unknown",
        "size_gib": size_gib,
        "bw_gbs": spec["bandwidth_gbs"],
        "moe": moe,
        "arch": arch,
        "type_k": type_k,
        "type_v": type_v,
    }
    tps = predict_pack_v1_1(v11_model(pack), phys)
    if tps is None:
        return None
    tier = "rough" if moe or not seen else "near"
    return {"tps": tps, "low": tps / (1 + m), "high": tps * (1 + m), "tier": tier,
            "route": route,
            "bytes_per_token": terms[2] if terms else None,
            "active_share": terms[0] if terms else None,
            "kv_bytes": terms[1] if terms else None}


def _v11(name, q, spec, arch=None, type_k=None, type_v=None, moe=False):
    return {"name": name, "query": dict(q, moe=moe), "spec": spec, "arch": arch, "type_k": type_k, "type_v": type_v}


V11_CASES = [
    # measured cells (no arch needed)
    _v11("measured_fa1_tg", _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_A),
    _v11("measured_fa_none_tg", _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None), SPEC_A),
    _v11("measured_pp_rocm_amd", _q("Radeon RX 7900 XTX", "ROCm", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "pp", 0, True), SPEC_B),
    _v11("measured_canonical_name", _q("NVIDIA GeForce RTX 5060 Ti", "cuda", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_A),
    # Near: GPU seen, v1.1 route
    _v11("near_dense_d0_archless", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 0, True), SPEC_A),
    _v11("near_dense_d0_fa_none_pp", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "pp", 0, None), SPEC_A),
    _v11("near_dense_d0_fa0", _q("RTX 5060 Ti", "Vulkan", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 0, False), SPEC_A),
    _v11("near_amd_rocm_d0", _q("Radeon RX 7900 XTX", "ROCm", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 0, None), SPEC_B),
    _v11("near_arch_d4096", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 4096, True), SPEC_A, ARCH_DENSE),
    _v11("near_arch_d16000", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 16000, True), SPEC_A, ARCH_DENSE),
    _v11("near_swa_d4096_above_window", _q("RTX 5060 Ti", "CUDA", "gemma", 12.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 4096, True), SPEC_A, ARCH_SWA),
    _v11("near_swa_d512_below_window", _q("RTX 5060 Ti", "CUDA", "gemma", 12.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 512, True), SPEC_A, ARCH_SWA),
    _v11("near_swa_no_layer_types", _q("RTX 5060 Ti", "CUDA", "gemma", 12.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 4096, True), SPEC_A, ARCH_SWA_NO_LT),
    _v11("near_kv_q8_d4096", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 4096, True), SPEC_A, ARCH_DENSE, "q8_0", "q8_0"),
    # MoE rows: Rough on any GPU (interval from moe_mdape, no gate)
    _v11("rough_moe_active_params", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 0, True), SPEC_A, ARCH_MOE_ACTIVE, moe=True),
    _v11("rough_moe_shape_share_d2048", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 2048, True), SPEC_A, ARCH_MOE_SHAPE, moe=True),
    _v11("rough_moe_bytes_d0", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 0, True), SPEC_A, ARCH_MOE_BYTES_A, moe=True),
    _v11("rough_moe_bytes_d4096", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 4096, True), SPEC_A, ARCH_MOE_BYTES_A, moe=True),
    _v11("rough_moe_bytes_other_quant_size_d0", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 0, True), SPEC_A, ARCH_MOE_BYTES_B, moe=True),
    _v11("rough_fallback_moe_arch_missing", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 0, True), SPEC_A, None, moe=True),
    _v11("near_fallback_arch_none_d8192", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 8192, True), SPEC_A),
    _v11("near_fallback_archless_d8192_llama7", _q("RTX 5060 Ti", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 8192, True), SPEC_A),
    _v11("near_fallback_head_dim_null_d8192", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 8192, True), SPEC_A, ARCH_HEAD_DIM_NULL),
    _v11("rough_fallback_moe_no_source", _q("RTX 5060 Ti", "CUDA", "qwen", 30.0, MOE30_BYTES, "Q4_K_M", "tg", 0, True), SPEC_A, ARCH_MOE_NO_SOURCE, moe=True),
    _v11("near_fallback_depth_bucket_absent", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 32768, True), SPEC_A),
    _v11("near_fallback_depth_snap_d4096", _q("RTX 5060 Ti", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 4096, True), SPEC_A),
    # Rough: GPU unseen (no alias, or alias with a null term)
    _v11("rough_dense_d0", _q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 0, True), SPEC_X),
    _v11("rough_arch_d8192_vulkan", _q("NVIDIA GeForce RTX 4090", "Vulkan", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "pp", 8192, None), SPEC_X, ARCH_DENSE),
    _v11("rough_fallback_arch_none_d8192", _q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 8192, True), SPEC_X),
    _v11("rough_null_term_gpu_c", _q("Fixture GPU C", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, None), SPEC_C),
    # null: no spec for an unseen GPU, unknown vendor, unknown API
    _v11("null_unseen_gpu_no_spec", _q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 13.0, LLAMA13_GIB_BYTES, "Q4_0", "tg", 0, True), None),
    _v11("null_unknown_vendor", _q("NVIDIA GeForce RTX 4090", "CUDA", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), _spec("Intel Arc", 448.0, "intel")),
    _v11("null_unknown_api", _q("NVIDIA GeForce RTX 4090", "CPU", "llama", 7.0, LLAMA7_BYTES, "Q4_0", "tg", 0, True), SPEC_X),
]


def build_cases_v11(pack: dict) -> list[dict]:
    out = []
    for c in V11_CASES:
        got = predict_v11(pack, c["query"], c["spec"], c["arch"], c["type_k"], c["type_v"])
        out.append({"name": c["name"],
                    "input": {"query": c["query"], "spec": c["spec"], "arch": c["arch"],
                              "type_k": c["type_k"], "type_v": c["type_v"]},
                    "expected": got})
    return out


def build_parity_v11() -> dict:
    pack = build_mini_pack_v11()
    return {"pack": pack, "cases": build_cases_v11(pack)}


def build_text_v11() -> str:
    return json.dumps(build_parity_v11(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the Rust parity files.")
    ap.add_argument("--formula", choices=["v1", "v1.1"], default="v1",
                    help="v1: parity.json + parity_v1.json (default). v1.1: parity_v11.json only.")
    args = ap.parse_args(argv)
    if args.formula == "v1.1":
        OUT_V11.parent.mkdir(parents=True, exist_ok=True)
        OUT_V11.write_text(build_text_v11(), encoding="utf-8")
        print(f"wrote {OUT_V11} ({len(V11_CASES)} cases)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build_text(), encoding="utf-8")
    print(f"wrote {OUT} ({len(QUERIES)} cases)")
    OUT_V1.write_text(build_text_v1(), encoding="utf-8")
    print(f"wrote {OUT_V1} ({len(V1_QUERIES)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
