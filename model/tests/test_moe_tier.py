"""v1.1 tiers: MoE rows are always Rough with the interval from pack["moe_mdape"]; dense seen GPUs stay Near."""
import copy
import math

from airig_model.export_parity import (GATE, V11_CASES, V11_MDAPE_CV10, V11_MOE_MDAPE_CV10, build_mini_pack_v11,
                                       predict_v11)

CASES = {c["name"]: c for c in V11_CASES}


def _predict(pack, name):
    c = CASES[name]
    return predict_v11(pack, c["query"], c["spec"], c["arch"], c["type_k"], c["type_v"])


def test_moe_seen_gpu_is_rough_with_moe_interval():
    pack = build_mini_pack_v11()
    for name in ("rough_moe_active_params", "rough_moe_shape_share_d2048",
                 "rough_fallback_moe_arch_missing", "rough_fallback_moe_no_source"):
        got = _predict(pack, name)
        assert got is not None and got["tier"] == "rough", name
        assert math.isclose(got["high"] / got["tps"], 1 + V11_MOE_MDAPE_CV10, rel_tol=1e-12), name
        assert math.isclose(got["tps"] / got["low"], 1 + V11_MOE_MDAPE_CV10, rel_tol=1e-12), name


def test_moe_interval_comes_from_pack_field():
    pack = build_mini_pack_v11()
    pack["moe_mdape"] = 0.9  # above GATE: MoE must still be shown, as Rough
    assert pack["moe_mdape"] > GATE
    got = _predict(pack, "rough_moe_active_params")
    assert got is not None and got["tier"] == "rough"
    assert math.isclose(got["high"] / got["tps"], 1.9, rel_tol=1e-12)


def test_dense_seen_gpu_stays_near():
    pack = build_mini_pack_v11()
    got = _predict(pack, "near_dense_d0_archless")
    assert got["tier"] == "near" and got["route"] == "v1.1"
    assert math.isclose(got["high"] / got["tps"], 1 + V11_MDAPE_CV10, rel_tol=1e-12)


def test_measured_cell_still_wins_for_moe_query():
    pack = build_mini_pack_v11()
    q = dict(CASES["measured_fa1_tg"]["query"], moe=True)
    got = predict_v11(pack, q, CASES["measured_fa1_tg"]["spec"])
    assert got["tier"] == "measured" and got["route"] == "cell"


def test_real_pack_moe_mdape_matches_exporter_constant():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "data" / "pack" / "pack-v1.1.json"
    if not path.exists():
        return
    pack = json.loads(path.read_text(encoding="utf-8"))
    assert pack["moe_mdape"] == V11_MOE_MDAPE_CV10
    assert pack["moe_mdape"] == pack["backtest"]["cv10"]["moe"]["v1_1"]["mdape"]
