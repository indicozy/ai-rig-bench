"""Parity v1.1: every case in crates/rig-pack/tests/parity_v11.json re-predicted with the Python predictor."""
import json
import math
from pathlib import Path

from airig_model.export_parity import build_text_v11, predict_v11

PARITY = Path(__file__).resolve().parents[2] / "crates" / "rig-pack" / "tests" / "parity_v11.json"
TOL = 1e-12


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=TOL, abs_tol=TOL)


def test_parity_file_is_current():
    # Regenerating must give the committed bytes; a stale file means the Rust side reads old numbers.
    assert PARITY.read_text(encoding="utf-8") == build_text_v11()


def test_parity_cases_repredict():
    data = json.loads(PARITY.read_text(encoding="utf-8"))
    pack, cases = data["pack"], data["cases"]
    assert len(cases) >= 18
    assert pack["formula"] == "v1.1" and pack["version"] == "v1"
    routes = set()
    for case in cases:
        i, exp = case["input"], case["expected"]
        got = predict_v11(pack, i["query"], i["spec"], i["arch"], i["type_k"], i["type_v"])
        assert (got is None) == (exp is None), case["name"]
        if exp is None:
            continue
        routes.add(exp["route"])
        assert got["tier"] == exp["tier"] and got["route"] == exp["route"], case["name"]
        for key in ("tps", "low", "high", "bytes_per_token", "active_share", "kv_bytes"):
            assert _close(got[key], exp[key]), (case["name"], key, got[key], exp[key])
    assert routes == {"cell", "v1.1", "fallback"}
