"""Calibrated intervals: per-tier residual quantiles and out-of-fold coverage of the 80% band."""
import math

import numpy as np
import pandas as pd

from airig_model.physics import INTERVAL_RULE, interval_table

SIGMA = 0.3
Z80 = 1.2815515655446004  # 90th percentile of the standard normal


def _frame(n: int, seed: int, group_col: str, groups: int, moe: bool = False, depth: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    resid = rng.normal(0.0, SIGMA, n)
    pred = np.full(n, 100.0)
    return pd.DataFrame({"tps": pred * np.exp(resid), "p11": pred, "moe": [moe] * n, "depth": [depth] * n,
                         group_col: np.arange(n) % groups})


def test_quantiles_and_coverage_on_normal_residuals():
    cv = _frame(3000, 1, "fold", 10)
    logo = _frame(3000, 2, "gpu", 6)
    table = interval_table(cv, logo)
    assert table["rule"] == INTERVAL_RULE
    for key in ("dense_seen", "dense_unseen"):
        t = table["tiers"][key]
        assert t["n"] == 3000
        assert abs(t["q10"] + Z80 * SIGMA) < 0.03
        assert abs(t["q90"] - Z80 * SIGMA) < 0.03
        assert abs(t["q50"]) < 0.03
        assert 0.75 <= t["coverage80"] <= 0.85
        assert 0.45 <= t["coverage50"] <= 0.55
        assert t["usable"] is True


def test_tier_with_ten_rows_is_not_usable():
    cv = pd.concat([_frame(3000, 3, "fold", 10), _frame(10, 4, "fold", 10, moe=True)], ignore_index=True)
    logo = _frame(3000, 5, "gpu", 6)
    table = interval_table(cv, logo)
    moe = table["tiers"]["moe_seen"]
    assert moe["n"] == 10
    assert moe["usable"] is False
    assert table["tiers"]["dense_seen"]["usable"] is True


def test_depth_tier_is_separate_from_dense():
    cv = pd.concat([_frame(2000, 6, "fold", 10), _frame(500, 7, "fold", 10, depth=2)], ignore_index=True)
    logo = _frame(2000, 8, "gpu", 4)
    table = interval_table(cv, logo)
    assert table["tiers"]["dense_seen"]["n"] == 2000
    assert table["tiers"]["depth_seen"]["n"] == 500
    assert table["tiers"]["depth_unseen"]["n"] == 2000  # no depth rows in logo: pooled tier is the dense rows only
    assert table["tiers"]["depth_unseen"]["pooled_from"] == "dense_unseen"
    assert table["tiers"]["depth_unseen"]["subset_coverage80"] is None
    assert table["tiers"]["depth_unseen"]["usable"] is False
    assert math.isfinite(table["tiers"]["depth_seen"]["q50"])


def test_depth_tier_pools_with_dense_when_alone_is_thin():
    cv = pd.concat([_frame(2000, 9, "fold", 10), _frame(22, 10, "fold", 10, depth=2)], ignore_index=True)
    logo = pd.concat([_frame(2000, 11, "gpu", 6), _frame(22, 12, "gpu", 6, depth=2)], ignore_index=True)
    table = interval_table(cv, logo)
    for seen in ("seen", "unseen"):
        d = table["tiers"][f"depth_{seen}"]
        assert d["pooled_from"] == f"dense_{seen}"
        assert d["n"] == 2022
        assert d["subset_n"] == 22
        assert d["usable"] is True
        assert 0.72 <= d["coverage80"] <= 0.88
        assert d["subset_coverage80"] >= 0.65
        assert abs(d["q10"] + Z80 * SIGMA) < 0.03
        assert abs(d["q90"] - Z80 * SIGMA) < 0.03
        assert "pooled_from" not in table["tiers"][f"dense_{seen}"]


def test_pooled_depth_tier_not_usable_when_depth_rows_are_shifted():
    cv = pd.concat([_frame(2000, 13, "fold", 10), _frame(40, 14, "fold", 10, depth=2)], ignore_index=True)
    cv.loc[cv["depth"] > 0, "tps"] *= 3.0  # thin depth rows sit far above the band of the dense rows
    logo = _frame(2000, 15, "gpu", 6)
    table = interval_table(cv, logo)
    d = table["tiers"]["depth_seen"]
    assert d["pooled_from"] == "dense_seen"
    assert d["subset_n"] == 40
    assert d["subset_coverage80"] < 0.65
    assert d["usable"] is False


def test_pooled_depth_tier_not_usable_below_min_rows():
    cv = pd.concat([_frame(30, 16, "fold", 10), _frame(10, 17, "fold", 10, depth=2)], ignore_index=True)
    logo = _frame(30, 18, "gpu", 6)
    table = interval_table(cv, logo)
    d = table["tiers"]["depth_seen"]
    assert d["pooled_from"] == "dense_seen"
    assert d["n"] == 40
    assert d["usable"] is False
