"""Cells: median speed per (gpu config, api, model, quant, test kind, tokens, depth, fa)."""

from __future__ import annotations

import pandas as pd

CELL_KEYS = ["gpu_config", "api", "model_id", "quant", "test_kind", "tokens", "depth_b", "fa"]
OUTLIER_MIN_N = 4


def mark_outliers(df: pd.DataFrame) -> pd.Series:
    """True for rows outside 1.5 x IQR of their cell. Cells with fewer than 4 rows are not tested."""
    flag = pd.Series(False, index=df.index)
    for _, idx in df.groupby(CELL_KEYS, sort=False).groups.items():
        vals = df.loc[idx, "tps"]
        if len(vals) < OUTLIER_MIN_N:
            continue
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        flag.loc[idx] = (vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)
    return flag


def build_cells(df: pd.DataFrame) -> pd.DataFrame:
    """df must hold usable rows with an `is_outlier` column."""
    kept = df[~df["is_outlier"]]
    rows = []
    for key, g in kept.groupby(CELL_KEYS, sort=True):
        newest = g.sort_values(["created_at", "build_number"], na_position="first").iloc[-1]
        rows.append({
            **dict(zip(CELL_KEYS, key)),
            "tps_median": round(float(g["tps"].median()), 2),
            "tps_p25": round(float(g["tps"].quantile(0.25)), 2),
            "tps_p75": round(float(g["tps"].quantile(0.75)), 2),
            "n_comments": int(g["comment_id"].nunique()),
            "n_rows": int(len(g)),
            "newest_date": str(newest["created_at"])[:10],
            "newest_build": int(newest["build_number"]) if pd.notna(newest["build_number"]) else None,
            "sources": sorted(set(g["source_url"])),
        })
    cells = pd.DataFrame(rows)
    n_out = df.groupby(CELL_KEYS)["is_outlier"].sum()
    if len(cells):
        cells["n_outliers"] = [int(n_out.loc[tuple(r)]) for r in cells[CELL_KEYS].itertuples(index=False)]
    return cells
