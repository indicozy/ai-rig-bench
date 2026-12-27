"""Robust log-linear speed model, one per test kind.

log(tps) ~ gpu_config + api + depth bucket + fa + log(size / reference size)

Rows are weighted by 1 / (rows from the same comment) and fitted with Huber's M-estimator
(own IRLS; statsmodels RLM was too slow on this design). Categorical reference levels are the most common level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from airig_model.prepare import REFERENCE_GIB

HUBER_C = 1.345


def _wls(X: np.ndarray, y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Weighted least squares via the normal equations (162 columns: much faster than SVD-based lstsq,
    which was ~0.3 s per call under BLAS thread contention)."""
    Xh = X * h[:, None]
    G = X.T @ Xh
    return np.linalg.pinv(G, rcond=1e-10, hermitian=True) @ (Xh.T @ y)  # minimum-norm if rank-deficient


def huber_irls(X: np.ndarray, y: np.ndarray, iters: int = 50, tol: float = 1e-9) -> tuple[np.ndarray, float, int]:
    """Huber M-estimate by iteratively reweighted least squares. Returns (beta, scale, rank).
    X and y are already multiplied by the comment weight's square root. Stops when the largest coefficient
    change is below tol or after iters iterations."""
    X = np.ascontiguousarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rank = int(np.linalg.matrix_rank(X.T @ X))
    ones = np.ones(len(y))
    beta = _wls(X, y, ones)
    scale = 1.0
    for _ in range(iters):
        r = y - X @ beta
        scale = 1.4826 * float(np.median(np.abs(r))) or float(np.std(r)) or 1.0
        u = np.abs(r) / (HUBER_C * scale)
        h = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
        new = _wls(X, y, h)
        change = float(np.max(np.abs(new - beta)))
        beta = new
        if change < tol:
            break
    return beta, scale, rank

CATEGORICAL = ["gpu_config", "api", "depth_b", "fa"]


def fit_kind(df: pd.DataFrame, test_kind: str) -> dict:
    d = df[df["test_kind"] == test_kind].copy()
    d["w"] = 1.0 / d.groupby("comment_id")["comment_id"].transform("size")
    refs = {c: str(d[c].mode().iloc[0]) for c in CATEGORICAL}
    levels = {c: sorted(str(v) for v in d[c].unique() if str(v) != refs[c]) for c in CATEGORICAL}
    cols = {"const": np.ones(len(d)), "log_size": np.log(d["size_gib"].astype(float).values / REFERENCE_GIB)}
    names = ["const", "log_size"]
    for c in CATEGORICAL:
        for lv in levels[c]:
            name = f"{c}={lv}"
            cols[name] = (d[c].astype(str).values == lv).astype(float)
            names.append(name)
    X = np.column_stack([cols[n] for n in names])
    y = np.log(d["tps"].astype(float).values)
    sw = np.sqrt(d["w"].values)
    beta, scale, rank = huber_irls(X * sw[:, None], y * sw)
    coef = dict(zip(names, (float(v) for v in beta)))
    return {
        "test_kind": test_kind,
        "method": "Huber M-estimate (IRLS, c=1.345) on log(tps), weights 1/rows-per-comment",
        "design_columns": len(names),
        "design_rank": rank,
        "intercept": coef.pop("const"),
        "log_size_slope": coef.pop("log_size"),
        "reference_size_gib": REFERENCE_GIB,
        "references": refs,
        "terms": coef,
        "levels": levels,
        "scale_log": float(scale),
        "n_rows": int(len(d)),
        "n_comments": int(d["comment_id"].nunique()),
    }


def predict(model: dict, row: dict) -> float | None:
    """Predicted tps for one row, or None when a categorical level was not seen in training."""
    refs = model["references"]
    logp = model["intercept"] + model["log_size_slope"] * np.log(float(row["size_gib"]) / model["reference_size_gib"])
    for c in CATEGORICAL:
        v = str(row[c])
        if v == refs[c]:
            continue
        if v not in model["levels"][c]:
            return None
        logp += model["terms"][f"{c}={v}"]
    return float(np.exp(logp))
