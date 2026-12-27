"""Grouped k-fold backtest (folds are whole comments).

Two predictors are scored on each held-out row:
- regression: the fitted log-linear model (fit.py);
- reference scaling: this GPU config's measured llama-7B Q4_0 speed on the same API, scaled by
  model size (size ratio). Scored only on the matching reference test (tg128 / pp512, depth 0)
  and not on the reference model itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from airig_model.fit import fit_kind, predict
from airig_model.prepare import REFERENCE_MODEL_ID, REFERENCE_QUANT, REFERENCE_TOKENS


def _ape_row(group: str, n_eval: int, n_pred: int, apes: np.ndarray) -> dict:
    return {
        "group": group,
        "n_heldout": int(n_eval),
        "n_predicted": int(n_pred),
        "coverage": round(n_pred / n_eval, 3) if n_eval else None,
        "mdape": round(float(np.median(apes)), 4) if len(apes) else None,
        "p90_ape": round(float(np.percentile(apes, 90)), 4) if len(apes) else None,
    }


def _summarise(scored: pd.DataFrame) -> dict:
    """scored has columns: api, test_kind, pred (NaN when not predicted), tps."""
    def table(by: str | None):
        groups = [("overall", scored)] if by is None else list(scored.groupby(by))
        rows = []
        for key, g in groups:
            p = g.dropna(subset=["pred"])
            apes = (np.abs(p["pred"] - p["tps"]) / p["tps"]).values
            label = key if by is None else (f"{by}={key}")
            rows.append(_ape_row(label, len(g), len(p), apes))
        return rows
    return {"overall": table(None)[0], "by_api": table("api"), "by_test_kind": table("test_kind")}


def run_backtest(df: pd.DataFrame, folds: int = 10, seed: int = 0) -> dict:
    data = df[df["usable"] & ~df["is_outlier"]].copy()
    comments = np.array(sorted(data["comment_id"].unique()))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(comments, rng.permutation(len(comments)) % folds))
    data["fold"] = data["comment_id"].map(fold_of)

    reg_parts, ref_parts = [], []
    for f in range(folds):
        train, test = data[data["fold"] != f], data[data["fold"] == f]
        models = {k: fit_kind(train, k) for k in ("tg", "pp")}

        # Regression predictions for the held-out rows of each kind.
        for kind, model in models.items():
            t = test[test["test_kind"] == kind]
            preds = [predict(model, r) for r in t.to_dict("records")]
            reg_parts.append(pd.DataFrame({
                "api": t["api"].values, "test_kind": kind, "tps": t["tps"].values,
                "pred": [np.nan if p is None else p for p in preds],
            }))

        # Reference scaling, built from the training fold only.
        for kind in ("tg", "pp"):
            ref_rows = train[(train["model_id"] == REFERENCE_MODEL_ID) & (train["quant"] == REFERENCE_QUANT)
                             & (train["test_kind"] == kind) & (train["tokens"] == REFERENCE_TOKENS[kind])
                             & (train["depth_b"] == 0)]
            ref = ref_rows.groupby(["gpu_config", "api"]).agg(
                ref_tps=("tps", "median"), ref_gib=("size_gib", "median"))
            t = test[(test["test_kind"] == kind) & (test["tokens"] == REFERENCE_TOKENS[kind])
                     & (test["depth_b"] == 0) & (test["model_id"] != REFERENCE_MODEL_ID)]
            keys = list(zip(t["gpu_config"], t["api"]))
            hit = [ref.loc[k] if k in ref.index else None for k in keys]
            pred = [np.nan if h is None else float(h["ref_tps"]) * float(h["ref_gib"]) / float(s)
                    for h, s in zip(hit, t["size_gib"])]
            ref_parts.append(pd.DataFrame({
                "api": t["api"].values, "test_kind": kind, "tps": t["tps"].values, "pred": pred,
            }))

    reg = _summarise(pd.concat(reg_parts, ignore_index=True))
    ref = _summarise(pd.concat(ref_parts, ignore_index=True))
    return {
        "method": (f"grouped {folds}-fold by comment (seed {seed}); held-out rows exclude outliers; "
                   "MdAPE = median |pred - measured| / measured"),
        "folds": folds,
        "regression": reg,
        "reference_scaling": ref,
    }
