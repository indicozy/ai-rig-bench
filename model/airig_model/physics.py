"""Pack v1: catalog-resolved GPUs and a bandwidth-normalised generation (tg) speed model.

Target (dense models, tg): efficiency = tps * bytes_per_token / (bandwidth_gbs * 1e9), with
bytes_per_token = model file bytes (size_gib * 2^30). log(efficiency) is fitted with
  log eff = intercept + log_size term + depth bucket + fa + vendor|api mean + gpu term
The gpu term is ridge-shrunk toward 0, i.e. toward its vendor|api mean (random-effect-like).
An unseen GPU is predicted at its vendor|api mean efficiency times its catalog bandwidth / bytes.

Sanity filters (D19) run on the input rows before cells, fits and backtests:
  (a) tg efficiency > 1.0 (faster than memory bandwidth allows) -> ignored
  (b) pp 2 * params * tps > PP_FP16_CEILING * fp16 TFLOPS -> ignored (see PP_FP16_CEILING)
  (c) tps <= 0, NaN, or tps_stddev > tps_mean -> ignored
  (d) GPU resolved without catalog bandwidth (or fp16) -> kept, flagged "unchecked"
MoE rows are not checked against either ceiling (active parameters are not in the row); flagged.
"""

from __future__ import annotations

import hashlib
import datetime as dt
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from airig_model.arch import active_share, kv_bytes_per_token, load_archs, resolve_arch
from airig_model.backtest import _ape_row
from airig_model.catalog_ids import catalog_hf_ids, catalog_model_ids
from airig_model.cells import build_cells, mark_outliers
from airig_model.engine_factors import build_engine_factors
from airig_model.fit import fit_kind, predict
from airig_model.fit import fit_kind as v0_fit  # v0 regression, refitted on the same rows
from airig_model.gpu_match import Matcher, load_catalog, match_key
from airig_model.issue_rows import load_issue_rows
from airig_model.prepare import REFERENCE_GIB, load_rows, prepare
from airig_model.resolve import Resolution, resolve_gpu_v1
from airig_model.seed import SEED_COMMENT_ID, SEED_SOURCE, load_seed

GIB = 2 ** 30
LAMBDA_GPU = 2.0
# The catalog fp16_tflops (Wikipedia) is mostly the shader (non-tensor) FP16 rate. llama.cpp prompt
# processing runs on tensor cores (NVIDIA), WMMA (AMD RDNA3+) or XMX (Intel), which are several times
# faster, so pp above the shader rate is expected, not an error. The catalog has no tensor column, so
# the pp rule only fires when the tps-implied rate exceeds 4x the catalog value.
PP_FP16_CEILING = 4.0
LAMBDA_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
LAMBDA_VA = 1.0
LARGE_GIB = 10.0
MAX_PACK_BYTES = 1_500_000
MOE_RE = re.compile(r"moe|\d+(?:\.\d+)?\s*b[-_. ]?a\d+(?:\.\d+)?\s*b", re.I)
SANITY_REASONS = ("tg_over_bandwidth", "pp_over_fp16", "bad_tps")
# Approved GitHub-issue rows in the v1.1 fit: off. 10-fold CV MdAPE without / with the 7 rows (all RTX 5090): all 0.1291 / 0.1304,
# dense depth0 0.1242 / 0.1252, MoE 0.3407 / 0.3279.
ISSUE_ROWS_DEFAULT = False


# ---------- transform ----------

def efficiency(tps, size_gib, bw_gbs):
    """tps * bytes_per_token / (bandwidth * 1e9). Works on scalars and arrays."""
    return np.asarray(tps, dtype=float) * (np.asarray(size_gib, dtype=float) * GIB) / (np.asarray(bw_gbs, dtype=float) * 1e9)


def tps_from_efficiency(eff, size_gib, bw_gbs):
    return np.asarray(eff, dtype=float) * (np.asarray(bw_gbs, dtype=float) * 1e9) / (np.asarray(size_gib, dtype=float) * GIB)


def is_moe(model_raw) -> bool:
    return bool(model_raw) and bool(MOE_RE.search(str(model_raw)))


def _row_moe(row: dict) -> bool:
    """Seed rows carry the MoE flag from catalog/models.json; corpus rows fall back to MOE_RE."""
    return bool(row["moe"]) if "moe" in row else is_moe(row.get("model"))


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def sanity(row: dict, test_kind: str, bw, fp16, size_gib: float) -> tuple[str | None, str | None, float | None]:
    """Return (ignore_reason, flag, ratio). ratio is the ceiling ratio when one was computed."""
    tps = row.get("tps_mean")
    sd = row.get("tps_stddev")
    if _nan(tps) or tps <= 0 or (not _nan(sd) and sd > tps):
        return "bad_tps", None, None
    moe = _row_moe(row)
    if test_kind == "tg":
        if bw is None or _nan(bw):
            return None, "unchecked", None
        if moe:
            return None, "moe_unchecked", None
        ratio = float(tps) * (float(size_gib) * GIB) / (float(bw) * 1e9)
        return ("tg_over_bandwidth" if ratio > 1.0 else None), None, ratio
    if test_kind == "pp":
        params = row.get("params_b")
        if fp16 is None or _nan(fp16) or params is None or _nan(params):
            return None, "unchecked", None
        if moe:
            return None, "moe_unchecked", None
        ratio = float(tps) * 2.0 * float(params) * 1e9 / (float(fp16) * 1e12)
        return ("pp_over_fp16" if ratio > PP_FP16_CEILING else None), None, ratio
    return None, None, None


# ---------- data ----------

def prepare_v1(raw: list[dict], matcher: Matcher, catalog: dict[str, dict]) -> pd.DataFrame:
    """v0 row fields, with the GPU re-resolved to canonical ids and the D19 sanity filters applied."""
    df = prepare(raw)
    df["v0_gpu_config"] = df["gpu_config"]
    gpu_, cfg, rule, ndev, vend, bw, fp16, flag, ratio, reason = ([] for _ in range(10))
    for r, row in zip(raw, df.itertuples(index=False)):
        res = resolve_gpu_v1(r.get("backend"), r.get("dev"), r.get("sm"), r.get("hardware_mentions"), matcher)
        if res.gpu is None and row.resolve_rule == "llm":
            # Comment-level GPU from the LLM gate (prepare.py); the v1 matcher found nothing for it.
            res = Resolution(row.gpu, row.gpu_config, "llm", row.n_devices, res.api)
        entry = catalog.get(res.gpu) if res.gpu else None
        gpu_.append(res.gpu)
        cfg.append(res.gpu_config)
        rule.append(res.rule)
        ndev.append(res.n_devices)
        vend.append(entry["vendor"] if entry else None)
        bw.append(entry.get("bandwidth_gbs") if entry else None)
        fp16.append(entry.get("fp16_tflops") if entry else None)
        why, fl, rat = None, None, None
        if res.gpu_config is None:
            why = "unresolved_gpu"
        elif res.gpu_config == "CPU":
            why = "cpu"
        elif res.api is None:
            why = "no_backend"
        elif row.model_id is None:
            why = "no_model"
        elif row.quant is None:
            why = "no_quant"
        elif row.size_gib is None or _nan(row.size_gib):
            why = "no_size"
        elif r.get("tps_mean") is None:
            why = "no_tps"
        else:
            why, fl, rat = sanity(r, row.test_kind, entry.get("bandwidth_gbs") if entry else None,
                                  entry.get("fp16_tflops") if entry else None, row.size_gib)
            if why is not None:
                why = "sanity:" + why
        flag.append(fl)
        ratio.append(rat)
        reason.append(why)
    df["gpu"] = gpu_
    df["gpu_config"] = cfg
    df["resolve_rule"] = rule
    df["n_devices"] = ndev
    df["gpu_vendor"] = vend
    df["bw_gbs"] = bw
    df["fp16_tflops"] = fp16
    df["sanity_flag"] = flag
    df["sanity_ratio"] = ratio
    df["drop_reason"] = reason
    df["usable"] = df["drop_reason"].isna()
    df["moe"] = [_row_moe(r) for r in raw]
    df["tps_stddev"] = [r.get("tps_stddev") for r in raw]
    df["params_b"] = [r.get("params_b") for r in raw]
    df["build_number"] = [r.get("build_number") for r in raw]
    return df


def sanity_table(df: pd.DataFrame, top: int = 10) -> dict:
    ign = df[df["drop_reason"].fillna("").str.startswith("sanity:")]
    counts = {k: int(v) for k, v in Counter(ign["drop_reason"].str.slice(7)).items()}
    ranked = ign.dropna(subset=["sanity_ratio"]).sort_values("sanity_ratio", ascending=False).head(top)
    extreme = [{
        "reason": r.drop_reason[7:], "tps": float(r.tps), "test_kind": r.test_kind,
        "size_gib": float(r.size_gib), "params_b": None if _nan(r.params_b) else float(r.params_b),
        "gpu": r.gpu, "bw_gbs": None if _nan(r.bw_gbs) else float(r.bw_gbs),
        "fp16_tflops": None if _nan(r.fp16_tflops) else float(r.fp16_tflops),
        "ratio": round(float(r.sanity_ratio), 3), "source_url": r.source_url,
    } for r in ranked.itertuples(index=False)]
    flags = {k: int(v) for k, v in Counter(df["sanity_flag"].dropna()).items()}

    def brief(r):
        return {"reason": r.drop_reason[7:] if isinstance(r.drop_reason, str) else None,
                "tps": float(r.tps), "size_gib": float(r.size_gib), "model": str(r.model_id), "gpu": r.gpu,
                "bw_gbs": None if _nan(r.bw_gbs) else float(r.bw_gbs),
                "fp16_tflops": None if _nan(r.fp16_tflops) else float(r.fp16_tflops),
                "ratio": round(float(r.sanity_ratio), 3), "source_url": r.source_url}
    tg_ign = ign[ign["drop_reason"] == "sanity:tg_over_bandwidth"].sort_values("sanity_ratio", ascending=False)
    pp_all = df[(df["test_kind"] == "pp") & df["sanity_ratio"].notna()].copy()
    pp_all["dist"] = (np.log(pp_all["sanity_ratio"].astype(float)) - math.log(PP_FP16_CEILING)).abs()
    nearest = pp_all.sort_values("dist").head(top)
    return {"ignored_total": int(len(ign)), "ignored_by_reason": counts, "flags": flags,
            "most_extreme_ignored": extreme,
            "tg_over_bandwidth_rows": [brief(r) for r in tg_ign.itertuples(index=False)],
            "pp_nearest_threshold": [brief(r) for r in nearest.itertuples(index=False)],
            "pp_ceiling": PP_FP16_CEILING}


def fit_base(df: pd.DataFrame) -> pd.DataFrame:
    """Dense, single-GPU, tg rows that passed every filter and are not outliers."""
    return df[df["usable"] & ~df["is_outlier"] & (df["test_kind"] == "tg") & ~df["moe"]
              & (df["gpu_config"] == df["gpu"])]


# ---------- fit and predict ----------

def fit_physics(train: pd.DataFrame, lam_gpu: float = LAMBDA_GPU, lam_va: float = LAMBDA_VA) -> dict:
    d = train.copy()
    d["w"] = 1.0 / d.groupby("comment_id")["comment_id"].transform("size")
    d["va"] = d["gpu_vendor"].astype(str) + "|" + d["api"].astype(str)
    d["y"] = np.log(efficiency(d["tps"].astype(float), d["size_gib"].astype(float), d["bw_gbs"].astype(float)))
    refs = {"depth_b": str(d["depth_b"].mode().iloc[0]), "fa": str(d["fa"].mode().iloc[0])}
    levels = {c: sorted(str(v) for v in d[c].astype(str).unique() if str(v) != refs[c]) for c in refs}
    va_levels = sorted(d["va"].unique())
    gpu_levels = sorted(d["gpu"].unique())

    cols = [np.ones(len(d)), np.log(d["size_gib"].astype(float).values / REFERENCE_GIB)]
    pen = [0.0, 0.0]
    names = [("const", None), ("log_size", None)]
    for c in ("depth_b", "fa"):
        for lv in levels[c]:
            cols.append((d[c].astype(str).values == lv).astype(float)); pen.append(0.0); names.append((c, lv))
    for lv in va_levels:
        cols.append((d["va"].values == lv).astype(float)); pen.append(lam_va); names.append(("va", lv))
    for lv in gpu_levels:
        cols.append((d["gpu"].values == lv).astype(float)); pen.append(lam_gpu); names.append(("gpu", lv))
    X = np.column_stack(cols)
    y = d["y"].values
    sw = np.sqrt(d["w"].values)
    P = np.sqrt(np.array(pen))
    pen_idx = np.nonzero(P)[0]
    Pm = np.zeros((len(pen_idx), X.shape[1]))
    Pm[np.arange(len(pen_idx)), pen_idx] = P[pen_idx]
    A = np.vstack([X * sw[:, None], Pm])
    b = np.concatenate([y * sw, np.zeros(len(pen_idx))])
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    resid = y - X @ beta
    out = {"intercept": 0.0, "log_size_slope": 0.0, "depth": {}, "fa": {}, "va": {}, "gpu": {}}
    for (kind, lv), v in zip(names, beta):
        if kind == "const":
            out["intercept"] = float(v)
        elif kind == "log_size":
            out["log_size_slope"] = float(v)
        elif kind == "depth_b":
            out["depth"][lv] = float(v)
        elif kind == "fa":
            out["fa"][lv] = float(v)
        elif kind == "va":
            out["va"][lv] = float(v)
        else:
            out["gpu"][lv] = float(v)
    out.update({
        "reference_size_gib": REFERENCE_GIB, "references": refs, "lambda_gpu": lam_gpu, "lambda_va": lam_va,
        "scale_log": float(np.sqrt(np.average(resid ** 2, weights=d["w"].values))),
        "n_rows": int(len(d)), "n_comments": int(d["comment_id"].nunique()),
        "n_gpus": len(gpu_levels), "gpu_rows": {g: int(n) for g, n in d["gpu"].value_counts().items()},
    })
    return out


def _fallback_depth_term(model: dict, depth_b: str) -> float | None:
    """Depth term of the v1 block for a depth bucket. The block carries only some buckets, so a requested
    bucket that is not there snaps to the nearest one in log scale; the reference bucket counts as available
    with term 0 and ties go to the lower bucket. Bucket 0 is never snapped."""
    ref = str(model["references"]["depth_b"])
    if depth_b == "0":
        return 0.0 if ref == "0" else model["depth"].get("0")
    candidates = {int(k): v for k, v in model["depth"].items() if int(k) > 0}
    if int(ref) > 0:
        candidates[int(ref)] = 0.0
    if not candidates:
        return None
    want = math.log(float(depth_b))
    best = min(sorted(candidates), key=lambda b: abs(math.log(b) - want))  # min keeps the first, i.e. the lower
    return candidates[best]


def predict_physics(model: dict, row: dict) -> float | None:
    """Predicted tps for one row (needs gpu, gpu_vendor, api, depth_b, fa, size_gib, bw_gbs), or None."""
    bw = row.get("bw_gbs")
    if _nan(bw):
        return None
    logeff = model["intercept"] + model["log_size_slope"] * math.log(float(row["size_gib"]) / model["reference_size_gib"])
    for c, key in (("depth_b", "depth"), ("fa", "fa")):
        v = str(row[c])
        if v == model["references"][c]:
            continue
        if c == "depth_b":
            term = _fallback_depth_term(model, v)
            if term is None:
                return None
            logeff += term
            continue
        if v not in model[key]:
            return None
        logeff += model[key][v]
    va = f"{row['gpu_vendor']}|{row['api']}"
    if va not in model["va"]:
        return None
    logeff += model["va"][va]
    logeff += model["gpu"].get(row.get("gpu"), 0.0)  # unseen GPU -> its vendor|api mean
    return float(tps_from_efficiency(math.exp(logeff), row["size_gib"], bw))


# ---------- backtest ----------

def _score(rows: pd.DataFrame, preds: dict, large_only: bool) -> dict:
    p = rows.copy()
    p["pred0"], p["pred1"] = preds["pred0"], preds["pred1"]
    if large_only:
        p = p[p["size_gib"].astype(float) > LARGE_GIB]
    out = {}
    for name in ("pred0", "pred1"):
        ok = p.dropna(subset=[name])
        apes = (np.abs(ok[name] - ok["tps"]) / ok["tps"]).values
        out[name] = _ape_row("", len(p), len(ok), apes)
    out["n_rows"] = int(len(p))
    return out


def _fold_of(base: pd.DataFrame, folds: int, seed: int) -> pd.Series:
    """Grouped fold per row: whole comments go to one fold (seeded permutation)."""
    comments = np.array(sorted(base["comment_id"].unique()))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(comments, rng.permutation(len(comments)) % folds))
    return base["comment_id"].map(fold_of)


def cv_mdape(train: pd.DataFrame, lam_gpu: float, folds: int = 10, seed: int = 0) -> float:
    """Grouped-CV median APE of the physics model at one lambda_gpu (rows without a prediction skipped)."""
    fold = _fold_of(train, folds, seed).values
    apes = []
    for k in range(folds):
        tr, te = train[fold != k], train[fold == k]
        m = fit_physics(tr, lam_gpu=lam_gpu)
        for r in te.to_dict("records"):
            p = predict_physics(m, r)
            if p is not None:
                apes.append(abs(p - float(r["tps"])) / float(r["tps"]))
    return float(np.median(apes)) if apes else float("nan")


def select_lambda_gpu(train: pd.DataFrame, grid=LAMBDA_GRID, folds: int = 10, seed: int = 0) -> tuple[float, dict]:
    """Pick lambda_gpu by grouped CV over grid. Returns (best, {lambda: cv MdAPE}). Ties go to the smaller lambda."""
    curve = {float(lam): cv_mdape(train, lam, folds, seed) for lam in grid}
    best = min(curve, key=lambda lam: (curve[lam], lam))
    return best, curve


def backtest_physics(base: pd.DataFrame, folds: int = 10, seed: int = 0, lam_gpu: float = LAMBDA_GPU,
                     grid=LAMBDA_GRID) -> dict:
    """10-fold uses lambda chosen by nested grouped CV inside each training fold (no leakage of the held-out
    fold). Leave-one-GPU-out uses lam_gpu (the shipped value, chosen on all fit rows). The fixed-lambda
    CV curve over grid is reported for transparency.
    v0 does not depend on lambda, so it is fitted once per 10-fold training split and reused everywhere.
    v0 is not scored leave-one-GPU-out: its gpu_config is unseen there, so coverage is 0 by construction."""
    d = base.copy()
    d["fold"] = _fold_of(d, folds, seed).values
    d["size_gib"] = d["size_gib"].astype(float)
    splits = [(d[d["fold"] != f], d[d["fold"] == f]) for f in range(folds)]
    v0_models = [v0_fit(tr.assign(test_kind="tg"), "tg") for tr, _ in splits]

    def score_frame(te, m0, m1):
        recs = te.to_dict("records")
        return pd.DataFrame({
            "tps": te["tps"].values, "size_gib": te["size_gib"].values,
            "pred0": [np.nan if m0 is None else (np.nan if (p := predict(m0, r)) is None else p) for r in recs],
            "pred1": [np.nan if (p := predict_physics(m1, r)) is None else p for r in recs],
        }, index=te.index)

    def run_cv(choose):
        parts, chosen = [], []
        for f, (tr, te) in enumerate(splits):
            lam = choose(tr)
            chosen.append(lam)
            parts.append(score_frame(te, v0_models[f], fit_physics(tr, lam_gpu=lam)))
        return pd.concat(parts).loc[d.index], chosen

    def run_logo():
        parts = []
        for g in sorted(d["gpu"].unique()):
            tr, te = d[d["gpu"] != g], d[d["gpu"] == g]
            parts.append(score_frame(te, None, fit_physics(tr, lam_gpu=lam_gpu)))
        return pd.concat(parts).loc[d.index]

    cv, chosen = run_cv(lambda tr: select_lambda_gpu(tr, grid, folds, seed)[0])
    logo = run_logo()
    curve = {}
    for lam in grid:
        cvl, _ = run_cv(lambda tr, lam=lam: lam)
        curve[str(lam)] = _score(d, {"pred0": cvl["pred0"], "pred1": cvl["pred1"]}, False)["pred1"]["mdape"]

    def block(res, v0_na=False):
        out = {"overall": _score(d, {"pred0": res["pred0"], "pred1": res["pred1"]}, False),
               "large": _score(d, {"pred0": res["pred0"], "pred1": res["pred1"]}, True)}
        if v0_na:
            for key in ("overall", "large"):
                out[key]["pred0"] = {"group": "", "n_heldout": out[key]["n_rows"], "n_predicted": 0,
                                     "coverage": 0.0, "mdape": None, "p90_ape": None, "note": "n/a"}
        return out

    return {
        "method": (f"tg, dense, single-GPU, outliers excluded; grouped {folds}-fold by comment (seed {seed}); "
                   "10-fold lambda_gpu chosen by nested grouped CV on each training fold; "
                   f"leave-one-GPU-out uses lambda_gpu {lam_gpu} and has no v0 column (n/a); "
                   "MdAPE = median |pred - tps| / tps; large = size > 10 GiB"),
        "rows": int(len(d)),
        "folds": folds,
        "cv10": block(cv),
        "cv10_chosen_lambda_gpu": chosen,
        "logo": block(logo, v0_na=True),
        "lambda_gpu_cv_curve_cv10_mdape_v1": curve,
    }


# ---------- build ----------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_v1(input_path: Path, pack_path: Path, report_path: Path) -> dict:
    catalog_entries = load_catalog()
    catalog = {e["canonical_id"]: e for e in catalog_entries}
    matcher = Matcher(catalog_entries)
    corpus = load_rows(input_path)
    seed = load_seed()
    raw = corpus + seed
    df = prepare_v1(raw, matcher, catalog)
    df["is_outlier"] = False
    usable = df["usable"]
    df.loc[usable, "is_outlier"] = mark_outliers(df[usable]).values

    base = fit_base(df)
    tg_usable = df[df["usable"] & ~df["is_outlier"] & (df["test_kind"] == "tg")]
    fit_df = base[base["bw_gbs"].notna()]
    no_bw_dropped = int(len(base) - len(fit_df))
    lam_gpu, lam_curve = select_lambda_gpu(fit_df)
    model = fit_physics(fit_df, lam_gpu=lam_gpu)
    backtest = backtest_physics(fit_df, lam_gpu=lam_gpu)

    # Efficiency distribution per vendor|api (tg, fit rows).
    fd = fit_df.assign(eff=efficiency(fit_df["tps"].astype(float), fit_df["size_gib"].astype(float),
                                      fit_df["bw_gbs"].astype(float)))
    fd["va"] = fd["gpu_vendor"] + "|" + fd["api"]
    dist = {}
    for va, g in fd.groupby("va"):
        e = g["eff"].values
        dist[va] = {"rows": int(len(g)), "gpus": int(g["gpu"].nunique()),
                    "median": float(np.median(e)), "p25": float(np.percentile(e, 25)),
                    "p75": float(np.percentile(e, 75))}
    means = {va: {"efficiency_mean": float(math.exp(model["intercept"] + c)), "rows": dist.get(va, {}).get("rows", 0)}
             for va, c in model["va"].items()}

    gpus = []
    seen = sorted(df["gpu"].dropna().unique())
    for gid in seen:
        e = catalog[gid]
        gpus.append({"canonical_id": gid, "name": e["name"], "vendor": e["vendor"], "vram_gb": e["vram_gb"],
                     "bandwidth_gbs": e.get("bandwidth_gbs"),
                     "n": int(model["gpu_rows"].get(gid, 0)),
                     "efficiency_term": model["gpu"].get(gid)})

    aliases = {}
    for e in catalog_entries:
        for a in e["aliases"]:
            hit = matcher.match(a, vendor=None)
            if hit is not None:
                aliases.setdefault(match_key(a), hit["canonical_id"])

    cells_df = build_cells(df[usable & ~df["is_outlier"]])
    cells = {}
    for rec in json.loads(cells_df.drop(columns=["source_url"], errors="ignore").to_json(orient="records")):
        gid = rec.pop("gpu_config")
        cells.setdefault(gid, []).append(rec)

    resolution = resolution_stats(df)
    sanity = sanity_table(df)
    builds = pd.to_numeric(df.loc[tg_usable.index, "build_number"], errors="coerce").dropna()
    generated = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    pack = {
        "version": "v1",
        "generated_at": generated,
        "input": {"file": "data/parsed/llamacpp.jsonl", "rows": len(corpus), "sha256": _sha256(input_path)},
        "seed": {"file": SEED_SOURCE, "rows": len(seed), "rows_ok": len(seed), "comment_id": SEED_COMMENT_ID},
        "fixture": False,
        "newest_build": int(builds.max()) if len(builds) else None,
        "catalog": {"file": "catalog/gpus.json", "entries": len(catalog_entries)},
        "model": {
            "target": "log(tps * bytes_per_token / (bandwidth_gbs * 1e9)); bytes_per_token = size_gib * 2^30",
            "form": "log eff = intercept + log_size + depth_b + fa + vendor|api + gpu (ridge toward vendor|api)",
            "intercept": model["intercept"], "log_size_slope": model["log_size_slope"],
            "reference_size_gib": REFERENCE_GIB, "references": model["references"],
            "depth": model["depth"], "fa": model["fa"],
            "lambda_gpu": model["lambda_gpu"], "lambda_va": model["lambda_va"],
            "scale_log": model["scale_log"], "n_rows": model["n_rows"], "n_gpus": model["n_gpus"],
            "unseen_gpu": "vendor|api mean efficiency x catalog bandwidth / bytes",
        },
        "vendor_api_means": means,
        "vendor_api_distribution": dist,
        "gpus": gpus,
        "aliases": aliases,
        "cells": cells,
        "backtest": backtest,
        "lambda_gpu_selection": {"chosen": lam_gpu, "grid_cv10_mdape": {str(k): v for k, v in lam_curve.items()}},
        "resolution": resolution,
        "sanity": sanity,
    }
    text = json.dumps(pack, separators=(",", ":"), ensure_ascii=False)
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_text(text, encoding="utf-8")
    pack_size = pack_path.stat().st_size
    if pack_size > MAX_PACK_BYTES:
        print(f"warning: pack is {pack_size} bytes, above the 1.5 MB target", file=sys.stderr)

    v0_full = v0_fit(base, "tg")
    preds = {}
    for label, gid, vend in (("8 GB", "nvidia-rtx-5060-ti-8gb", "nvidia"), ("16 GB", "nvidia-rtx-5060-ti-16gb", "nvidia")):
        for size in (3.56, 9.0, 19.8):
            row = {"gpu": gid, "gpu_vendor": vend, "api": "CUDA", "depth_b": 0, "fa": "1", "size_gib": size,
                   "bw_gbs": catalog[gid]["bandwidth_gbs"], "gpu_config": gid}
            preds[f"{label}|{size}"] = {
                "v1": predict_physics(model, row), "v1_gpu_seen": gid in model["gpu"],
                "v0": predict(v0_full, {**row, "gpu_config": gid, "size_gib": size}),
            }
    seed_check_rows = seed_check(df, usable, fit_df, model, lam_gpu, cells_df, catalog)
    from airig_model.report_v1 import write_v1_report
    write_v1_report(report_path, {
        "raw_rows": len(raw), "resolution": resolution, "sanity": sanity, "fit_rows": len(fit_df),
        "fit_base_rows": len(base), "no_bw_dropped": no_bw_dropped, "tg_usable": int(len(tg_usable)),
        "dist": dist, "backtest": backtest, "model": model, "preds": preds, "generated": generated,
        "lam_curve": lam_curve, "seed_check": seed_check_rows,
        "pack_bytes": pack_size, "v0_rows": None, "cells_n": sum(len(v) for v in cells.values()),
    })
    return {"pack_bytes": pack_size, "fit_rows": len(fit_df), "no_bw_dropped": no_bw_dropped,
            "ignored": sanity["ignored_total"], "gpus": len(gpus), "newest_build": pack["newest_build"]}


SEED_GPU = "nvidia-rtx-5060-ti-16gb"


def seed_check(df: pd.DataFrame, usable: pd.Series, fit_df: pd.DataFrame, model: dict, lam_gpu: float,
               cells_df: pd.DataFrame, catalog: dict) -> list[dict]:
    """Seed models on the 5060 Ti at depth 0, tg128: pack cell (Measured) vs the physics prediction without
    the cell. `in_fit` uses the model fitted with the seed rows; `heldout` refits without them."""
    held = fit_physics(fit_df[fit_df["comment_id"] != SEED_COMMENT_ID], lam_gpu=lam_gpu)
    s = df[usable & ~df["is_outlier"] & (df["comment_id"] == SEED_COMMENT_ID) & (df["gpu_config"] == SEED_GPU)
           & (df["test_kind"] == "tg") & (df["tokens"] == 128) & (df["depth_b"] == 0)]
    out = []
    for (mid, quant), g in s.groupby(["model_id", "quant"], sort=True):
        cell = cells_df[(cells_df["gpu_config"] == SEED_GPU) & (cells_df["api"] == "CUDA")
                        & (cells_df["model_id"] == mid) & (cells_df["quant"] == quant)
                        & (cells_df["test_kind"] == "tg") & (cells_df["tokens"] == 128)
                        & (cells_df["depth_b"] == 0) & (cells_df["fa"] == "1")]
        moe = bool(g["moe"].iloc[0])
        row = {"gpu": SEED_GPU, "gpu_vendor": "nvidia", "api": "CUDA", "depth_b": 0, "fa": "1",
               "size_gib": float(g["size_gib"].iloc[0]), "bw_gbs": catalog[SEED_GPU]["bandwidth_gbs"]}
        measured = float(cell["tps_median"].iloc[0]) if len(cell) else None
        pin = None if moe else predict_physics(model, row)
        pho = None if moe else predict_physics(held, row)
        out.append({"model_id": mid, "quant": quant, "moe": moe, "measured": measured,
                    "cell_rows": int(cell["n_rows"].iloc[0]) if len(cell) else 0,
                    "seed_rows": int(len(g)), "in_fit": pin, "heldout": pho})
    return out


def resolution_stats(df: pd.DataFrame) -> dict:
    def gpu_resolved(col):
        nc = df[df[col] != "CPU"]
        resolved = nc[col].notna()
        return {"rows": int(len(df)), "cpu_rows": int((df[col] == "CPU").sum()),
                "non_cpu_rows": int(len(nc)), "gpu_resolved_rows": int(resolved.sum()),
                "gpu_resolved_pct": round(100 * resolved.mean(), 2) if len(nc) else None}
    v0 = gpu_resolved("v0_gpu_config")
    v1 = gpu_resolved("gpu_config")
    rules = {k: int(v) for k, v in sorted(Counter(df["resolve_rule"].fillna("none")).items())}
    return {"v0": v0, "v1": v1, "v1_rules": rules,
            "v1_multi_gpu_rows": int((df["n_devices"].fillna(1) > 1).sum()),
            "distinct_gpus_v1": int(df["gpu"].dropna().nunique()),
            "unresolved_comments_v1": int(df[df["gpu_config"].isna()]["comment_id"].nunique()),
            "drop_reasons": {k: int(v) for k, v in sorted(Counter(df["drop_reason"].dropna()).items())}}


# ---------- pack v1.1: depth-aware bytes per token and a MoE multiplier ----------
# bytes_per_token = active_share * file_bytes + kv_bytes(arch, depth, type_k, type_v). Dense depth-0 rows
# without an arch are kept (share 1, kv 0). Everything else without a usable arch (MoE without a share,
# arch-less depth > 0) is predicted by the embedded v1 model (model.fallback_v1) and flagged route=fallback.
# The v1 path above is unchanged.

V11_FORMULA = "v1.1"
V11_PACK_PATH = Path(__file__).resolve().parents[2] / "data" / "pack" / "pack-v1.1.json"


def _depth_of(d) -> int:
    if d is None or (isinstance(d, float) and math.isnan(d)) or not d:
        return 0
    return int(round(float(d)))


def _str_or_none(x) -> str | None:
    return None if _nan(x) or not x else str(x)


def v11_terms(arch, moe: bool, depth, size_gib, type_k=None, type_v=None) -> tuple[float, float, float] | None:
    """(active_share, kv_bytes, bytes_per_token) for the v1.1 route, or None when the row falls back to v1."""
    if _nan(size_gib):
        return None
    d = _depth_of(depth)
    if not isinstance(arch, dict):
        if moe or d > 0:
            return None
        share, kv = 1.0, 0.0
    else:
        share = active_share(arch)
        if share is None:
            return None
        kv = 0.0
        if d > 0:
            kv = kv_bytes_per_token(arch, d, _str_or_none(type_k), _str_or_none(type_v))
            if kv is None:
                return None
    return share, float(kv), share * float(size_gib) * GIB + float(kv)


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def offload_reason(raw_row: dict, moe: bool, arch, gpu_vram_gb, size_gib) -> str | None:
    """Why a MoE row ran partly on the CPU (so its speed is RAM speed, not the GPU's), or None.

    Flags: an override-tensor (`-ot`) in the row, n_cpu_moe > 0, ngl below the layer count (no arch: ngl < 99),
    or a single-GPU file larger than the catalog VRAM (vram_gb is decimal GB, the file is GiB). Dense rows are
    never flagged here. Flagged rows stay in the frame and in the v1.1 fit; the flag is informational.
    """
    if not moe:
        return None
    extra = raw_row.get("extra") or {}
    if str(extra.get("ot") or "").strip():
        return "override_tensor"
    ncm = _num(extra.get("n_cpu_moe") or extra.get("ncmoe") or raw_row.get("n_cpu_moe"))
    if ncm:
        return "n_cpu_moe"
    ngl = _num(raw_row.get("ngl"))
    if ngl is None:
        ngl = _num(extra.get("ngl"))
    if ngl is not None and ngl >= 0:
        layers = arch.get("num_hidden_layers") if isinstance(arch, dict) else None
        if layers is not None and ngl < layers + 1:
            return "ngl_below_layers"
        if layers is None and ngl < 99:
            return "ngl_below_99"
    if gpu_vram_gb is not None and not _nan(size_gib) and float(size_gib) * GIB > float(gpu_vram_gb) * 1e9:
        return "file_over_vram"
    return None


def prepare_v1_1(raw: list[dict], matcher: Matcher, catalog: dict[str, dict], archs: list[dict]) -> pd.DataFrame:
    """prepare_v1 plus raw depth, type_k/type_v, the resolved arch, and the v1.1 terms (route v1.1 | fallback)."""
    df = prepare_v1(raw, matcher, catalog)
    depth, tk, tv, arch_col, share, kv, bpt, route, offload = ([] for _ in range(9))
    for r, gpu, cfg in zip(raw, df["gpu"], df["gpu_config"]):
        arch = resolve_arch(r.get("model"), r.get("params_b"), archs)
        moe = _row_moe(r)
        terms = v11_terms(arch, moe, r.get("depth"), r.get("size_gib"), r.get("type_k"), r.get("type_v"))
        vram = catalog[gpu].get("vram_gb") if gpu and cfg == gpu and gpu in catalog else None
        offload.append(offload_reason(r, moe, arch, vram, r.get("size_gib")))
        depth.append(_depth_of(r.get("depth")))
        tk.append(_str_or_none(r.get("type_k")))
        tv.append(_str_or_none(r.get("type_v")))
        arch_col.append(arch)
        share.append(terms[0] if terms else None)
        kv.append(terms[1] if terms else None)
        bpt.append(terms[2] if terms else None)
        route.append("v1.1" if terms else "fallback")
    df["depth"] = depth
    df["type_k"] = tk
    df["type_v"] = tv
    df["arch"] = pd.Series(arch_col, index=df.index, dtype=object)
    df["active_share"] = share
    df["kv_bytes"] = kv
    df["bpt"] = bpt
    df["route"] = route
    df["offload"] = pd.Series(offload, index=df.index, dtype=object)
    return df


def fit_base_v1_1(df: pd.DataFrame) -> pd.DataFrame:
    """v1.1 fit rows: tg, single GPU, usable, not outliers, on the v1.1 route (MoE rows included). Offload-flagged rows stay in (see offload_reason: excluding them lowered the MoE fit to 17 rows and raised MdAPE)."""
    return df[df["usable"] & ~df["is_outlier"] & (df["test_kind"] == "tg") & (df["route"] == "v1.1")
              & (df["gpu_config"] == df["gpu"]) & df["bw_gbs"].notna()]


def _ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, pen: list[float]) -> np.ndarray:
    sw = np.sqrt(w)
    P = np.sqrt(np.array(pen))
    idx = np.nonzero(P)[0]
    Pm = np.zeros((len(idx), X.shape[1]))
    Pm[np.arange(len(idx)), idx] = P[idx]
    A = np.vstack([X * sw[:, None], Pm])
    b = np.concatenate([y * sw, np.zeros(len(idx))])
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_v1_1(train: pd.DataFrame, lam_gpu: float = LAMBDA_GPU, lam_va: float = LAMBDA_VA) -> dict:
    """log(tps * bpt / (bw * 1e9)) = intercept + log_size + fa + moe + vendor|api + gpu. One unpenalised MoE term."""
    d = train.copy()
    d["w"] = 1.0 / d.groupby("comment_id")["comment_id"].transform("size")
    d["va"] = d["gpu_vendor"].astype(str) + "|" + d["api"].astype(str)
    bpt = d["bpt"].astype(float).values
    d["y"] = np.log(d["tps"].astype(float).values * bpt / (d["bw_gbs"].astype(float).values * 1e9))
    fa_ref = str(d["fa"].mode().iloc[0])
    fa_levels = sorted(str(v) for v in d["fa"].astype(str).unique() if str(v) != fa_ref)
    va_levels = sorted(d["va"].unique())
    gpu_levels = sorted(d["gpu"].unique())
    moe = d["moe"].astype(bool).values.astype(float)

    cols = [np.ones(len(d)), np.log(d["size_gib"].astype(float).values / REFERENCE_GIB)]
    pen = [0.0, 0.0]
    names = [("const", None), ("log_size", None)]
    for lv in fa_levels:
        cols.append((d["fa"].astype(str).values == lv).astype(float)); pen.append(0.0); names.append(("fa", lv))
    cols.append(moe); pen.append(0.0); names.append(("moe", None))
    for lv in va_levels:
        cols.append((d["va"].values == lv).astype(float)); pen.append(lam_va); names.append(("va", lv))
    for lv in gpu_levels:
        cols.append((d["gpu"].values == lv).astype(float)); pen.append(lam_gpu); names.append(("gpu", lv))
    X = np.column_stack(cols)
    y = d["y"].values
    beta = _ridge(X, y, d["w"].values, pen)
    resid = y - X @ beta
    out = {"intercept": 0.0, "log_size_slope": 0.0, "moe_multiplier": 1.0, "fa": {}, "va": {}, "gpu": {}}
    for (kind, lv), v in zip(names, beta):
        if kind == "const":
            out["intercept"] = float(v)
        elif kind == "log_size":
            out["log_size_slope"] = float(v)
        elif kind == "moe":
            out["moe_multiplier"] = float(math.exp(v))
        elif kind == "fa":
            out["fa"][lv] = float(v)
        elif kind == "va":
            out["va"][lv] = float(v)
        else:
            out["gpu"][lv] = float(v)
    out.update({
        "reference_size_gib": REFERENCE_GIB, "references": {"fa": fa_ref}, "lambda_gpu": lam_gpu, "lambda_va": lam_va,
        "scale_log": float(np.sqrt(np.average(resid ** 2, weights=d["w"].values))),
        "n_rows": int(len(d)), "n_moe_rows": int(moe.sum()), "n_comments": int(d["comment_id"].nunique()),
        "n_gpus": len(gpu_levels), "gpu_rows": {g: int(n) for g, n in d["gpu"].value_counts().items()},
    })
    return out


def predict_v1_1(model: dict, row: dict) -> float | None:
    """tps from a row carrying size_gib, bw_gbs, bpt, gpu, gpu_vendor, api, fa, moe. None if not predictable."""
    bw, bpt = row.get("bw_gbs"), row.get("bpt")
    if _nan(bw) or _nan(bpt):
        return None
    logeff = model["intercept"] + model["log_size_slope"] * math.log(float(row["size_gib"]) / model["reference_size_gib"])
    fa = str(row["fa"])
    if fa != model["references"]["fa"]:
        if fa not in model["fa"]:
            return None
        logeff += model["fa"][fa]
    if _row_moe(row):
        logeff += math.log(model["moe_multiplier"])
    va = f"{row['gpu_vendor']}|{row['api']}"
    if va not in model["va"]:
        return None
    logeff += model["va"][va]
    logeff += model["gpu"].get(row.get("gpu"), 0.0)  # unseen GPU -> its vendor|api mean
    return float(math.exp(logeff) * float(bw) * 1e9 / float(bpt))


def predict_pack_v1_1(model: dict, row: dict) -> float | None:
    """Route one row the way the pack does: v1.1 formula, or the embedded v1 block for fallback rows."""
    arch = row.get("arch")
    terms = v11_terms(arch if isinstance(arch, dict) else None, _row_moe(row), row.get("depth"), row.get("size_gib"),
                      row.get("type_k"), row.get("type_v"))
    if terms is None:
        return predict_physics(model["fallback_v1"], row)
    return predict_v1_1(model, {**row, "bpt": terms[2]})


def cv_mdape_v1_1(train: pd.DataFrame, lam_gpu: float, folds: int = 10, seed: int = 0) -> float:
    fold = _fold_of(train, folds, seed).values
    apes = []
    for k in range(folds):
        tr, te = train[fold != k], train[fold == k]
        m = fit_v1_1(tr, lam_gpu=lam_gpu)
        for r in te.to_dict("records"):
            p = predict_v1_1(m, r)
            if p is not None:
                apes.append(abs(p - float(r["tps"])) / float(r["tps"]))
    return float(np.median(apes)) if apes else float("inf")


def select_lambda_gpu_v1_1(train: pd.DataFrame, grid=LAMBDA_GRID, folds: int = 10, seed: int = 0) -> tuple[float, dict]:
    curve = {lam: cv_mdape_v1_1(train, lam, folds, seed) for lam in grid}
    return min(curve, key=curve.get), curve


COMPARE_SUBSETS = ("all", "depth>0", "moe", "dense depth0", "large >10 GiB")


_FAMILY_RE = re.compile(r"-\d+(?:\.\d+)?b\b.*$")


def _fam(model_id) -> str:
    """Family for the MoE check: the catalog id without its size suffix (qwen3-30b-a3b -> qwen3)."""
    if not model_id or _nan(model_id):
        return "other"
    return _FAMILY_RE.sub("", str(model_id).lower()) or "other"


def _fit_base_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """v1.1 fit rows (dense and MoE) and the v1 fit rows (dense only, same filters as build_v1)."""
    d = fit_base_v1_1(df).copy()
    d["size_gib"] = d["size_gib"].astype(float)
    v1 = fit_base(df[~df["issue"]] if "issue" in df.columns else df)  # issue rows: v1.1 fit only
    v1 = v1[v1["bw_gbs"].notna()].copy()
    v1["size_gib"] = v1["size_gib"].astype(float)
    return d, v1


def _preds(rows: list[dict], fn) -> np.ndarray:
    return np.array([np.nan if (p := fn(r)) is None else p for r in rows], dtype=float)


def _fit_score(tr: pd.DataFrame, te: pd.DataFrame, tr1: pd.DataFrame, lam11: float, lam1: float) -> pd.DataFrame:
    """Fit v1.1 on tr and v1 on tr1, predict the same held-out rows te. Also a per-family MoE check (p11_fam):
    the per-family median log residual of the training MoE rows is applied on top of the global multiplier."""
    m11 = fit_v1_1(tr, lam_gpu=lam11)
    m1 = fit_physics(tr1, lam_gpu=lam1)
    recs = te.to_dict("records")
    p1 = _preds(recs, lambda r: predict_physics(m1, r))
    p11 = _preds(recs, lambda r: predict_v1_1(m11, r))
    p11_fam = p11.copy()
    trm = tr[tr["moe"].astype(bool)]
    if len(trm):
        ptr = _preds(trm.to_dict("records"), lambda r: predict_v1_1(m11, r))
        rs = pd.DataFrame({"r": np.log(trm["tps"].astype(float).values) - np.log(ptr),
                           "fam": trm["model_id"].map(_fam).values}).dropna()
        adj = rs.groupby("fam")["r"].median().to_dict()
        fam_te = te["model_id"].map(_fam).values
        is_moe = te["moe"].astype(bool).values
        for i in np.nonzero(is_moe)[0]:
            if fam_te[i] in adj:
                p11_fam[i] = p11[i] * math.exp(adj[fam_te[i]])
    return pd.DataFrame({"tps": te["tps"].astype(float).values, "size_gib": te["size_gib"].values,
                         "depth": te["depth"].astype(int).values, "moe": te["moe"].astype(bool).values,
                         "fam": te["model_id"].map(_fam).values, "p1": p1, "p11": p11, "p11_fam": p11_fam},
                        index=te.index)


def _table(sc: pd.DataFrame, p11: str = "p11") -> dict:
    """Per subset: v1 and v1.1 on their own predicted rows, and both on the rows where both predict."""
    tps = sc["tps"].values
    pa, pb = sc["p1"].values, sc[p11].values
    both = ~np.isnan(pa) & ~np.isnan(pb)
    moe = sc["moe"].values
    depth = sc["depth"].values
    size = sc["size_gib"].values
    masks = {"all": np.ones(len(sc), bool), "depth>0": depth > 0, "moe": moe,
             "dense depth0": ~moe & (depth == 0), "large >10 GiB": size > LARGE_GIB}
    out = {}
    for name in COMPARE_SUBSETS:
        m = masks[name]
        n = int(m.sum())
        row = {"n_heldout": n, "n_both": int((m & both).sum())}
        for key, p in (("v1", pa), ("v1_1", pb)):
            ok = m & ~np.isnan(p)
            row[key] = _ape_row(name, n, int(ok.sum()), np.abs(p[ok] - tps[ok]) / tps[ok])
            okb = m & both
            row[key + "_both"] = _ape_row(name, n, int(okb.sum()), np.abs(p[okb] - tps[okb]) / tps[okb])
        out[name] = row
    return out


INTERVAL_RULE = ("tps*exp(q10)..tps*exp(q90); usable if n >= 60 and 0.72 <= coverage80 <= 0.88; "
                 "a depth tier not usable alone is pooled with its dense tier (same seen/unseen), and the pooled tier "
                 "is usable if n >= 60, 0.72 <= coverage80 <= 0.88 and subset_coverage80 >= 0.65")
INTERVAL_MIN_N = 60
INTERVAL_COVERAGE80 = (0.72, 0.88)
INTERVAL_SUBSET_COVERAGE80_MIN = 0.65


def _oof_counts(r: np.ndarray, g: np.ndarray, sub: np.ndarray | None = None) -> tuple[int, int, int, int, int]:
    """Out-of-group counts: each group's residuals are scored against the 80% and 50% bands of the other groups.
    Returns (in80, in50, scored, sub_in80, sub_scored); the sub_ counts cover the rows flagged in `sub`."""
    in80 = in50 = ev = sin80 = sev = 0
    for grp in np.unique(g):
        train = r[g != grp]
        if len(train) == 0:
            continue
        in_grp = g == grp
        test = r[in_grp]
        lo80, hi80 = np.quantile(train, [0.1, 0.9])
        lo50, hi50 = np.quantile(train, [0.25, 0.75])
        ok80 = (test >= lo80) & (test <= hi80)
        ev += len(test)
        in80 += int(ok80.sum())
        in50 += int(((test >= lo50) & (test <= hi50)).sum())
        if sub is not None:
            s = sub[in_grp]
            sev += int(s.sum())
            sin80 += int(ok80[s].sum())
    return in80, in50, ev, sin80, sev


def _interval_tier(sc: pd.DataFrame, mask: np.ndarray, group_col: str) -> dict:
    """Residual quantiles of one tier, and out-of-group coverage: each group's rows are counted against the
    quantiles of the other groups' residuals in the same tier. Rows whose group has no other group are not counted."""
    p = sc["p11"].astype(float).values
    tps = sc["tps"].astype(float).values
    sel = mask & ~np.isnan(p)
    r = np.log(tps[sel] / p[sel])
    g = sc[group_col].values[sel]
    q = {k: float(np.quantile(r, k / 100)) for k in (10, 25, 50, 75, 90)} if len(r) else {}
    in80, in50, ev, _, _ = _oof_counts(r, g)
    cov80 = in80 / ev if ev else None
    cov50 = in50 / ev if ev else None
    usable = bool(len(r) >= INTERVAL_MIN_N and cov80 is not None
                  and INTERVAL_COVERAGE80[0] <= cov80 <= INTERVAL_COVERAGE80[1])
    out = {"n": int(len(r)), **{f"q{k}": round(v, 4) for k, v in q.items()},
           "coverage_n": int(ev), "coverage80": round(cov80, 4) if cov80 is not None else None,
           "coverage50": round(cov50, 4) if cov50 is not None else None, "usable": usable}
    return out


def _pooled_tier(sc: pd.DataFrame, dense_mask: np.ndarray, depth_mask: np.ndarray, group_col: str,
                 dense_key: str) -> dict:
    """Depth tier pooled with its dense tier: quantiles from both sets of out-of-fold residuals. coverage80 is the
    pooled out-of-group coverage; subset_coverage80 is the same band counted on the depth rows only."""
    p = sc["p11"].astype(float).values
    tps = sc["tps"].astype(float).values
    sel = (dense_mask | depth_mask) & ~np.isnan(p)
    r = np.log(tps[sel] / p[sel])
    g = sc[group_col].values[sel]
    sub = depth_mask[sel]
    q = {k: float(np.quantile(r, k / 100)) for k in (10, 25, 50, 75, 90)} if len(r) else {}
    in80, in50, ev, sin80, sev = _oof_counts(r, g, sub)
    cov80 = in80 / ev if ev else None
    cov50 = in50 / ev if ev else None
    sub_cov80 = sin80 / sev if sev else None
    usable = bool(len(r) >= INTERVAL_MIN_N and cov80 is not None
                  and INTERVAL_COVERAGE80[0] <= cov80 <= INTERVAL_COVERAGE80[1]
                  and sub_cov80 is not None and sub_cov80 >= INTERVAL_SUBSET_COVERAGE80_MIN)
    return {"n": int(len(r)), **{f"q{k}": round(v, 4) for k, v in q.items()},
            "coverage_n": int(ev), "coverage80": round(cov80, 4) if cov80 is not None else None,
            "coverage50": round(cov50, 4) if cov50 is not None else None, "usable": usable,
            "pooled_from": dense_key, "subset_n": int(sub.sum()),
            "subset_coverage80": round(sub_cov80, 4) if sub_cov80 is not None else None}


def interval_table(cv: pd.DataFrame, logo: pd.DataFrame) -> dict:
    """Per-tier residual quantiles (ln actual/predicted, v1.1 predictions only) with out-of-fold coverage.
    Seen tiers come from cv (grouped by fold), unseen tiers from logo (grouped by gpu).
    dense = not MoE and depth 0; depth = not MoE and depth > 0; moe = MoE row.
    A depth tier that is not usable alone is replaced by the pooled tier (dense + depth rows of the same frame)."""
    tiers = {}
    for frame, group_col, seen in ((cv, "fold", "seen"), (logo, "gpu", "unseen")):
        moe = frame["moe"].astype(bool).values
        depth = frame["depth"].astype(int).values
        masks = {"dense": ~moe & (depth == 0), "depth": ~moe & (depth > 0), "moe": moe}
        for name, m in masks.items():
            tiers[f"{name}_{seen}"] = _interval_tier(frame, m, group_col)
        if not tiers[f"depth_{seen}"]["usable"]:
            tiers[f"depth_{seen}"] = _pooled_tier(frame, masks["dense"], masks["depth"], group_col, f"dense_{seen}")
    return {"rule": INTERVAL_RULE, "tiers": tiers}


def compare_v1_1(df: pd.DataFrame, folds: int = 10, seed: int = 0, grid=LAMBDA_GRID,
                 frames: dict | None = None) -> dict:
    """v1 vs v1.1 on the same held-out rows: grouped 10-fold (nested lambda_gpu per fold) and leave-one-GPU-out.
    v1 is refitted on the dense rows of each training split; v1.1 on its own rows (dense and MoE)."""
    d, v1 = _fit_base_split(df)
    d["fold"] = _fold_of(d, folds, seed).values
    cfold = dict(zip(d["comment_id"], d["fold"]))
    v1["fold"] = v1["comment_id"].map(cfold).fillna(-1).astype(int)  # comments outside v1.1 rows: always trained on
    parts, chosen = [], []
    for f in range(folds):
        tr, te = d[d["fold"] != f], d[d["fold"] == f]
        tr1 = v1[v1["fold"] != f]
        lam11 = select_lambda_gpu_v1_1(tr, grid, folds, seed)[0]
        lam1 = select_lambda_gpu(tr1, grid, folds, seed)[0]
        chosen.append({"v1_1": lam11, "v1": lam1})
        parts.append(_fit_score(tr, te, tr1, lam11, lam1).assign(fold=f))
    cv = pd.concat(parts)
    lam11_full, curve11 = select_lambda_gpu_v1_1(d, grid, folds, seed)
    lam1_full, curve1 = select_lambda_gpu(v1, grid, folds, seed)
    logo = pd.concat([_fit_score(d[d["gpu"] != g], d[d["gpu"] == g], v1[v1["gpu"] != g], lam11_full, lam1_full)
                      .assign(gpu=g) for g in sorted(d["gpu"].dropna().unique())])
    if frames is not None:  # held-out frames for interval_table (fold for cv, gpu for logo)
        frames["cv"], frames["logo"] = cv, logo
    m11 = fit_v1_1(d, lam_gpu=lam11_full)
    trm = d[d["moe"].astype(bool)]
    ptr = _preds(trm.to_dict("records"), lambda r: predict_v1_1(m11, r))
    rs = pd.DataFrame({"r": np.log(trm["tps"].astype(float).values) - np.log(ptr),
                       "fam": trm["model_id"].map(_fam).values}).dropna()
    cvm = cv[cv["moe"]].dropna(subset=["p11"])
    moe_apes = np.abs(cvm["p11"] - cvm["tps"]) / cvm["tps"]
    fam_apes = np.abs(cvm["p11_fam"] - cvm["tps"]) / cvm["tps"]
    fam_check = {
        "moe_rows_cv": int(len(cv[cv["moe"]])), "moe_rows_predicted": int(len(cvm)),
        "global_multiplier": m11["moe_multiplier"],
        "global_mdape": round(float(np.median(moe_apes)), 4) if len(moe_apes) else None,
        "per_family_mdape": round(float(np.median(fam_apes)), 4) if len(fam_apes) else None,
        "per_family_p90": round(float(np.percentile(fam_apes, 90)), 4) if len(fam_apes) else None,
        "rows_by_family": {k: int(v) for k, v in trm["model_id"].map(_fam).value_counts().items()},
        "in_sample_family_multiplier": {k: round(math.exp(v), 4) for k, v in rs.groupby("fam")["r"].median().items()},
    }
    return {
        "method": (f"tg, single-GPU, outliers excluded, usable; grouped {folds}-fold by comment (seed {seed}), "
                   "lambda_gpu chosen by nested grouped CV in each training fold; leave-one-GPU-out uses the "
                   "full-data lambda_gpu of each model. Both models are scored on the same held-out rows; "
                   "v1 is fitted on dense rows only and has no MoE term. MdAPE = median |pred - tps| / tps; "
                   "p90 = 90th percentile APE; coverage = share of held-out rows a model predicts."),
        "rows": int(len(d)), "folds": folds,
        "cv10_chosen_lambda_gpu": chosen,
        "lambda_gpu_full": {"v1_1": lam11_full, "v1": lam1_full},
        "lambda_gpu_cv_curve_v1_1": {str(k): v for k, v in curve11.items()},
        "lambda_gpu_cv_curve_v1": {str(k): v for k, v in curve1.items()},
        "cv10": _table(cv),
        "logo": _table(logo),
        "moe_family_check": fam_check,
    }


def build_v1_1(input_path: Path, pack_path: Path, issue_rows: bool = ISSUE_ROWS_DEFAULT) -> dict:
    """Writes only the v1.1 pack. Never touches pack-v1.json or any report. Carries the same measured cells,
    alias table, vendor|api distribution, sanity and resolution blocks as build_v1 (the Rust reader needs
    cells and aliases); the formula fields are the v1.1 ones plus the embedded v1 block for fallback rows.
    issue_rows: append the approved GitHub-issue rows to the v1.1 fit only (not the cells, v1 block or ids)."""
    catalog_entries = load_catalog()
    catalog = {e["canonical_id"]: e for e in catalog_entries}
    matcher = Matcher(catalog_entries)
    archs = load_archs()
    corpus = load_rows(input_path)
    seed = load_seed()
    extra = load_issue_rows()[0] if issue_rows else []
    raw = corpus + seed + extra
    df = prepare_v1_1(raw, matcher, catalog, archs)
    df["engine"] = pd.Series([r.get("engine") for r in raw], index=df.index, dtype=object)
    df["issue"] = [bool(r.get("issue")) for r in raw]
    df["is_outlier"] = False
    usable = df["usable"]
    df.loc[usable, "is_outlier"] = mark_outliers(df[usable]).values

    base = fit_base_v1_1(df)
    lam_gpu, lam_curve = select_lambda_gpu_v1_1(base)
    model = fit_v1_1(base, lam_gpu=lam_gpu)

    # Issue rows stay out of the v1 block, cells, builds and catalog ids; they only enter the v1.1 fit above.
    core = df[~df["issue"]]
    # Embedded v1 block for fallback rows: the v1 formula on the dense rows (same fit as build_v1).
    v1_fit = fit_base(core)
    v1_fit = v1_fit[v1_fit["bw_gbs"].notna()]
    v1_lam, _ = select_lambda_gpu(v1_fit)
    fallback = fit_physics(v1_fit, lam_gpu=v1_lam)

    fd = v1_fit.assign(eff=efficiency(v1_fit["tps"].astype(float), v1_fit["size_gib"].astype(float),
                                      v1_fit["bw_gbs"].astype(float)))
    fd["va"] = fd["gpu_vendor"] + "|" + fd["api"]
    dist = {}
    for va, g in fd.groupby("va"):
        e = g["eff"].values
        dist[va] = {"rows": int(len(g)), "gpus": int(g["gpu"].nunique()),
                    "median": float(np.median(e)), "p25": float(np.percentile(e, 25)),
                    "p75": float(np.percentile(e, 75))}
    means = {va: {"efficiency_mean": float(math.exp(model["intercept"] + c)), "rows": dist.get(va, {}).get("rows", 0)}
             for va, c in model["va"].items()}

    gpus = []
    for gid in sorted(df["gpu"].dropna().unique()):
        e = catalog[gid]
        gpus.append({"canonical_id": gid, "name": e["name"], "vendor": e["vendor"], "vram_gb": e["vram_gb"],
                     "bandwidth_gbs": e.get("bandwidth_gbs"), "n": int(model["gpu_rows"].get(gid, 0)),
                     "efficiency_term": model["gpu"].get(gid)})

    aliases = {}
    for e in catalog_entries:
        for a in e["aliases"]:
            hit = matcher.match(a, vendor=None)
            if hit is not None:
                aliases.setdefault(match_key(a), hit["canonical_id"])

    cells_df = build_cells(core[core["usable"] & ~core["is_outlier"]])
    cells = {}
    for rec in json.loads(cells_df.drop(columns=["source_url"], errors="ignore").to_json(orient="records")):
        gid = rec.pop("gpu_config")
        cells.setdefault(gid, []).append(rec)

    tg_usable = core[core["usable"] & ~core["is_outlier"] & (core["test_kind"] == "tg")]
    builds = pd.to_numeric(tg_usable["build_number"], errors="coerce").dropna()
    resolution = resolution_stats(df)
    resolution["route_v11_rows"] = int((df["usable"] & (df["route"] == "v1.1")).sum())
    resolution["route_fallback_rows"] = int((df["usable"] & (df["route"] == "fallback")).sum())
    resolution["fit_rows"] = model["n_rows"]
    generated = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    held_out: dict = {}
    backtest = compare_v1_1(df, frames=held_out)
    intervals = interval_table(held_out["cv"], held_out["logo"])
    moe_mdape = backtest["cv10"]["moe"]["v1_1"]["mdape"]
    pack = {
        "version": "v1",
        "formula": V11_FORMULA,
        "generated_at": generated,
        "input": {"file": "data/parsed/llamacpp.jsonl", "rows": len(corpus), "sha256": _sha256(input_path)},
        "seed": {"file": SEED_SOURCE, "rows": len(seed), "rows_ok": len(seed), "comment_id": SEED_COMMENT_ID},
        "fixture": False,
        "newest_build": int(builds.max()) if len(builds) else None,
        "catalog": {"file": "catalog/gpus.json", "entries": len(catalog_entries)},
        "model": {
            "target": "log(tps * bytes_per_token / (bandwidth_gbs * 1e9))",
            "bytes_per_token": "active_share * size_gib * 2^30 + kv_bytes(arch, depth, type_k, type_v)",
            "form": "log eff = intercept + log_size + fa + moe + vendor|api + gpu (ridge toward vendor|api)",
            "intercept": model["intercept"], "log_size_slope": model["log_size_slope"],
            "moe_multiplier": model["moe_multiplier"],
            "reference_size_gib": REFERENCE_GIB, "references": model["references"], "fa": model["fa"],
            "lambda_gpu": model["lambda_gpu"], "lambda_va": model["lambda_va"], "lambda_cv": lam_curve,
            "scale_log": model["scale_log"], "n_rows": model["n_rows"], "n_moe_rows": model["n_moe_rows"],
            "n_gpus": model["n_gpus"],
            "unseen_gpu": "vendor|api mean efficiency x catalog bandwidth / bytes",
            "fallback_v1": {**fallback, "lambda_gpu": v1_lam},
        },
        "vendor_api_means": means,
        "vendor_api_distribution": dist,
        "gpus": gpus,
        "aliases": aliases,
        "cells": cells,
        "catalog_model_ids": catalog_model_ids(raw, df.assign(usable=df["usable"] & ~df["issue"]),
                                               set(cells_df["model_id"]), catalog_hf_ids()),
        "backtest": backtest,
        # MoE Rough interval: v1.1 cv10 MdAPE on the MoE held-out rows (see docs/model/pack-schema.md, v1.1 tiers)
        "moe_mdape": moe_mdape,
        "intervals": intervals,
        "engine_factors": build_engine_factors(),
        "lambda_gpu_selection": {"chosen": lam_gpu, "grid_cv10_mdape": {str(k): v for k, v in lam_curve.items()}},
        "resolution": resolution,
        "sanity": sanity_table(df),
    }
    text = json.dumps(pack, separators=(",", ":"), ensure_ascii=False)
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_text(text, encoding="utf-8")
    return {"pack_bytes": pack_path.stat().st_size, "lambda_gpu": lam_gpu, "moe_multiplier": model["moe_multiplier"],
            "fit_rows": model["n_rows"], "moe_rows": model["n_moe_rows"], "fallback_lambda": v1_lam,
            "cells": sum(len(v) for v in cells.values()), "aliases": len(aliases)}
