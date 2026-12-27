"""`uv run python -m airig_model build`: parsed rows -> data pack and report."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from airig_model.backtest import run_backtest
from airig_model.cells import CELL_KEYS, build_cells, mark_outliers
from airig_model.fit import fit_kind
from airig_model.prepare import load_rows, prepare
from airig_model.resolve import vendor_of

REPO = Path(__file__).resolve().parents[2]
PACK_VERSION = "v0"
MAX_PACK_BYTES = 1_000_000


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_list(df: pd.DataFrame) -> list[dict]:
    d = df[df["gpu"].notna()]
    out = []
    for name, g in d.groupby("gpu"):
        out.append({
            "name": name,
            "vendor": vendor_of(name),
            "n_comments": int(g["comment_id"].nunique()),
            "n_rows": int(len(g)),
            "n_comments_usable": int(g[g["usable"]]["comment_id"].nunique()),
        })
    return sorted(out, key=lambda x: (-x["n_comments"], x["name"]))


def resolution_stats(df: pd.DataFrame) -> dict:
    n = len(df)
    rule_counts = Counter(df["resolve_rule"].fillna("none"))
    drop = Counter(df["drop_reason"].dropna())
    multi = df[df["n_devices"].fillna(1) > 1]
    cfg = df["gpu_config"].dropna()
    return {
        "rows": n,
        "comments": int(df["comment_id"].nunique()),
        "gpu_resolved_rows": int(df["gpu"].notna().sum()),
        "cpu_rows": int((df["gpu_config"] == "CPU").sum()),
        "unresolved_gpu_rows": int(df["gpu_config"].isna().sum()),
        "unresolved_comments": int(df[df["gpu_config"].isna()]["comment_id"].nunique()),
        "by_rule": {k: int(v) for k, v in sorted(rule_counts.items())},
        "multi_gpu_rows": int(len(multi)),
        "multi_gpu_configs": int(cfg[cfg.str.match(r"^\d+x ")].nunique()),
        "split_count_unknown_rows": int(cfg.str.contains("count unknown").sum()),
        "distinct_gpus": int(df["gpu"].dropna().nunique()),
        "distinct_gpu_configs": int(cfg.nunique()),
        "drop_reasons": {k: int(v) for k, v in sorted(drop.items())},
        "usable_rows": int(df["usable"].sum()),
    }


def build(input_path: Path, pack_path: Path, report_path: Path) -> dict:
    raw = load_rows(input_path)
    df = prepare(raw)
    df["is_outlier"] = False
    usable = df["usable"]
    df.loc[usable, "is_outlier"] = mark_outliers(df[usable]).values
    stats = resolution_stats(df)
    stats["outlier_rows"] = int((df["usable"] & df["is_outlier"]).sum())

    cells = build_cells(df[usable])
    stats["cells"] = int(len(cells))
    stats["cells_by_test_kind"] = {k: int(v) for k, v in cells["test_kind"].value_counts().items()}

    coefficients = {k: fit_kind(df[usable & ~df["is_outlier"]], k) for k in ("tg", "pp")}
    backtest = run_backtest(df)

    work = pack_path.parent
    work.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["source_url"]).to_csv(work / "resolved-rows.csv", index=False)

    generated = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    pack = {
        "version": PACK_VERSION,
        "generated_at": generated,
        "input": {"file": "data/parsed/llamacpp.jsonl", "rows": len(raw), "sha256": _sha256(input_path)},
        "fixture": False,
        "cells": json.loads(cells.to_json(orient="records")) if len(cells) else [],
        "coefficients": coefficients,
        "gpus": gpu_list(df),
        "backtest": backtest,
        "resolution": {"unresolved_rows": stats["unresolved_gpu_rows"],
                       "unresolved_comments": stats["unresolved_comments"],
                       "drop_reasons": stats["drop_reasons"]},
    }
    text = json.dumps(pack, separators=(",", ":"), ensure_ascii=False)
    pack_path.write_text(text, encoding="utf-8")
    size = pack_path.stat().st_size
    stats["pack_bytes"] = size
    if size > MAX_PACK_BYTES:
        print(f"warning: pack is {size} bytes, above the 1 MB target", file=sys.stderr)

    from airig_model.report import write_report
    write_report(report_path, stats, cells, coefficients, backtest, pack["gpus"], input_path, generated)
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="airig_model")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the v0 data pack and report")
    b.add_argument("--input", type=Path, default=REPO / "data/parsed/llamacpp.jsonl")
    b.add_argument("--pack", type=Path, default=REPO / "data/pack/pack-v0.json")
    b.add_argument("--report", type=Path, default=REPO / "docs/model/v0-report.md")
    b.add_argument("--pack-version", type=int, choices=(0, 1), default=0)
    b.add_argument("--formula", choices=("v1", "v1.1"), default=None,
                   help="v1.1 writes data/pack/pack-v1.1.json; v1 writes data/pack/pack-v1.json. "
                        "Default with --pack-version 1: v1.1")
    args = p.parse_args(argv)
    formula = args.formula or ("v1.1" if args.pack_version == 1 else None)
    if args.cmd == "build" and formula == "v1.1":
        from airig_model.physics import V11_PACK_PATH, build_v1_1
        pack = args.pack if args.pack != REPO / "data/pack/pack-v0.json" else V11_PACK_PATH
        print(json.dumps(build_v1_1(args.input, pack)))
        return 0
    if args.cmd == "build" and formula == "v1":
        from airig_model.physics import build_v1
        pack = args.pack if args.pack != REPO / "data/pack/pack-v0.json" else REPO / "data/pack/pack-v1.json"
        report = args.report if args.report != REPO / "docs/model/v0-report.md" else REPO / "docs/model/v1-report.md"
        print(json.dumps(build_v1(args.input, pack, report)))
        return 0
    if args.cmd == "build":
        stats = build(args.input, args.pack, args.report)
        print(json.dumps({k: stats[k] for k in ("rows", "unresolved_gpu_rows", "usable_rows", "cells",
                                                "pack_bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
