"""Markdown report for a build (docs/model/v0-report.md)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("-" if v is None or (isinstance(v, float) and math.isnan(v))
                                     else str(v) for v in r) + " |")
    return "\n".join(out)


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def write_report(path: Path, stats: dict, cells: pd.DataFrame, coefficients: dict, backtest: dict,
                 gpus: list[dict], input_path: Path, generated: str) -> None:
    from airig_model.build import _sha256

    lines = [
        "# airig model v0: build report",
        "",
        f"Generated {generated} by `uv run python -m airig_model build` (model/).",
        f"Input: `data/parsed/llamacpp.jsonl`, {stats['rows']} rows from {stats['comments']} comments, "
        f"sha256 `{_sha256(input_path)[:16]}`. Pack: `data/pack/pack-v0.json` "
        f"({stats.get('pack_bytes', 0) / 1024:.0f} KiB). Output is generated; do not edit by hand.",
        "",
        "## 1. GPU resolution",
        "",
        "Rules in order: `dev` names a GPU; exactly one distinct GPU in the comment; several GPUs narrowed to "
        "one vendor by the compute API; otherwise unresolved. Backend CPU rows get config `CPU`.",
        "",
        _table(["rule", "rows"], [[k, v] for k, v in stats["by_rule"].items()]),
        "",
        f"- Rows with a GPU or CPU config: {stats['rows'] - stats['unresolved_gpu_rows']} of {stats['rows']} "
        f"({_pct((stats['rows'] - stats['unresolved_gpu_rows']) / stats['rows'])}).",
        f"- Unresolved: {stats['unresolved_gpu_rows']} rows in {stats['unresolved_comments']} comments "
        "(kept, for later LLM extraction).",
        f"- Multi-GPU rows (device list with several entries): {stats['multi_gpu_rows']}, "
        f"{stats['multi_gpu_configs']} multi-GPU configs such as `2x RX 7900 XTX`.",
        f"- Split-mode rows (layer/row/tensor) without a device list, kept as `<GPU> (split, count unknown)`: "
        f"{stats['split_count_unknown_rows']}.",
        f"- Distinct single GPUs: {stats['distinct_gpus']}; distinct GPU configs: {stats['distinct_gpu_configs']}.",
        "",
        "## 2. Usable rows and cells",
        "",
        _table(["drop reason", "rows"], [[k, v] for k, v in stats["drop_reasons"].items()]),
        "",
        f"- Usable rows: {stats['usable_rows']}. Outlier rows (outside 1.5 x IQR, cells with n>=4): "
        f"{stats['outlier_rows']} (marked, excluded from cell stats and from the fit).",
        f"- Cells: {stats['cells']} ({', '.join(f'{k}: {v}' for k, v in stats['cells_by_test_kind'].items())}).",
        "",
        "## 3. Top 20 GPUs by comments",
        "",
        _table(["#", "GPU", "vendor", "comments", "rows", "usable comments"],
               [[i + 1, g["name"], g["vendor"], g["n_comments"], g["n_rows"], g["n_comments_usable"]]
                for i, g in enumerate(gpus[:20])]),
        "",
        "## 4. Fitted speed model",
        "",
        "log(tps) ~ gpu_config + api + depth bucket + fa + log(size / 3.56 GiB), Huber M-estimate, weights 1/rows-per-comment.",
        "",
        _table(["test", "rows", "comments", "tps at reference (exp intercept)", "size slope",
                "residual scale (log)", "reference levels"],
               [[k, c["n_rows"], c["n_comments"], round(math.exp(c["intercept"]), 2),
                 round(c["log_size_slope"], 3), round(c["scale_log"], 3),
                 ", ".join(f"{a}={b}" for a, b in c["references"].items())]
                for k, c in coefficients.items()]),
        "",
        "The tps value is the reference config (most common GPU config, api, depth and fa) at 3.56 GiB. "
        "Term-level coefficients are in the pack.",
        "",
        "## 5. Backtest",
        "",
        f"{backtest['method']}.",
        "",
    ]
    for name, key in (("Regression (fitted model)", "regression"), ("Reference scaling (llama-7B Q4_0, by size)",
                                                                       "reference_scaling")):
        b = backtest[key]
        rows = [[r["group"], r["n_heldout"], _pct(r["coverage"]), _pct(r["mdape"]), _pct(r["p90_ape"])]
                for r in [b["overall"], *b["by_api"], *b["by_test_kind"]]]
        lines += [f"### {name}", "", _table(["group", "held-out rows", "coverage", "MdAPE", "P90 APE"], rows), ""]
    lines += [
        "## 6. Limits of v0",
        "",
        "- `dev` values are backend device indexes (`Vulkan1`, `CUDA0`), not GPU names, so the `dev` rule "
        "matches no rows; the API narrows vendors instead.",
        "- Model size comes from `size_gib` per row; active parameters of MoE models are not used.",
        "- Reference scaling scales by size for both pp and tg, as the design says; pp is compute-bound, "
        "so expect larger errors there.",
        "- The `fa` and depth terms are fitted on whatever settings the comments used; unseen levels are "
        "not predicted.",
        "- No uncertainty intervals yet; the backtest errors are the only error measure.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
