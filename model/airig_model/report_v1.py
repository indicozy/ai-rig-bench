"""docs/model/v1-report.md: resolution, efficiency per vendor|api, backtest v0 vs v1, 5060 Ti predictions."""

from __future__ import annotations

from pathlib import Path


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def _pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _n(v):
    return "n/a" if v is None else f"{v:.3f}"


def write_v1_report(path: Path, s: dict) -> None:
    res, sn, bt, m = s["resolution"], s["sanity"], s["backtest"], s["model"]
    L = [f"# Pack v1 report (generated {s['generated']})", "",
         "Pack v1 (part a, Python only): GPU mentions resolved to catalog canonical ids, and a "
         "bandwidth-normalised tg speed model. Built by `cd model && uv run python -m airig_model build --pack-version 1`. "
         "Pack: `data/pack/pack-v1.json` (%d bytes). v0 output and v0 report are unchanged." % s["pack_bytes"], "",
         "## 1. Resolution", ""]
    L.append(_table(["", "v0 (rule-based names)", "v1 (catalog Matcher)"], [
        ["rows", res["v0"]["rows"], res["v1"]["rows"]],
        ["CPU rows", res["v0"]["cpu_rows"], res["v1"]["cpu_rows"]],
        ["non-CPU rows", res["v0"]["non_cpu_rows"], res["v1"]["non_cpu_rows"]],
        ["GPU resolved (non-CPU)", res["v0"]["gpu_resolved_rows"], res["v1"]["gpu_resolved_rows"]],
        ["GPU resolved % (non-CPU)", f'{res["v0"]["gpu_resolved_pct"]}%', f'{res["v1"]["gpu_resolved_pct"]}%'],
        ["distinct GPUs", "", res["distinct_gpus_v1"]],
    ]))
    L += ["", "v1 resolution rules: " + ", ".join(f"{k}={v}" for k, v in res["v1_rules"].items()),
          f"Multi-GPU rows (v1): {res['v1_multi_gpu_rows']}. Unresolved comments (v1): {res['unresolved_comments_v1']}.", ""]
    L += ["## 2. Sanity filters (D19)", "",
          "Ignored rows never enter cells, fits or backtests. Counts per reason:", ""]
    L.append(_table(["reason", "rows"], [[k, v] for k, v in sn["ignored_by_reason"].items()] + [["total", sn["ignored_total"]]]))
    L += ["", "Flags (kept rows): " + ", ".join(f"{k}={v}" for k, v in sn["flags"].items()), "",
          "Ten most extreme ignored rows (ceiling ratio):", ""]
    L.append(_table(["reason", "kind", "tps", "size GiB", "params B", "gpu", "bw GB/s", "fp16 TF", "ratio", "source"],
                    [[e["reason"], e["test_kind"], round(e["tps"], 2), round(e["size_gib"], 2), e["params_b"], e["gpu"],
                      e["bw_gbs"], e["fp16_tflops"], e["ratio"], e["source_url"]] for e in sn["most_extreme_ignored"]]))
    L += ["", f"Ten pp rows nearest the threshold (ratio {sn['pp_ceiling']:g}, log distance; both sides, kept and ignored):", ""]
    L.append(_table(["reason", "model", "tps", "size GiB", "gpu", "fp16 TF", "ratio", "source"],
                    [[e["reason"] or "kept", e["model"], round(e["tps"], 2), round(e["size_gib"], 2), e["gpu"],
                      e["fp16_tflops"], e["ratio"], e["source_url"]] for e in sn["pp_nearest_threshold"]]))
    tg_rows = sn["tg_over_bandwidth_rows"]
    L += ["", f"All {len(tg_rows)} tg_over_bandwidth rows, by GPU then model (ratio = tps x bytes / bandwidth):", ""]
    L.append(_table(["gpu", "model", "tps", "size GiB", "bw GB/s", "ratio", "source"],
                    [[e["gpu"], e["model"], round(e["tps"], 2), round(e["size_gib"], 2), e["bw_gbs"], e["ratio"],
                      e["source_url"]] for e in sorted(tg_rows, key=lambda e: (e["gpu"], e["model"], -e["ratio"]))]))
    L += ["", "## 3. Fit", "",
          f"tg dense single-GPU rows passing filters: {s['fit_base_rows'] + s['no_bw_dropped']}; "
          f"dropped for no catalog bandwidth: {s['no_bw_dropped']}; fitted rows: {s['fit_rows']}, "
          f"GPUs: {m['n_gpus']}, comments: {m['n_comments']}. Intercept {m['intercept']:.3f}, log-size slope "
          f"{m['log_size_slope']:.3f} (reference {m['reference_size_gib']} GiB), ridge lambda_gpu {m['lambda_gpu']}, "
          f"lambda_va {m['lambda_va']}, residual sd (log) {m['scale_log']:.3f}.", "",
          "Depth and fa effects (log, vs reference): " +
          ", ".join(f"depth {k}: {v:+.3f}" for k, v in m["depth"].items()) + "; " +
          ", ".join(f"fa {k}: {v:+.3f}" for k, v in m["fa"].items()), ""]
    L += ["## 4. Efficiency distribution per vendor|api (tg, fit rows)", "",
          "efficiency = tps x bytes / (bandwidth x 1e9). Median and IQR across rows.", ""]
    L.append(_table(["vendor|api", "rows", "GPUs", "median", "p25", "p75"],
                    [[k, v["rows"], v["gpus"], f"{v['median']:.3f}", f"{v['p25']:.3f}", f"{v['p75']:.3f}"]
                     for k, v in sorted(s["dist"].items(), key=lambda kv: -kv[1]["rows"])]))
    L += ["", "## 5. Backtest (tg, dense, single-GPU, outliers excluded)", "",
          bt["method"] + ".", ""]
    rows = []
    for label, key in (("10-fold by comment, all", ("cv10", "overall")), ("10-fold, size > 10 GiB", ("cv10", "large")),
                       ("leave-one-GPU-out, all", ("logo", "overall")), ("leave-one-GPU-out, size > 10 GiB", ("logo", "large"))):
        blk = bt[key[0]][key[1]]
        for mdl, name in (("pred0", "v0 regression"), ("pred1", "v1 physics")):
            r = blk[mdl]
            if r.get("note") == "n/a":
                rows.append([label, name, blk["n_rows"], "n/a", "n/a", "n/a", "n/a"])
                continue
            rows.append([label, name, blk["n_rows"], r["n_predicted"], _pct(r["coverage"]), _pct(r["mdape"]), _pct(r["p90_ape"])])
    L.append(_table(["setting", "model", "held-out rows", "predicted", "coverage", "MdAPE", "p90 APE"], rows))
    L += ["", "v0 cannot predict an unseen gpu_config (coverage 0 by construction). lambda_gpu is chosen by nested grouped CV; "
          "fixed-lambda 10-fold MdAPE by lambda_gpu: " + ", ".join(f"{k}: {_pct(v)}" for k, v in bt["lambda_gpu_cv_curve_cv10_mdape_v1"].items()) + ".", ""]
    L += ["## 6. Predicted tg for RTX 5060 Ti", "",
          "CUDA, depth 0, fa on, tg128. Catalog bandwidth 448 GB/s. Bare \"RTX 5060 Ti\" maps to the 16 GB entry "
          "(Matcher default: largest memory). The 8 GB entry is shown for comparison.", ""]
    prow = []
    for key, v in s["preds"].items():
        label, size = key.split("|")
        prow.append([label, size, "seen" if v["v1_gpu_seen"] else "unseen (vendor|api mean)",
                     round(v["v1"], 1) if v["v1"] is not None else None,
                     round(v["v0"], 1) if v["v0"] is not None else "n/a (unseen config)"])
    L.append(_table(["variant", "model GiB", "GPU term", "v1 tg tps", "v0 tg tps"], prow))
    L += ["", "## 7. Notes", "",
          "- MoE rows are excluded from the physics fit (active parameters are not in the row) and flagged.",
          "- Multi-GPU rows are excluded from the fit (one bandwidth does not describe a split run); they stay in cells.",
          "- The v0 comparison refits the v0 regression on the same rows; the shipped v0 backtest is in data/pack/pack-v0.json.",
          "- Seed rows (data/seed/2026-12-15-llm.jsonl, status ok only, 140 rows) are ingested as one comment group "
          "(SEED-2026-12-15-llm), so they carry the weight of one comment in the fit and form one fold. Single-GPU "
          "seed rows (gpu0, gpu1) enter the fit and the cells; split rows enter the cells only as `2x <gpu>`. "
          "A cell is one median over both GPU indices. Seed build numbers are local build counts (llama.cpp build 30, "
          "commit 969d733) and no corpus row carries that commit, so seed rows have no build number and an unknown era. "
          "The MoE flag for seed rows comes from catalog/models.json (num_experts), not MOE_RE.",
          "- Before seed ingest (commit 783cd5c): 10-fold by comment, all: v1 physics MdAPE 11.9% on 1558 rows; "
          "leave-one-GPU-out 18.3% on 1558 rows. The formula is unchanged; only the rows changed.",
          "- Unseen-GPU prediction multiplies the vendor|api mean by the depth, fa and size terms, so it is not a bare mean.",
          ""]
    L += ["", "## 8. Seed check (5060 Ti 16 GB, CUDA, depth 0, tg128)", "",
          "Measured = pack cell (median over gpu0 and gpu1, plus any corpus rows with the same key). "
          "In-fit = physics prediction from the model fitted with the seed rows. Held-out = physics prediction "
          "from a refit without the seed rows. Physics prediction does not use the cell. MoE rows have no "
          "physics prediction yet (MoE term is a later step).", ""]
    srows = []
    for r in s.get("seed_check", []):
        err = None
        if r["measured"] and r["heldout"]:
            err = 100 * (r["heldout"] / r["measured"] - 1)
        srows.append([r["model_id"], r["quant"], "MoE" if r["moe"] else "dense", r["seed_rows"],
                      round(r["measured"], 1) if r["measured"] else None, r["cell_rows"],
                      round(r["in_fit"], 1) if r["in_fit"] else ("n/a (MoE)" if r["moe"] else None),
                      round(r["heldout"], 1) if r["heldout"] else ("n/a (MoE)" if r["moe"] else None),
                      round(err, 1) if err is not None else None])
    L.append(_table(["model", "quant", "class", "seed rows", "Measured tg128 (cell)", "cell rows",
                     "physics in-fit", "physics held-out", "held-out vs Measured %"], srows))
    path.parent.mkdir(parents=True, exist_ok=True)
    from airig_model.report_v11 import keep_v11_section
    path.write_text(keep_v11_section(path, "\n".join(L)), encoding="utf-8")
