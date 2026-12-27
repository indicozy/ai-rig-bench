#!/usr/bin/env python3
"""Render a seed-run JSONL file (one or many models) as a Markdown report.

Usage:
  python3 -I tools/seed/summarize.py data/seed/2026-12-15-llm.jsonl \
      [--out docs/seed/2026-12-15-llm.md] [--catalog catalog/models.json]

Without --out the Markdown goes to stdout. Rows are grouped by (hf_id, quant,
config, depth); when a group was written more than once the newest run (largest
`date`) wins. Sizes are MiB as nvidia-smi reports them (1 MiB = 1048576 bytes).
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = ["gpu0", "gpu1", "split"]
DEPTHS = [0, 4096, 16384]
MIB = 1024 * 1024
# Per-model caveats printed under the model heading.
NOTES = {
    "openai/gpt-oss-20b": (
        "The original release stores MoE experts as MXFP4. The catalog has no MXFP4 quant, so "
        "the file benched is `unsloth/gpt-oss-20b-GGUF` Q4_K_M (11.6 GB), a different quantization. "
        "Numbers apply to that file, not to the MXFP4 original."),
}


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def latest_groups(rows):
    """Map (hf_id, quant, config, depth) -> rows of the newest run for that key."""
    best = {}
    for r in rows:
        key = (r["hf_id"], r["quant"], r["config"], r.get("depth", -1))
        date = str(r.get("date", ""))
        if key not in best or date > best[key][0]:
            best[key] = (date, [r])
        elif date == best[key][0]:
            best[key][1].append(r)
    return {k: v[1] for k, v in best.items()}


def catalog_entry(catalog, hf_id):
    for m in catalog:
        if m.get("hf_id") == hf_id:
            return m
    return None


def kv_formula(entry):
    """Expected f16 KV bytes per token: 2 (K,V) x full-attn layers x kv_heads x head_dim x 2 bytes.

    For models with sliding-window layers (gemma-3) the sliding layers keep only the
    window, so they do not add to the per-token slope beyond the window. Returns
    (formula_bytes, all_layer_bytes, note).
    """
    if not entry:
        return None, None, "model not in catalog"
    layers = entry.get("num_hidden_layers")
    kv = entry.get("num_key_value_heads")
    hd = entry.get("head_dim") or (entry["hidden_size"] // entry["num_attention_heads"])
    per_layer = 2 * kv * hd * 2
    types = (entry.get("extra") or {}).get("layer_types_count") or {}
    full = types.get("full_attention")
    all_bytes = per_layer * layers
    if full is None:
        return all_bytes, all_bytes, "all layers full attention"
    note = (f"{full} full-attention + {types.get('sliding_attention')} sliding "
            f"(window {entry.get('sliding_window')}); sliding layers add no slope past the window")
    return per_layer * full, all_bytes, note


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def ratio(a, b):
    return a / b if a and b else None


def tps(rs, prefix):
    return next((r.get("tps") for r in rs if str(r.get("test", "")).startswith(prefix)), None)


def model_label(hf_id, quant):
    return f"{hf_id} {quant}"


def short_mode(pm):
    m = re.search(r"mode:\s+(\S+)", pm or "")
    return m.group(1) if m else (pm or "-")


def norm_powermode(pm):
    """Powermode text without the per-GPU clock sample, so equal settings compare equal."""
    s = re.sub(r"clock \d+ MHz", "clock <sampled> MHz", pm or "-")
    return re.sub(r"\s+", " ", s)


def cond_cell(row):
    """'W limit / max °C' for the GPUs a row used; '-' when the row has no conditions."""
    c = row.get("conditions")
    if not c:
        return "-"
    devs = row.get("devices") or []
    per_gpu = [c.get(str(g)) or {} for g in devs]
    limits = [((d.get("pre") or {}).get("enforced.power.limit")) for d in per_gpu]
    temps = [d.get("max_temp_c") for d in per_gpu]
    limits = [x for x in limits if x is not None]
    temps = [x for x in temps if x is not None]
    lim = fmt(min(limits), 0) if limits else "-"
    tmp = fmt(max(temps), 0) if temps else "-"
    return f"{lim} / {tmp}"


def total_peak(row, config):
    peak = row.get("peak_vram_mb") or {}
    if config == "gpu0":
        return peak.get("0")
    if config == "gpu1":
        return peak.get("1")
    return sum(v for v in (peak.get("0"), peak.get("1")) if v is not None)


def build(rows, catalog):
    groups = latest_groups(rows)
    models = []
    for r in rows:
        k = (r["hf_id"], r["quant"])
        if k not in models:
            models.append(k)
    # Stable sort by family name, then size text, is not needed: keep file order.
    out = []
    out.append("# Seed LLM benchmark, 2026-12-15\n")

    dates = sorted({str(r.get("date", ""))[:8] for r in rows if r.get("date")})
    gpus = set()
    for r in rows:
        for g in r.get("cuda_devices_seen") or []:
            m = re.match(r"Device (\d+): ([^,]+)", g)
            if m:
                gpus.add((int(m.group(1)), m.group(2)))
    drivers = sorted({str(r.get("driver")) for r in rows if r.get("driver")})
    llama = sorted({str(r.get("llama_bench_version")) for r in rows if r.get("llama_bench_version")})
    commits = sorted({m.group(1) for v in llama for m in [re.search(r"commit (\w+)", v)] if m})
    pms = {}
    for r in rows:
        pm = norm_powermode(r.get("powermode"))
        pms[pm] = pms.get(pm, 0) + 1
    modes = sorted({str(r.get("ai_resources_mode")) for r in rows if r.get("ai_resources_mode")})
    out.append("## Setup\n")
    iso = [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in dates]
    out.append(f"- Date: {', '.join(iso) if iso else '-'}")
    out.append("- GPUs (CUDA): " + "; ".join(f"GPU{i}: {n}" for i, n in sorted(gpus)))
    out.append(f"- Driver: {', '.join(drivers)}")
    out.append(f"- llama.cpp: commit {', '.join(commits) if commits else '-'} "
               f"(`{llama[0] if llama else '-'}`)")
    out.append(f"- ai-resources mode at run time: {', '.join(modes) if modes else '-'}")
    out.append("- Powermode per row: the table column shows the mode name. The full setting "
               "(sampled GPU clocks removed) seen per row:")
    for pm, n in sorted(pms.items(), key=lambda kv: -kv[1]):
        out.append(f"  - {n} rows: `{pm}`")
    out.append("- Flags: `-p 512 -n 128 -d <depth> -fa 1 -ngl 99 -r 3 -o jsonl`; "
               "split adds `-sm layer` and both GPUs. Peak VRAM = max nvidia-smi memory.used "
               "during the run minus the idle baseline, per GPU, 200 ms polling.")
    out.append("- Status `oom` means llama-bench failed to load or allocate on the config; "
               "the row is kept, no speed is reported.\n")

    out.append("## Results per model\n")
    per_model = {}
    for hf_id, quant in models:
        label = model_label(hf_id, quant)
        first = next(r for r in rows if r["hf_id"] == hf_id and r["quant"] == quant)
        file_mib = first["file_bytes"] / MIB
        out.append(f"### {label}\n")
        out.append(f"File `{first['file']}`, {first['file_bytes']} bytes ({file_mib / 1024:.2f} GiB).")
        if hf_id in NOTES:
            out.append(f"\nNote: {NOTES[hf_id]}")
        out.append("")
        has_cond = any(rs and rs[0].get("conditions") for (h, q, _c, _d), rs in groups.items()
                       if (h, q) == (hf_id, quant))
        cond_hdr = " W limit / max °C |" if has_cond else ""
        cond_sep = "---|" if has_cond else ""
        out.append("| config | depth | pp512 tok/s | tg128 tok/s | peak GPU0 (MiB) | peak GPU1 (MiB) |"
                   + cond_hdr + " powermode | status |")
        out.append("|---|---|---|---|---|---|" + cond_sep + "---|---|")
        speeds = {}
        for config in CONFIGS:
            for depth in DEPTHS:
                rs = groups.get((hf_id, quant, config, depth))
                if not rs:
                    out.append(f"| {config} | {depth} | - | - | - | - | " + ("- | " if has_cond else "") + "- | not run |")
                    continue
                status = rs[0]["status"]
                pm = short_mode(rs[0].get("powermode"))
                if status != "ok":
                    cc = f"{cond_cell(rs[0])} | " if has_cond else ""
                    out.append(f"| {config} | {depth} | - | - | - | - | " + cc + f"{pm} | {status} |")
                    speeds[(config, depth)] = {"status": status}
                    continue
                pp, tg = tps(rs, "pp"), tps(rs, "tg")
                vram = rs[0]["peak_vram_mb"]
                speeds[(config, depth)] = {"status": "ok", "pp": pp, "tg": tg, "row": rs[0]}
                cc = f"{cond_cell(rs[0])} | " if has_cond else ""
                out.append(f"| {config} | {depth} | {fmt(pp)} | {fmt(tg)} | "
                           f"{fmt(vram.get('0'), 0)} | {fmt(vram.get('1'), 0)} | " + cc + f"{pm} | ok |")
        out.append("")
        per_model[(hf_id, quant)] = {"speeds": speeds, "file_mib": file_mib, "first": first}

    # Finding 1: GPU0 (x8, display) vs GPU1 (x4)
    out.append("## Finding 1: GPU0 (x8, display) vs GPU1 (x4)\n")
    out.append("Ratio = GPU0 / GPU1 for the single-GPU configs at each depth (both ok).\n")
    out.append("| model | tg ratio d0 / d4096 / d16384 | pp ratio d0 / d4096 / d16384 |")
    out.append("|---|---|---|")
    f1_tg = []
    for (hf_id, quant), m in per_model.items():
        sp = m["speeds"]
        tgs, pps = [], []
        for d in DEPTHS:
            a, b = sp.get(("gpu0", d)), sp.get(("gpu1", d))
            if a and b and a["status"] == "ok" and b["status"] == "ok":
                tgs.append(ratio(a["tg"], b["tg"]))
                pps.append(ratio(a["pp"], b["pp"]))
            else:
                tgs.append(None)
                pps.append(None)
        f1_tg.extend(x for x in tgs if x)
        cell = lambda xs: " / ".join(fmt(x, 3) if x else "-" for x in xs)
        out.append(f"| {model_label(hf_id, quant)} | {cell(tgs)} | {cell(pps)} |")
    if f1_tg:
        out.append(f"\nAcross {len(f1_tg)} depth points, tg GPU0/GPU1 is {min(f1_tg):.3f} to {max(f1_tg):.3f} "
                   f"(GPU0 faster in {sum(x > 1 for x in f1_tg)} of {len(f1_tg)}). "
                   "GPU0 has the x8 link and also drives the display, so this ratio mixes both causes. "
                   "The data here cannot separate them.\n")
    else:
        out.append("\nNo model had both single-GPU configs ok.\n")

    # Finding 2: split vs best single GPU
    out.append("## Finding 2: split vs best single GPU\n")
    out.append("Ratio = split / best single GPU (max of gpu0, gpu1 tg or pp) at each depth.\n")
    out.append("| model | tg split/best d0 / d4096 / d16384 | pp split/best d0 / d4096 / d16384 | note |")
    out.append("|---|---|---|---|")
    f2_tg, f2_pp, f2_nobase = [], [], []
    for (hf_id, quant), m in per_model.items():
        sp = m["speeds"]
        tgs, pps, notes = [], [], []
        for d in DEPTHS:
            s = sp.get(("split", d))
            singles = [sp.get((c, d)) for c in ("gpu0", "gpu1")]
            ok_singles = [x for x in singles if x and x["status"] == "ok"]
            if not (s and s["status"] == "ok") or not ok_singles:
                tgs.append(None)
                pps.append(None)
                continue
            best_tg = max(x["tg"] for x in ok_singles)
            best_pp = max(x["pp"] for x in ok_singles)
            tgs.append(ratio(s["tg"], best_tg))
            pps.append(ratio(s["pp"], best_pp))
        f2_tg.extend(x for x in tgs if x)
        f2_pp.extend(x for x in pps if x)
        if all(x is None for x in tgs):
            single = [sp.get((c, 0), {}).get("status", "not run") for c in ("gpu0", "gpu1")]
            notes.append(f"single GPU: gpu0 {single[0]}, gpu1 {single[1]}; no speed comparison")
            f2_nobase.append(model_label(hf_id, quant))
        cell = lambda xs: " / ".join(fmt(x, 3) if x else "-" for x in xs)
        out.append(f"| {model_label(hf_id, quant)} | {cell(tgs)} | {cell(pps)} | {'; '.join(notes) or '-'} |")
    if f2_tg:
        out.append(f"\nWhere both run, split tg is {min(f2_tg):.3f} to {max(f2_tg):.3f} of the best single GPU "
                   f"(split faster in {sum(x > 1 for x in f2_tg)} of {len(f2_tg)}); "
                   f"pp is {min(f2_pp):.3f} to {max(f2_pp):.3f}.")
    if f2_nobase:
        out.append("No single-GPU baseline (weights do not fit one 16 GB card) for: "
                   + ", ".join(f2_nobase) + ". Split is the only measured config for them.")
    out.append("")

    # Finding 3: VRAM overhead and KV slope
    out.append("## Finding 3: VRAM overhead and KV slope\n")
    out.append("Overhead = peak VRAM (summed over the GPUs the config uses) minus the GGUF file size. "
               "It covers KV cache, compute buffers and CUDA context, so it is not KV alone.\n")
    out.append("| model | config | overhead d0 / d4096 / d16384 (MiB) | measured slope (bytes/token) | KV formula (bytes/token) | ratio | note |")
    out.append("|---|---|---|---|---|---|---|")
    f3 = {"single": [], "split": [], "sliding": []}
    for (hf_id, quant), m in per_model.items():
        sp = m["speeds"]
        entry = catalog_entry(catalog, hf_id)
        formula, all_layers, note = kv_formula(entry)
        file_mib = m["file_mib"]
        picked = False
        for config in CONFIGS:
            rows_c = [sp.get((config, d)) for d in DEPTHS]
            if not all(x and x["status"] == "ok" for x in rows_c):
                continue
            totals = [total_peak(x["row"], config) for x in rows_c]
            over = [t - file_mib if t is not None else None for t in totals]
            slope = (totals[2] - totals[0]) * MIB / 16384 if totals[0] is not None and totals[2] is not None else None
            ratio_s = ratio(slope, formula) if slope and formula else None
            out.append(f"| {model_label(hf_id, quant)} | {config} | "
                       f"{' / '.join(fmt(x, 0) for x in over)} | {fmt(slope, 0)} | "
                       f"{fmt(formula, 0)} | {fmt(ratio_s, 2)} | {note} |")
            if ratio_s:
                if "sliding" in note:  # gemma-3 and gpt-oss
                    f3["sliding"].append(ratio_s)
                else:
                    f3["split" if config == "split" else "single"].append(ratio_s)
            picked = True
        if not picked:
            out.append(f"| {model_label(hf_id, quant)} | - | - | - | {fmt(formula, 0)} | - | no config ok at all depths |")
    def span(xs):
        return f"{min(xs):.2f} to {max(xs):.2f} ({len(xs)} points)" if xs else "none"
    out.append("\nMeasured slope / formula: single-GPU all-full-attention models " + span(f3["single"])
               + "; split " + span(f3["split"]) + "; models with sliding-window layers (gemma-3, gpt-oss) " + span(f3["sliding"]) + ".")
    out.append("Sliding-window layers cap their KV at the window (1024 for gemma-3, 128 for gpt-oss), so they "
               "should add no slope past the window. The gap above the full-layer formula for gemma-3 is "
               "therefore not explained by KV alone. "
               "Compute buffers also grow with depth and are counted in peak VRAM. This report does not separate them.")
    out.append("Negative overhead at depth 0 (Qwen3-8B Q8_0, single GPU) means peak VRAM was below the file size. "
               "This report does not explain it.\n")
    out.append("KV formula: 2 (K,V) x full-attention layers x kv_heads x head_dim x 2 bytes (f16 KV). "
               "The catalog fields are `num_hidden_layers`, `num_key_value_heads`, `head_dim`, and "
               "`extra.layer_types_count` for gemma-3.\n")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out")
    ap.add_argument("--catalog", default=str(REPO / "catalog" / "models.json"))
    a = ap.parse_args()
    cat = json.loads(Path(a.catalog).read_text())
    catalog = cat["models"] if isinstance(cat, dict) and "models" in cat else cat
    text = build(load_rows(a.jsonl), catalog)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
