"""Import the vladmandic SD benchmark rows into data/parsed/sd-vladmandic.jsonl (local only, not published).

Input: the raw JSON list of positional rows (no header). Only 11-element rows are parsed; other
lengths are dropped and counted as schema_variant. Dropped: usernames, notes, version URLs.
GPU status: resolved | unresolved | no_gpu (VRAM-only, " 0GB", "GPU 设备:" prefix, unknown
format as unparsed) | gpu_error ("error:..."). Only whitelisted keys are kept from the
optimizations/settings strings. Batch sizes are unlabelled in the source: kept as a positional list.

Usage (from model/):  uv run python -m airig_model.import_sd --raw ../data/raw/sd/vladmandic-2026-12-15.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from airig_model.import_common import DB_DOCS, PARSED, make_matcher, md_table, resolve_slug, share, top, write_jsonl

APP_KEYS = ("app", "updated", "hash")
SYSTEM_KEYS = ("arch", "cpu", "system", "release", "python")
LIB_KEYS = ("torch", "xformers", "diffusers", "transformers")
OPT_KEYS = ("pipeline", "crossattention", "flags", "compute", "compile", "dtype")
SET_KEYS = ("pipeline", "model", "vae", "width", "height")

VRAM_ONLY = re.compile(r"^(\d+(?:\.\d+)?)GB$")
GPU_BODY = re.compile(r"^(?:GPU 设备:|device:)\s*(.*)$")
NAME_STOP = re.compile(r"\s+(?:\(|\[|cuda:|hip:|cudnn:|driver:|\d+(?:\.\d+)?GB\s*$)")
VRAM_TAIL = re.compile(r"(\d+(?:\.\d+)?)GB\s*$")


def kv_fields(text: str | None, keys: tuple, stop: tuple = ()) -> dict:
    """Split 'k:value k2:value2' strings. Values run until the next key in keys+stop.
    Only keys are returned; stop-only keys (e.g. url) are never returned."""
    if not text:
        return {}
    alt = "|".join(keys + stop)
    out_alt = "|".join(keys)
    pat = re.compile(rf"(?:^|\s)({out_alt}):(.*?)(?=\s+(?:{alt}):|$)")
    return {m[1]: m[2].strip() for m in pat.finditer(text)}


def parse_gpu(text: str | None, matcher) -> tuple[dict, str]:
    out = {"name": None, "backend": None, "cuda": None, "cudnn": None, "driver": None,
           "hip": None, "vram_gb": None, "slug": None}
    text = (text or "").strip()
    if text.startswith("error"):
        return out, "gpu_error"
    m = VRAM_ONLY.match(text)
    if m:
        out["vram_gb"] = float(m[1]) or None
        return out, "no_gpu"
    if text.startswith("GPU 设备:"):
        return out, "no_gpu"
    body = GPU_BODY.match(text)
    if not body:
        return out, "unparsed"
    rest = body[1]
    name = NAME_STOP.split(rest, maxsplit=1)[0].strip() or None
    for key in ("cuda", "cudnn", "driver", "hip"):
        found = re.search(rf"\b{key}:(\S+)", rest)
        if found:
            out[key] = found[1]
    vram = VRAM_TAIL.search(rest)
    if vram:
        out["vram_gb"] = float(vram[1]) or None
    backend = "cuda" if out["cuda"] else ("hip" if (out["hip"] or "ZLUDA" in rest) else None)
    out["backend"] = backend
    out["name"] = name
    out["slug"] = resolve_slug(matcher, name, {"cuda": "nvidia", "hip": "amd"}.get(backend))
    return out, ("resolved" if out["slug"] else "unresolved")


def clean_model(value: str | None) -> str | None:
    """Model file name without the trailing [hash] and without any directory part."""
    if not value:
        return None
    value = re.sub(r"\s*\[[^\]]*\]\s*$", "", value.strip())
    return re.split(r"[\\/]", value)[-1] or None


def parse_its(text: str) -> list:
    if not text or not text.strip():
        return []
    out = []
    for part in text.split(" / "):
        try:
            out.append(float(part))
        except ValueError:
            out.append(None)
    return out


def parse_row(row, matcher) -> dict | None:
    """One positional row -> output dict, or None for off-schema rows (counted by the caller)."""
    if not isinstance(row, list) or len(row) != 11:
        return None
    rid, date, its, version, system, libs, gpu, opt, settings, _user, _note = row
    gpu_out, status = parse_gpu(gpu, matcher)
    set_f = kv_fields(settings, SET_KEYS)
    bare_model = None if set_f else ((settings or "").strip() or None)
    model = clean_model(set_f.get("model") or bare_model)
    width, height = set_f.get("width", ""), set_f.get("height", "")
    return {
        "source": "vladmandic",
        "id": rid,
        "date": date,
        "its_values": parse_its(its),
        "app": kv_fields(version, APP_KEYS, stop=("url",)),
        "system": kv_fields(system, SYSTEM_KEYS),
        "libs": kv_fields(libs, LIB_KEYS),
        "gpu": gpu_out,
        "gpu_status": status,
        "gpu_slug": gpu_out["slug"],
        "optimizations": kv_fields(opt, OPT_KEYS),
        "settings": {
            "pipeline": set_f.get("pipeline"),
            "model": model,
            "vae": set_f.get("vae"),
            "width": int(width) if width.isdigit() else None,
            "height": int(height) if height.isdigit() else None,
        },
    }


def load_rows(raw: Path, matcher) -> tuple[list[dict], dict]:
    data = json.loads(raw.read_text(encoding="utf-8"))
    rows, counts = [], {"raw_rows": len(data), "schema_variant": 0}
    for item in data:
        parsed = parse_row(item, matcher)
        if parsed is None:
            counts["schema_variant"] += 1
        else:
            rows.append(parsed)
    return rows, counts


def render_stats(rows: list[dict], counts: dict) -> str:
    n = len(rows)
    statuses = ("resolved", "unresolved", "no_gpu", "gpu_error", "unparsed")
    status = {s: sum(1 for r in rows if r["gpu_status"] == s) for s in statuses}
    with_gpu = status["resolved"] + status["unresolved"]
    unresolved = top(r["gpu"]["name"] for r in rows if r["gpu_status"] == "unresolved")
    top_gpus = top(r["gpu_slug"] for r in rows if r["gpu_status"] == "resolved")
    models = top(r["settings"]["model"] for r in rows)
    resolutions = top(
        f"{r['settings']['width']}x{r['settings']['height']}" if r["settings"]["width"] else None
        for r in rows
    )
    no_res = sum(1 for r in rows if not r["settings"]["width"])
    apps = top(r["app"].get("app") for r in rows)
    lines = [
        "# vladmandic SD benchmark rows: import stats",
        "",
        "Local import only. Generated by `model/airig_model/import_sd.py` from the raw JSON. "
        "Output: `data/parsed/sd-vladmandic.jsonl` (gitignored, not published).",
        "",
        "## Licence",
        "",
        "Repo code: MIT (Copyright 2023 Vladimir Mandic). The benchmark submissions have no data "
        "terms and are opt-in. **Publishing the rows needs permission from the owner.**",
        "",
        "## Rows",
        "",
        f"- Raw rows: {counts['raw_rows']}",
        f"- Off-schema rows dropped (not 11 fields): {counts['schema_variant']}",
        f"- Rows written: {n}",
        "",
        "## GPU status counts",
        "",
        md_table(list(status.items()), head=("gpu_status", "rows")),
        "",
        "`no_gpu` covers VRAM-only (\" 12GB\"), \" 0GB\" (CPU or Apple rows) and the `GPU 设备:` "
        "prefix, which is not parsed. `unparsed` is an unknown GPU format.",
        "",
        "## GPU resolution",
        "",
        f"- GPU-resolved share (all rows): {share(status['resolved'], n)}",
        f"- GPU-resolved share (rows with a GPU string): {share(status['resolved'], with_gpu)}",
        "",
        "## Top unresolved GPU strings",
        "",
        md_table(unresolved, head=("raw GPU name", "rows")),
        "",
        "## Top GPUs (resolved rows, catalog id)",
        "",
        md_table(top_gpus, head=("gpu_slug", "rows")),
        "",
        "## Models, resolutions and apps",
        "",
        md_table(models, head=("model", "rows")),
        "",
        md_table(resolutions, head=("resolution", "rows")),
        "",
        f"Rows without a resolution (old format, not defaulted): {no_res}",
        "",
        md_table(apps, head=("app", "rows")),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True, type=Path, help="raw vladmandic JSON (list of rows)")
    ap.add_argument("--out", type=Path, default=PARSED / "sd-vladmandic.jsonl")
    ap.add_argument("--stats", type=Path, default=DB_DOCS / "sd-vladmandic-stats.md")
    args = ap.parse_args(argv)
    rows, counts = load_rows(args.raw, make_matcher())
    write_jsonl(rows, args.out)
    args.stats.write_text(render_stats(rows, counts), encoding="utf-8")
    print(f"sd-vladmandic: {len(rows)} rows -> {args.out}; stats -> {args.stats}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
