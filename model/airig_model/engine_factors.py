"""Speed of other engines relative to llama.cpp, from our own runs (pack key `engine_factors`)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

SEED_DIR = Path(__file__).resolve().parents[2] / "data" / "seed"
SEED_FILES = ("2026-12-16-sweep.jsonl", "2026-12-16-prose.jsonl", "2026-12-16-gap.jsonl")
BASELINE = {"engine": "llama.cpp", "version": "b13335", "format": "q4_k_m"}
GPU_IDS = ["nvidia-rtx-5060-ti-16gb"]
KIND = {"qwen3-14b": "dense", "qwen3.5-9b": "dense", "qwen3.8-27b": "dense", "qwen4-35b-a3b": "moe", "gpt-oss-20b": "moe"}
# config -> (setup, split)
SETUP = {"gpu0": ("one_gpu", None), "gpu1": ("one_gpu", None), "single": ("one_gpu", None),
         "layer-split": ("two_gpus", "layer"), "tp2": ("two_gpus", "tensor"), "expert-offload": ("gpu_ram", None)}
# No Q4_K_M of the 27B fits one 16 GB card, so the 3-bit runs pair with each other.
BASELINE_FORMAT = {("qwen3.8-27b", "one_gpu"): "iq3_s"}

# These runs left 4 GB of the card free (--n-cpu-moe 24), which made the other engines look faster than they are. The
# "offload-full" cells replace them.
SKIP_CELLS = {"llamacpp-qwen4-q4km-offload-draft-off", "llamacpp-qwen4-q4km-offload-draft-on"}


def _usable(row: dict) -> bool:
    version = str(row.get("engine_version"))
    # The sweep file did not record drafting, and it is on by default for some engines. Qwen3 14B has no drafter.
    known_drafting = bool(row.get("drafting")) or row.get("model_label") == "qwen3-14b"
    return (row.get("status") == "ok" and row.get("cell") not in SKIP_CELLS and row.get("config") in SETUP and row.get("model_label") in KIND
            and bool(row.get("tps")) and known_drafting and "rc" not in version and "dev" not in version)


def _summary(by_model: dict[str, list[float]]) -> dict:
    ratios = [r for v in by_model.values() for r in v]
    return {"factor": round(geometric_mean(median(v) for v in by_model.values()), 4),
            "min": round(min(ratios), 4), "max": round(max(ratios), 4), "n_models": len(by_model)}


def build_engine_factors(seed_dir: Path = SEED_DIR) -> dict:
    """Each ratio pairs two rows of the same file, model, setup, card (one_gpu only), test and depth; tg128 and tg256
    count as one test. The baseline is llama.cpp without drafting, split by layers on two cards. Median over cards per
    model, then the geometric mean over models; min and max are over the single ratios. A depth that was not measured is
    left out. llama.cpp itself is a row only where it ran with drafting."""
    rows = []
    for name in SEED_FILES:
        path = Path(seed_dir) / name
        if path.exists():
            rows += [(name, r) for r in map(json.loads, path.read_text().splitlines()) if _usable(r)]

    def key(name: str, r: dict) -> tuple:
        setup = SETUP[r["config"]][0]
        return (name, r["model_label"], setup, r["devices"][0] if setup == "one_gpu" else None,
                "tg" if r["test"].startswith("tg") else r["test"], r["depth"])

    base = defaultdict(list)
    for name, r in rows:
        setup, split = SETUP[r["config"]]
        fmt = BASELINE_FORMAT.get((r["model_label"], setup), BASELINE["format"])
        if ((r["engine"], r["engine_version"], r["format"]) == (BASELINE["engine"], BASELINE["version"], fmt)
                and r.get("drafting") != "on" and split != "tensor"):
            base[key(name, r)].append(r["tps"])

    found: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for name, r in rows:
        k = key(name, r)
        setup, split = SETUP[r["config"]]
        fmt = BASELINE_FORMAT.get((r["model_label"], setup), BASELINE["format"])
        if k not in base or (r["engine"] == BASELINE["engine"] and r["format"] != fmt):
            continue
        drafting = r.get("drafting") == "on"
        if k[4] == "tg":
            slot = ("tg_drafting" if drafting else "tg", r["depth"])
        elif k[4] == "pp512" and not drafting:
            slot = ("pp512", 0)
        else:
            continue
        group = (setup, KIND[r["model_label"]], r["engine"], r["engine_version"], r["format"], split, fmt)
        found[group][slot][r["model_label"]].append(r["tps"] / median(base[k]))

    out = []
    for group, slots in sorted(found.items(), key=lambda kv: [str(x).lower() for x in kv[0]]):
        setup, kind, engine, version, fmt, split, base_fmt = group
        depths = {k: [{"depth": d, **_summary(slots[s, d])} for s, d in sorted(slots) if s == k]
                  for k in ("tg", "tg_drafting")}
        if engine == BASELINE["engine"] and not depths["tg_drafting"]:
            continue
        out.append({"setup": setup, "kind": kind, "engine": engine, "version": version, "format": fmt, "split": split,
                    "baseline_format": base_fmt, "models": sorted({m for by_model in slots.values() for m in by_model}),
                    "tg": depths["tg"], "pp512": _summary(slots["pp512", 0]) if ("pp512", 0) in slots else None,
                    "tg_drafting": depths["tg_drafting"]})
    return {"baseline": dict(BASELINE), "gpu_ids": list(GPU_IDS), "rows": out}
