"""v1.1 section of docs/model/v1-report.md, between the markers. Also keeps that section across a v1 rewrite.

Run: cd model && uv run python -m airig_model.report_v11
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "model" / "v1-report.md"
PACK = ROOT / "data" / "pack" / "pack-v1.1.json"
CORPUS = ROOT / "data" / "parsed" / "llamacpp.jsonl"
START, END = "<!-- v1.1 start -->", "<!-- v1.1 end -->"
HF_IDS = {"Qwen/Qwen3-8B": "qwen3-8b", "google/gemma-3-12b-it": "gemma3-12b",
          "openai/gpt-oss-20b": "gpt-oss-20b", "Qwen/Qwen3-30B-A3B": "qwen3moe-30b-a3b"}


def splice(text: str, block: str) -> str:
    """Replace the marker block in text, or append block when the markers are absent."""
    if START in text and END in text:
        a = text.index(START)
        b = text.index(END) + len(END)
        return text[:a] + block + text[b:]
    return text.rstrip("\n") + "\n\n" + block + "\n"


def keep_v11_section(path: Path, new_text: str) -> str:
    """For a v1 rewrite: carry the existing v1.1 block over into the new text."""
    if not path.exists():
        return new_text
    old = path.read_text(encoding="utf-8")
    if START not in old or END not in old:
        return new_text
    block = old[old.index(START): old.index(END) + len(END)]
    return splice(new_text, block)


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def seed_measured(path: Path) -> dict:
    """(model, config, depth) -> ok tg128 Q4_K_M tps values, for the seed models in HF_IDS."""
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("status") != "ok" or r.get("tps") is None or r.get("hf_id") not in HF_IDS
                or r.get("quant") != "Q4_K_M" or r.get("test") != "tg128"):
            continue
        out[(HF_IDS[r["hf_id"]], r["config"], int(r.get("depth") or 0))].append(r["tps"])
    return out


def _frame():
    """The v1.1 frame, built as build_v1_1 builds it (corpus + seed, outliers marked)."""
    from airig_model.arch import load_archs
    from airig_model.cells import mark_outliers
    from airig_model.gpu_match import Matcher, load_catalog
    from airig_model.physics import prepare_v1_1
    from airig_model.prepare import load_rows
    from airig_model.seed import load_seed

    entries = load_catalog()
    catalog = {e["canonical_id"]: e for e in entries}
    df = prepare_v1_1(load_rows(CORPUS) + load_seed(), Matcher(entries), catalog, load_archs())
    df["is_outlier"] = False
    u = df["usable"]
    df.loc[u, "is_outlier"] = mark_outliers(df[u]).values
    return df, catalog


def seed_checks(lam: float, seed_path: Path) -> list[dict]:
    """In-fit (refit with seed rows) and held-out (refit without the seed comment group) v1.1 predictions."""
    from airig_model.physics import SEED_COMMENT_ID, SEED_GPU, fit_base_v1_1, fit_v1_1, predict_pack_v1_1

    df, catalog = _frame()
    base = fit_base_v1_1(df)
    m_in = fit_v1_1(base, lam_gpu=lam)
    m_held = fit_v1_1(base[base["comment_id"] != SEED_COMMENT_ID], lam_gpu=lam)
    meas = seed_measured(seed_path)
    bw = catalog[SEED_GPU]["bandwidth_gbs"]

    def row(model_id: str, depth: int) -> dict:
        r = df[(df["comment_id"] == SEED_COMMENT_ID) & (df["model_id"] == model_id)
               & (df["depth_b"] == depth)].iloc[0].to_dict()
        r.update({"gpu": SEED_GPU, "gpu_vendor": "nvidia", "api": "CUDA", "bw_gbs": bw, "fa": "1"})
        return r

    out = []

    def add(case: str, model_id: str, depth: int, measured: float, scale: float = 1.0) -> None:
        r = row(model_id, depth)
        pin = predict_pack_v1_1(m_in, r)
        pho = predict_pack_v1_1(m_held, r)
        pin = None if pin is None else pin * scale
        pho = None if pho is None else pho * scale
        out.append({"case": case, "depth": depth, "measured": measured,
                    "in_fit": pin, "heldout": pho,
                    "held_err": None if pho is None else 100 * (pho / measured - 1)})

    for case, key, model_id in (("qwen3-8b Q4_K_M", "qwen3-8b", "qwen3-8b"),
                                ("gemma-3-12b Q4_K_M", "gemma3-12b", "gemma3-12b"),
                                ("gpt-oss-20b Q4_K_M", "gpt-oss-20b", "gpt-oss-20b")):
        for d in (0, 4096, 16384):
            vals = meas[(key, "gpu0", d)] + meas[(key, "gpu1", d)]
            add(case, model_id, d, statistics.median(vals))
    # Split rows: slower card = the 5060 Ti (both indices resolve to the same catalog entry), x 0.9.
    for d in (0, 4096, 16384):
        add("qwen3-30b-a3b split vs 0.9 x single", "qwen3moe-30b-a3b", d,
            statistics.median(meas[("qwen3moe-30b-a3b", "split", d)]), scale=0.9)
    return out


def _bt_rows(bt: dict) -> list:
    rows = []
    for setting, key in (("10-fold by comment", "cv10"), ("leave-one-GPU-out", "logo")):
        for sub, label in (("all", "all"), ("dense depth0", "dense depth0"), ("depth>0", "depth>0"),
                           ("moe", "MoE"), ("large >10 GiB", "> 10 GiB")):
            blk = bt[key][sub]
            a, b = blk["v1"], blk["v1_1"]
            rows.append([setting, label, blk["n_heldout"],
                         _pct(a["mdape"]), _pct(a["p90_ape"]), _pct(a["coverage"]),
                         _pct(b["mdape"]), _pct(b["p90_ape"]), _pct(b["coverage"])])
    return rows


def build_section(pack: dict, seeds: list[dict]) -> str:
    bt, mdl, fam = pack["backtest"], pack["model"], pack["backtest"]["moe_family_check"]
    L = [START, "## 9. v1.1 (MoE active share, depth KV bytes, MoE multiplier)", "",
         "v1.1 is the same physics as v1 with two changes. Bytes per token use the active share of the "
         "weights (MoE expert shape) and the KV bytes of the arch at the row depth. MoE rows get one "
         "multiplier. Rows without a resolved arch use the embedded v1 block. Pack: "
         "`data/pack/pack-v1.1.json` (version %s, formula %s, generated %s). v1 output is unchanged."
         % (pack["version"], pack["formula"], pack["generated_at"]), "",
         "### 9.1 Backtest (tg128, single-GPU, outliers excluded)", "",
         bt["method"] + ". Held-out rows: %d. Scored on each model's own predictable rows; coverage is the share "
         "of held-out rows each model can predict." % bt["rows"], ""]
    L.append(_table(["setting", "subset", "held-out rows", "v1 MdAPE", "v1 p90", "v1 coverage",
                     "v1.1 MdAPE", "v1.1 p90", "v1.1 coverage"], _bt_rows(bt)))
    cv, lo = bt["cv10"]["depth>0"], bt["logo"]["depth>0"]
    L += ["", "Same-rows comparison for depth>0 (both models predicted, n=%d): 10-fold v1 %s vs v1.1 %s; "
          "leave-one-GPU-out v1 %s vs v1.1 %s. v1.1 is worse on the leave-one-GPU-out depth>0 rows."
          % (cv["v1_both"]["n_predicted"], _pct(cv["v1_both"]["mdape"]),
             _pct(cv["v1_1_both"]["mdape"]), _pct(lo["v1_both"]["mdape"]), _pct(lo["v1_1_both"]["mdape"])), "",
          "### 9.2 MoE multiplier", "",
          "The MoE multiplier is %.3f (log space, applied to MoE rows only). The grouped check gives a "
          "global multiplier of %.3f on the %d MoE rows (%d predicted): MdAPE %s."
          % (mdl["moe_multiplier"], fam["global_multiplier"], fam["moe_rows_cv"], fam["moe_rows_predicted"],
             _pct(fam["global_mdape"])), "",
          "There is no per-family term. In grouped CV a per-family multiplier gives MdAPE %s against %s for the "
          "global one (%d rows, %d families: %s). The in-sample family multipliers differ (%s), "
          "but grouped CV says the per-family fit hurts, so it is not shipped."
          % (_pct(fam["per_family_mdape"]), _pct(fam["global_mdape"]), fam["moe_rows_predicted"],
             len(fam["rows_by_family"]), ", ".join(f"{k} {v}" for k, v in fam["rows_by_family"].items()),
             ", ".join(f"{k} {v:.2f}" for k, v in fam["in_sample_family_multiplier"].items())), "",
          "### 9.3 Seed checks (RTX 5060 Ti 16 GB, CUDA, fa on, tg128)", "",
          "Measured is the median of the two single-GPU indices (or the split run). In-fit is the v1.1 refit "
          "with the seed rows. Held-out is the refit without the seed comment group. The pack lambda_gpu is "
          "used for both. The in-fit refit reproduces the pack intercept.", ""]
    rows = []
    for s in seeds:
        rows.append([s["case"], s["depth"], round(s["measured"], 1),
                     None if s["in_fit"] is None else round(s["in_fit"], 1),
                     None if s["heldout"] is None else round(s["heldout"], 1),
                     None if s["held_err"] is None else f"{s['held_err']:+.1f}%"])
    L.append(_table(["case", "depth", "measured tg128 (tps)", "physics in-fit", "physics held-out",
                     "held-out vs measured"], rows))
    L += ["", "- qwen3-8b Q4_K_M is within about 5% at all three depths. gemma-3-12b Q4_K_M is over by 5 to 11%.",
          "- gpt-oss-20b on one GPU is under-predicted by about 55% at all depths, in-fit and held-out. "
          "This is the active share bias (0.201 from the expert shape) and is open.",
          "- The qwen3-30b-a3b split rows are under-predicted by 44 to 58% against 0.9 x the single-GPU "
          "prediction. The split runs are measured higher than that base. The 60 split seed rows are "
          "dropped as unresolved_gpu in the v1.1 frame, so they are not in the cells.",
          "- The MoE misses are the same sign in-fit and held-out, so the seed group is not what causes them.", "",
          "### 9.4 Known gaps", "",
          "- llama-2-7b: arch skipped (gated), so its rows take the v1 fallback.",
          "- gpt-oss active share 0.201 biases MoE predictions low (see 9.3).",
          "- Leave-one-GPU-out depth>0 is worse for v1.1 (n=17 both-scored rows, see 9.1).",
          "- MoE held-out MdAPE is still about 39% (10-fold) and 38% (LOGO).", "",
          "### 9.5 Recommendation", "",
          "v1.1 replaces v1 as default once the Rust reader passes parity.", "",
          "Open before the switch: the MoE seed checks in 9.3 are off by about half, so the MoE term needs a "
          "decision first.", "", END]
    return "\n".join(L)


def write_section(doc: Path = DOC, pack_path: Path = PACK) -> None:
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    seeds = seed_checks(pack["model"]["lambda_gpu"], Path(__file__).resolve().parents[2] / "data" / "seed" / "2026-12-15-llm.jsonl")
    block = build_section(pack, seeds)
    text = doc.read_text(encoding="utf-8") if doc.exists() else ""
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(splice(text, block), encoding="utf-8")


if __name__ == "__main__":
    write_section()
    print("wrote v1.1 section to", DOC)
