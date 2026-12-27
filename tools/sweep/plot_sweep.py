# /// script
# dependencies = ["matplotlib"]
# ///
"""Sweep chart: Qwen3-14B generation and prompt speed per engine, one card and two cards.

Run: uv run tools/sweep/plot_sweep.py [out.png]
Reads data/seed/2026-12-16-sweep.jsonl. One-card rows are the mean of both cards when both ran.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
NOTED = {"mistral.rs", "FastLLM"}  # described in the notes under the chart, not drawn
NOTES = (
    "Not in the chart:",
    "mistral.rs 0.9.5 (Q4_K_M, one card): about 34 tok/s on a short prompt (20 to 24 in an earlier run), 10 tok/s at 4k context, "
    "out of graphics memory at 16k.",
    "FastLLM 1.9.2: no result. It does not recognise Qwen3 in GGUF format.",
    "",
    "Silent mode (GPU clock capped at 2050 MHz), one request at a time, 2026-12-16. Prompt reading: about 450 tokens. "
    "One card: mean of both cards, except ExLlamaV3.",
    "The 16k test prompt was about 13,500 tokens; ExLlamaV3 ran its own benchmark script with the full 16,384.",
)
FMT = {"q4_k_m": "Q4_K_M", "awq": "AWQ", "nvfp4": "NVFP4", "exl3": "EXL3"}


def load():
    vals = defaultdict(lambda: defaultdict(list))
    for line in open(ROOT / "data/seed/2026-12-16-sweep.jsonl"):
        r = json.loads(line)
        if r["status"] != "ok" or not r["tps"] or r["model_label"] != "qwen3-14b":
            continue
        if r["engine"] in NOTED:
            continue
        cell = re.sub(r"-gpu[01]$", "", r["cell"])
        two = not cell.endswith("-single")
        name = r["engine"] + (" nightly" if "nightly" in cell else "")
        fmt = next((v for k, v in FMT.items() if r["format"].lower().startswith(k)), r["format"])
        how = {"layer-split": ", layer split", "graph-split": ", graph split"}
        name += f" ({fmt}{next((v for k, v in how.items() if cell.endswith(k)), '')})"
        vals[(two, name)][(r["test"], r["depth"])].append(r["tps"])
    return {k: {t: sum(v) / len(v) for t, v in d.items()} for k, d in vals.items()}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/seed/2026-12-16-sweep-qwen3-14b.png"
    data = load()
    groups = []
    for two, title in ((False, "One RTX 5060 Ti"), (True, "Two RTX 5060 Ti")):
        rows = sorted(((n, d) for (t, n), d in data.items() if t == two), key=lambda x: -x[1].get(("tg128", 0), 0))
        groups.append((title, rows))
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})
    n = [len(g[1]) for g in groups]
    fig, axes = plt.subplots(2, 2, figsize=(13, 3.6 + 0.6 * sum(n)), sharex="col",
                             gridspec_kw={"height_ratios": n, "width_ratios": [1.5, 1]})
    for i, (title, rows) in enumerate(groups):
        g, p = axes[i]
        y = range(len(rows))
        for off, depth, color, label in ((-0.19, 0, BLUE, "Short prompt"), (0.19, 16384, ORANGE, "16k-token context")):
            v = [d.get(("tg128", depth), 0) for _, d in rows]
            g.barh([k + off for k in y], v, height=0.34, color=color, label=label)
            for k, x in zip(y, v):
                g.text(x + 0.7, k + off, f"{x:.1f}", va="center", fontsize=9.5)
        v = [d.get(("pp512", 0), 0) for _, d in rows]
        p.barh(list(y), v, height=0.42, color=BLUE)
        for k, x in zip(y, v):
            p.text(x + 30, k, f"{x:,.0f}", va="center", fontsize=9.5)
        g.set_yticks(list(y), [r[0] for r in rows], fontsize=10.5, color=INK)
        p.set_yticks([])
        g.set_title(f"{title}: generation, tok/s", loc="left", fontsize=11.5, fontweight="bold")
        p.set_title(f"{title}: prompt reading, tok/s", loc="left", fontsize=11.5, fontweight="bold")
        for ax in (g, p):
            ax.invert_yaxis()
            ax.set_xlim(0, 1.12 * max(d.get(t, 0) for d in data.values() for t in ([("tg128", 0)] if ax is g else [("pp512", 0)])))
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=INK2)
            for s in ax.spines.values():
                s.set_visible(False)
        g.tick_params(axis="y", colors=INK)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Qwen3-14B at about 4 bits, by engine", x=0.012, y=0.99, ha="left", fontsize=16, fontweight="bold")
    fig.legend(h, lab, loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2, frameon=False, fontsize=10.5)
    h_in = fig.get_figheight()
    fig.text(0.012, 0.12 / h_in, "\n".join(NOTES), fontsize=9.5, color=INK2, va="bottom", linespacing=1.45)
    fig.tight_layout(rect=(0, 1.5 / h_in, 1, 1 - 0.6 / h_in))
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
