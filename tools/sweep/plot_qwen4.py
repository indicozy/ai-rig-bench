# /// script
# dependencies = ["matplotlib"]
# ///
"""Sweep chart: Qwen4-35B-A3B speed on llama.cpp, Basalt and capy-flash, one card and two cards.

Run: uv run tools/sweep/plot_qwen4.py [out.png]
Reads data/seed/2026-12-16-sweep.jsonl. An asterisk marks engines that ran with speculative decoding.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
GROUPS = (
    ("One RTX 5060 Ti + system RAM", {
        "basalt-qwen4-35b-nvfp4-expert-offload-single": "Basalt* (NVFP4)",
        "llamacpp-qwen4-35b-mxfp4-expert-offload-single": "llama.cpp (MXFP4)",
        "llamacpp-qwen4-35b-q4km-expert-offload-single": "llama.cpp (Q4_K_M)",
    }),
    ("Two RTX 5060 Ti", {
        "basalt-qwen4-35b-nvfp4-split": "Basalt* (NVFP4)",
        "capy-qwen4-35b-nvfp4-tp2": "capy-flash* (NVFP4)",
        "llamacpp-qwen4-35b-mxfp4-layer-split": "llama.cpp (MXFP4)",
        "llamacpp-qwen4-35b-q4km-layer-split": "llama.cpp (Q4_K_M)",
    }),
)
NOTES = (
    "* Guesses several tokens ahead (speculative decoding). llama.cpp ran without it, so this is not engine against engine alone.",
    "The test text is repetitive, which makes guessing easier, most of all at 16k. Expect lower speeds from * engines on normal text.",
    "",
    "Silent mode (GPU clock capped at 2050 MHz), one request at a time, 2026-12-16. Prompt reading: about 450 tokens.",
    "The 16k test prompt was about 13,500 tokens. capy-flash was not run on one card with this model.",
)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/seed/2026-12-16-sweep-qwen4-35b.png"
    tps = defaultdict(dict)
    for line in open(ROOT / "data/seed/2026-12-16-sweep.jsonl"):
        r = json.loads(line)
        if r["status"] == "ok" and r["tps"]:
            tps[r["cell"]][(r["test"], r["depth"])] = r["tps"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    n = [len(c) for _, c in GROUPS]
    fig, axes = plt.subplots(2, 2, figsize=(13, 4.2 + 0.7 * sum(n)), sharex="col",
                             gridspec_kw={"height_ratios": n, "width_ratios": [1.5, 1]})
    for (title, cells), (g, p) in zip(GROUPS, axes):
        y = range(len(cells))
        for off, depth, color, label in ((-0.19, 0, BLUE, "Short prompt"), (0.19, 16384, ORANGE, "16k-token context")):
            v = [tps[c][("tg128", depth)] for c in cells]
            g.barh([k + off for k in y], v, height=0.34, color=color, label=label)
            for k, x in zip(y, v):
                g.text(x + 2.5, k + off, f"{x:.0f}", va="center", fontsize=10)
        v = [tps[c][("pp512", 0)] for c in cells]
        p.barh(list(y), v, height=0.42, color=BLUE)
        for k, x in zip(y, v):
            p.text(x + 30, k, f"{x:,.0f}", va="center", fontsize=10)
        g.set_yticks(list(y), list(cells.values()), fontsize=10.5)
        p.set_yticks([])
        g.set_title(f"{title}: generation, tok/s", loc="left", fontsize=11.5, fontweight="bold")
        p.set_title("Prompt reading, tok/s", loc="left", fontsize=11.5, fontweight="bold")
        for ax, top in ((g, 250), (p, 3000)):
            ax.invert_yaxis()
            ax.set_xlim(0, top)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=INK2)
            for s in ax.spines.values():
                s.set_visible(False)
        g.tick_params(axis="y", colors=INK)
    h = fig.get_figheight()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Qwen4-35B-A3B at about 4 bits, by engine", x=0.012, y=0.985, ha="left", fontsize=16, fontweight="bold")
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2, frameon=False, fontsize=10.5)
    fig.text(0.012, 0.12 / h, "\n".join(NOTES), fontsize=9.5, color=INK2, va="bottom", linespacing=1.45)
    fig.tight_layout(rect=(0, 1.3 / h, 1, 1 - 0.6 / h))
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
