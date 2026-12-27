# /// script
# dependencies = ["matplotlib"]
# ///
"""Speed of one model on each Basalt release, drafting (guessing tokens ahead) off and on.

Run: uv run tools/sweep/plot_basalt_versions.py inkling|27b  -> docs/seed/2026-12-16-basalt-versions-<name>.png
BROKEN lists tests whose output was not real text (checked by reading it), so their speed is left out.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
VERSIONS = ("0.5.6", "0.6.0", "0.7.0", "0.8.0")
CHARTS = {"inkling": ("inkling-2-mini", False, "Inkling 2 Mini (NVFP4/MX8), one RTX 5060 Ti + system RAM"),
          "27b": ("qwen3.8-27b", True, "Qwen3.8-27B (NVFP4), layers split over two RTX 5060 Ti")}
BROKEN = {("inkling-2-mini", "0.7.0"): ("pp", 4096, 16384)}
TESTS = ((0, "Generation, short prompt"), (4096, "Generation, 4k context"), (16384, "Generation, 16k context"), ("pp", "Prompt reading"))


def main(name):
    model, two, title = CHARTS[name]
    data = {}
    for line in open(ROOT / "data/seed/2026-12-16-basalt-versions.jsonl"):
        r = json.loads(line)
        if r["status"] == "ok" and r["model_label"] == model and ("," in r["cuda_visible"]) == two:
            test = "pp" if r["test"].startswith("pp") else r["depth"]
            if test not in BROKEN.get((model, r["engine_version"]), ()):
                data[(r["engine_version"], r["drafting"], test)] = r["tps"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6))
    for ax, (test, label) in zip(axes, TESTS):
        top = max(v for k, v in data.items() if k[2] == test)
        for i, v in enumerate(VERSIONS):
            off, on = data.get((v, "off", test)), data.get((v, "on", test))
            bars = [(0, max(off or 0, on or 0), BLUE)] if test == "pp" else [(-0.2, off, BLUE), (0.2, on, ORANGE)]
            for dx, val, color in bars:
                if val:
                    ax.bar(i + dx, val, width=0.5 if test == "pp" else 0.36, color=color)
                    ax.text(i + dx, val + top * 0.015, f"{val:,.0f}", ha="center", fontsize=10)
            if not (off or on):
                ax.text(i, top * 0.03, "broken\noutput", ha="center", fontsize=9, color=INK2)
        ax.set_title(f"{label}, tok/s", loc="left", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(VERSIONS)), VERSIONS, fontsize=10.5)
        ax.set_ylim(0, top * 1.1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Basalt releases: {title}", x=0.012, ha="left", fontsize=15, fontweight="bold")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], ["Guessing ahead off", "Guessing ahead on"],
               loc="upper left", bbox_to_anchor=(0.008, 0.935), ncol=2, frameon=False, fontsize=10.5)
    note = ("Silent mode (GPU clock capped at 2050 MHz), one request at a time, 2026-12-16. Normal text, 256 generated tokens, median of 5. "
            "Prompt reading (about 550 tokens): the better of the two runs.")
    if (model, "0.7.0") in BROKEN:
        note += "\n0.7.0 wrote only \"!!!!\" when the prompt held a text passage, so those speeds are left out. Its short-prompt answers were normal."
    fig.text(0.012, 0.02, note, fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.085, 1, 0.885))
    out = ROOT / f"docs/seed/2026-12-16-basalt-versions-{name}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
