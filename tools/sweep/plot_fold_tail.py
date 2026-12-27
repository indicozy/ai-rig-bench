# /// script
# dependencies = ["matplotlib"]
# ///
"""Time to first token on Basalt 0.8.0 before and after the prompt-tail fix.

Run: uv run tools/sweep/plot_fold_tail.py -> docs/seed/2026-12-16-basalt-fold-tail.png
Reads data/seed/2026-12-16-basalt-fold-tail.jsonl. Each bar is the mean of two runs' medians.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def main():
    ms, runs = defaultdict(list), set()
    for line in open(ROOT / "data/seed/2026-12-16-basalt-fold-tail.jsonl"):
        r = json.loads(line)
        if r["kind"] == "ttft":
            ms[(r["spec"], r["prompt_tokens"], r["fold_tail"])].append(r["ms_median"])
        elif r["kind"] == "second_turn":
            ms[(r["spec"], "next", r["fold_tail"])].append(r["ttft_ms"])
            runs.add((r["spec"], r["fold_tail"], r["run"]))
    assert len(runs) == 8, f"unfinished: {sorted(runs)}"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, (spec, head) in zip(axes, (("0", "Guessing ahead off"), ("default", "Guessing ahead on"))):
        keys = ["next", *sorted({k[1] for k in ms if k[0] == spec and k[1] != "next"})]
        val = {(k, f): sum(ms[(spec, k, f)]) / len(ms[(spec, k, f)]) for k in keys for f in (0, 1)}
        for i, k in enumerate(keys):
            for f, color, dx in ((0, BLUE, -0.2), (1, ORANGE, 0.2)):
                ax.bar(i + dx, val[k, f], width=0.36, color=color)
                ax.text(i + dx, val[k, f] + 35, f"{val[k, f]:,.0f}", ha="center", fontsize=9)
            ax.text(i, -0.2, f"{val[k, 1] - val[k, 0]:+,.0f} ms", ha="center", fontsize=10, fontweight="bold",
                    transform=ax.get_xaxis_transform())
        ax.set_title(head, loc="left", fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(keys)), ["Follow-up\nmessage" if k == "next" else f"{k:,}\ntokens" for k in keys], fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Basalt prompt fix: time to first token in ms (lower is better)", x=0.012, ha="left", fontsize=15, fontweight="bold")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], ["Basalt 0.8.0", "Basalt 0.8.0 with the fix"],
               loc="upper left", bbox_to_anchor=(0.008, 0.935), ncol=2, frameon=False, fontsize=10.5)
    fig.text(0.012, 0.02, "Qwen3.8-27B (NVFP4), layers split over two RTX 5060 Ti, silent mode (GPU clock capped at 2050 MHz), 2026-12-16. Mean of two runs, "
             "7 prompts each.\nFollow-up message: a second question after a prompt of about 6,000 tokens, with the saved chat reused (one per run).",
             fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    out = ROOT / "docs/seed/2026-12-16-basalt-fold-tail.png"
    fig.savefig(out, dpi=130, facecolor="white")
    for k, v in sorted(ms.items(), key=str):
        print(k, v)


if __name__ == "__main__":
    main()
