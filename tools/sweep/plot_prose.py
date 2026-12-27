# /// script
# dependencies = ["matplotlib"]
# ///
"""Charts of the normal-text sweep: every engine with drafting (guessing tokens ahead) off and on.

Run: uv run tools/sweep/plot_prose.py   -> docs/seed/2026-12-16-prose-{9b,27b,qwen4}.png
Reads data/seed/2026-12-16-prose.jsonl. One-card tests that ran on both cards show the mean.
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
FMT = {"q4_k_m": "Q4_K_M", "awq": "AWQ", "nvfp4": "NVFP4", "mxfp4": "MXFP4", "exl3": "EXL3 4.0", "basalt-nvfp4": "NVFP4",
       "capy-nvfp4": "NVFP4", "capy-nvfp4-a16": "NVFP4"}
SPLIT = {"Basalt": "layer split", "llama.cpp": "layer split", "Ollama": "layer split", "mistral.rs": "layer split",
         "ik_llama.cpp": "graph split"}  # everything else on two cards: tensor split
COMMON = ("Silent mode (GPU clock capped at 2050 MHz), one request at a time, 2026-12-16. Normal text: varied questions and passages "
          "from a novel,\n256 generated tokens, median of 5. Prompt reading (about 550 tokens): the better of the two runs. "
          "\nExLlamaV3 ran its own benchmark script (128 tokens, 3 runs). The 16k prompt is about 13,000 to 16,400 tokens.")
CHARTS = {
    "9b": ("Qwen3.5-9B at about 4 bits, one RTX 5060 Ti", [("", "qwen3.5-9b", None)]),
    "27b": ("Qwen3.8-27B at about 4 bits, two RTX 5060 Ti", [("", "qwen3.8-27b", None)]),
    "qwen4": ("Qwen4-35B-A3B at about 4 bits", [("One RTX 5060 Ti + system RAM", "qwen4-35b-a3b", False),
                                                ("Two RTX 5060 Ti", "qwen4-35b-a3b", True)]),
}
NOTES = Path(__file__).with_name("prose_notes.json")  # chart name -> extra note lines


def load():
    vals = defaultdict(list)
    for line in open(ROOT / "data/seed/2026-12-16-prose.jsonl"):
        r = json.loads(line)
        if r["status"] != "ok" or not r["tps"]:
            continue
        two = "," in r["cuda_visible"]
        name = f"{r['engine']} ({FMT[r['format']]}" + (f", {SPLIT.get(r['engine'], 'tensor split')})" if two else ")")
        test = "pp" if r["test"].startswith("pp") else r["depth"]
        vals[(r["model_label"], two, name, r["drafting"], test)].append(r["tps"])
    return {k: sum(v) / len(v) for k, v in vals.items()}


def main():
    data = load()
    extra = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    for key, (title, groups) in CHARTS.items():
        parts = []
        for head, model, two in groups:
            names = {k[2] for k in data if k[0] == model and (two is None or k[1] == two)}
            two_ = two if two is not None else next(k[1] for k in data if k[0] == model)

            def val(name, state, test, model=model, two_=two_):
                return data.get((model, two_, name, state, test), 0)
            names = sorted(names, key=lambda n: -max(val(n, "off", 0), val(n, "on", 0)))
            parts.append((head, names, val))
        n = [len(p[1]) for p in parts]
        notes = "\n".join(["No orange bar: guessing ahead is not available or not tested there.", *extra.get(key, []), COMMON])
        foot = 0.45 + 0.2 * (notes.count("\n") + 1)
        fig, axes = plt.subplots(len(parts), 3, figsize=(15, 1.5 + foot + 0.62 * sum(n) + 0.5 * len(n)), sharex="col",
                                 squeeze=False, gridspec_kw={"height_ratios": n, "width_ratios": [1.25, 1.25, 1]})
        for (head, names, val), row in zip(parts, axes):
            y = range(len(names))
            for ax, test, label in zip(row, (0, 16384, "pp"), ("Generation, short prompt", "Generation, 16k context", "Prompt reading")):
                best = max(v(m, s, test) for _, ms, v in parts for m in ms for s in ("off", "on"))
                states = (("off", BLUE, "Guessing ahead off", -0.19), ("on", ORANGE, "Guessing ahead on", 0.19))
                for state, color, lab, off in states[:1] if test == "pp" else states:
                    v = [max(val(m, "off", test), val(m, "on", test)) if test == "pp" else val(m, state, test) for m in names]
                    ys = [k + (0 if test == "pp" else off) for k in y]
                    ax.barh(ys, v, height=0.42 if test == "pp" else 0.34, color=color, label=lab)
                    for yy, x in zip(ys, v):
                        if x:
                            ax.text(x + best * 0.012, yy, f"{x:,.0f}", va="center", fontsize=9.5)
                ax.set_title((f"{head}\n" if head and test == 0 else "") + f"{label}, tok/s", loc="left", fontsize=11, fontweight="bold")
                ax.set_yticks(list(y), names if test == 0 else [""] * len(names), fontsize=10.5)
                ax.set_ylim(len(names) - 0.45, -0.55)
                ax.set_xlim(0, best * 1.14)
                ax.grid(axis="x", color=GRID, lw=0.8)
                ax.set_axisbelow(True)
                ax.tick_params(length=0, colors=INK2)
                for s in ax.spines.values():
                    s.set_visible(False)
            row[0].tick_params(axis="y", colors=INK)
        h = fig.get_figheight()
        fig.suptitle(title, x=0.012, y=1 - 0.15 / h, ha="left", fontsize=16, fontweight="bold")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 1 - 0.1 / h), ncol=2, frameon=False, fontsize=10.5)
        fig.text(0.012, 0.12 / h, notes, fontsize=9.5, color=INK2, va="bottom", linespacing=1.45)
        fig.tight_layout(rect=(0, foot / h, 1, 1 - 0.55 / h))
        out = ROOT / f"docs/seed/2026-12-16-prose-{key}.png"
        fig.savefig(out, dpi=140, facecolor="white")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
