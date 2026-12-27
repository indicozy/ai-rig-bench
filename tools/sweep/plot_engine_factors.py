# /// script
# dependencies = ["matplotlib"]
# ///
"""Charts of the pack's `engine_factors`: each engine's generation speed relative to llama.cpp, one panel per setup.

Run: uv run tools/sweep/plot_engine_factors.py   -> docs/seed/2026-12-16-engine-factors-{one,two}.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
FMT = {"q4_k_m": "Q4_K_M", "awq": "AWQ", "nvfp4": "NVFP4", "exl3": "EXL3", "basalt-nvfp4": "NVFP4", "capy-nvfp4": "NVFP4",
       "capy-nvfp4-a16": "NVFP4", "capy-3bit": "3-bit"}
NAMES = {"qwen3-14b": "Qwen3-14B", "qwen3.5-9b": "Qwen3.5-9B", "qwen3.8-27b": "Qwen3.8-27B", "qwen4-35b-a3b": "Qwen4-35B-A3B",
         "gpt-oss-20b": "gpt-oss-20b"}
CHARTS = {"one": ("Other engines against llama.cpp, one RTX 5060 Ti",
                  [("one_gpu", "dense", "Normal (dense) models"), ("one_gpu", "moe", "MoE model that fits the card"),
                   ("gpu_ram", "moe", "MoE model, part of it in system RAM")]),
          "two": ("Other engines against llama.cpp, two RTX 5060 Ti",
                  [("two_gpus", "dense", "Normal (dense) models"), ("two_gpus", "moe", "MoE model")])}
NOTE = ("1.0 = llama.cpp with guessing ahead off, same model, same cards, short prompt{ram}.\n"
        "Where an engine ran two models, the bar is their average. Formats differ between engines, all about 4 bits{capy}.\n"
        "Silent mode, one request at a time, 2026-12-16. No orange bar: guessing ahead is not available or not tested there.")
EXTRA = {"one": {"ram": " (4k context for the RAM panel)", "capy": ";\ncapy-flash is 3-bit, compared with llama.cpp at 3 bits"},
         "two": {"ram": "", "capy": ""}}


def main():
    rows = json.loads((ROOT / "data/pack/pack-v1.1.json").read_text())["engine_factors"]["rows"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    for key, (title, panels) in CHARTS.items():
        parts = []
        for setup, kind, head in panels:
            rs = [r for r in rows if (r["setup"], r["kind"]) == (setup, kind)]
            models = sorted({m for r in rs for m in r["models"]})
            if all(r["engine"] != "llama.cpp" for r in rs):
                rs.append({"engine": "llama.cpp", "format": "q4_k_m", "split": None, "tg": [{"depth": 0, "factor": 1.0}], "tg_drafting": []})

            def speed(r, k):
                return r[k][0]["factor"] if r[k] else 0  # the lowest measured depth
            rs.sort(key=lambda r: -max(speed(r, "tg"), speed(r, "tg_drafting")))
            parts.append((f"{head}: {', '.join(NAMES[m] for m in models)}", rs, speed))
        n = [len(p[1]) for p in parts]
        fig, axes = plt.subplots(len(parts), 1, figsize=(11, 2.1 + 0.46 * sum(n) + 0.75 * len(n)), sharex=True, squeeze=False,
                                 gridspec_kw={"height_ratios": n})
        best = max(max(sp(r, "tg"), sp(r, "tg_drafting")) for _, rs, sp in parts for r in rs)
        for (head, rs, sp), ax in zip(parts, axes[:, 0]):
            for k, color, lab, off in (("tg", BLUE, "Guessing ahead off", -0.19), ("tg_drafting", ORANGE, "Guessing ahead on", 0.19)):
                v = [sp(r, k) for r in rs]
                ax.barh([i + off for i in range(len(rs))], v, height=0.34, color=color, label=lab)
                for i, x in enumerate(v):
                    if x:
                        ax.text(x + best * 0.008, i + off, f"{x:.2f}x", va="center", fontsize=9.5)
            labels = [f"{r['engine']} ({FMT[r['format']]}" + {"tensor": ", tensor split)", "layer": ", layer split)"}.get(r["split"], ")") for r in rs]
            ax.axvline(1, color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
            ax.set_title(head, loc="left", fontsize=11.5, fontweight="bold")
            ax.set_yticks(range(len(rs)), labels, fontsize=10.5)
            ax.set_ylim(len(rs) - 0.45, -0.55)
            ax.set_xlim(0, best * 1.1)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=INK2)
            ax.tick_params(axis="y", colors=INK)
            for s in ax.spines.values():
                s.set_visible(False)
        h = fig.get_figheight()
        fig.suptitle(title, x=0.012, y=1 - 0.15 / h, ha="left", fontsize=16, fontweight="bold")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.5 / h), ncol=2, frameon=False, fontsize=10.5)
        fig.text(0.012, 0.12 / h, NOTE.format(**EXTRA[key]), fontsize=9.5, color=INK2, va="bottom", linespacing=1.45)
        fig.tight_layout(rect=(0, 1.1 / h, 1, 1 - 0.6 / h))
        out = ROOT / f"docs/seed/2026-12-16-engine-factors-{key}.png"
        fig.savefig(out, dpi=140, facecolor="white")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
