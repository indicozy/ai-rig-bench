# /// script
# dependencies = ["matplotlib"]
# ///
"""Charts from the llama.cpp community scoreboards (GitHub discussions), Llama 7B Q4_0, one GPU.

Run: uv run tools/seed/plot_online.py
Reads data/pack/resolved-rows.csv; writes docs/seed/online-gpu-speed.png and docs/seed/online-native-vs-vulkan.png.
Each value is the median over reports (one value per comment: that comment's median).
"""
import csv
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/seed"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VENDOR = {"NVIDIA": "#257de0", "AMD": "#f47230", "Apple": "#00b894", "Intel": "#f2a600"}
NATIVE = {"NVIDIA": "CUDA", "AMD": "ROCm", "Apple": "Metal", "Intel": "SYCL"}
MIN_PEOPLE = 3
MINE = "RTX 5060 Ti"


def label(slug):
    s = re.sub(r"^(nvidia|amd|intel|apple)-", "", slug).replace("-", " ")
    s = re.sub(r"\b(rtx|gtx|rx|xtx|xt|gre|hx|ai|pro|vii)\b", lambda m: m[0].upper(), s)
    s = re.sub(r"(\d+)gb\b", r"\1 GB", s)
    return " ".join(w if w[:1].isupper() or w[:1].isdigit() else w.capitalize() for w in s.split())


def load():
    by = defaultdict(lambda: defaultdict(list))
    vendor = {}
    for r in csv.DictReader(open(ROOT / "data/pack/resolved-rows.csv")):
        if r["model_id"] != "llama-7b" or r["quant"] != "Q4_0" or r["usable"] != "True" or r["is_outlier"] == "True":
            continue
        if r["n_devices"] != "1.0" or r["depth_b"] != "0" or (r["test_kind"], r["tokens"]) not in (("tg", "128"), ("pp", "512")):
            continue
        by[(r["gpu"], r["api"], r["test_kind"])][r["comment_id"]].append(float(r["tps"]))
        vendor[r["gpu"]] = r["gpu_vendor"]
    med = {k: (st.median(st.median(v) for v in c.values()), len(c)) for k, c in by.items()}
    return med, vendor


def style(ax):
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)


def finish(fig, title, sub, note, path):
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.22 / h, title, ha="left", va="top", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.012, 1 - 0.58 / h, sub, ha="left", va="top", fontsize=10.5, color=INK2)
    fig.text(0.012, 0.12 / h, note, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.35 / h, 1, 1 - 1.15 / h))
    fig.savefig(path, dpi=140, facecolor="white")
    print(path)


def gpu_speed(med, vendor):
    rows = []
    for g, v in vendor.items():
        apis = [a for (gg, a, t) in med if gg == g and t == "tg" and med[(g, a, "tg")][1] >= MIN_PEOPLE]
        if not apis or v not in VENDOR:
            continue
        api = NATIVE[v] if NATIVE[v] in apis else max(apis, key=lambda a: med[(g, a, "tg")][1])
        rows.append((g, v, api, *med[(g, api, "tg")], med.get((g, api, "pp"), (0, 0))[0]))
    rows.sort(key=lambda r: -r[3])
    print(len(rows), "gpus")
    rows = rows[:32] if any(r[0].startswith(MINE) for r in rows[:32]) else rows[:31] + [r for r in rows if r[0].startswith(MINE)]
    fig, (g, p) = plt.subplots(1, 2, figsize=(13, 1.8 + 0.31 * len(rows)), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
    y = range(len(rows))
    for ax, i, t in ((g, 3, "Generation, tok/s"), (p, 5, "Prompt reading, tok/s")):
        ax.barh(list(y), [r[i] for r in rows], height=0.62, color=[VENDOR[r[1]] for r in rows])
        top = max(r[i] for r in rows)
        for k, r in zip(y, rows):
            ax.text(r[i] + top * 0.01, k, f"{r[i]:,.0f}" if r[i] else "no data", va="center", fontsize=9,
                    fontweight="bold" if r[0].startswith(MINE) else "normal")
        ax.set_xlim(0, top * 1.1)
        ax.set_title(t, loc="left", fontsize=11.5, fontweight="bold")
    style(g)
    p.grid(axis="x", color=GRID, lw=0.8), p.set_axisbelow(True), p.tick_params(length=0, colors=INK2)
    for s in p.spines.values():
        s.set_visible(False)
    g.set_yticks(list(y), [f"{label(r[0])}  ({r[2]}, {r[4]})" for r in rows], fontsize=9.5, color=INK)
    for tick, r in zip(g.get_yticklabels(), rows):
        tick.set_fontweight("bold" if r[0].startswith(MINE) else "normal")
    used = [v for v in VENDOR if any(r[1] == v for r in rows)]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=VENDOR[v]) for v in used], used, loc="upper right",
               bbox_to_anchor=(0.99, 1 - 0.1 / fig.get_figheight()), ncol=4, frameon=False, fontsize=10.5)
    finish(fig, "Which GPU runs a small model fastest",
           "Llama 7B, Q4_0, llama.cpp, one GPU. In brackets: software used and number of reports.",
           f"Median of reports in llama.cpp GitHub discussions; GPUs with {MIN_PEOPLE}+ reports. llama.cpp versions and settings differ between reports.",
           OUT / "online-gpu-speed.png")


def native_vs_vulkan(med, vendor):
    rows = []
    for g, v in vendor.items():
        a, b = med.get((g, NATIVE.get(v), "tg")), med.get((g, "Vulkan", "tg"))
        if v != "Apple" and a and b and min(a[1], b[1]) >= 2:
            rows.append((g, v, a, b))
    rows.sort(key=lambda r: -r[2][0])
    print(len(rows), "pairs")
    fig, ax = plt.subplots(figsize=(11, 1.8 + 0.5 * len(rows)))
    y = range(len(rows))
    top = max(max(r[2][0], r[3][0]) for r in rows)
    for off, i, color, lab in ((-0.19, 2, "#257de0", "Native (CUDA, ROCm, SYCL)"), (0.19, 3, "#f47230", "Vulkan")):
        ax.barh([k + off for k in y], [r[i][0] for r in rows], height=0.34, color=color, label=lab)
        for k, r in zip(y, rows):
            extra = f"  ({(r[3][0] / r[2][0] - 1) * 100:+.0f}%)" if i == 3 else ""
            ax.text(r[i][0] + top * 0.008, k + off, f"{r[i][0]:.0f}{extra}", va="center", fontsize=9)
    style(ax)
    ax.set_xlim(0, top * 1.13)
    ax.set_yticks(list(y), [f"{label(r[0])}  ({NATIVE[r[1]]} {r[2][1]}, Vulkan {r[3][1]})" for r in rows], fontsize=9.5, color=INK)
    ax.set_title("Generation, tok/s", loc="left", fontsize=11.5, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.99, 1 - 0.1 / fig.get_figheight()),
               ncol=2, frameon=False, fontsize=10.5)
    finish(fig, "Vulkan against the card's own software", "Llama 7B, Q4_0, llama.cpp, one GPU. In brackets: number of reports.",
           "Median of reports in llama.cpp GitHub discussions; 2+ reports on each side. llama.cpp versions and settings differ between reports.",
           OUT / "online-native-vs-vulkan.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    m, ven = load()
    gpu_speed(m, ven)
    native_vs_vulkan(m, ven)
