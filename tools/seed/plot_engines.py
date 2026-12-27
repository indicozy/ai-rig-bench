# /// script
# dependencies = ["matplotlib"]
# ///
"""Bar chart: one RTX 5060 Ti (GPU 0), four engines, Qwen3 8B/14B at ~4 bits.

Run: uv run tools/seed/plot_engines.py [out.png]
Reads data/seed/2026-12-15-{llm,vllm,sglang,exl3}.jsonl.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ENGINES = [  # file key, label, quant filter, colour
    ("llm", "llama.cpp (Q4_K_M)", "Q4_K_M", "#4C72B0"),
    ("vllm", "vLLM (AWQ)", None, "#DD8452"),
    ("sglang", "SGLang (AWQ)", None, "#55A868"),
    ("exl3", "ExLlamaV3 (EXL3 4.0bpw)", None, "#C44E52"),
]
CONFIG = "gpu0"


def load():
    out = {}
    for key, _, qf, _ in ENGINES:
        for line in open(ROOT / f"data/seed/2026-12-15-{key}.jsonl"):
            r = json.loads(line)
            if (r.get("config") or r.get("gpu_config")) != CONFIG or r.get("status") != "ok":
                continue
            if qf and r.get("quant") != qf:
                continue
            m = str(r.get("hf_id") or r.get("model"))
            size = "8B" if "Qwen3-8B" in m else "14B" if "Qwen3-14B" in m else None
            if not size:
                continue
            test = r.get("test") or r.get("test_kind")
            out[(key, size, test, r.get("depth"))] = r.get("tps")
    return out


def main():
    d = load()
    panels = [
        ("Qwen3-8B: generation speed", "8B", "tg128", [0, 4096, 16384]),
        ("Qwen3-14B: generation speed", "14B", "tg128", [0, 4096, 16384]),
        ("Prompt reading (512 tokens)", None, "pp512", [0]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [3, 3, 2]})
    w = 0.2
    for ax, (title, size, test, depths) in zip(axes, panels):
        groups = [(s, 0) for s in ("8B", "14B")] if size is None else [(size, dp) for dp in depths]
        labels = ["Qwen3-8B", "Qwen3-14B"] if size is None else ["no context", "4k context", "16k context"]
        for i, (key, label, _, colour) in enumerate(ENGINES):
            for g, (s, dp) in enumerate(groups):
                v = d.get((key, s, test, dp))
                x = g + (i - 1.5) * w
                if v is None:
                    ax.text(x, 1, "OOM", ha="center", va="bottom", fontsize=7, rotation=90, color="#888")
                    continue
                ax.bar(x, v, w, color=colour, label=label if g == 0 else None)
                ax.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(groups)), labels)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("tokens / second")
        ax.spines[["top", "right"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("One RTX 5060 Ti 16 GB, single user, ~4-bit quants (150 W power limit, 2026-12-15)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "docs/seed/2026-12-15-engines-one-gpu.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
