"""Build the review queue from a regated issue-row file: ok rows only, every row `review: "pending"`.

Usage: python -m airig_model.review_queue SRC.jsonl [--out ../data/review/issue-rows-queue.jsonl]

Sanity flags: physics.sanity() (D19) reads v0 benchmark rows (tps_mean, bandwidth, size) and marks
MoE rows `moe_unchecked`, so it cannot judge issue rows. Instead `suspect: true` when tps > 20000,
or metric == decode and tps > 1000 (both implausible for a single consumer GPU).
Output goes to the review queue only; it never reaches the pack or the site.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
QUEUE = REPO / "data" / "review" / "issue-rows-queue.jsonl"
FIELDS = ["engine", "engine_version", "model", "quant_or_precision", "gpu_name", "gpu_count", "metric",
          "tps_low", "tps_high", "range", "concurrency", "mode", "context_or_input_len", "tps",
          "engine_note", "gpu", "status"]


def is_suspect(row: dict) -> bool:
    tps = row.get("tps") or 0
    return tps > 20000 or (row.get("metric") == "decode" and tps > 1000)


def build(src: Path, out: Path = QUEUE) -> Counter:
    stats = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for line in src.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("error"):
                stats["llm_error"] += 1
            for row in rec.get("rows") or []:
                if row.get("status") != "ok":
                    continue
                q = {"repo": rec["repo"], "number": rec["number"], "url": rec["url"],
                     **{k: row.get(k) for k in FIELDS},
                     "evidence": (row.get("evidence") or "")[:200],
                     "suspect": is_suspect(row), "review": "pending"}
                fh.write(json.dumps(q, ensure_ascii=False) + "\n")
                stats[f"ok:{rec['repo']}"] += 1
                stats["suspect"] += q["suspect"]
                stats["ok"] += 1
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=QUEUE)
    args = ap.parse_args(argv)
    stats = build(args.src, args.out)
    print(json.dumps(dict(stats), sort_keys=True))


if __name__ == "__main__":
    main()
