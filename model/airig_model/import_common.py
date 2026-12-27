"""Shared helpers for the local benchmark importers (Basalt, vladmandic SD).

Outputs go to data/parsed/ (gitignored) and stats docs to docs/db/. Nothing here is published.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from airig_model.gpu_match import CATALOG, Matcher, load_catalog
from airig_model.resolve import match_catalog

REPO = Path(__file__).resolve().parents[2]
PARSED = REPO / "data" / "parsed"
DB_DOCS = REPO / "docs" / "db"


def make_matcher() -> Matcher:
    return Matcher(load_catalog(CATALOG))


def resolve_slug(matcher, name: str | None, api_vendor: str | None) -> str | None:
    """Catalog canonical_id for a raw GPU name, or None (generic names never match)."""
    if not name:
        return None
    entry = match_catalog(name, matcher, api_vendor=api_vendor)
    return entry["canonical_id"] if entry else None


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def share(part: int, whole: int) -> str:
    return "n/a" if not whole else f"{100 * part / whole:.1f}% ({part}/{whole})"


def md_table(pairs, head=("value", "count")) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += [f"| {k} | {v} |" for k, v in pairs]
    return "\n".join(lines)


def top(items, n: int = 10):
    return Counter(i for i in items if i is not None).most_common(n)
