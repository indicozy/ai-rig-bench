"""Fetch the newest GitHub issues that mention a throughput phrase and an RTX card.

Pilot for issue-based benchmark extraction (Ollama, vLLM, ExLlamaV3). Uses the authenticated `gh`
CLI (the same login tools/fetch-gh-discussions.sh uses). Each issue goes to
data/raw/issues/<repo>-<number>.json with the issue body and every comment (pages followed).

Usage: python -m airig_model.fetch_issues [--counts ollama=17,vllm=17,exllamav3=16]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW_ISSUES = REPO / "data" / "raw" / "issues"

# repo -> (short name, search phrase). Phrases from research/11 and 12 (Ollama "eval rate",
# vLLM "Output token throughput", ExLlamaV3 "t/s"). `in:body,comments` gives 35-66 matches each.
SOURCES = {
    "ollama/ollama": ("ollama", '"eval rate" RTX'),
    "vllm-project/vllm": ("vllm", '"Output token throughput" RTX'),
    "turboderp-org/exllamav3": ("exllamav3", '"t/s" RTX'),
}
DEFAULT_COUNTS = {"ollama": 17, "vllm": 17, "exllamav3": 16}


def gh(args: list[str]) -> str:
    """Run a read-only gh call. Sleeps 60 s and retries on 403/429/rate-limit errors (8 tries)."""
    msg = ""
    for _ in range(8):
        try:
            return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, timeout=120).stdout
        except subprocess.CalledProcessError as exc:
            msg = f"{exc.stderr or ''} {exc.stdout or ''}".strip()
            if not re.search(r"403|429|rate limit", msg, re.I):
                raise RuntimeError(msg[:300]) from exc
            print(f"rate limited, sleeping 60 s: {msg[:120]}", flush=True)
            time.sleep(60)
    raise RuntimeError(f"still rate limited after 8 tries: {msg[:300]}")


def search(repo: str, phrase: str, limit: int) -> list[dict]:
    q = f"repo:{repo} is:issue {phrase} in:body,comments"
    data = json.loads(gh(["api", "-X", "GET", "search/issues", "-f", f"q={q}",
                          "-f", "sort=created", "-f", "order=desc", "-f", f"per_page={limit}"]))
    return data["items"][:limit]


def comments(repo: str, number: int) -> list[dict]:
    """All issue comments. `gh api --paginate` prints one JSON array per page back to back."""
    text = gh(["api", "--paginate", f"repos/{repo}/issues/{number}/comments"])
    dec, pos, out = json.JSONDecoder(), 0, []
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        page, pos = dec.raw_decode(text, pos)
        out.extend(page)
    return [{"user": (c.get("user") or {}).get("login"), "created_at": c.get("created_at"),
             "url": c.get("html_url"), "body": c.get("body") or ""} for c in out]


def fetch(counts: dict[str, int], out_dir: Path = RAW_ISSUES) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for repo, (short, phrase) in SOURCES.items():
        for item in search(repo, phrase, counts[short]):
            number = item["number"]
            rec = {
                "repo": repo,
                "number": number,
                "url": item["html_url"],
                "title": item["title"],
                "created_at": item["created_at"],
                "state": item["state"],
                "search": phrase,
                "body": item.get("body") or "",
                "comments": comments(repo, number),
            }
            path = out_dir / f"{short}-{number}.json"
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            written.append(path)
            print(f"{short}#{number} comments={len(rec['comments'])} body={len(rec['body'])}")
    return written


# Big run (~600 issues). Keywords in priority order; each query is newest first, paged.
KEYWORDS = ['"tok/s"', '"t/s"', '"tokens per second"', "benchmark", "slow", "speed"]
# repo -> (short name, target new issues, add the RTX qualifier). RTX is dropped for exllamav3 only:
# with RTX its keyword hits total 4-35 per phrase, which cannot reach 200.
BIG_SOURCES = {
    "ollama/ollama": ("ollama", 250, True),
    "turboderp-org/exllamav3": ("exllamav3", 200, False),
    "ikawrakow/ik_llama.cpp": ("ik_llama", 150, True),
}
BIG_MANIFEST = REPO / "data" / "parsed" / "issues-big-manifest.txt"
PILOT_LIST = Path("/mnt/ai_models/airig-seed/extract/pilot-50-files.txt")


def search_page(q: str, page: int) -> list[dict]:
    time.sleep(2)  # search API allows about 30 requests a minute
    data = json.loads(gh(["api", "-X", "GET", "search/issues", "-f", f"q={q}", "-f", "sort=created",
                          "-f", "order=desc", "-f", "per_page=100", "-f", f"page={page}"]))
    return data["items"]


def select_big(repo: str, target: int, rtx: bool, exclude: set[int]) -> list[tuple[dict, str]]:
    """Union over keywords in priority order, newest first, skipping excluded and already-picked numbers."""
    picked: dict[int, tuple[dict, str]] = {}
    for kw in KEYWORDS:
        q = f"repo:{repo} is:issue {kw}{' RTX' if rtx else ''} in:body,comments"
        for page in range(1, 11):
            if len(picked) >= target:
                break
            items = search_page(q, page)
            for it in items:
                if it["number"] not in exclude and it["number"] not in picked:
                    picked[it["number"]] = (it, q)
            if len(items) < 100:
                break
        print(f"{repo} after '{kw}': {len(picked)} selected", flush=True)
        if len(picked) >= target:
            break
    return list(picked.values())[:target]


def fetch_big(out_dir: Path = RAW_ISSUES, manifest: Path = BIG_MANIFEST) -> list[str]:
    """Write the big-run issues (resumable: existing files are not refetched) and the manifest."""
    pilot = set(PILOT_LIST.read_text().split())
    out_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for repo, (short, target, rtx) in BIG_SOURCES.items():
        exclude = {int(m.group(1)) for n in pilot if (m := re.fullmatch(rf"{short}-(\d+)\.json", n))}
        chosen = select_big(repo, target, rtx, exclude)
        print(f"{repo}: selected {len(chosen)} of target {target}", flush=True)
        for item, q in chosen:
            number = item["number"]
            name = f"{short}-{number}.json"
            names.append(name)
            path = out_dir / name
            if path.exists():
                continue
            rec = {"repo": repo, "number": number, "url": item["html_url"], "title": item["title"],
                   "created_at": item["created_at"], "state": item["state"], "search": q,
                   "body": item.get("body") or "", "comments": comments(repo, number)}
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{name} comments={len(rec['comments'])}", flush=True)
    manifest.write_text("\n".join(names) + "\n", encoding="utf-8")
    return names


def parse_counts(text: str) -> dict[str, int]:
    counts = dict(DEFAULT_COUNTS)
    for part in filter(None, text.split(",")):
        key, _, val = part.partition("=")
        counts[key.strip()] = int(val)
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", default="", help="per-repo issue counts, e.g. ollama=17,vllm=17,exllamav3=16")
    ap.add_argument("--big", action="store_true", help="big run: ollama 250, exllamav3 200, ik_llama 150, minus pilot")
    args = ap.parse_args(argv)
    if args.big:
        names = fetch_big()
        print(f"big run: {len(names)} issues in {BIG_MANIFEST}")
        return
    paths = fetch(parse_counts(args.counts))
    print(f"wrote {len(paths)} issues to {RAW_ISSUES}")


if __name__ == "__main__":
    main()
