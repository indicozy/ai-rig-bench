#!/usr/bin/env python3
"""Pin sha256, exact bytes and revision for every GGUF quant in catalog/models.json.

Uses only the Hugging Face API metadata (api/models/<repo>?blobs=true); no model
files are downloaded. For each gguf repo the commit sha is stored as
gguf.revision. For each quant the LFS sha256 and size of its file(s) are written:
single files get "sha256" and "bytes"; sharded quants also get
"files": [{file, bytes, sha256}] with bytes = sum of shards.

A quant whose file(s) are not in the repo is marked "missing": true (not deleted).
Raw API JSON is cached in data/raw/hf/ (gitignored).

Run: python3 -I tools/catalog/pin_artifacts.py
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CATALOG = os.path.join(ROOT, "catalog", "models.json")
RAW_DIR = os.path.join(ROOT, "data", "raw", "hf")
UA = "airig-catalog/1.0"
DELAY = 0.5
SHARD_RE = re.compile(r"-\d{5}-of-\d{5}$")


def fetch_repo(repo):
    """GET the repo metadata with blobs, cache the raw JSON, return parsed dict or None on 404."""
    url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, repo.replace("/", "__") + ".json")
    with open(cache, "wb") as f:
        f.write(raw)
    return json.loads(raw)


def file_info(sibling):
    """Return (bytes, sha256) for a sibling entry; sha256 from its LFS pointer."""
    lfs = sibling.get("lfs") or {}
    sha = lfs.get("sha256") or lfs.get("oid")
    size = sibling.get("size")
    if sha is None or size is None:
        raise ValueError(f"no LFS sha256/size for {sibling.get('rfilename')}")
    return int(size), sha


def match_files(quant, siblings_by_name, all_siblings):
    """Return the list of repo siblings that make up this quant, in shard order."""
    name = quant["file"]
    if (quant.get("shards") or 1) == 1 and name in siblings_by_name:
        return [siblings_by_name[name]]
    stem = SHARD_RE.sub("", name[: -len(".gguf")]) if name.endswith(".gguf") else None
    if stem is None:
        return []
    group = []
    for s in all_siblings:
        fn = s.get("rfilename", "")
        if not fn.endswith(".gguf"):
            continue
        base = fn[: -len(".gguf")]
        if SHARD_RE.sub("", base) == stem and SHARD_RE.search(base):
            group.append(s)
    return sorted(group, key=lambda s: s["rfilename"])


def main():
    with open(CATALOG, encoding="utf-8") as f:
        raw_text = f.read()
    cat = json.loads(raw_text)

    repos = []
    for m in cat["models"]:
        g = m.get("gguf")
        if g and g.get("repo") and g["repo"] not in repos:
            repos.append(g["repo"])

    stats = {"repos": 0, "repos_missing": 0, "quants": 0, "pinned": 0,
             "size_changes": [], "missing": [], "sharded": [], "errors": []}
    meta_cache = {}

    for i, repo in enumerate(repos):
        if i:
            time.sleep(DELAY)
        try:
            meta = fetch_repo(repo)
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"ERROR fetching {repo}: {e}", file=sys.stderr)
            stats["errors"].append(f"{repo}: {e}")
            meta = None
        meta_cache[repo] = meta
        stats["repos"] += 1
        if meta is None:
            stats["repos_missing"] += 1
            print(f"repo not found or fetch failed: {repo}", file=sys.stderr)

    for m in cat["models"]:
        g = m.get("gguf")
        if not g or not g.get("repo"):
            continue
        repo = g["repo"]
        meta = meta_cache.get(repo)
        if meta is None:
            # Repo unavailable: nothing can be pinned. Leave entries as they are.
            continue
        g["revision"] = meta.get("sha")
        siblings = [s for s in meta.get("siblings", []) if s.get("rfilename")]
        by_name = {s["rfilename"]: s for s in siblings}

        for qname, q in g.get("quants", {}).items():
            stats["quants"] += 1
            where = f"{m['hf_id']} {qname} ({repo})"
            group = match_files(q, by_name, siblings)
            expected = q.get("shards", 1) or 1
            if not group or (expected == 1 and len(group) != 1) or (expected > 1 and len(group) != expected):
                q["missing"] = True
                stats["missing"].append(f"{where}: {q.get('file')} "
                                        f"(found {len(group)} file(s), expected {expected})")
                continue
            try:
                infos = [(s["rfilename"],) + file_info(s) for s in group]
            except ValueError as e:
                stats["errors"].append(f"{where}: {e}")
                continue
            q.pop("missing", None)
            total = sum(b for _, b, _ in infos)
            if len(infos) == 1:
                fn, b, sha = infos[0]
                q["file"] = fn
                q["sha256"] = sha
                q["bytes"] = b
                q.pop("files", None)
            else:
                q["file"] = infos[0][0]
                q["shards"] = len(infos)
                q["bytes"] = total
                q["files"] = [{"file": fn, "bytes": b, "sha256": sha} for fn, b, sha in infos]
                stats["sharded"].append(f"{where}: {len(infos)} shards")
            stats["pinned"] += 1

    # Size changes are compared against the catalog values before pinning.
    # Recomputed here from the original text so the report is accurate.
    orig = json.loads(raw_text)
    orig_bytes = {}
    for m in orig["models"]:
        g = m.get("gguf") or {}
        for qname, q in (g.get("quants") or {}).items():
            orig_bytes[(m["hf_id"], qname)] = q.get("bytes")
    for m in cat["models"]:
        g = m.get("gguf") or {}
        for qname, q in (g.get("quants") or {}).items():
            old = orig_bytes.get((m["hf_id"], qname))
            if old is not None and q.get("bytes") is not None and old != q["bytes"] and not q.get("missing"):
                stats["size_changes"].append(f"{m['hf_id']} {qname}: {old} -> {q['bytes']}")

    indent = 1  # matches the layout of the existing file
    out = json.dumps(cat, indent=indent, ensure_ascii=False) + "\n"
    with open(CATALOG, "w", encoding="utf-8") as f:
        f.write(out)

    print(f"repos={stats['repos']} repos_unavailable={stats['repos_missing']}")
    print(f"quants={stats['quants']} pinned={stats['pinned']} "
          f"size_changes={len(stats['size_changes'])} missing={len(stats['missing'])} "
          f"sharded={len(stats['sharded'])} errors={len(stats['errors'])}")
    for label in ("size_changes", "missing", "sharded", "errors"):
        for line in stats[label]:
            print(f"{label}: {line}")


if __name__ == "__main__":
    main()
