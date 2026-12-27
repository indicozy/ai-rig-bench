#!/usr/bin/env python3
"""Pin the llama.cpp release assets used by the rig installer into catalog/engines.json.

Reads the GitHub releases API (no token). llama.cpp marks every build (tag bNNNN) as a
prerelease, so the prerelease flag is ignored; the newest bNNNN release published at least
14 days before the run date is picked (other tags such as nightly-only releases are skipped).
From its assets it keeps the binary archives for
Linux x64 (CUDA, Vulkan, CPU), macOS arm64 and Windows x64 (CUDA, Vulkan, CPU).

sha256 comes from the asset "digest" field ("sha256:<hex>"). When the field is missing
or not sha256, the asset gets sha256 "NOT_PINNED". Nothing is downloaded to hash.

server_path is the llama-server binary relative to the extract dir (see server_path_of).
Run: python3 -I tools/catalog/pin_engines.py
Offline: python3 -I tools/catalog/pin_engines.py --rederive
  re-derives the server_path fields of the current engines.json without the network.
"""
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "catalog", "engines.json")
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20&page={page}"
UA = "airig-catalog/1.0"
MIN_AGE = timedelta(days=14)
MAX_PAGES = 30  # 600 releases at most; the page size is fixed at 20

# (regex on asset name, os, arch, backend). Group 1 of a regex is the CUDA version.
RULES = [
    (r"-bin-ubuntu-cuda-([\d.]+)-x64\.tar\.gz$", "linux", "x64", "cuda"),
    (r"-bin-ubuntu-vulkan-x64\.tar\.gz$", "linux", "x64", "vulkan"),
    (r"-bin-ubuntu-x64\.tar\.gz$", "linux", "x64", "cpu"),
    (r"-bin-macos-arm64\.tar\.gz$", "macos", "arm64", "metal"),
    (r"-bin-win-cuda-([\d.]+)-x64\.zip$", "windows", "x64", "cuda"),
    (r"-bin-win-vulkan-x64\.zip$", "windows", "x64", "vulkan"),
    (r"-bin-win-cpu-x64\.zip$", "windows", "x64", "cpu"),
]
# Only the main llama-<tag>-bin-* archives; cudart-* runtime packs are not binaries.
NAME_RE = re.compile(r"^llama-b\d+-bin-")


def fetch_releases():
    """Yield release dicts page by page, until the caller stops iterating."""
    for page in range(1, MAX_PAGES + 1):
        req = urllib.request.Request(API.format(page=page), headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            batch = json.load(resp)
        if not batch:
            return
        for rel in batch:
            yield rel


BUILD_TAG_RE = re.compile(r"^b\d+$")

# Archive layout. tar.gz archives extract to a top folder `llama-<tag>/` with the binaries
# directly inside; the Windows zip has llama-server.exe at the top level. Only the
# (tag, asset name) pairs below were checked on a real install. Any other asset gets the same
# server_path by assumption, with server_path_verified false. Add a pair after a real install.
VERIFIED = {("b12887", "llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz")}


def server_path_of(tag, os_name):
    """Path of llama-server relative to the extract dir, from the archive layout rule."""
    if os_name == "windows":
        return "llama-server.exe"
    return f"llama-{tag}/llama-server"


def server_fields(tag, name, os_name):
    return {
        "server_path": server_path_of(tag, os_name),
        "server_path_verified": (tag, name) in VERIFIED,
    }


def pick_release(now):
    """Newest bNNNN build (not a draft) published at least MIN_AGE before `now`.

    Releases come newest first, so the walk stops at the first match."""
    checked = 0
    for rel in fetch_releases():
        checked += 1
        if rel.get("draft") or not BUILD_TAG_RE.match(rel["tag_name"]):
            continue
        published = datetime.strptime(rel["published_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        if now - published >= MIN_AGE:
            return rel, checked
    raise SystemExit(f"no bNNNN release >= 14 days old in {checked} releases")


def classify(name):
    for pattern, os_name, arch, backend in RULES:
        m = re.search(pattern, name)
        if m:
            entry = {"os": os_name, "arch": arch, "backend": backend}
            if backend == "cuda":
                entry["cuda_version"] = m.group(1)
            return entry
    return None


def sha256_of(asset):
    digest = asset.get("digest") or ""
    if digest.startswith("sha256:") and re.fullmatch(r"[0-9a-f]{64}", digest[7:]):
        return digest[7:]
    return "NOT_PINNED"


def build(rel):
    tag = rel["tag_name"]
    assets = []
    for asset in rel.get("assets", []):
        name = asset["name"]
        if not NAME_RE.match(name):
            continue
        cls = classify(name)
        if cls is None:
            continue
        assets.append(
            {
                "name": name,
                "browser_download_url": asset["browser_download_url"],
                "size": asset["size"],
                "sha256": sha256_of(asset),
                **cls,
                **server_fields(tag, name, cls["os"]),
            }
        )
    assets.sort(key=lambda a: a["name"])
    return assets


def write_doc(doc):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def rederive():
    """Recompute the server_path fields of the existing catalog. No network."""
    with open(OUT, encoding="utf-8") as f:
        doc = json.load(f)
    rel = doc["llama_cpp"]
    for a in rel["assets"]:
        a.update(server_fields(rel["tag"], a["name"], a["os"]))
    write_doc(doc)
    print(f"rederived server_path for {len(rel['assets'])} assets of {rel['tag']}")


def main():
    if "--rederive" in sys.argv[1:]:
        return rederive()
    now = datetime.now(timezone.utc)
    rel, checked = pick_release(now)
    assets = build(rel)
    have = {(a["os"], a["arch"], a["backend"]) for a in assets}
    wanted = {(o, a, b) for _, o, a, b in RULES}
    missing = sorted(wanted - have)
    if missing:
        print(f"warning: no asset for {missing}", file=sys.stderr)
    doc = {
        "llama_cpp": {
            "tag": rel["tag_name"],
            "published_at": rel["published_at"],
            "assets": assets,
        }
    }
    write_doc(doc)
    print(f"tag {rel['tag_name']} published {rel['published_at']} (checked {checked} releases)")
    for a in assets:
        label = a["backend"] + (f" {a['cuda_version']}" if "cuda_version" in a else "")
        pinned = "yes" if a["sha256"] != "NOT_PINNED" else "no"
        print(f"{a['os']:8} {a['arch']:6} {label:14} pinned={pinned:3} {a['name']}")


if __name__ == "__main__":
    main()
