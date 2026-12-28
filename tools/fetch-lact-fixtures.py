#!/usr/bin/env python3
"""Copy the amdgpu sysfs files of one LACT test snapshot into a fixture folder.

Usage: fetch-lact-fixtures.py <snapshot> <fixture dir> [--info-out PATH]

Plain Python, standard library only. Reads the file list of the pinned LACT commit
(one GitHub API call), keeps only the paths of a fixed allow-list (the files that
rig-detect reads, plus info.json), and downloads them from raw.githubusercontent.com.
Files are written as <fixture dir>/sys/class/drm/cardN/device/... (N as in the snapshot).
uevent is written with only its DRIVER= and PCI_ID= lines. info.json is never written
into the fixture; pass --info-out to save it elsewhere (for reading composed values).
Downloaded data is treated as data only and never executed.
"""

import argparse
import json
import os
import re
import sys
import urllib.request

COMMIT = "cc605b22917920ff871a35e14b075208aa50e192"
REPO = "ilya-zlobintsev/LACT"
PREFIX = "tests/snapshots/amd/"
RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
TREE = "https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"
USER_AGENT = "fixture-fetch/1.0"

# Paths relative to <snapshot>/ (cardN/device/... forms are matched by ALLOWED below).
DEVICE_FILES = (
    "uevent|vendor|device|revision|subsystem_vendor|subsystem_device|"
    "mem_info_vram_total|mem_info_vram_used|mem_info_gtt_total|mem_info_vis_vram_total|"
    "max_link_speed|max_link_width|current_link_speed|current_link_width|"
    "pp_dpm_mclk|pp_dpm_sclk"
)
ALLOWED = [
    re.compile(r"^card\d+/device/(" + DEVICE_FILES + r")$"),
    re.compile(r"^card\d+/device/hwmon/hwmon\d+/(name|in1_input|freq2_input|temp1_input|"
               r"power1_cap|power1_cap_default|power1_cap_min|power1_cap_max)$"),
    re.compile(r"^card\d+-[^/]+/status$"),
    re.compile(r"^info\.json$"),
]
FORBIDDEN = ("unique", "serial", "product", "fru")


def open_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def snapshot_files(snapshot):
    tree = json.loads(open_url(TREE.format(repo=REPO, commit=COMMIT)))
    if tree.get("truncated"):
        sys.exit("git tree listing was truncated; refusing to guess")
    base = PREFIX + snapshot + "/"
    names = []
    for entry in tree["tree"]:
        if entry["type"] == "blob" and entry["path"].startswith(base):
            names.append(entry["path"][len(base):])
    return names


def filter_uevent(data):
    lines = data.decode("utf-8", "replace").splitlines(keepends=True)
    kept = [l for l in lines if l.startswith("DRIVER=") or l.startswith("PCI_ID=")]
    return "".join(kept).encode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("fixture_dir")
    ap.add_argument("--info-out")
    args = ap.parse_args()

    wanted = []
    for rel in snapshot_files(args.snapshot):
        if any(w in rel for w in FORBIDDEN):
            continue
        if any(p.match(rel) for p in ALLOWED):
            wanted.append(rel)
    present = set(wanted)
    found_any = False
    for rel in sorted(wanted):
        path = PREFIX + args.snapshot + "/" + rel
        data = open_url(RAW.format(repo=REPO, commit=COMMIT, path=path))
        if rel == "info.json":
            found_any = True
            if args.info_out:
                with open(args.info_out, "wb") as f:
                    f.write(data)
            print("info.json", len(data), "bytes (not kept in fixture)")
            continue
        if rel.endswith("/uevent"):
            data = filter_uevent(data)
        out = os.path.join(args.fixture_dir, "sys", "class", "drm", rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(data)
        found_any = True
        print("wrote", rel, len(data), "bytes")
    if not found_any:
        sys.exit("no allow-listed files in snapshot " + args.snapshot)
    print("files:", len(present))


if __name__ == "__main__":
    main()
