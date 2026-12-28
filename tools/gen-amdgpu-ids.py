#!/usr/bin/env python3
"""Make catalog/amdgpu-ids.tsv from libdrm's data/amdgpu.ids (libdrm, MIT; see catalog/README.md).

Usage: tools/gen-amdgpu-ids.py <amdgpu.ids> > catalog/amdgpu-ids.tsv

Keeps the `DEVICE,<TAB>REV,<TAB>NAME` lines (4 and 2 hex digits). Skips the version line, comments
and child lines (board overrides by subsystem id, which start with a tab). Output: `#` header lines,
then `device<TAB>revision<TAB>name`, lower-case hex, sorted.
"""

import re
import sys

TAG = "libdrm-2.4.134"
SOURCE = f"https://gitlab.freedesktop.org/mesa/libdrm/-/raw/{TAG}/data/amdgpu.ids"
ROW = re.compile(r"^([0-9A-Fa-f]{4}),\t([0-9A-Fa-f]{2}),\t(\S.*?)\s*$")


def rows(text):
    found = []
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            found.append((m.group(1).lower(), m.group(2).lower(), m.group(3)))
    return sorted(set(found))


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: gen-amdgpu-ids.py <amdgpu.ids>")
    with open(sys.argv[1], encoding="utf-8") as f:
        found = rows(f.read())
    print("# AMD GPU device ids, revisions and product names (libdrm data/amdgpu.ids).")
    print(f"# Source: {SOURCE}")
    print(f"# Tag {TAG}, libdrm, MIT licence (text and credit in catalog/README.md).")
    print("# Columns: device id (4 hex digits), revision (2 hex digits), product name; tab separated.")
    print("# Made by tools/gen-amdgpu-ids.py. Do not edit by hand.")
    for dev, rev, name in found:
        print(f"{dev}\t{rev}\t{name}")


if __name__ == "__main__":
    main()
