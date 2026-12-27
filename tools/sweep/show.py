#!/usr/bin/env python3
"""Print one line per sweep test: prompt speed, then generation speed at each context length. Usage: show.py FILE [REGEX]"""
import json
import re
import sys

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if len(sys.argv) < 3 or re.search(sys.argv[2], r["cell"]):
        rows.setdefault(r["cell"], []).append(r)
for cell, rs in rows.items():
    ok = [r for r in rs if r["status"] == "ok"]
    print(f"{cell:46}", " ".join(f"{r['tps'] or 0:8.1f}" for r in ok) or rs[-1]["status"])
