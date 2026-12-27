#!/usr/bin/env python3
"""Build catalog/gpus.json from Wikipedia GPU list pages, and check llama.cpp mentions.

Stdlib only. Run from the repo root as:  python3 -I tools/catalog/fetch_gpus.py
Pages are read from the cache data/raw/wiki/<title>.json (gitignored); a missing page is
fetched from the MediaWiki API at most once per second with User-Agent airig-catalog/0.1.
Writes catalog/gpus.json (entries, aliases, source url and revid) and
catalog/gpu-aliases-check.txt (match rate of data/parsed/llamacpp.jsonl hardware mentions).
Part 1 covers NVIDIA and Apple. AMD and Intel are listed as pending in the check file.
"""

import datetime
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from html_tables import grid, parse as parse_tables  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CACHE = os.path.join(ROOT, "data", "raw", "wiki")
OUT = os.path.join(ROOT, "catalog", "gpus.json")
CHECK = os.path.join(ROOT, "catalog", "gpu-aliases-check.txt")
MENTIONS = os.path.join(ROOT, "data", "parsed", "llamacpp.jsonl")

UA = "airig-catalog/0.1"
API = "https://en.wikipedia.org/w/api.php"
MIN_YEAR = 2014
# (vendor, wikipedia title). Apple silicon is one page; NVIDIA is one page.
PAGES = [
    ("nvidia", "List_of_Nvidia_graphics_processing_units"),
    ("apple", "Apple_silicon"),
    ("amd", "List_of_AMD_graphics_processing_units"),
    ("intel", "List_of_Intel_graphics_processing_units"),
]
# Integrated AMD graphics (APUs) share system memory, so they have no vram size. Two pages give
# the six models named in APU_MODELS: the list of AMD processors with 3D graphics (780M, 680M)
# and Zen 5 (890M, 880M, 8060S, 8050S). Order matters: the first row giving a value wins.
APU_PAGES = [
    ("amd", "List_of_AMD_processors_with_3D_graphics"),
    ("amd", "Zen_5"),
]
APU_MODELS = ("8060S", "8050S", "890M", "880M", "860M", "840M", "820M", "780M", "760M", "740M", "680M")
APU_EXTRA_ALIASES = {"8060S": ["Strix Halo", "Radeon 8060S Graphics"], "890M": ["Strix Point", "Radeon 890M Graphics"],
                     "880M": ["Strix Point"], "780M": ["Radeon 780M Graphics"]}
APU_ROW = re.compile(r"^(%s)\b" % "|".join(APU_MODELS), re.I)
# Table sections (raw) used for Intel: integrated Gen 12.5 is skipped, the Arc tables are kept.
INTEL_TABLES = [13, 14, 15, 16, 17, 18]
# Extra aliases for canonical ids that the generated names cannot give (see README, Titan V).
EXTRA_ALIASES = {
    "nvidia-titan-v-ceo-32gb": ["Titan V 32 GB", "Titan V CEO Edition"],
    "amd-vii-16gb": ["Radeon Pro VII"],
}
GB10_RECORD = {
    "name_raw": "DGX Spark (GB10)", "name": "GB10", "vram_gb": 128, "memory_type": "LPDDR5X",
    "bus_width_bits": None, "bandwidth_gbs": None, "fp16_tflops": None, "tdp_w": None,
    "year": 2025, "arch": "Blackwell", "pcie": None, "gpu_cores": None, "table_section": "DGX Spark",
}
GB10_ALIASES = ["GB10", "GB10 128 GB", "DGX Spark", "DGX Spark 128 GB", "Spark", "Spark 128 GB"]

_last_request = [0.0]


def load_page(title):
    """Return (html, revid, url) for a Wikipedia page, from cache or the API."""
    path = os.path.join(CACHE, title + ".json")
    if not os.path.exists(path):
        wait = 1.0 - (time.monotonic() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        query = urllib.parse.urlencode({
            "action": "parse", "page": title, "prop": "text|revid",
            "format": "json", "formatversion": "1",
        })
        req = urllib.request.Request(API + "?" + query, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read()
        _last_request[0] = time.monotonic()
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(body)
    with open(path, encoding="utf-8") as fh:
        parse = json.load(fh)["parse"]
    return parse["text"]["*"], parse["revid"], "https://en.wikipedia.org/wiki/" + title


# ---------- generic table reading ----------

DIGIT = re.compile(r"\d")
NUM = re.compile(r"\d+(?:\.\d+)?")
RANGE = re.compile(r"\d\s*[–—-]\s*\d")
YEAR = re.compile(r"\b((?:19|20)\d\d)\b")
MEMTYPE = re.compile(r"GDDR\w*|HBM\w*|LPDDR\w*|DDR\d\w*")
HEADER_FIRST = ("model", "model name", "name", "product")
# Words that describe a card but are not part of its model name.
DESCRIPTORS = {"workstation", "edition", "desktop", "server", "generation", "blackwell", "founders",
               "module", "computing", "gpu", "accelerator", "computer", "deskside", "pcie",
               "sxm", "sxm2", "sxm3", "sxm4", "nvl", "card", "series"}
EMBEDDED = re.compile(r"embedded|jetson", re.I)
# Laptop (mobile) rows are kept and tagged. A workstation row with a Max-Q word is a desktop-class card.
LAPTOP = re.compile(r"mobile|laptop|notebook|max-q|\b\d{3,4}M\b|\bGo\b", re.I)
NAME_KEEP = ("blackwell", "generation")  # words kept in display names (ids are unchanged)
RAW_DROP = {"gpu", "accelerator", "card", "computing", "module", "server"}


def is_laptop(raw):
    return bool(LAPTOP.search(raw)) and not re.search(r"workstation", raw, re.I)
# Rows kept on purpose (lead decision, part 1), keyed by the raw row name in the page, with the
# display name to use. They bypass the mobile filter, and the year filter where noted in the README.
KEPT_ROWS = {
    "RTX 3500 Mobile Ada Generation": "RTX 3500 Ada Generation",
    "GeForce RTX 4050 Mobile/ Laptop": "GeForce RTX 4050",
    "RTX PRO 500 Blackwell Mobile": "RTX PRO 500 Blackwell",
    "K40 GPU accelerator": "Tesla K40",
    "Nvidia Titan V (CEO Edition)": "Titan V CEO Edition",
}
# Code-name prefix -> architecture (used when the table has no architecture column).
CODENAME_ARCH = [
    ("GK", "Kepler"), ("GM", "Maxwell"), ("GP", "Pascal"), ("GV", "Volta"),
    ("TU", "Turing"), ("GA", "Ampere"), ("AD", "Ada Lovelace"), ("GH", "Hopper"),
    ("GB", "Blackwell"),
]


def nums(cell):
    """Numbers in a cell. None for a range such as '712-1530' (unknown value)."""
    if not cell or RANGE.search(cell):
        return None
    return [float(x) for x in NUM.findall(cell)]


def per_variant(cell, k):
    """Values for k memory variants: zipped when counts match, broadcast when one value."""
    vals = nums(cell)
    if vals is None or not vals:
        return [None] * k
    if len(vals) == k:
        return vals
    if len(vals) == 1:
        return vals * k
    return [None] * k


def fmt_num(x):
    return str(int(x)) if float(x).is_integer() else str(x)


GBS_PER_UNIT = {"tb": 1000.0, "gb": 1.0, "mb": 0.001}
UNIT_RE = re.compile(r"\b(TB|GB|MB)/s\b", re.I)


def bw_factor(text):
    """GB/s multiplier for a unit written as 'TB/s', 'GB/s' or 'MB/s' in text, else None."""
    m = UNIT_RE.search(text or "")
    return GBS_PER_UNIT[m.group(1).lower()] if m else None


def die_value(cell):
    """'2× 240' is two dies at 240 each: drop the die count so the per-die value is kept."""
    return re.sub(r"\b\d+\s*×\s*", "", cell or "")


def to_gbs(vals, cell, label):
    """Convert bandwidth values to GB/s. The unit comes from the cell first ('1.2 TB/s'
    footnote style), then from the column header ('Bandwidth (TB/s)'), else GB/s."""
    f = bw_factor(cell) or bw_factor(label) or 1.0
    return [None if v is None else round(v * f, 3) for v in vals]


def split_header(g):
    """Leading rows with few digits are headers. Return (combined lowercase labels, body rows)."""
    n = 0
    for row in g:
        if n >= 3 or not any(row):
            break
        frac = sum(1 for c in row if DIGIT.search(c)) / max(1, len(row))
        first = row[0].lower() if row else ""
        if frac >= 0.3 and first not in HEADER_FIRST:
            break
        n += 1
    n = max(n, 1)
    head, body = g[:n], g[n:]
    labels = []
    for c in range(len(g[0])):
        parts = []
        for row in head:
            t = row[c] if c < len(row) else ""
            if t and t not in parts:
                parts.append(t)
        labels.append(" ".join(parts).lower())
    return labels, body


def find_col(labels, pattern, exclude=None):
    for i, lab in enumerate(labels):
        if re.search(pattern, lab) and not (exclude and re.search(exclude, lab)):
            return i
    return None


def size_cols(labels):
    out = []
    for i, lab in enumerate(labels):
        if re.search(r"size|memory|capacity|vram", lab) and re.search(r"\b(gb|gib)\b", lab) \
                and not re.search(r"clock|bandwidth|bus|cache|l1|l2|die|tex|pixel|fillrate|mhz|"
                                  r"gt/s|transistor|channel|process|tdp|power|price|gb/s", lab):
            out.append(i)
    return out


def fp16_scale(label):
    """Convert a half precision column to TFLOPS, using the unit in its label."""
    if "gflops" in label or "(gf" in label:
        return 0.001
    return 1.0


def arch_from_codename(code):
    for prefix, name in CODENAME_ARCH:
        if code and re.match(prefix + r"\d", code.strip()):
            return name
    return None


def clean_name(raw):
    s = re.sub(r"\[.*?\]", "", raw)
    s = re.sub(r"\(.*?\)", "", s)
    return " ".join(s.split())


def base_model(name, keep=()):
    """Model name without descriptor words, e.g. 'V100 GPU accelerator' -> 'V100'. Words in keep stay."""
    name = re.sub(r"\s+\d+(?:\.\d+)?\s*(?:GB|GiB)$", "", name, flags=re.I)
    words = [w for w in name.split() if w.lower().strip(",") not in DESCRIPTORS or w.lower() in keep]
    return " ".join(words)


def nvidia_rows(html):
    """Yield raw GPU variant records from every table with name, year and memory-size columns."""
    tables = parse_tables(html)
    skipped = Counter()
    records = []
    for t in tables:
        g = grid(t["rows"])
        if len(g) < 3:
            continue
        labels, body = split_header(g)
        s_cols = size_cols(labels)
        y_col = find_col(labels, r"launch|release", exclude=r"price")
        if not s_cols or y_col is None:
            skipped["table without size or year column"] += 1
            continue
        s_col = s_cols[0]
        bw_col = find_col(labels, r"bandwidth")
        bus_col = find_col(labels, r"bus width")
        type_col = find_col(labels, r"dram type|bus type|memory type")
        tdp_col = find_col(labels, r"tdp")
        fp_col = find_col(labels, r"half precision", exclude=r"tensor")
        pcie_col = find_col(labels, r"bus interface")
        code_col = find_col(labels, r"code ?name|codename")
        arch_col = find_col(labels, r"microarchitecture|architecture")
        sec = t["sec"]
        for row in body:
            if len(row) < len(labels):
                skipped["short row"] += 1
                continue
            name_raw = row[0] if row else ""
            kept = name_raw in KEPT_ROWS
            if not name_raw or (not kept and (EMBEDDED.search(name_raw) or EMBEDDED.search(sec))):
                skipped["mobile or embedded"] += 1
                continue
            ym = YEAR.search(row[y_col])
            year = int(ym.group(1)) if ym else None
            if not kept and (year is None or year < MIN_YEAR):
                skipped["before %d or undated" % MIN_YEAR] += 1
                continue
            sizes = nums(row[s_col])
            if not sizes:
                skipped["no memory size"] += 1
                continue
            k = len(sizes)
            code = row[code_col] if code_col is not None else ""
            arch = None
            if arch_col is not None and row[arch_col]:
                arch = row[arch_col]
            arch = arch or arch_from_codename(code) or None
            fp_vals = None
            if fp_col is not None:
                scale = fp16_scale(labels[fp_col])
                raw = per_variant(row[fp_col], k)
                fp_vals = [None if v is None else round(v * scale, 3) for v in raw]
            types = None
            if type_col is not None:
                tok = MEMTYPE.findall(row[type_col])
                types = (tok * k)[:k] if len(tok) == 1 else (tok if len(tok) == k else [None] * k)
            for i, vram in enumerate(sizes):
                records.append({
                    "name_raw": name_raw,
                    "name": KEPT_ROWS.get(name_raw, clean_name(name_raw)),
                    "vram_gb": vram,
                    "memory_type": types[i] if types else None,
                    "bus_width_bits": per_variant(die_value(row[bus_col]), k)[i] if bus_col is not None else None,
                    "bandwidth_gbs": to_gbs(per_variant(die_value(row[bw_col]), k), row[bw_col], labels[bw_col])[i] if bw_col is not None else None,
                    "fp16_tflops": fp_vals[i] if fp_vals else None,
                    "tdp_w": per_variant(row[tdp_col], k)[i] if tdp_col is not None else None,
                    "year": year,
                    "arch": arch,
                    "pcie": row[pcie_col] or None if pcie_col is not None else None,
                    "gpu_cores": None,
                    "table_section": sec,
                })
    records += rtx50_laptop_records(html)
    return records, skipped


def rtx50_laptop_records(html):
    """RTX 50 laptop table: models are columns, specs are rows (group in col 0, metric in col 1)."""
    out = []
    for t in parse_tables(html):
        if t["sec"] != "GeForce RTX 50 series":
            continue
        g = grid(t["rows"])
        if not g or not any("Laptop" in c for c in g[0][2:]):
            continue
        def row(metric, group=None):
            for r in g[1:]:
                if len(r) > 2 and r[1].strip().lower().startswith(metric) and (group is None or r[0].strip() == group):
                    return r
            return None
        year_r, die_r, size_r = row("release date"), row("gpu die"), row("size", "Memory")
        type_r, bw_r, bus_r, pcie_r = row("type", "Memory"), row("bandwidth", "Memory"), row("bus width"), row("host")
        for i, model in enumerate(g[0][2:], start=2):
            if not model.strip():
                continue
            ym = YEAR.search(year_r[i]) if year_r else None
            die = die_r[i] if die_r else ""
            sizes = nums(size_r[i]) if size_r else []
            mt = MEMTYPE.search(type_r[i]) if type_r else None
            out.append({
                "name_raw": "GeForce RTX " + model,
                "name": "GeForce RTX " + model,
                "vram_gb": sizes[0] if sizes else None,
                "memory_type": mt.group(0) if mt else None,
                "bus_width_bits": nums(bus_r[i])[0] if bus_r and nums(bus_r[i]) else None,
                "bandwidth_gbs": nums(bw_r[i])[0] if bw_r and nums(bw_r[i]) else None,
                "fp16_tflops": None,  # the table's FP16/FP32 row is not a single FP16 figure: left null
                "tdp_w": None,  # the table gives a TDP range per model: left null
                "year": int(ym.group(1)) if ym else None,
                "arch": arch_from_codename(die.split()[0]) if die else None,
                "pcie": pcie_r[i] if pcie_r else None,
                "gpu_cores": None,
                "table_section": t["sec"],
            })
    return out


def apple_rows(html):
    tables = parse_tables(html)
    records = []
    skipped = Counter()
    for t in tables:
        g = grid(t["rows"])
        labels, body = split_header(g)
        bw_col = find_col(labels, r"theoretical bandwidth|bandwidth")
        cap_col = find_col(labels, r"available capacity|memory capacity|unified memory")
        if bw_col is None or cap_col is None:
            continue
        bus_col = find_col(labels, r"bus width")
        type_col = find_col(labels, r"memory type")
        gpu_col = find_col(labels, r"^gpu cores|gpu cores")
        year_col = find_col(labels, r"first release|release")
        for row in body:
            name = re.sub(r" Bionic$", "", clean_name(row[0]))
            if not re.match(r"^(M\d+( (Pro|Max|Ultra))?|A(1[4-9]|2\d)( Pro)?)$", name):
                skipped["not an M-series chip row"] += 1
                continue
            sizes = nums(row[cap_col])
            if not sizes:
                skipped["no memory size"] += 1
                continue
            k = len(sizes)
            ym = YEAR.search(row[year_col]) if year_col is not None else None
            tok = MEMTYPE.findall(row[type_col]) if type_col is not None else []
            gpu = nums(row[gpu_col]) if gpu_col is not None else None
            for i, vram in enumerate(sizes):
                records.append({
                    "name_raw": row[0],
                    "name": name,
                    "vram_gb": vram,
                    "memory_type": (tok[0] if tok else None),
                    "bus_width_bits": per_variant(row[bus_col], k)[i] if bus_col is not None else None,
                    "bandwidth_gbs": to_gbs(per_variant(row[bw_col], k), row[bw_col], labels[bw_col])[i],
                    "fp16_tflops": None,
                    "tdp_w": None,
                    "year": int(ym.group(1)) if ym else None,
                    "arch": "Apple GPU",
                    "pcie": None,
                    "gpu_cores": int(gpu[0]) if gpu else None,
                    "table_section": t["sec"],
                })
    return records, skipped


# ---------- AMD discrete GPUs ----------

# Tables on the AMD page (revid 1390148462): RX 400 to RX 9000 desktop tables (30-37), desktop and
# workstation Radeon Pro (69-78, 79 AI Pro), Radeon Pro V series (94) and Instinct (95-96).
# Left out: mobile tables, FirePro/FireGL, Mac-only Radeon Pro 4xx-5xx and Vega (83-86), and
# APUs (integrated, read from other pages in a later step).
# FirePro desktop (62-68) and Radeon Pro mobile (82-89, GB sizes). 80-81 (Mobility FireGL, FirePro Mobile)
# list memory in MB and are all before MIN_YEAR, so they are left out.
AMD_MOBILE_TABLES = [57, 58, 59] + list(range(82, 90))  # 57-59: RX 5000M-7000M (laptop)
AMD_TABLES = list(range(30, 38)) + list(range(62, 69)) + list(range(69, 80)) + AMD_MOBILE_TABLES + [94, 95, 96]
AMD_SKIP_NAME = re.compile(r"embedded", re.I)
AMD_LAPTOP = re.compile(r"mobile|laptop|notebook|\d{3,4}M\b", re.I)
AMD_BUS = re.compile(r"((?:\d+\s*×\s*)?\d+)-bit")
AMD_ARCH = re.compile(r"^(Terascale \d|GCN \d|RDNA(?: \d)?|CDNA(?: \d)?|Vega|Polaris)")
AMD_ROW_START = re.compile(r"^(AMD |Radeon|Instinct|FirePro|Mobility|FireGL|FireMV|FireStream)")
BAND_WIDTH_SPLIT = re.compile(r"band-\s*width")


def amd_nums(cell):
    """Numbers in an AMD cell. 'A × B' is the product (two dies); None for a range or no number."""
    if not cell or RANGE.search(cell):
        return None
    s = re.sub(r"(\d+(?:\.\d+)?)\s*×\s*(\d+(?:\.\d+)?)",
               lambda m: fmt_num(float(m.group(1)) * float(m.group(2))), cell.replace(",", ""))
    return [float(x) for x in NUM.findall(s)]


def spread(vals, k):
    """One value per variant: zipped when counts match, broadcast when there is one value."""
    if not vals:
        return [None] * k
    if len(vals) == k:
        return vals
    if len(vals) == 1:
        return vals * k
    return [None] * k


def amd_split(g):
    """Header rows are the rows before the first model row (names start with AMD, Radeon or Instinct).
    Labels join the header rows of each column; 'band- width' becomes 'bandwidth'."""
    head, body, started = [], [], False
    for row in g:
        if not started and not re.match(AMD_ROW_START, row[0].strip() if row else ""):
            head.append(row)
            continue
        started = True
        body.append(row)
    labels = []
    for c in range(len(g[0])):
        parts = []
        for row in head:
            t = BAND_WIDTH_SPLIT.sub("bandwidth", row[c] if c < len(row) else "").strip()
            if t and t not in parts:
                parts.append(t)
        labels.append(" ".join(parts).lower())
    return labels, body


def amd_rows(html):
    """Yield raw variant records from the AMD discrete tables (AMD_TABLES)."""
    tables = parse_tables(html)
    records = []
    skipped = Counter()
    for idx in AMD_TABLES:
        t = tables[idx]
        labels, body = amd_split(grid(t["rows"]))
        y_col = find_col(labels, r"launch|release")
        s_col = find_col(labels, r"^memory size")
        bus_col = find_col(labels, r"bus type|bus width")
        bw_col = find_col(labels, r"^memory bandwidth")
        tdp_col = find_col(labels, r"^(tbp|tdp|tgp)")
        fp_col = find_col(labels, r"half|fp16")
        arch_col = find_col(labels, r"architecture")
        fp_scale = fp16_scale(labels[fp_col]) if fp_col is not None else 1.0
        for row in body:
            name_raw = row[0].strip() if row else ""
            if not name_raw:
                continue
            if AMD_SKIP_NAME.search(name_raw):
                skipped["embedded"] += 1
                continue
            laptop = idx in AMD_MOBILE_TABLES or bool(AMD_LAPTOP.search(name_raw))
            ym = YEAR.search(row[y_col]) if y_col is not None else None
            year = int(ym.group(1)) if ym else None
            if year is None or year < MIN_YEAR:
                skipped["before %d or undated" % MIN_YEAR] += 1
                continue
            sizes = amd_nums(row[s_col]) if s_col is not None else None
            if not sizes:
                skipped["no memory size"] += 1
                continue
            k = len(sizes)
            name = clean_name(re.split(r"\s*\(", name_raw)[0])
            name = re.sub(r"^AMD\s+", "", name)
            name = re.sub(r"\s+50th$", "", name)
            bus_cell = row[bus_col] if bus_col is not None else ""
            bus = spread([amd_nums(x)[0] for x in AMD_BUS.findall(bus_cell)], k)
            tok = MEMTYPE.findall(bus_cell)
            types = (tok * k)[:k] if len(tok) == 1 else (tok if len(tok) == k else [None] * k)
            bw = to_gbs(spread(amd_nums(row[bw_col]), k), row[bw_col], labels[bw_col]) if bw_col is not None else [None] * k
            tdp = spread(amd_nums(row[tdp_col]), k) if tdp_col is not None else [None] * k
            fp = spread(amd_nums(row[fp_col]), k) if fp_col is not None else [None] * k
            am = AMD_ARCH.match(row[arch_col].strip()) if arch_col is not None else None
            arch = am.group(1) if am else None
            for i, vram in enumerate(sizes):
                records.append({
                    "name_raw": name_raw,
                    "name": name,
                    "vram_gb": vram,
                    "memory_type": types[i],
                    "bus_width_bits": bus[i],
                    "bandwidth_gbs": bw[i],
                    "fp16_tflops": None if fp[i] is None else round(fp[i] * fp_scale, 3),
                    "tdp_w": tdp[i],
                    "year": year,
                    "arch": arch,
                    "pcie": None,
                    "gpu_cores": None,
                    "table_section": t["sec"],
                    "laptop": laptop,
                })
    return records, skipped


def head_labels(g, heads):
    """Header rows are the leading rows whose first cell is one of heads (lowercase).
    Labels join the header rows of each column, in order, without repeats."""
    head, body = [], []
    for row in g:
        first = row[0].strip().lower() if row else ""
        if not body and first in heads:
            head.append(row)
        elif first:
            body.append(row)
    labels = []
    for c in range(len(g[0])):
        parts = []
        for row in head:
            t = BAND_WIDTH_SPLIT.sub("bandwidth", row[c] if c < len(row) else "").strip()
            if t and t not in parts:
                parts.append(t)
        labels.append(" ".join(parts).lower())
    return labels, body


def cell(row, col):
    return row[col] if col is not None and col < len(row) else ""


def intel_rows(html):
    """Yield raw variant records from the Intel Arc and Data Center GPU Max tables (INTEL_TABLES).
    Arc names are 'Arc ' + the model column ('Arc 7 | A770' -> 'Arc A770'); Arc Pro rows use
    'Arc Pro '. Mobile models (suffix M, e.g. A30M) and rows without a year are skipped."""
    tables = parse_tables(html)
    records = []
    skipped = Counter()
    for idx in INTEL_TABLES:
        t = tables[idx]
        labels, body = head_labels(grid(t["rows"]), ("branding and model", "model"))
        y_col = find_col(labels, r"launch")
        s_col = find_col(labels, r"^memory size")
        bus_col = find_col(labels, r"bus width")
        bw_col = find_col(labels, r"^memory bandwidth")
        type_col = find_col(labels, r"^memory type")
        tdp_col = find_col(labels, r"^tdp")
        fp_col = find_col(labels, r"half precision")
        pcie_col = find_col(labels, r"bus interface")
        fp_scale = fp16_scale(labels[fp_col]) if fp_col is not None else 1.0
        for row in body:
            c0 = row[0].strip()
            laptop = False
            if c0.startswith("Data Center GPU"):
                name = name_raw = c0
            elif c0 == "Arc Pro" or c0.startswith("Arc "):
                model = re.sub(r"\s+\d+\s*GB$", "", cell(row, 1).strip())
                if not model:
                    skipped["Arc row without model"] += 1
                    continue
                # Mobile models (M suffix, table 15 and Arc Pro M) are laptop rows, not skipped.
                laptop = bool(re.search(r"\dM$", model)) or t["sec"] == "Mobile"
                name = ("Arc Pro " if c0 == "Arc Pro" else "Arc ") + model
                name_raw = c0 + " " + cell(row, 1).strip()
            else:
                skipped["not Arc or Data Center"] += 1
                continue
            ym = YEAR.search(cell(row, y_col))
            year = int(ym.group(1)) if ym else None
            if year is None or year < MIN_YEAR:
                skipped["before %d or undated" % MIN_YEAR] += 1
                continue
            sizes = amd_nums(cell(row, s_col))
            if not sizes:
                skipped["no memory size"] += 1
                continue
            bus_vals = [amd_nums(x)[0] for x in AMD_BUS.findall(cell(row, bus_col))]
            mt = MEMTYPE.findall(cell(row, type_col))
            bw = to_gbs(amd_nums(cell(row, bw_col)) or [], cell(row, bw_col), labels[bw_col]) if bw_col is not None else []
            tdp = amd_nums(cell(row, tdp_col))
            fp = amd_nums(cell(row, fp_col))
            pcie = cell(row, pcie_col).strip() or None
            records.append({
                "name_raw": name_raw,
                "name": name,
                "vram_gb": sizes[0],
                "memory_type": mt[0] if mt else None,
                "bus_width_bits": bus_vals[0] if bus_vals else None,
                "bandwidth_gbs": bw[0] if bw else None,
                "fp16_tflops": round(fp[0] * fp_scale, 3) if fp else None,
                "tdp_w": tdp[0] if tdp else None,
                "year": year,
                "arch": None,
                "pcie": pcie,
                "gpu_cores": None,
                "table_section": t["sec"],
                "laptop": laptop,
            })
    return records, skipped


def apu_rows(html, url, revid):
    """Raw APU records (one per table row naming one of APU_MODELS). Memory is shared with the
    CPU, so only the bandwidth, bus and memory type the page gives are kept; the rest stay null."""
    tables = parse_tables(html)
    records = []
    for t in tables:
        labels, body = head_labels(grid(t["rows"]), ("branding and model", "model"))
        y_col = find_col(labels, r"release date")
        bw_col = find_col(labels, r"^memory bandwidth")
        bus_col = find_col(labels, r"bus type|bus width")
        for row in body:
            model = None
            for c in row:
                m = APU_ROW.match(c.strip())
                if m:
                    model = m.group(1).upper()
                    break
            if not model:
                continue
            ym = YEAR.search(cell(row, y_col))
            bw = to_gbs(amd_nums(cell(row, bw_col)) or [], cell(row, bw_col), labels[bw_col]) if bw_col is not None else []
            bus = [amd_nums(x)[0] for x in AMD_BUS.findall(cell(row, bus_col))]
            mt = MEMTYPE.findall(cell(row, bus_col))
            records.append({
                "model": model,
                "branding": " ".join(row[:2]).strip(),
                "year": int(ym.group(1)) if ym else None,
                "bandwidth_gbs": bw[0] if bw else None,
                "bus_width_bits": bus[0] if bus else None,
                "memory_type": mt[0] if mt else None,
                "table_section": t["sec"],
                "url": url,
                "revid": revid,
            })
    return records


def build_apu_entries(records):
    """One entry per APU model: variant 'shared', vram_gb null. Year is the earliest row's year."""
    by_model = {}
    for r in records:
        by_model.setdefault(r["model"], []).append(r)
    entries = []
    for model in APU_MODELS:
        rows = by_model.get(model)
        if not rows:
            continue
        first = rows[0]
        years = [r["year"] for r in rows if r["year"]]
        aliases = ["Radeon " + model, model, "AMD Radeon " + model] + APU_EXTRA_ALIASES.get(model, [])
        for r in rows:
            # SKU names as the page writes them: 'Ryzen AI MAX+ (PRO) 395' -> 'Ryzen AI Max+ 395'
            bm = re.search(r"Ryzen AI MAX(\+?)\s*(?:\(PRO\)\s*)?(\d{3})\b", r["branding"], re.I)
            if bm:
                sku = "Ryzen AI Max%s %s" % (bm.group(1), bm.group(2))
                if sku not in aliases:
                    aliases.append(sku)
        def pick(key):
            for r in rows:
                if r[key] is not None:
                    return r[key]
            return None
        entries.append({
            "canonical_id": "amd-radeon-%s" % model.lower(),
            "vendor": "amd",
            "name": "Radeon " + model,
            "variant": "shared",
            "vram_gb": None,
            "memory_type": pick("memory_type"),
            "bus_width_bits": pick("bus_width_bits"),
            "bandwidth_gbs": pick("bandwidth_gbs"),
            "fp16_tflops": None,
            "tdp_w": None,
            "year": min(years) if years else None,
            "arch": None,
            "pcie": None,
            "gpu_cores": None,
            "aliases": aliases,
            "source_url": first["url"],
            "revid": first["revid"],
        })
    return entries


# ---------- entries, aliases and matching ----------

BRAND_PREFIX = re.compile(r"^(geforce|nvidia|apple|radeon)\s+", re.I)
SHORT_DROP = ("rtx", "gtx", "gt", "quadro", "tesla", "titan")


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def match_key(text):
    """Normalised key: lowercase, brand words and all non-alphanumerics removed."""
    s = re.sub(r"\b(nvidia|geforce|apple)\b", "", text.lower())
    return re.sub(r"[^a-z0-9]", "", s)


def make_aliases(vendor, display, vram, section=""):
    """Aliases with and without the memory size. display is the cleaned full name."""
    core = BRAND_PREFIX.sub("", display).strip()
    words = core.split()
    bare = [display, core]
    # Suffixes of the name that keep a letter and a digit: 'Quadro RTX 6000' -> 'RTX 6000'.
    for k in range(1, len(words)):
        tail = " ".join(words[k:])
        if re.search(r"[A-Za-z]", tail) and re.search(r"\d", tail):
            bare.append(tail)
    if vendor == "apple":
        bare.append("Apple " + core)
    if vendor == "amd":
        bare.append("AMD " + display)
    if section and re.match(r"(Tesla|Volta)", section):
        bare.append("Tesla " + core)
    out = []
    size_tag = fmt_num(vram) + " GB"
    for a in bare:
        for alias in (a, a + " " + size_tag):
            if alias.strip() and alias not in out:
                out.append(alias)
    return out


def nvidia_names(r):
    """(is_laptop, old display, display) for an NVIDIA record. The old display is the id stem, so
    ids do not change; the display keeps Blackwell and Generation words."""
    laptop = is_laptop(r["name_raw"])
    plain = r["name"]
    if laptop:
        plain = " ".join(re.sub(r"\s*\b(mobile|laptop|notebook)\b/?", " ", plain, flags=re.I).split())
    return laptop, base_model(plain), base_model(plain, keep=NAME_KEEP)


def raw_aliases(name_raw, laptop, sec):
    """Raw table row names used as aliases: laptop rows that say Mobile/Laptop, and datacenter rows
    (e.g. 'H100 GPU accelerator (PCIe card)' -> 'H100 PCIe')."""
    if laptop:
        return [" ".join(name_raw.split())] if re.search(r"laptop|mobile", name_raw, re.I) else []
    if sec != "Tesla":
        return []
    full = " ".join(re.sub(r'[()"]', " ", name_raw).split())
    short = " ".join(w for w in full.split() if w.lower() not in RAW_DROP)
    return list(dict.fromkeys(x for x in (full, short) if x))


def build_entries(vendor, records, revid, url):
    """Collapse variants to one entry per canonical id, keeping the most complete record."""
    best = {}
    raw_bases = {}
    # Settled rule: a laptop row gets the "-laptop" id and laptop-only aliases only when a desktop
    # row has the same base name. Other laptop rows keep their existing id and bare aliases.
    desktop_bases = set()
    if vendor == "nvidia":
        for r in records:
            if r["vram_gb"] is not None:
                lap, base, _ = nvidia_names(r)
                if not lap:
                    desktop_bases.add(base)
    if vendor == "amd":
        desktop_bases = {r["name"] for r in records if r["vram_gb"] is not None and not r.get("laptop")}
    for r in records:
        if r["vram_gb"] is None:
            continue
        laptop, old, shared = False, None, False
        if vendor == "nvidia":
            laptop, old, display = nvidia_names(r)
            shared = laptop and old in desktop_bases
            if shared:
                display += " Laptop GPU"
            canonical = "%s-%s%s-%sgb" % (vendor, slug(BRAND_PREFIX.sub("", old)), "-laptop" if shared else "", fmt_num(r["vram_gb"]))
            bases = raw_bases.setdefault(canonical, [])
            bases += [b for b in raw_aliases(r["name_raw"], shared, r["table_section"]) if b not in bases]
        elif vendor == "amd":
            # Laptop rows: "-laptop" id only when a desktop row has the same name (settled rule).
            laptop = bool(r.get("laptop"))
            shared = laptop and r["name"] in desktop_bases
            display = r["name"] + (" Laptop" if shared else "")
            canonical = "%s-%s%s-%sgb" % (vendor, slug(BRAND_PREFIX.sub("", r["name"])), "-laptop" if shared else "", fmt_num(r["vram_gb"]))
        else:
            display = {"apple": lambda n: "Apple " + n}.get(vendor, lambda n: n)(r["name"])
            canonical = "%s-%s-%sgb" % (vendor, slug(BRAND_PREFIX.sub("", display)), fmt_num(r["vram_gb"]))
            laptop = bool(r.get("laptop"))
        filled = sum(1 for f in ("bandwidth_gbs", "bus_width_bits", "tdp_w", "year")
                     if r.get(f) is not None)
        rank = (filled, r.get("gpu_cores") or 0)
        if canonical in best and best[canonical][0] >= rank:
            continue
        best[canonical] = (rank, r, display, laptop, old, shared)
    entries = []
    for canonical, (_, r, display, laptop, old, shared) in best.items():
        vram = r["vram_gb"]
        aliases = make_aliases(vendor, display, vram, r["table_section"])
        if vendor == "nvidia":
            if shared:
                # The name without " GPU" too; every laptop alias contains "laptop" or "mobile".
                aliases += [a for a in make_aliases(vendor, display[:-4], vram, r["table_section"]) if a not in aliases]
                for b in raw_bases.get(canonical, []):
                    aliases += [a for a in (b, b + " " + fmt_num(vram) + " GB") if a not in aliases]
                aliases = [a for a in aliases if re.search(r"laptop|mobile", a, re.I)]
            else:
                aliases += [a for a in make_aliases(vendor, old, vram, r["table_section"]) if a not in aliases]
                for b in raw_bases.get(canonical, []):
                    aliases += [a for a in (b, b + " " + fmt_num(vram) + " GB") if a not in aliases]
        if vendor == "amd" and laptop:
            aliases += [a for a in make_aliases(vendor, r["name"], vram, r["table_section"]) if a not in aliases]
            if r["name_raw"] != r["name"] and "mobile" in r["name_raw"].lower():
                aliases += [" ".join(r["name_raw"].split())]
            if shared:
                aliases = [a for a in aliases if re.search(r"laptop|mobile", a, re.I)]
        if laptop:
            entries_extra = {"form": "laptop"}
        else:
            entries_extra = {}
        entries.append({
            **entries_extra,
            "canonical_id": canonical,
            "vendor": vendor,
            "name": display,
            "variant": fmt_num(vram) + " GB",
            "vram_gb": vram,
            "memory_type": r["memory_type"],
            "bus_width_bits": r["bus_width_bits"],
            "bandwidth_gbs": r["bandwidth_gbs"],
            "fp16_tflops": r["fp16_tflops"],
            "tdp_w": r["tdp_w"],
            "year": r["year"],
            "arch": r["arch"],
            "pcie": r["pcie"],
            "gpu_cores": r["gpu_cores"],
            "aliases": aliases,
            "source_url": url,
            "revid": revid,
        })
    entries.sort(key=lambda e: (e["vendor"], e["year"] or 0, e["name"], e["vram_gb"] or 0))
    return entries


class Matcher:
    """Map a mention string to an entry. Exact alias with size first; without size, the
    default variant is the one with the largest memory (or the one matching the size given)."""

    def __init__(self, entries):
        self.exact = {}
        self.base = {}
        for e in entries:
            for alias in e["aliases"]:
                if re.search(r"\d+(?:\.\d+)? GB$", alias):
                    self.exact.setdefault(match_key(alias), e)
                else:
                    self.base.setdefault(match_key(alias), []).append(e)

    def match(self, mention, vendor=None):
        k = match_key(mention)
        if k in self.exact:
            return self.exact[k]
        m = re.match(r"^(.*?)(\d+(?:\.\d+)?)gb$", k)
        base_key, gb = (m.group(1), float(m.group(2))) if m else (k, None)
        cands = self.base.get(base_key)
        if not cands:
            return None
        # A bare name can exist for two vendors (Intel Arc Pro A40, NVIDIA A40): prefer the mention's.
        same = [e for e in cands if e["vendor"] == vendor]
        cands = same or cands
        if gb is None:
            return max(cands, key=lambda e: e["vram_gb"] or 0)
        for e in cands:
            if e["vram_gb"] == gb:
                return e
        return None


MENTION_VENDOR = [
    ("amd", re.compile(r"^(radeon|rx|rdna|strix|instinct|mi\d|vega|ryzen|firepro|w\d{4}|pro w|"
                       r"r\d|hd\s?\d|v620)\b", re.I)),
    ("amd", re.compile(r"^\d{4}\s?(xtx|xt|gre)\b", re.I)),
    ("intel", re.compile(r"^(arc|iris|uhd|xe\b|data center gpu|max\s?\d|"
                         r"(b50|b60|b65|b70|b570|b580|a310|a380|a580|a750|a770)\b)", re.I)),
    ("apple", re.compile(r"^(apple\s+)?(m\d+(\s+(pro|max|ultra))?|a(1[4-9]|2\d)(\s+(pro|bionic))?)$", re.I)),  # not A16: NVIDIA A16 shares the name
    ("nvidia", re.compile(r"^(nvidia\s+)?((geforce|quadro|tesla|titan)\s+)?"
                          r"(rtx|gtx|gt|mx|quadro|tesla|titan|dgx|gb\d|gh\d|[ab]\d{2,3}\b|"
                          r"[ahlpvt]\d{2,4}\b|t\d{1,3}\b|b\d{3}\b|h\d{3}\b|v\d{3}\b|l\d{1,2}s?\b|\d{4}\b)", re.I)),
]


def mention_vendor(text):
    t = text.strip()
    for vendor, pat in MENTION_VENDOR:
        if pat.search(t):
            return vendor
    return "other"


def check_mentions(entries):
    matcher = Matcher(entries)
    counts = Counter()
    with open(MENTIONS, encoding="utf-8") as fh:
        for line in fh:
            for m in json.loads(line).get("hardware_mentions") or []:
                counts[m] += 1
    total = sum(counts.values())
    per_vendor = Counter()
    matched_vendor = Counter()
    rows = []
    for mention, n in counts.most_common():
        vendor = mention_vendor(mention)
        hit = matcher.match(mention, vendor)
        per_vendor[vendor] += n
        if hit:
            matched_vendor[vendor] += n
        rows.append((n, mention, vendor, hit["canonical_id"] if hit else None))
    hit_all = sum(matched_vendor.values())
    overall = 100.0 * hit_all / total if total else 0.0
    core_occ = per_vendor["nvidia"] + per_vendor["apple"]
    core_hit = matched_vendor["nvidia"] + matched_vendor["apple"]
    core_rate = 100.0 * core_hit / core_occ if core_occ else 0.0
    lines = [
        "GPU alias check: hardware_mentions in data/parsed/llamacpp.jsonl matched against catalog/gpus.json",
        "occurrences=%d distinct=%d" % (total, len(counts)),
        "catalog entries: " + ", ".join("%s=%d" % (v, sum(1 for e in entries if e["vendor"] == v))
                                        for v in sorted({e["vendor"] for e in entries})),
        "",
        "Match rate per class (occurrences, matched, rate):",
    ]
    for v in ("nvidia", "apple", "amd", "intel", "other"):
        rate_v = 100.0 * matched_vendor[v] / per_vendor[v] if per_vendor[v] else 0.0
        lines.append("  %-7s %5d %5d %6.1f%%" % (v, per_vendor[v], matched_vendor[v], rate_v))
    lines.append("NVIDIA+Apple occurrences=%d matched=%d rate=%.1f%%" % (core_occ, core_hit, core_rate))
    lines.append("ALL occurrences=%d matched=%d rate=%.1f%%" % (total, hit_all, overall))
    lines.append("")
    unmatched = [r for r in rows if r[3] is None]
    lines.append("TOP 15 UNMATCHED, all classes (count, mention, class)")
    for n, mention, vendor, _ in unmatched[:15]:
        lines.append("  %5d  %-28s %s" % (n, mention, vendor))
    lines.append("")
    lines.append("ALL UNMATCHED (count, mention, class)")
    for n, mention, vendor, _ in unmatched:
        lines.append("  %5d  %-28s %s" % (n, mention, vendor))
    lines.append("")
    lines.append("MATCHED (count, mention -> canonical_id)")
    for n, mention, vendor, cid in rows:
        if cid:
            lines.append("  %5d  %-28s -> %s" % (n, mention, cid))
    return "\n".join(lines) + "\n", overall, core_rate


def sanity_flags(entries):
    """Entries whose bandwidth is implausible: effective rate outside 0.5-40 Gbps per pin
    (bandwidth_gbs / (bus_width_bits / 8)), or under 20 GB/s for a discrete or datacenter
    GPU (APU entries share system memory and are exempt)."""
    flags = []
    for e in entries:
        bw, bus = e["bandwidth_gbs"], e["bus_width_bits"]
        if bw is None:
            continue
        if bus:
            rate = bw / (bus / 8)
            if rate < 0.5 or rate > 40:
                flags.append((e["canonical_id"], "%.2f Gbps per pin" % rate))
        if bw < 20 and e["variant"] != "shared":
            flags.append((e["canonical_id"], "%g GB/s under 20" % bw))
    return flags


OVERRIDES = os.path.join(ROOT, "catalog", "gpu-overrides.json")


def apply_overrides(entries, overrides, tol=0.005):
    """Fill bandwidth_gbs from catalog/gpu-overrides.json, only where it is null (the last step of
    main; also run offline with --apply-overrides). Also fills bus_width_bits where it is null.
    Checks each override: rate x bus / 8 must match bandwidth_gbs within tol. Unknown ids raise.
    Returns the canonical ids that were filled."""
    by_id = {}
    for e in entries:
        by_id.setdefault(e["canonical_id"], []).append(e)
    filled = []
    for o in overrides:
        cid = o["canonical_id"]
        if cid not in by_id:
            raise ValueError("override for unknown canonical_id %s" % cid)
        bw, rate, bus = o["bandwidth_gbs"], o.get("data_rate_gbps"), o.get("bus_width_bits")
        if rate is not None and bus is not None and abs(bw - rate * bus / 8) > tol * bw:
            raise ValueError("override %s: %s x %s / 8 != %s" % (cid, rate, bus, bw))
        for e in by_id[cid]:
            if e.get("bandwidth_gbs") is None:
                e["bandwidth_gbs"] = float(bw)
                if e.get("bus_width_bits") is None and bus is not None:
                    e["bus_width_bits"] = float(bus)
                filled.append(cid)
    return filled


def run_overrides_only():
    """Rewrite catalog/gpus.json with the overrides applied, without fetching any page."""
    with open(OUT, encoding="utf-8") as fh:
        doc = json.load(fh)
    with open(OVERRIDES, encoding="utf-8") as fh:
        overrides = json.load(fh)
    filled = apply_overrides(doc["entries"], overrides)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    sys.stderr.write("overrides: filled %d entries\n" % len(filled))
    for cid, why in sanity_flags(doc["entries"]):
        sys.stderr.write("SANITY bandwidth %s: %s\n" % (cid, why))
    return 0


def main():
    if "--apply-overrides" in sys.argv[1:]:
        return run_overrides_only()
    entries = []
    pages = []
    for vendor, title in PAGES:
        html, revid, url = load_page(title)
        records, skipped = {"nvidia": nvidia_rows, "apple": apple_rows, "amd": amd_rows,
                            "intel": intel_rows}[vendor](html)
        vendor_entries = build_entries(vendor, records, revid, url)
        for e in vendor_entries:
            e["aliases"] += [a for a in EXTRA_ALIASES.get(e["canonical_id"], []) if a not in e["aliases"]]
        entries.extend(vendor_entries)
        pages.append({"vendor": vendor, "title": title, "revid": revid, "url": url})
        sys.stderr.write("%s: %d variant rows, %d entries, skipped %s\n"
                         % (vendor, len(records), len(vendor_entries), dict(skipped)))
    # GB10 (DGX Spark): the DGX page gives 128 GB of unified RAM but no bandwidth, and the
    # RTX Spark page's bandwidth row is N1X, not GB10; the bandwidth comes from gpu-overrides.json (see README).
    html, revid, url = load_page("Nvidia_DGX")
    gb10 = build_entries("nvidia", [GB10_RECORD], revid, url)
    for e in gb10:
        e["aliases"] += [a for a in GB10_ALIASES if a not in e["aliases"]]
    entries.extend(gb10)
    apu_records = []
    for vendor, title in APU_PAGES:
        html, revid, url = load_page(title)
        apu_records += apu_rows(html, url, revid)
        pages.append({"vendor": vendor, "title": title, "revid": revid, "url": url,
                      "role": "APU graphics (shared memory)"})
    apu_entries = build_apu_entries(apu_records)
    entries.extend(apu_entries)
    sys.stderr.write("apu: %d rows, %d entries\n" % (len(apu_records), len(apu_entries)))
    pages.append({"vendor": "nvidia", "title": "Nvidia_DGX", "revid": revid, "url": url,
                  "role": "GB10 memory size"})
    _, rtx_revid, rtx_url = load_page("Nvidia_RTX_Spark")
    pages.append({"vendor": "nvidia", "title": "Nvidia_RTX_Spark", "revid": rtx_revid,
                  "url": rtx_url, "role": "GB10 memory type (same silicon as N1X row)"})
    with open(OVERRIDES, encoding="utf-8") as fh:
        apply_overrides(entries, json.load(fh))
    doc = {
        "schema": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Wikipedia (CC BY-SA), MediaWiki parse API",
        "user_agent": UA,
        "min_year": MIN_YEAR,
        "pages": pages,
        "entry_count": len(entries),
        "entries": entries,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    flags = sanity_flags(entries)
    for cid, why in flags:
        sys.stderr.write("SANITY bandwidth %s: %s\n" % (cid, why))
    sys.stderr.write("sanity: %d flagged\n" % len(flags))
    report, overall, core_rate = check_mentions(entries)
    with open(CHECK, "w", encoding="utf-8") as fh:
        fh.write(report)
    sys.stderr.write("entries=%d, NVIDIA+Apple match %.1f%%, overall match %.1f%%\n"
                     % (len(entries), core_rate, overall))


if __name__ == "__main__":
    main()
