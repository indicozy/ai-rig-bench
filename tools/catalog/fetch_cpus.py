#!/usr/bin/env python3
"""Build catalog/cpus.json: desktop/workstation CPU specs from Wikipedia tables.

Stdlib only. Run from the repo root as:  python3 -I tools/catalog/fetch_cpus.py
Pages are read from the cache data/raw/wiki/<title>.json (gitignored); a missing page is
fetched from the MediaWiki API at most once per second with User-Agent airig-catalog/0.1.
Scope (v1): Intel Alder Lake-S, Raptor Lake-S (+Refresh), Arrow Lake-S; AMD Ryzen 5000/7000/9000
desktop, Threadripper 7000 (non-PRO), Ryzen AI Max (Strix Halo).
Memory facts come from the page sentences or memory tables named in MEM_* below; a value the
page does not state is null. Bandwidth is derived: channels x 8 bytes x MT/s.
Run with --check to print the matcher results for the four test names.
"""

import datetime
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from html_tables import grid, parse as parse_tables  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CACHE = os.path.join(ROOT, "data", "raw", "wiki")
OUT = os.path.join(ROOT, "catalog", "cpus.json")
UA = "airig-catalog/0.1"
API = "https://en.wikipedia.org/w/api.php"

# (wikipedia title, table index, expected section heading, memory rule key)
SECTIONS = [
    ("Alder_Lake", 1, "Desktop processors (Alder Lake-S)", "alder"),
    ("Raptor_Lake", 0, "Raptor Lake-S", "raptor"),
    ("Raptor_Lake", 6, "Raptor Lake-S Refresh", "raptor"),
    ("Arrow_Lake_(microprocessor)", 2, "Arrow Lake-S", "arrow"),
    ("Arrow_Lake_(microprocessor)", 6, "Arrow Lake-S", "arrow"),
    ("Zen_3", 0, "Vermeer", "zen3"),
    ("Zen_4", 0, "Raphael", "zen4"),
    ("Zen_4", 3, "Storm Peak", "tr7000"),
    ("Zen_5", 2, "Granite Ridge", "zen5"),
    ("Zen_5", 7, "Strix Halo", "strix"),
]

_last = [0.0]


def load_page(title):
    """Return (html, revid, url) for a Wikipedia page, from cache or the API."""
    path = os.path.join(CACHE, title + ".json")
    if not os.path.exists(path):
        wait = 1.0 - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        query = urllib.parse.urlencode({"action": "parse", "page": title, "prop": "text|revid",
                                        "format": "json", "formatversion": "1"})
        req = urllib.request.Request(API + "?" + query, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read()
        _last[0] = time.monotonic()
        json.loads(body)["parse"]  # refuse to cache an error page
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(body)
    with open(path, encoding="utf-8") as fh:
        parse = json.load(fh)["parse"]
    return parse["text"]["*"], parse["revid"], "https://en.wikipedia.org/wiki/" + title


def page_text(html):
    import html as H
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S)
    return " ".join(H.unescape(re.sub(r"<[^>]+>", " ", html)).split())


def section_rows(title, idx, section):
    """Data rows (grid), composite column labels, revid, url for one wikitable."""
    html, revid, url = load_page(title)
    t = parse_tables(html)[idx]
    assert t["sec"] == section, (title, idx, t["sec"])
    rows = t["rows"]
    nh = 0
    while nh < len(rows) and rows[nh] and all(c["th"] for c in rows[nh]):
        nh += 1
    g = grid(rows)
    hdr = g[:max(nh, 1)]
    labels = [" | ".join(dict.fromkeys(h[c] for h in hdr if h[c])) for c in range(len(g[0]))]
    return g[nh:], labels, revid, url


def num(cell):
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*$", cell or "")
    if m:
        return float(m.group(1))
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(MB|W|GHz)?\s*$", cell or "")
    return float(m.group(1)) if m else None


def cores_of(cell):
    m = re.match(r"^\s*(\d+)\s*\((\d+)\)\s*$", cell or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def ordinal(n):
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return "%d%s" % (n, suf)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# ---------- memory facts, from the page text or memory tables ----------

def memory_rule(key, title, idx):
    """Return dict(types, channels, mts{type:int}, fast_upto=model prefix or None, fast_mts)."""
    html, _, _ = load_page(title)
    txt = page_text(html)

    def grab(pat):
        m = re.search(pat, txt, re.S)
        assert m, (key, pat)
        return m

    if key == "alder":
        m = grab(r"up to 128 GB of DDR4-(\d+) or DDR5-(\d+) RAM in dual channel mode")
        return dict(types=["DDR4", "DDR5"], channels=2,
                    mts={"DDR4": int(m.group(1)), "DDR5": int(m.group(2))}, fast_upto=None)
    if key == "raptor":
        m = grab(r"All models support up to DDR4-(\d+) or DDR5-(\d+)\. The i5-(\d{5}) \(K/KF/T\) "
                 r"and all models above it support DDR5 speeds up to (\d+) MT/s")
        return dict(types=["DDR4", "DDR5"], channels=2,
                    mts={"DDR4": int(m.group(1)), "DDR5": int(m.group(2))},
                    fast_upto=m.group(3), fast_mts=int(m.group(4)))
    if key == "arrow":
        grab(r"Arrow Lake-S desktop processors support the same DDR5-(\d+) UDIMM")
        ch = grab(r"Memory channels (\d+) channels").group(1)
        rows, _, _, _ = section_rows(title, 1, "Memory controller")
        mts = [r for r in rows if r[0] == "UDIMM" and r[1] == "1R"]
        assert mts, "UDIMM 1R row missing"
        return dict(types=["DDR5"], channels=int(ch), mts={"DDR5": int(mts[0][2])}, fast_upto=None)
    if key == "zen3":
        m = grab(r"Ryzen 5000 desktop CPUs: .{0,120}?support DDR4 ?-(\d+) RAM in dual-channel")
        return dict(types=["DDR4"], channels=2, mts={"DDR4": int(m.group(1))}, fast_upto=None)
    if key == "zen4":
        m = grab(r"Ryzen 7000 desktop CPUs: .{0,120}?support DDR5 ?-(\d+) RAM in dual-channel")
        return dict(types=["DDR5"], channels=2, mts={"DDR5": int(m.group(1))}, fast_upto=None)
    if key == "zen5":
        m = grab(r"Ryzen 9000 desktop CPUs: .{0,120}?support DDR5 ?-(\d+) RAM in dual-channel")
        return dict(types=["DDR5"], channels=2, mts={"DDR5": int(m.group(1))}, fast_upto=None)
    if key == "tr7000":
        m = grab(r"Ryzen 7000 HEDT.{0,400}?Threadripper CPUs support DDR5 ?-(\d+) in quad-channel")
        return dict(types=["DDR5"], channels=4, mts={"DDR5": int(m.group(1))}, fast_upto=None)
    if key == "strix":
        return dict(types=["LPDDR5X"], channels=None, mts={"LPDDR5X": 8000}, fast_upto=None)
    raise KeyError(key)


# ---------- row reading ----------

MODEL = re.compile(r"^\d{3,5}[A-Z0-9]*(?: Plus)?$")


def read_section(title, idx, section, key):
    rule = memory_rule(key, title, idx)
    rows, labels, revid, url = section_rows(title, idx, section)
    cols = lambda pred: [c for c, l in enumerate(labels) if pred(l)]  # noqa: E731
    cores_c = cols(lambda l: l.startswith("Cores"))
    skip = ("TDP", "Power", "GPU", "UHD", "Iris", "Arc", "Cache", "Memory", "CPU | Cores")
    base_c = cols(lambda l: "Base" in l and not l.startswith(skip) and "Smart" not in l)
    boost_c = cols(lambda l: ("Turbo" in l or "TVB" in l or "Boost" in l)
                   and not l.startswith(skip))
    tdp_c = cols(lambda l: l == "TDP" or (l.startswith(("TDP", "Power")) and "Base" in l))
    l3_c = cols(lambda l: "L3" in l or "Smart cache" in l)
    year_c = cols(lambda l: l.startswith("Release"))
    fast_row = None
    if rule["fast_upto"]:
        for i, r in enumerate(rows):
            if r[1].startswith(rule["fast_upto"]):
                fast_row = i
                break
        # The page states the 5600 cutoff only for Raptor-S; other tables keep the common 4800.
    out = []
    for i, r in enumerate(rows):
        brand, model = r[0].strip(), r[1].strip()
        pro = model.startswith("(PRO)")
        if pro:
            model = model[5:].strip()
        model = re.sub(r"\s+Dual$", "", model)
        if not MODEL.match(model) or not brand or "PRO" in brand or "Pentium" in brand:
            continue
        if key == "tr7000" and "Threadripper" not in brand:
            continue
        ch = ch_th = None
        if cores_c:
            c = cores_of(r[cores_c[0]])
            ch = c[0] if c else None
            ch_th = c[1] if c else None
        e = cores_of(r[cores_c[1]]) if len(cores_c) > 1 else None
        p_cores = ch
        e_cores = e[0] if e else (0 if len(cores_c) > 1 else None)
        threads = ch_th + (e[1] if e else 0) if ch_th is not None else None
        cores = (p_cores or 0) + (e_cores or 0) if len(cores_c) > 1 else p_cores
        boosts = [num(r[c]) for c in boost_c if num(r[c]) is not None]
        mts = dict(rule["mts"])
        if fast_row is not None and i <= fast_row:
            mts["DDR5"] = rule["fast_mts"]
        year = None
        for c in year_c:
            m = re.search(r"\b((?:19|20)\d\d)\b", r[c])
            if m:
                year = int(m.group(1))
        tdp = None
        if tdp_c and re.match(r"^\s*\d+\s*W\s*$", r[tdp_c[0]] or ""):
            tdp = int(re.match(r"^\s*(\d+)", r[tdp_c[0]]).group(1))
        vendor = "intel" if brand.startswith("Core") else "amd"
        if vendor == "intel":
            name = f"{brand} {model}" if brand.startswith("Core Ultra") else f"{brand}-{model}"
        else:
            name = f"{brand} {model}"
        out.append(dict(
            vendor=vendor, brand=brand, model=model, pro=pro, name=name, section=section,
            cores=cores, cores_p=p_cores if len(cores_c) > 1 else None,
            cores_e=e_cores if len(cores_c) > 1 else None, threads=threads,
            base_ghz=num(r[base_c[0]]) if base_c else None,
            boost_ghz=max(boosts) if boosts else None,
            l3_mb=num(r[l3_c[0]]) if l3_c else None,
            tdp_w=tdp, year=year, mts=mts, rule=rule, revid=revid, url=url,
        ))
    return out


def aliases_of(rec):
    name, brand, model = rec["name"], rec["brand"], rec["model"]
    al = [name]
    if rec["vendor"] == "intel":
        if brand.startswith("Core Ultra"):
            short = brand[len("Core "):]
            al += [f"Intel(R) Core(TM) {short} {model}"]
        else:
            n = re.match(r"(\d+)", model).group(1)
            gen = int(n[:2]) if len(n) == 5 else int(n[0])
            short = name[len("Core "):]
            al += [f"Intel(R) Core(TM) {short}", f"{ordinal(gen)} Gen Intel(R) Core(TM) {short}"]
    else:
        al += [f"AMD {name}"]
        if rec["cores"]:
            al += [f"AMD {name} {rec['cores']}-Core Processor"]
        if rec["pro"]:
            al += [f"{brand} PRO {model}", f"AMD {brand} PRO {model}"]
    seen = []
    for a in al:
        if a.strip() and a not in seen:
            seen.append(a)
    return seen


def norm(text):
    """Matcher key: lowercase, trademark marks and noise words removed, '+' spelled out."""
    s = text.lower()
    s = re.sub(r"\((r|tm|c)\)|[™®]", " ", s)
    s = re.sub(r"\s+w/.*$", "", s)
    s = re.sub(r"\bcpu\s*@.*$", "", s)
    s = re.sub(r"\b\d+-core processor\b", " ", s)
    s = re.sub(r"\b\d+(st|nd|rd|th) gen\b", " ", s)
    s = s.replace("+", " plus ")
    drop = {"amd", "intel", "core", "processor", "cpu", "gen", "with"}
    return " ".join(t for t in re.findall(r"[a-z0-9]+", s) if t not in drop)


def build():
    recs = []
    sources = {}
    for title, idx, section, key in SECTIONS:
        for rec in read_section(title, idx, section, key):
            recs.append(rec)
            sources[title] = (rec["url"], rec["revid"])
    models, index, collisions = [], {}, 0
    for rec in recs:
        cid = f"{rec['vendor']}-{slug(rec['name'])}"
        if any(m["canonical_id"] == cid for m in models):
            continue
        rule, mts = rec["rule"], rec["mts"]
        ch = rule["channels"]
        bw = {t: round(ch * 8 * v / 1000, 1) if ch else None for t, v in mts.items()}
        al = aliases_of(rec)
        models.append(dict(
            canonical_id=cid, vendor=rec["vendor"], name=rec["name"], aliases=al,
            section=rec["section"], cores=rec["cores"], cores_p=rec["cores_p"],
            cores_e=rec["cores_e"], threads=rec["threads"], base_ghz=rec["base_ghz"],
            boost_ghz=rec["boost_ghz"], l3_mb=rec["l3_mb"], memory_types=rule["types"],
            memory_channels=ch, max_memory_mts=mts, mem_bw_gbs_derived=bw,
            avx512=None, tdp_w=rec["tdp_w"], year=rec["year"],
            source_url=rec["url"], revid=rec["revid"],
        ))
        for a in al:
            k = norm(a)
            if k in index and index[k] != cid:
                collisions += 1
                continue
            index[k] = cid
    models.sort(key=lambda m: m["canonical_id"])
    doc = dict(schema=1, generated_at=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               source="MediaWiki API action=parse (en.wikipedia.org)", user_agent=UA,
               sources={t: dict(url=u, revid=r) for t, (u, r) in sources.items()},
               model_count=len(models), alias_collisions=collisions, models=models, failures=[])
    return doc


def match(name, doc):
    """Return canonical_id for a /proc/cpuinfo style name, or None (exact normalised key)."""
    index = {}
    for m in doc["models"]:
        for a in m["aliases"]:
            index.setdefault(norm(a), m["canonical_id"])
    return index.get(norm(name))


TEST_NAMES = ["12th Gen Intel(R) Core(TM) i7-12700K", "AMD Ryzen 9 7950X 16-Core Processor",
              "Intel(R) Core(TM) Ultra 9 285K", "AMD Ryzen AI Max+ 395 w/ Radeon 8060S"]


def main():
    if "--check" in sys.argv:
        doc = json.load(open(OUT, encoding="utf-8"))
    else:
        doc = build()
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        print("models", doc["model_count"], "alias_collisions", doc["alias_collisions"], file=sys.stderr)
    for n in TEST_NAMES:
        print(f"{n!r} -> {match(n, doc)}")


if __name__ == "__main__":
    main()
