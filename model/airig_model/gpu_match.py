"""GPU mention -> catalog canonical_id, the Matcher from tools/catalog/fetch_gpus.py.

The block below is copied verbatim from that file (lines 631, 639-643 and 710-763) so the model
package has no dependency on tools/. tests/test_gpu_match.py asserts the copy still agrees with
the tool. Matching: exact alias with size first; a bare name takes the largest-memory variant
unless the mention carries a size; the mention's vendor breaks ties between vendors.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATALOG = REPO / "catalog" / "gpus.json"


def load_catalog(path: Path = CATALOG) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


BRAND_PREFIX = re.compile(r"^(geforce|nvidia|apple|radeon)\s+", re.I)

def match_key(text):
    """Normalised key: lowercase, brand words and all non-alphanumerics removed."""
    s = re.sub(r"\b(nvidia|geforce|apple)\b", "", text.lower())
    return re.sub(r"[^a-z0-9]", "", s)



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

