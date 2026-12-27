#!/usr/bin/env python3
"""Dense vs expert bytes per MoE model, from GGUF headers only (HTTP Range, stdlib).

For each catalog model with num_experts > 1 this takes the Q4_K_M quant (else the first quant),
reads every shard's header with `Range: bytes=0-` requests, parses the GGUF v3 tensor table and
writes `moe_bytes: {quant, dense_bytes, expert_bytes}` into catalog/models.json.

Tensor sizes are the differences between consecutive data offsets (sorted per shard); the last
tensor of a shard ends at the shard's file size. Tensor data is never requested. A tensor is an
expert when its name contains `_exps` (llama.cpp: ffn_{gate,up,down}_exps, ffn_gate_up_exps);
everything else, including the router (ffn_gate_inp) and shared experts (_shexp), is dense.

Run from the repo root:  python3 -I tools/catalog/gguf_tensor_split.py [--only SUBSTR] [--dry-run]
Headers are cached under data/raw/gguf/ (gitignored). Stdlib only.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request

UA = "airig-catalog/1.0"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CATALOG = os.path.join(ROOT, "catalog", "models.json")
CACHE = os.path.join(ROOT, "data", "raw", "gguf")
CHUNK = 8 * 1024 * 1024
GAP_S = 0.5
_last = [0.0]

# GGUF metadata value types -> struct format (None for STRING / ARRAY handled separately)
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}
T_STRING, T_ARRAY = 8, 9


class Need(Exception):
    """Parser ran past the bytes fetched so far."""


class Header:
    """Byte buffer over a remote file that grows by Range requests on demand."""

    def __init__(self, url, cache_path):
        self.url, self.cache_path = url, cache_path
        self.buf = bytearray()
        self.size = None
        self.exhausted = False
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                self.buf = bytearray(f.read())
            self.size = self._load_size()
            self.exhausted = self.size is not None and len(self.buf) >= self.size

    def _size_path(self):
        return self.cache_path + ".size"

    def _load_size(self):
        p = self._size_path()
        return int(open(p).read()) if os.path.exists(p) else None

    def _fetch(self, start, end):
        wait = GAP_S - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
        _last[0] = time.monotonic()
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")
            if r.status != 206 or not cr:
                raise RuntimeError(f"no range support: HTTP {r.status} for {self.url}")
            total = int(cr.rsplit("/", 1)[1])
            want = end - start + 1
            data = r.read(want + 1)
        if len(data) > want:
            data = data[:want]
        return data, total

    def ensure(self, n):
        """Make at least n bytes available (or the whole file)."""
        while len(self.buf) < n and not self.exhausted:
            start = len(self.buf)
            data, total = self._fetch(start, start + CHUNK - 1)
            if self.size is None:
                self.size = total
            self.buf.extend(data)
            if len(self.buf) >= self.size:
                self.exhausted = True
            if not data:
                raise RuntimeError(f"empty range response at {start} for {self.url}")
        if len(self.buf) < n:
            raise Need(n)

    def save(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "wb") as f:
            f.write(bytes(self.buf))
        with open(self._size_path(), "w") as f:
            f.write(str(self.size))


class Cursor:
    def __init__(self, hdr):
        self.h, self.pos = hdr, 0

    def take(self, n):
        self.h.ensure(self.pos + n)
        out = bytes(self.h.buf[self.pos:self.pos + n])
        self.pos += n
        return out

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype in SCALAR:
            return self.unpack(SCALAR[vtype])
        if vtype == T_STRING:
            return self.string()
        if vtype == T_ARRAY:
            etype = self.unpack("<I")
            count = self.unpack("<Q")
            if etype in SCALAR:  # skip fixed-width arrays in one step
                width = struct.calcsize(SCALAR[etype])
                self.take(width * count)
                return None
            for _ in range(count):
                self.value(etype)
            return None
        raise ValueError(f"unknown GGUF value type {vtype}")


def parse_tensors(hdr):
    """Return (tensors[(name, offset, type, dims)], file_size, alignment, end of tensor infos)."""
    c = Cursor(hdr)
    if c.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = c.unpack("<I")
    if version < 2:
        raise ValueError(f"GGUF version {version} not supported (need v2/v3)")
    n_tensors = c.unpack("<Q")
    n_kv = c.unpack("<Q")
    alignment = 32
    for _ in range(n_kv):
        key = c.string()
        vtype = c.unpack("<I")
        if key == "general.alignment" and vtype in SCALAR:
            alignment = c.value(vtype)
        else:
            c.value(vtype)
    tensors = []
    for _ in range(n_tensors):
        name = c.string()
        n_dims = c.unpack("<I")
        dims = [c.unpack("<Q") for _ in range(n_dims)]
        ttype = c.unpack("<I")
        offset = c.unpack("<Q")
        tensors.append((name, offset, ttype, dims))
    infos_end = c.pos
    data_start = (infos_end + alignment - 1) // alignment * alignment
    if hdr.size is None:
        raise RuntimeError("file size unknown")
    return tensors, hdr.size, alignment, infos_end


def split_sizes(tensors, data_start, file_size):
    """Per-tensor byte size from consecutive offsets; last tensor ends at file_size."""
    srt = sorted(tensors, key=lambda t: t[1])
    sizes = {}
    for i, (name, off, ttype, dims) in enumerate(srt):
        end = srt[i + 1][1] if i + 1 < len(srt) else file_size - data_start
        sizes[name] = (end - off, ttype, dims)
    return sizes


def is_expert(name):
    return "_exps" in name


def quant_files(q):
    """Shard list for a quant entry: files[] when sharded, else the single file."""
    if q.get("files"):
        return [f["file"] for f in q["files"]]
    return [q["file"]]


def read_shard(repo, revision, file, report):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
    key = hashlib.sha256(f"{repo}@{revision}/{file}".encode()).hexdigest()[:16]
    cache = os.path.join(CACHE, f"{key}.hdr")
    hdr = Header(url, cache)
    hdr.ensure(1)  # first range (8 MB); a shard smaller than that arrives whole
    # Tensor table may need more bytes: parse, growing the buffer on Need.
    while True:
        try:
            tensors, file_size, alignment, infos_end = parse_tensors(hdr)
            break
        except Need as e:
            if hdr.exhausted:
                raise RuntimeError(f"truncated header in {file}") from e
            hdr.ensure(len(hdr.buf) + CHUNK)
    hdr.save()
    # tensor data starts at infos_end rounded up to alignment; offsets are relative to it
    data_start = (infos_end + alignment - 1) // alignment * alignment
    sizes = split_sizes(tensors, data_start, file_size)
    dense = sum(s for n, (s, _, _) in sizes.items() if not is_expert(n))
    expert = sum(s for n, (s, _, _) in sizes.items() if is_expert(n))
    for n in sizes:
        report.setdefault("patterns", set()).add(("E " if is_expert(n) else "D ") + re.sub(r"blk\.\d+\.", "blk.N.", n))
    return {"file": file, "file_size": file_size, "header_bytes": data_start, "dense": dense,
            "expert": expert, "n_tensors": len(tensors)}


def measure(repo, revision, q):
    report = {}
    shards = [read_shard(repo, revision, f, report) for f in quant_files(q)]
    for pat in sorted(report.get("patterns", ())):
        print("  tensor pattern:", pat, file=sys.stderr)
    dense = sum(s["dense"] for s in shards)
    expert = sum(s["expert"] for s in shards)
    return dense, expert, shards


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="substring of hf_id to restrict to")
    ap.add_argument("--dry-run", action="store_true", help="print plan, no requests, no writes")
    args = ap.parse_args(argv)
    with open(CATALOG, encoding="utf-8") as f:
        cat = json.load(f)
    rows = []
    for m in cat["models"]:
        if (m.get("num_experts") or 0) <= 1 or not m.get("gguf"):
            continue
        if args.only and args.only not in m["hf_id"]:
            continue
        g = m["gguf"]
        qs = g.get("quants") or {}
        if not qs:
            continue
        qname = "Q4_K_M" if "Q4_K_M" in qs else next(iter(qs))
        rows.append((m, g["repo"], g["revision"], qname, qs[qname]))
    for m, repo, rev, qname, q in rows:
        print(f"{m['hf_id']}: {qname} shards={len(quant_files(q))}", file=sys.stderr)
    if args.dry_run:
        return 0
    for m, repo, rev, qname, q in rows:
        dense, expert, shards = measure(repo, rev, q)
        total_hdr = sum(s["header_bytes"] for s in shards)
        file_total = sum(s["file_size"] for s in shards)
        if dense + expert + total_hdr != file_total:
            raise RuntimeError(f"{m['hf_id']}: sizes do not add up")
        m["moe_bytes"] = {"quant": qname, "dense_bytes": dense, "expert_bytes": expert}
        print(f"{m['hf_id']}: {qname} dense={dense} expert={expert} "
              f"tensors={sum(s['n_tensors'] for s in shards)}", file=sys.stderr)
    with open(CATALOG, "w", encoding="utf-8") as f:
        json.dump(cat, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
