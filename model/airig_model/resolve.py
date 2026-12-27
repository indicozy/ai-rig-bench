"""Resolve each llama-bench row to one GPU (or a multi-GPU config).

Rules, in order:
1. `dev` names a GPU (not a backend device index such as `Vulkan1`) -> that GPU.
2. Exactly one distinct GPU is mentioned in the comment -> that GPU.
3. Several distinct GPUs are mentioned, and the compute API narrows them to one
   vendor (CUDA->NVIDIA, ROCm->AMD, SYCL->Intel, Metal->Apple) -> that GPU.
4. Otherwise `unresolved` (kept, counted, left for later LLM extraction).

CPU rows (backend CPU) get the config `CPU` and do not need a GPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BACKEND_VENDOR = {"CUDA": "NVIDIA", "ROCm": "AMD", "SYCL": "Intel", "Metal": "Apple"}

_API_CANON = {
    "cuda": "CUDA",
    "rocm": "ROCm",
    "vulkan": "Vulkan",
    "sycl": "SYCL",
    "metal": "Metal",
    "mtl": "Metal",
    "cpu": "CPU",
    "opencl": "OpenCL",
    "openvino": "OpenVINO",
    "rpc": "RPC",
    "blas": "BLAS",
}

# Names that are the same chip under another marketing name.
_ALIASES = {
    "strix halo": "Radeon 8060S",
    "strixhalo": "Radeon 8060S",
    "dgx spark": "GB10",
}

_TOKEN_CASE = {
    "rtx": "RTX", "gtx": "GTX", "rx": "RX", "xt": "XT", "xtx": "XTX", "gre": "GRE",
    "ti": "Ti", "super": "SUPER", "arc": "Arc", "pro": "Pro", "max": "Max",
    "ultra": "Ultra", "xe": "Xe", "amd": "AMD",
}

_VENDOR_RULES = [
    (re.compile(r"^(Arc|Iris|Intel|Data Center GPU)\b", re.I), "Intel"),
    (re.compile(r"^(RX|Radeon|MI\d|Instinct|Ryzen|Strix)", re.I), "AMD"),
    (re.compile(r"^A1[4-9]\b"), "Apple"),  # Apple A-series phone chips, checked before the bare A-numbers
    (re.compile(r"^(RTX|GTX|Tesla|Quadro|GB\d|DGX|Jetson|GH\d|[AVHLT]\d{2,4}\b|NVIDIA)", re.I), "NVIDIA"),
    (re.compile(r"^(M\d+)(\b|$)"), "Apple"),
]

_DEV_INDEX = re.compile(r"^[A-Za-z]+\d+(/[A-Za-z]+\d+)*$")


def canon_api(raw: str | None) -> str | None:
    """Canonical compute API from a `backend` token ("RPC,Vulkan" -> "Vulkan")."""
    if not raw:
        return None
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    tokens = [t for t in tokens if t not in ("rpc", "blas")] or tokens
    return _API_CANON.get(tokens[0], raw.strip()) if tokens else None


def api_from_row(backend: str | None, dev: str | None) -> str | None:
    """The compute API that ran the kernels. The `dev` prefix wins when it is in the backend list."""
    if not backend:
        return None
    tokens = [_API_CANON.get(t.strip().lower(), t.strip()) for t in backend.split(",") if t.strip()]
    if dev:
        m = re.match(r"[A-Za-z]+", dev)
        if m and _API_CANON.get(m.group(0).lower()) in tokens:
            return _API_CANON[m.group(0).lower()]
    useful = [t for t in tokens if t not in ("RPC", "BLAS")]
    return (useful or tokens)[0]


_NOISE_PAREN = re.compile(r"\((?!\s*\d+\s*GB)[^)]*\)", re.I)  # driver/codename tags; "(16GB)" is kept
_GENERIC = {"", "radeon", "graphics", "intel", "amd", "nvidia", "gpu", "iris xe", "radeon graphics",
            "intel graphics", "arc", "processor"}
_BARE_NUMBER = re.compile(r"^[A-Za-z]{0,2}\d{3,4}$")


def normalise_name(raw: str) -> str:
    """Strip marketing and driver decoration before alias lookup. Used by the rule path (`canon_gpu`)
    and the LLM gate (`match_catalog`).

    "Intel(R) Arc(TM) A770 Graphics (DG2) (Intel open-source Mesa driver)" -> "Arc A770";
    "AMD Radeon (TM) Pro VII (RADV VEGA20) (radv)" -> "Radeon Pro VII";
    "AMD Radeon Graphics, gfx1151 (0x1151)" -> "Radeon" (generic, see `is_generic`).
    """
    s = raw.replace("®", " ").replace("™", " ")
    s = re.sub(r"\((R|TM|tm|Intel Corporation)\)", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = _NOISE_PAREN.sub(" ", s)
    s = re.sub(r",\s*gfx\w*.*$", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(Intel|AMD|NVIDIA)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+Graphics$", "", s, flags=re.I)
    return s.strip()


def is_generic(name: str) -> bool:
    """Generic iGPU or vendor names that must never resolve to a catalog card."""
    return name.strip().lower() in _GENERIC


def match_catalog(name: str | None, matcher, api_vendor: str | None = None):
    """Catalog entry for a GPU name, or None. Tries the normalised name, then `canon_gpu` of it.
    A bare model number ("3090") matches only when exactly one catalog name ends with it and the
    backend's vendor (`api_vendor`, lower case, e.g. "nvidia") agrees."""
    from airig_model.gpu_match import mention_vendor

    if not name:
        return None
    norm = normalise_name(name)
    if is_generic(norm):
        return None
    for cand in dict.fromkeys([norm, canon_gpu(norm), name]):
        entry = matcher.match(cand, vendor=mention_vendor(cand)) or matcher.match(cand)
        if entry is not None:
            return entry
    if _BARE_NUMBER.match(norm):
        entries = {e["canonical_id"]: e for es in matcher.base.values() for e in es}
        entries.update({e["canonical_id"]: e for e in matcher.exact.values()})
        names = {e["name"] for e in entries.values()
                 if re.search(r"(^|\s)" + re.escape(norm) + r"$", e["name"], re.I)}
        if len(names) == 1:
            (only,) = names
            vendors = {e["vendor"] for e in entries.values() if e["name"] == only}
            if len(vendors) == 1 and (api_vendor is None or next(iter(vendors)) == api_vendor):
                return matcher.match(only, vendor=next(iter(vendors)))
    return None


def canon_gpu(raw: str) -> str:
    """Canonical GPU name: no vendor prefix, one spacing and case convention.

    "NVIDIA GeForce RTX 4070 Ti SUPER" -> "RTX 4070 Ti SUPER"; "Radeon RX 7900 XTX" -> "RX 7900 XTX";
    "RTX3090" -> "RTX 3090"; "M2Max" -> "M2 Max"; "Intel(R) Arc(TM) A770 Graphics" -> "Arc A770".
    """
    n = normalise_name(raw)
    if not is_generic(n):
        raw = n
    s = re.sub(r"\s+", " ", raw.strip())
    s = re.sub(r"^(NVIDIA|AMD|Intel|Apple)\s+", "", s, flags=re.I)
    s = re.sub(r"^(GeForce|Tesla|Quadro)\s+", "", s, flags=re.I)
    s = re.sub(r"^Radeon\s+(?=RX\b)", "", s, flags=re.I)
    s = re.sub(r"^(RTX|GTX|RX)(?=\d)", r"\1 ", s, flags=re.I)
    s = re.sub(r"(\d)(XTX|XT|Ti|TI|SUPER|Super|GRE)\b", r"\1 \2", s)
    s = re.sub(r"^(M\d)(Max|Pro|Ultra)$", r"\1 \2", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    if s.lower() in _ALIASES:
        return _ALIASES[s.lower()]
    words = [_TOKEN_CASE.get(w.lower(), w) for w in s.split(" ")]
    s = " ".join(words)
    return _ALIASES.get(s.lower(), s)


def vendor_of(gpu: str) -> str | None:
    for pattern, vendor in _VENDOR_RULES:
        if pattern.search(gpu):
            return vendor
    return None


@dataclass(frozen=True)
class Resolution:
    gpu: str | None  # canonical single GPU, None when unresolved or CPU
    gpu_config: str | None  # "RTX 3090", "2x RTX 3090", "CPU", or None when unresolved
    rule: str  # dev | mention | backend_vendor | cpu | no_mention | ambiguous
    n_devices: int | None
    api: str | None


def device_count(dev: str | None) -> int | None:
    """Devices named by a backend index list ("Vulkan0/Vulkan1" -> 2, "CUDA0" -> 1). None otherwise."""
    if dev and _DEV_INDEX.match(dev):
        return len(dev.split("/"))
    return None


def resolve_row(backend: str | None, dev: str | None, sm: str | None,
                mentions: list[str] | None) -> Resolution:
    api = api_from_row(backend, dev)
    if api == "CPU":
        return Resolution(None, "CPU", "cpu", None, api)

    gpu: str | None = None
    rule = ""
    if dev and not _DEV_INDEX.match(dev):
        gpu, rule = canon_gpu(dev), "dev"
    if gpu is None:
        distinct = sorted({canon_gpu(m) for m in (mentions or []) if m and m.strip()})
        if len(distinct) == 1:
            gpu, rule = distinct[0], "mention"
        elif not distinct:
            rule = "no_mention"
        else:
            vendor = BACKEND_VENDOR.get(api or "")
            narrowed = [g for g in distinct if vendor and vendor_of(g) == vendor]
            if len(narrowed) == 1:
                gpu, rule = narrowed[0], "backend_vendor"
            else:
                rule = "ambiguous"
    if gpu is None:
        return Resolution(None, None, rule, None, api)

    split = (sm or "none").lower() in ("layer", "row", "tensor")
    n = device_count(dev)
    if split and n is None:
        # Split mode with no device list: the device count is not in the row.
        return Resolution(gpu, f"{gpu} (split, count unknown)", rule, None, api)
    if n and n > 1:
        # A device list with several entries is a multi-GPU run even without a split flag.
        return Resolution(gpu, f"{n}x {gpu}", rule, n, api)
    return Resolution(gpu, gpu, rule, 1, api)


def resolve_gpu_v1(backend: str | None, dev: str | None, sm: str | None, mentions: list[str] | None,
                   matcher) -> Resolution:
    """v1 resolution: the same rules as `resolve_row`, but each mention is matched to a catalog entry
    (gpu.Matcher) and `gpu` is the catalog canonical_id. Several ids are narrowed by the API's vendor."""
    api = api_from_row(backend, dev)
    if api == "CPU":
        return Resolution(None, "CPU", "cpu", None, api)

    entry: dict | None = None
    rule = ""
    vendor = BACKEND_VENDOR.get(api or "", "").lower() or None
    if dev and not _DEV_INDEX.match(dev):
        entry = match_catalog(dev, matcher, vendor)
        if entry is not None:
            rule = "dev"
    if entry is None:
        hits: dict[str, dict] = {}
        named = [m for m in (mentions or []) if m and m.strip()]
        for m in named:
            hit = match_catalog(m, matcher, vendor)
            if hit is not None:
                hits[hit["canonical_id"]] = hit
        if len(hits) == 1:
            entry, rule = next(iter(hits.values())), "mention"
        elif not named:
            rule = "no_mention"
        elif not hits:
            rule = "unmatched"
        else:
            narrowed = [e for e in hits.values() if vendor and e["vendor"] == vendor]
            if len(narrowed) == 1:
                entry, rule = narrowed[0], "backend_vendor"
            else:
                rule = "ambiguous"
    if entry is None:
        return Resolution(None, None, rule, None, api)

    gpu = entry["canonical_id"]
    split = (sm or "none").lower() in ("layer", "row", "tensor")
    n = device_count(dev)
    if split and n is None:
        return Resolution(gpu, f"{gpu} (split, count unknown)", rule, None, api)
    if n and n > 1:
        return Resolution(gpu, f"{n}x {gpu}", rule, n, api)
    return Resolution(gpu, gpu, rule, 1, api)
