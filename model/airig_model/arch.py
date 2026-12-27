"""Corpus row -> architecture config resolution for pack v1.1.

Corpus rows carry a free-text model string ("llama 7B Q4_0", "qwen35moe ?B Q8_0"). The family is the
first whitespace token; it is mapped through ALIAS to a catalog family, then the catalog entry with the
nearest params_b is taken if it lies within PARAMS_TOL. Llama-2-7B (the classic llama-bench reference)
has no catalog entry, so REFERENCE_ARCH is read from a cached official config.json when present.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO / "catalog" / "models.json"
REFERENCE_CACHE = REPO / "data" / "raw" / "hf" / "meta-llama__Llama-2-7b-hf.config.json"
# Official source of the reference architecture (gated: needs an authenticated download to cache).
REFERENCE_URL = "https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/config.json"
REFERENCE_PARAMS_B = 6.738  # LLaMA-2-7B nominal size; llama 7B rows carry 6.74
PARAMS_TOL = 0.15

# Corpus family (first token of the model string) -> catalog family. Only families with a catalog counterpart.
ALIAS = {
    "llama": "llama",
    "llama3.1": "llama",
    "qwen3": "qwen3",
    "qwen35": "qwen3_5",
    "qwen35moe": "qwen3_5_moe",
    "qwen3moe": "qwen3_moe",
    "qwen2": "qwen2",
    "qwen2.5-coder": "qwen2",
    "r1-distill-qwen": "qwen2",
    "gpt-oss": "gpt_oss",
    "gemma3": "gemma3",
    "gemma4": "gemma4",
    "mistral3": "mistral3",
    "exaone4": "exaone4",
    "granite": "granite",
    "granitehybrid": "granitemoehybrid",
    "granitemoe": "granitemoehybrid",
    "qwen3next": "qwen3_next",
    "glm4moe": "glm4_moe",
}

ARCH_FIELDS = ("num_hidden_layers", "hidden_size", "num_key_value_heads", "head_dim", "sliding_window",
               "num_experts", "num_experts_per_tok", "active_params_b", "moe_intermediate_size", "moe_bytes")

# Bytes per element for KV cache types (llama.cpp ggml types, per element incl. block scales).
KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
            "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


def family_of(model: str | None) -> str | None:
    if not model:
        return None
    tok = model.strip().split()[0]
    return tok.lower() if tok.lower() in ALIAS else tok if tok in ALIAS else None


def _arch_from_catalog(m: dict) -> dict:
    ex = m.get("extra") or {}
    lt = ex.get("layer_types_count")
    moe_inter = ex.get("moe_intermediate_size") or m.get("moe_intermediate_size")
    if m.get("num_experts") and not moe_inter:
        moe_inter = m.get("intermediate_size")  # gpt-oss: intermediate_size is the per-expert width
    moe_bytes = None
    mb = m.get("moe_bytes")
    if mb:  # file_bytes of the measured quant: the share is (dense + expert*k/n) / file_bytes
        fb = ((m.get("gguf") or {}).get("quants") or {}).get(mb.get("quant"), {}).get("bytes")
        if fb:
            moe_bytes = {**mb, "file_bytes": fb}
    return {
        "hf_id": m["hf_id"], "family": m["family"], "params_b": m["params_b"],
        "num_hidden_layers": m.get("num_hidden_layers"), "hidden_size": m.get("hidden_size"),
        "num_key_value_heads": m.get("num_key_value_heads"), "head_dim": m.get("head_dim"),
        "sliding_window": m.get("sliding_window"), "layer_types_count": lt,
        "num_experts": m.get("num_experts"), "num_experts_per_tok": m.get("num_experts_per_tok"),
        "active_params_b": m.get("active_params_b"), "moe_intermediate_size": moe_inter,
        "moe_bytes": moe_bytes,
    }


def _reference_arch() -> dict | None:
    """LLaMA-2-7B from the cached official config.json. Absent cache -> None (row falls back to v1)."""
    if not REFERENCE_CACHE.exists():
        return None
    try:
        c = json.loads(REFERENCE_CACHE.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return {
        "hf_id": "meta-llama/Llama-2-7b-hf", "family": "llama", "params_b": REFERENCE_PARAMS_B,
        "num_hidden_layers": c["num_hidden_layers"], "hidden_size": c["hidden_size"],
        "num_key_value_heads": c.get("num_key_value_heads", c["num_attention_heads"]),
        "head_dim": c["hidden_size"] // c["num_attention_heads"], "sliding_window": None,
        "layer_types_count": None, "num_experts": None, "num_experts_per_tok": None,
        "active_params_b": None, "moe_intermediate_size": None, "source_url": REFERENCE_URL,
    }


def load_archs(catalog_path: Path = CATALOG_PATH) -> list[dict]:
    models = json.loads(catalog_path.read_text())["models"]
    archs = [_arch_from_catalog(m) for m in models]
    ref = _reference_arch()
    if ref is not None:
        archs.append(ref)
    return archs


def resolve_arch(model: str | None, params_b: float | None, archs: list[dict]) -> dict | None:
    """Nearest-params arch in the mapped family within PARAMS_TOL, ties broken by hf_id. None if unresolved."""
    fam = family_of(model)
    if fam is None or params_b is None or (isinstance(params_b, float) and math.isnan(params_b)):
        return None
    target = ALIAS[fam]
    best = None
    for a in archs:
        if a["family"] != target:
            continue
        rel = abs(a["params_b"] - float(params_b)) / float(params_b)
        if rel > PARAMS_TOL:
            continue
        key = (abs(a["params_b"] - float(params_b)), a["hf_id"])
        if best is None or key < best[0]:
            best = (key, a)
    return best[1] if best else None


def kv_bytes_per_token(arch: dict, depth: int, type_k: str | None = None, type_v: str | None = None) -> float | None:
    """KV cache bytes read per generated token at context depth, with sliding-window caps.

    Full-attention layers hold `depth` tokens; sliding layers hold min(depth, window). Without
    layer_types_count every layer is full attention (sliding_window ignored). head_dim null -> None.
    """
    hd, nkv, nl = arch.get("head_dim"), arch.get("num_key_value_heads"), arch.get("num_hidden_layers")
    if not hd or not nkv or not nl:
        return None
    per_tok_layer = nkv * hd * (KV_BYTES.get(type_k or "f16", 2.0) + KV_BYTES.get(type_v or "f16", 2.0))
    lt = arch.get("layer_types_count")
    if not lt:
        return float(nl * depth * per_tok_layer)
    win = arch.get("sliding_window") or depth
    total = 0.0
    for kind, n in lt.items():
        if kind == "full_attention":
            total += n * depth
        elif kind == "sliding_attention":
            total += n * min(depth, win)
        # linear/mamba-style layers keep no per-token KV
    return float(total * per_tok_layer)


def active_share(arch: dict) -> float | None:
    """Fraction of the quant's file bytes read per token. 1.0 for dense.

    With moe_bytes (GGUF header split, catalog/README.md) it is (dense_bytes + expert_bytes * k/n) over the
    measured quant's file bytes, so attention and embeddings kept at higher precision are counted at their
    real size. Without it: from active_params_b, else from the expert shape (a fraction of the parameters)."""
    if not arch.get("num_experts"):
        return 1.0
    mb = arch.get("moe_bytes")
    k, n = arch.get("num_experts_per_tok"), arch["num_experts"]
    if mb and k and n and mb.get("file_bytes"):
        active = float(mb["dense_bytes"]) + float(mb["expert_bytes"]) * float(k) / float(n)
        return min(1.0, active / float(mb["file_bytes"]))
    total = arch.get("params_b")
    if arch.get("active_params_b") and total:
        return min(1.0, float(arch["active_params_b"]) / float(total))
    h, mi, L = arch.get("hidden_size"), arch.get("moe_intermediate_size"), arch.get("num_hidden_layers")
    E, k = arch["num_experts"], arch.get("num_experts_per_tok")
    if not (h and mi and L and k and total):
        return None
    inactive_expert = L * (E - k) * 3 * h * mi / 1e9  # SwiGLU experts: gate, up, down
    return max(0.0, min(1.0, (float(total) - inactive_expert) / float(total)))
