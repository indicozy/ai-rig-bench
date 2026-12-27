#!/usr/bin/env python3
"""Build catalog/models.json from Hugging Face config files and GGUF trees.

Stdlib only. Run as:  python3 -I tools/catalog/fetch_models.py
Reads catalog/models.seed.txt (one HF repo id per line, '#' comments allowed).
Sends no credentials. User-Agent airig-catalog/0.1, at most 2 requests per second.
A model whose config.json cannot be read from the original repo (gated) falls back to
a GGUF mirror repo (unsloth/ then bartowski/). Failures are listed in the output.
"""

import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

UA = "airig-catalog/0.1"
HF = "https://huggingface.co"
MIN_INTERVAL = 0.5  # seconds between requests: 2 req/s ceiling
MIRRORS = ("unsloth", "bartowski")
# Longest tags first so MXFP4_MOE is not shadowed by MXFP4.
QUANTS = ("Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "MXFP4_MOE", "MXFP4")
CONFIG_EXTRA_KEYS = (
    "global_head_dim",
    "num_global_key_value_heads",
    "attention_k_eq_v",
    "full_attention_interval",
    "linear_num_key_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "attention_bias",
    "partial_rotary_factor",
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "use_sliding_window",
    "kv_lora_rank",
    "q_lora_rank",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "v_head_dim",
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = os.path.join(ROOT, "catalog", "models.seed.txt")
OUT = os.path.join(ROOT, "catalog", "models.json")

_last_request = [0.0]
failures = []


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def http_get(url, as_json):
    """GET with rate limit and one retry on 429/5xx. Returns parsed JSON or raw bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(2):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read()
            return json.loads(body) if as_json else body
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(5)
                continue
            raise
    raise RuntimeError("unreachable")


def fail(hf_id, stage, err):
    failures.append({"hf_id": hf_id, "stage": stage, "error": str(err)[:300]})
    log(f"  FAIL {hf_id} [{stage}]: {str(err)[:200]}")


def pick(cfg, *keys, default=None):
    for key in keys:
        if cfg.get(key) is not None:
            return cfg[key]
    return default


def fetch_metadata(repo):
    return http_get(f"{HF}/api/models/{repo}", True)


def fetch_config(repo):
    url = f"{HF}/{repo}/resolve/main/config.json"
    return http_get(url, True), url


def find_gguf_repo(hf_id):
    """Return (mirror_repo_id, tree) for the first mirror that has a GGUF repo with the same name."""
    org, name = hf_id.split("/", 1)
    for mirror in MIRRORS:
        query = urllib.parse.urlencode({"author": mirror, "search": name, "limit": 50})
        hits = http_get(f"{HF}/api/models?{query}", True)
        target = f"{mirror}/{name}-GGUF".lower()
        for hit in hits:
            if hit.get("id", "").lower() == target:
                repo = hit["id"]
                tree = http_get(f"{HF}/api/models/{repo}/tree/main?recursive=true", True)
                return repo, tree
    return None, None


def gguf_variants(repo, tree):
    """Map quant tag -> chosen file and total bytes (shards summed)."""
    groups = {}
    for entry in tree:
        path = entry.get("path", "")
        if entry.get("type") != "file" or not path.lower().endswith(".gguf"):
            continue
        # Skip vision projectors and multi-token-prediction draft models stored next to the weights.
        if re.search(r"mmproj|(^|[/_-])mtp([/_.-]|$)", path.lower()):
            continue
        folder, base = os.path.split(path)
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", base[: -len(".gguf")])
        low = stem.lower()
        folder_name = folder.split("/")[-1].lower() if folder else ""
        for tag in QUANTS:
            t = tag.lower()
            if low.endswith("-" + t) or folder_name == t:
                key = (tag, folder, stem)
                groups.setdefault(key, {"bytes": 0, "shards": 0, "path": path})
                groups[key]["bytes"] += entry.get("size") or 0
                groups[key]["shards"] += 1
                break
    chosen = {}
    for (tag, folder, stem), info in sorted(groups.items()):
        is_ud = "-ud-" in (folder + "-" + stem).lower() or stem.lower().startswith("ud-")
        rank = (is_ud, info["path"])
        if tag not in chosen or rank < chosen[tag][0]:
            chosen[tag] = (rank, {"file": info["path"], "bytes": info["bytes"], "shards": info["shards"]})
    return {tag: v[1] for tag, v in sorted(chosen.items())}


def sliding_layer_counts(text, layers):
    """Return {"sliding_attention": n, "full_attention": m} or None when there is no split.

    Explicit `layer_types` (gpt-oss, Gemma 4, EXAONE, Qwen3.5) is counted directly.
    Otherwise Gemma 3 style `sliding_window_pattern` N applies: transformers
    (src/transformers/models/gemma3/configuration_gemma3.py, default 6) sets layer i to
    "full_attention" when (i + 1) % N == 0, so full = layers // N and sliding = the rest.
    `use_sliding_window: false` (Qwen2/2.5/3, DeepSeek-R1-Distill-Qwen) means every layer is
    global, so no split is recorded.
    """
    if text.get("use_sliding_window") is False:
        return None
    layer_types = text.get("layer_types")
    if isinstance(layer_types, list):
        return dict(Counter(layer_types))
    pattern = text.get("sliding_window_pattern")
    if isinstance(pattern, int) and pattern > 0 and isinstance(layers, int) and text.get("sliding_window"):
        full = layers // pattern
        return {"sliding_attention": layers - full, "full_attention": full}
    return None


def build_record(hf_id, meta, cfg, cfg_url, gguf_repo, quants, now):
    text = dict(cfg)
    text.update(cfg.get("text_config") or {})
    layers = pick(text, "num_hidden_layers", "n_layer")
    hidden = pick(text, "hidden_size", "n_embd")
    heads = pick(text, "num_attention_heads", "n_head")
    kv_heads = pick(text, "num_key_value_heads", default=heads)
    head_dim = text.get("head_dim")
    head_dim_source = "config.head_dim"
    if head_dim is None and hidden and heads and hidden % heads == 0:
        head_dim = hidden // heads
        head_dim_source = "hidden_size/num_attention_heads"

    name = hf_id.split("/", 1)[1]
    active = None
    active_source = None
    m = re.search(r"-A(\d+(?:\.\d+)?)B\b", name, re.IGNORECASE)
    if m and pick(text, "num_experts", "num_local_experts", "n_routed_experts"):
        active = float(m.group(1))
        active_source = "repo name suffix -A<n>B (approximate, not from config)"

    st_total = ((meta or {}).get("safetensors") or {}).get("total")
    tags = (meta or {}).get("tags") or []
    license_id = ((meta or {}).get("cardData") or {}).get("license")
    if not license_id:
        lic = [t.split(":", 1)[1] for t in tags if t.startswith("license:")]
        license_id = lic[0] if lic else None

    layer_counts = sliding_layer_counts(text, layers)

    extra = {k: text[k] for k in CONFIG_EXTRA_KEYS if k in text}
    if layer_counts is not None:
        extra["layer_types_count"] = layer_counts

    return {
        "hf_id": hf_id,
        "family": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "params_b": round(st_total / 1e9, 3) if st_total else None,
        "params_source": "api/models safetensors.total" if st_total else None,
        "active_params_b": active,
        "active_params_source": active_source,
        "num_experts": pick(text, "num_experts", "num_local_experts", "n_routed_experts"),
        "num_experts_per_tok": pick(text, "num_experts_per_tok", "num_experts_per_token"),
        "num_hidden_layers": layers,
        "hidden_size": hidden,
        "intermediate_size": text.get("intermediate_size"),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "head_dim_source": head_dim_source if head_dim is not None else None,
        "max_position_embeddings": pick(text, "max_position_embeddings", "n_positions", "seq_length"),
        "sliding_window": text.get("sliding_window"),
        "vocab_size": text.get("vocab_size"),
        "tie_word_embeddings": text.get("tie_word_embeddings"),
        "license": license_id,
        "gated": (meta or {}).get("gated", None),
        "config_source": cfg_url,
        "gguf": {"repo": gguf_repo, "quants": quants} if gguf_repo else None,
        "extra": extra,
        "fetched_at": now,
        "source_url": f"{HF}/{hf_id}",
    }


def read_seed():
    with open(SEED, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def main():
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = []
    for hf_id in read_seed():
        log(f"{hf_id}")
        meta = None
        try:
            meta = fetch_metadata(hf_id)
        except Exception as err:  # noqa: BLE001 - record and continue
            fail(hf_id, "metadata", err)

        cfg = cfg_url = None
        try:
            cfg, cfg_url = fetch_config(hf_id)
        except Exception as err:  # noqa: BLE001
            fail(hf_id, "config (original repo)", err)

        gguf_repo = quants = None
        try:
            gguf_repo, tree = find_gguf_repo(hf_id)
            if gguf_repo:
                quants = gguf_variants(gguf_repo, tree)
            else:
                fail(hf_id, "gguf", "no unsloth/ or bartowski/ GGUF repo with the same name")
        except Exception as err:  # noqa: BLE001
            fail(hf_id, "gguf", err)

        if cfg is None and gguf_repo:
            try:
                cfg, cfg_url = fetch_config(gguf_repo)
                log(f"  config from mirror {gguf_repo}")
            except Exception as err:  # noqa: BLE001
                fail(hf_id, f"config (mirror {gguf_repo})", err)

        if cfg is None:
            fail(hf_id, "skipped", "no config.json available")
            continue
        records.append(build_record(hf_id, meta, cfg, cfg_url, gguf_repo, quants, now))

    records.sort(key=lambda r: r["hf_id"].lower())
    doc = {
        "schema": 1,
        "generated_at": now,
        "source": "huggingface.co (api/models, resolve/main/config.json, api/models/<repo>/tree/main)",
        "user_agent": UA,
        "model_count": len(records),
        "models": records,
        "failures": failures,
    }
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, OUT)
    log(f"wrote {OUT}: {len(records)} models, {len(failures)} failure entries")


if __name__ == "__main__":
    main()
