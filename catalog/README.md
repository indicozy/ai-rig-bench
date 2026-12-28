# Model catalog

Architecture facts for VRAM fit maths, taken from Hugging Face config files and
file listings. Nothing here is typed from memory: every value comes from a fetched
response, and `models.json` records the URL it came from.

## Files

- `models.seed.txt`: input list, one HF repo id per line (`#` comments allowed).
- `models.json`: output. Top level: `schema`, `generated_at`, `source`, `user_agent`,
  `model_count`, `models` (sorted by `hf_id`, case-insensitive), `failures`.
- `../tools/catalog/fetch_models.py`: the generator (Python stdlib only).

## Refresh

    python3 -I tools/catalog/fetch_models.py

Run from the repo root. It reads `catalog/models.seed.txt`, rewrites `catalog/models.json`
and prints progress and failures to stderr. About 4 minutes for 62 models
(about 250 requests at 2 requests/s). No token is read or sent. The User-Agent is
`airig-catalog/0.1`.

## Fields per model

| field | meaning | source |
|---|---|---|
| `hf_id` | Hugging Face repo id | seed file |
| `family` | `model_type` from config (e.g. `qwen3_moe`, `gemma4`) | `config.json` (top level) |
| `architectures` | HF architecture class names | `config.json` |
| `params_b` | total parameters, billions | `api/models/<id>` `safetensors.total` |
| `active_params_b` | active parameters per token, MoE only | repo name suffix `-A<n>B`; approximate, see `active_params_source` |
| `num_experts`, `num_experts_per_tok` | MoE routing | `config.json` |
| `num_hidden_layers` | layers | `config.json` (`text_config` merged over top level) |
| `hidden_size`, `intermediate_size` | widths | `config.json` |
| `num_attention_heads`, `num_key_value_heads` | query and KV heads (KV defaults to query heads if absent) | `config.json` |
| `head_dim`, `head_dim_source` | per-head dim; `config.head_dim` or `hidden_size/num_attention_heads` (null when not an integer) | `config.json` |
| `max_position_embeddings` | maximum context in the config | `config.json` |
| `sliding_window` | raw config value; check `extra.use_sliding_window` before using it | `config.json` |
| `vocab_size`, `tie_word_embeddings` | embedding facts | `config.json` |
| `license` | license id | `api/models` `cardData.license`, else `license:` tag |
| `gated` | HF gating flag as reported by the API | `api/models` |
| `config_source` | URL of the `config.json` actually used (original or mirror) | |
| `gguf.repo` | GGUF mirror repo used (`unsloth/` first, then `bartowski/`) | `api/models?search=` exact name match |
| `gguf.quants.<TAG>` | `file`, `bytes`, `shards` for Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, MXFP4_MOE, MXFP4 | `api/models/<repo>/tree/main?recursive=true` |
| `extra` | other architecture keys when present: `layer_types_count` (hybrid attention, e.g. full vs linear, or sliding vs full), `global_head_dim`, `num_global_key_value_heads`, `full_attention_interval`, `linear_*` (Gated DeltaNet), `use_sliding_window`, `moe_intermediate_size`, MLA keys (`kv_lora_rank`, `q_lora_rank`, `qk_rope_head_dim`, `qk_nope_head_dim`, `v_head_dim`) | `config.json` |
| `fetched_at` | UTC time of this record | |
| `source_url` | `https://huggingface.co/<hf_id>` | |

Notes for the VRAM maths:

- KV cache size needs the attention layout, not just the layer count. Use
  `extra.layer_types_count` for hybrid models (only full-attention layers hold a
  growing KV cache). Gemma 4 and some others use `global_head_dim` on global layers.
- MLA models (GLM-4.7-Flash, Mistral Small 4 in this set) have `head_dim` null or
  misleading, and their cache is described by the `kv_lora_rank` / rope keys in `extra`.
- Sliding-window layers cap their cache at `sliding_window` tokens.
- `active_params_b` is only a name-derived hint. Use it for speed estimates, not for
  memory.

## Sources and rules

- Metadata and listings: `https://huggingface.co/api/...`
- Config files: `https://huggingface.co/<repo>/resolve/main/config.json`
- GGUF sizes are the byte sizes of the files in the mirror repo, so they are exact for
  that build. Sharded quants are summed across shards.
- UD (Unsloth Dynamic) variants are not selected when a non-UD file exists for the same tag.
- Vision projectors (`mmproj`) and MTP draft files are skipped.
- Rate limit: at most 2 requests per second. Transient 429 or 5xx responses are retried once.

## Failures (last refresh)

Gated repos return HTTP 401 without a token, so their config comes from the GGUF mirror.
Failures are also listed in `models.json` under `failures`.

| hf_id | stage | error |
|---|---|---|
| google/gemma-3-1b-it | config (original repo) | HTTP 401, gated; config from mirror |
| google/gemma-3-4b-it | config (original repo) | HTTP 401, gated; config from mirror |
| google/gemma-3-12b-it | config (original repo) | HTTP 401, gated; config from mirror |
| google/gemma-3-27b-it | config (original repo) | HTTP 401, gated; config from mirror |
| meta-llama/Llama-3.2-1B-Instruct | config (original repo) | HTTP 401, gated; config from mirror |
| meta-llama/Llama-3.2-3B-Instruct | config (original repo) | HTTP 401, gated; config from mirror |
| meta-llama/Llama-3.1-8B-Instruct | config (original repo) | HTTP 401, gated; config from mirror |
| meta-llama/Llama-3.3-70B-Instruct | config (original repo) | HTTP 401, gated; config from mirror |
| LGAI-EXAONE/EXAONE-4.0-32B | gguf | no unsloth/ or bartowski/ GGUF repo with the same name; config is from the original repo, no GGUF sizes |

The gemma-2 entries were removed from the seed list because they are superseded and
have no mirror. Their 401 errors are therefore not in the table.

## Completeness

60 of 62 models have layers, KV heads, head_dim, max context and at least 3 GGUF sizes.
The exceptions are EXAONE-4.0-32B (no GGUF repo found) and GLM-4.7-Flash, whose
`head_dim` is null because it uses MLA (see `extra`). Its GGUF sizes are present.

## GPUs

Built by `tools/catalog/fetch_gpus.py` (stdlib only; run `python3 -I tools/catalog/fetch_gpus.py` from the repo root).
Output: `catalog/gpus.json` (501 entries: NVIDIA 252, Apple 71, AMD 155, Intel 17, AMD APU 6) and
`catalog/gpu-aliases-check.txt`.

Sources (Wikipedia, CC BY-SA, MediaWiki parse API, revids as of the last refresh):
- `List_of_Nvidia_graphics_processing_units`, revid 1389131939 (variant tables)
- `Apple_silicon`, revid 1389872330 (A-series and M-series tables)
- `Nvidia_DGX`, revid 1386770603 (GB10 / DGX Spark: 128 GB unified memory)
- `Nvidia_RTX_Spark`, revid 1391396531 (GB10 memory type, see below)
- `List_of_AMD_graphics_processing_units`, revid 1390148462 (discrete Radeon RX, Radeon Pro, Instinct)
- `List_of_Intel_graphics_processing_units`, revid 1388047898 (Arc desktop tables 14 and 17, Arc Pro
  tables 16 and 18, Data Center GPU Max table 13)
- APUs (vram null, variant `shared`): `List_of_AMD_processors_with_3D_graphics`, revid 1391370039 (780M,
  680M) and `Zen_5`, revid 1388877841 (890M, 880M, 8060S, 8050S). Bandwidth is taken from the first row
  that gives it: 8060S and 8050S are 256 GB/s ("Up to 256", LPDDR5X 256-bit) in the Strix Halo table,
  which comes before the Gorgon Halo table (273 GB/s for 8050S, not used). 890M, 880M, 780M and 680M
  have no bandwidth or memory type on these pages, so they are null.

Fields: `canonical_id` (vendor, model, memory size), `name`, `variant`, `vram_gb`, `memory_type`,
`bus_width_bits`, `bandwidth_gbs` (theoretical, from the page), `fp16_tflops`, `tdp_w`, `year`, `arch`,
`pcie`, `gpu_cores` (Apple), `aliases`, `source_url`, `revid`. Missing values are null.
When several rows map to one canonical id, the row with the most filled fields wins.

Matching: a mention matches an alias exactly (with the size when given). Without a size, the variant
with the largest memory is the default.

Refresh: pages are cached in `data/raw/wiki/` (gitignored). Delete a cached `<title>.json` to refetch
it; the script waits at least 1 s between API requests and sends UA `airig-catalog/0.1`. Then rerun the
script and check `catalog/gpu-aliases-check.txt` (last run: NVIDIA+Apple 99.8%, all occurrences 97.8%).

Bandwidth units: a cell with `TB/s` (or a `(TB/s)` column header) is converted to GB/s, and `MB/s` is
divided by 1000. Apple M5 Ultra gives "1.2 TB/s", so its entries are 1200 GB/s (was stored as 1.2). NVIDIA
cells with a die count ("2× 240") give the per-die value for bandwidth and bus width (K80, M60, M10, A16,
GTX Titan Z were 2 or 4 GB/s and 2 or 4 bits; now 240/160/83/200/336 GB/s and 384/256/128/128/384 bits).
The AMD, Intel and APU bandwidth parsers take the same unit conversion; no page has a TB/s cell there.

Bandwidth overrides: `catalog/gpu-overrides.json` lists values the pages do not give (mostly laptop GPUs
and the GB10). Each row has `canonical_id`, `bandwidth_gbs`, `data_rate_gbps`, `bus_width_bits`,
`source_url` and `note`. `tools/catalog/fetch_gpus.py` applies it last, and only where `bandwidth_gbs` is
null (it also fills `bus_width_bits` where that is null). It refuses an unknown id, or a row where
`data_rate_gbps x bus_width_bits / 8` differs from `bandwidth_gbs` by more than 0.5%. To apply it to the
existing `catalog/gpus.json` without fetching pages, run `python3 -I tools/catalog/fetch_gpus.py --apply-overrides`.
The file is a dated spec, not a fetch: a value there is only as good as its `source_url`. Notes:
- Filled (21 entries): RTX 5090 and 5090 D (1792 GB/s), RTX 5090 D v2 24 GB (1344), RTX 30 laptop
  3050 4/6 GB, 3060 6 GB, 3070 8 GB, RTX 40 laptop 4050 6 GB, 4060 8 GB, 4070 8 GB, 4080 12 GB,
  4090 16 GB, GB10 128 GB (273; bus 256 filled too), RX 460 2/4 GB, RX 470 4 GB / 8 GB / 470D 4 GB,
  RX 480 4/8 GB, RX 5600 XT 6 GB.
- The 5090 D v2 row has `source_url` null: the brief names a Tom's Hardware article with no URL.
  Add the URL before relying on that row.
- The 4070 laptop and 4090 laptop rows have an inferred data rate (16 and 18 Gbps). The
  bandwidth is therefore the page's bus width times that rate, not a value read from the page.
- RX 460 4 GB assumes the 2 GB memory spec. RX 470 4 GB and 470D 4 GB use the 8 GB reference spec.
- RX 5600 XT 6 GB uses the launch spec (288 GB/s). A later BIOS raised it to 336 GB/s, not used here.
- MX110 and MX130 stay null: each shipped with two memory types, so one value would be wrong.

Sanity check: the generator prints `SANITY bandwidth <id>` to stderr for an effective rate
(`bandwidth_gbs / (bus_width_bits / 8)`) outside 0.5 to 40 Gbps per pin, or a bandwidth under 20 GB/s
on a non-APU entry. The last run flagged 17 entries, all true to the page and not parser errors: 64-bit
DDR3/DDR4 low-end cards (GT 705, 710, 720 and 1030; GeForce 810M, 820M, 825M, 830M, 910M, 920M, 930M,
940M, 940MX; Quadro M500M; Radeon 520 1 GB). Their values are 12.8 to 16.8 GB/s.

Exclusions and known gaps:
- Pre-2014 rows are dropped (`MIN_YEAR`), except Tesla K40 (2013), kept on purpose for matching.
- Mobile and embedded rows are dropped, except RTX 3500 Ada (laptop), RTX 4050 (laptop row as listed,
  bandwidth null on the page) and RTX PRO 500 Blackwell (mobile, release date TBA, year null).
- GB10 / DGX Spark: 128 GB is from the DGX page. Bandwidth (273 GB/s) and bus width come from
  `gpu-overrides.json`, since neither page gives them for GB10. The
  RTX Spark page's 300.8 GB/s row is N1X, a different entry, and was not used. Memory type LPDDR5X is from
  the N1X row, since the page says N1 and GB10 are the same silicon. No partner OEM boxes are named on the
  page, so none are listed.
- Apple A-series: A14 to A20 Pro (A20 Pro: 12 GB, 115.2 GB/s). A10–A13 and A12X/Z are excluded as pre-A14. A16 is treated as NVIDIA A16 (not
  Apple) in mention classification.
- Apple M6 rows are included (16/24/32 GB).
- GH200 (Grace Hopper) is not in the cached NVIDIA list page, so it is excluded. Tesla T10 is pre-2014 and
  excluded. Those mentions stay unmatched in the check file.
- Titan V has two rows: 12 GB (bare "Titan V" maps here) and the 32 GB "Titan V CEO Edition" (named
  "Titan V CEO"; aliases "Titan V 32 GB", "Titan V CEO Edition" only; see `EXTRA_ALIASES`).
- Intel: Arc Pro M-suffix models (A30M, A60M) and mobile are excluded. The Gen 12.5 integrated table is
  not used. Rows without a launch year (e.g. Data Center GPU Max "abandoned") are dropped. Arc Pro B65
  is included with B50/B60/B70. Arc entries carry no arch (the page gives only code names). A bare "A40"
  mention is matched to NVIDIA (vendor preference in `Matcher`), so Arc Pro A40 needs "Arc Pro A40".
- Radeon 760M, 660M, 840M, RX 6800M and RX 7600S mentions are unmatched: these pages do not give them,
  or they are mobile rows excluded by scope.

## CPUs

`cpus.json` holds desktop and workstation CPU specs from Wikipedia tables (v1 scope:
Intel Alder Lake-S, Raptor Lake-S with Refresh, Arrow Lake-S; AMD Ryzen 5000, 7000, 9000
desktop, Threadripper 7000 non-PRO, Ryzen AI Max / Strix Halo). Refresh with

    python3 -I tools/catalog/fetch_cpus.py

Pages come from `data/raw/wiki/` (gitignored) or the MediaWiki API at 1 request/s with
User-Agent `airig-catalog/0.1`. Top level: `schema`, `generated_at`, `source`, `sources`
(page url and revid), `model_count`, `alias_collisions`, `models`, `failures`.

| field | meaning |
|---|---|
| `canonical_id` | `intel-` or `amd-` plus the slug of `name` |
| `name`, `aliases` | display name and the cpuinfo-style strings the matcher accepts |
| `cores`, `cores_p`, `cores_e`, `threads` | Intel hybrid split from the P and E columns; AMD has no split (null) |
| `base_ghz`, `boost_ghz` | base is the P-core base; boost is the max of the turbo columns |
| `l3_mb`, `tdp_w`, `year` | from the table; null for a range or a missing column |
| `memory_types`, `memory_channels`, `max_memory_mts` | from the page sentence or memory table of that section; Raptor-S gives DDR5-5600 to the i5-13600 and up, and the other tables keep the common DDR5-4800 |
| `mem_bw_gbs_derived` | derived, not stated: channels x 8 bytes x MT/s / 1000; null when channels are unknown (Strix Halo) |
| `avx512` | always null in v1 |

Matcher: names are normalised by lowercasing, removing `(R)`, `(TM)`, `w/ ...`, `N-Core
Processor`, `N-th Gen`, `CPU @ ...`, the words intel, amd, core, processor, cpu, gen, with,
and turning `+` into ` plus `. A name matches only when its normalised key equals an alias
key exactly. `--check` prints the match for four test names. Known gaps: Threadripper PRO
rows, Ryzen 5000 APUs, Zen 5 Threadripper 9000 and mobile parts are out of scope.

## GGUF pins

    python3 -I tools/catalog/pin_artifacts.py

Pins each GGUF quant to what the Hugging Face API reports, without downloading any model
file. It calls `api/models/<repo>?blobs=true` once per gguf repo (User-Agent
`airig-catalog/1.0`, 0.5 s between requests) and caches the raw JSON in `data/raw/hf/`
(gitignored). Per model it sets `gguf.revision` (the repo commit sha). Per quant it sets
`sha256` (LFS) and `bytes`. A sharded quant (`shards` > 1) also gets
`files: [{file, bytes, sha256}]`, with `bytes` as the sum of its shards. A quant whose
file is absent from the repo gets `"missing": true` and is kept. The script prints size
changes against the previous catalog values. `tools/seed/run_seed.py` reads `file`,
`bytes` and `shards` and is unaffected by the extra keys.

Re-running `fetch_models.py` rewrites `models.json` without these pins; run
`pin_artifacts.py` again afterwards.

## `moe_bytes` (MoE models only)

Written by `tools/catalog/gguf_tensor_split.py`, not by `fetch_models.py` (a refresh of
`models.json` drops it; rerun the tool after a refresh). For each model with `num_experts > 1`
it reads the GGUF tensor table of one quant through HTTP Range requests (header only, no tensor
data) and stores `moe_bytes: {quant, dense_bytes, expert_bytes}`.

- quant: `Q4_K_M` when present, else the first quant. Sharded quants: every shard's header is read and the sums are stored.
- tensor size: difference between consecutive data offsets within a shard (the last tensor ends at the shard's file size).
- expert: tensor name contains `_exps` (llama.cpp `ffn_{gate,up,down}_exps`, with `.weight` or `.bias`). Dense: everything else, including `ffn_gate_inp` (router), `_shexp` and `token_embd`/`output`.
- check: `dense_bytes + expert_bytes + header bytes == file size` for every shard, or the tool stops.
- cache: headers under `data/raw/gguf/` (gitignored). Run: `python3 -I tools/catalog/gguf_tensor_split.py [--only SUBSTR]`.

## llama.cpp release pins

`catalog/engines.json` pins the llama.cpp binary archives the installer downloads. Refresh with `python3 -I tools/catalog/pin_engines.py` (GitHub releases API, no token, no downloads).

- release: the newest `bNNNN` build published at least 14 days before the run. llama.cpp marks every build as a prerelease, so the prerelease flag is ignored; releases without `bNNNN` tags (for example `v1.1.0`, nightly-tag only) are skipped. Pages are read newest first and the walk stops at the first match (cap 30 pages of 20).
- assets: only the main `llama-bNNNN-bin-*` archives for Linux x64 (CUDA, Vulkan, CPU), macOS arm64 (Metal build, `backend: metal`) and Windows x64 (CUDA, Vulkan, CPU). `cudart-*` runtime packs are not included.
- `cuda_version` is set for CUDA assets; one entry per CUDA version the release ships.
- `sha256` is the `digest` field of the release asset. When GitHub reports no sha256 digest the value is `NOT_PINNED`; nothing is downloaded to hash.
- `server_path`: llama-server's path relative to the extract dir. tar.gz archives extract to a top folder `llama-<tag>/` with the binaries directly inside, so the value is `llama-<tag>/llama-server` (macOS and Linux alike). The Windows zip has `llama-server.exe` at the top level. The shared libraries sit next to the binary; the Linux and macOS builds use an `$ORIGIN` runpath, so no `LD_LIBRARY_PATH` is needed.
- `server_path_verified`: true only for the `(tag, asset name)` pairs listed as `VERIFIED` in `tools/catalog/pin_engines.py`. Currently `b12887` `ubuntu-cuda-12.8-x64.tar.gz`, checked on a real install (it extracts to `llama-b12887/llama-server`). Every other asset is `false`: the same layout is assumed. Add a pair to `VERIFIED` after a real install of that asset.
- `server_path` is derived by `server_path_of` / `server_fields` in `pin_engines.py`, not typed by hand. `python3 -I tools/catalog/pin_engines.py --rederive` recomputes the fields of the current file without the network.

## AMD GPU name table (`amdgpu-ids.tsv`)

`catalog/amdgpu-ids.tsv` lists AMD device ids, revisions and product names (device, revision, name, tab
separated). It is made by `tools/gen-amdgpu-ids.py` from libdrm's `data/amdgpu.ids` at the tag `libdrm-2.4.134`:
https://gitlab.freedesktop.org/mesa/libdrm/-/raw/libdrm-2.4.134/data/amdgpu.ids
(742 rows, 220 device ids, 310 product names). Child lines (board overrides by subsystem id) are not kept.

Credit: the libdrm project (freedesktop.org). libdrm is MIT licensed. The `amdgpu.ids` file has no licence
header of its own; the notice below is libdrm's MIT notice from `xf86drm.h` at the same tag.

```
Copyright 1999, 2000 Precision Insight, Inc., Cedar Park, Texas.
Copyright 2000 VA Linux Systems, Inc., Sunnyvale, California.
All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice (including the next
paragraph) shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
PRECISION INSIGHT AND/OR ITS SUPPLIERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```
