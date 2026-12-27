# Data pack schema (v0 and v1)

The v0 sections below describe the regression pack. The v1 section at the end describes the pack that
`airig` reads first: measured cells plus a physics model for GPUs the cells do not cover.

The data pack is the JSON file written by `model/airig_model/build.py` (`data/pack/pack-v0.json`, about 1 MB).
The Rust reader (`crates/rig-pack`) and the Python reference (`model/airig_model/fit.py`, `export_parity.py`)
must agree on every rule here. `crates/rig-pack/tests/parity.json` is generated from a small fixture pack
by `model/airig_model/export_parity.py` and holds the expected answers for both sides.

Numbers in the prose are from the real pack unless marked "fixture".

## Top-level keys

| key | type | meaning |
|---|---|---|
| `version` | string | `"v0"`. Readers accept major version 0 only. |
| `generated_at` | string | ISO 8601 UTC build time. Informational. |
| `input` | object | `file` (source JSONL path), `rows` (input row count), `sha256` (input hash). |
| `fixture` | bool | `false` for real builds, `true` for the parity fixture. |
| `cells` | array | Measured cells, one per key (see below). About 1,870 in v0. |
| `coefficients` | object | `{"tg": ..., "pp": ...}`, one regression per test kind. |
| `gpus` | array | GPU names seen in the corpus (141 in v0): `name`, `vendor`, `n_comments`, `n_rows`, `n_comments_usable`. |
| `backtest` | object | Held-out error measurements (see Backtest). |
| `resolution` | object | `unresolved_rows`, `unresolved_comments`, `drop_reasons`. Informational. |

## Cells

A cell is the median of all usable, non-outlier rows that share the key
`(gpu_config, api, model_id, quant, test_kind, tokens, depth_b, fa)`.

| field | type | meaning |
|---|---|---|
| `gpu_config` | string | Canonical GPU name (see GPU canonicalisation). |
| `api` | string | Canonical compute API: `CPU`, `CUDA`, `Metal`, `OpenCL`, `OpenVINO`, `ROCm`, `SYCL`, `Vulkan`, ... |
| `model_id` | string | `family-size`, e.g. `llama-7b`, `qwen35moe-35b-a3b`, `nemotron_h-unknown`. |
| `quant` | string | Quant bucket, e.g. `Q4_0`, `Q5_K_M`, `MXFP4`. |
| `test_kind` | string | `tg` (token generation) or `pp` (prompt processing). |
| `tokens` | int | Token count of the test, e.g. 128 for tg128, 512 for pp512. |
| `depth_b` | int | Context depth bucket: 0, or a power of two (see Levels). |
| `fa` | string | `"1"`, `"0"` or `"unknown"` (flash attention flag). |
| `tps_median` | float | Median tokens/s over the key's rows. This is the cell speed. |
| `tps_p25`, `tps_p75` | float | Quartiles. The measured interval is `[tps_p25, tps_p75]`. |
| `n_comments` | int | Distinct source comments. |
| `n_rows` | int | Rows in the cell. |
| `newest_date` | string | `YYYY-MM-DD` of the newest row. |
| `newest_build` | int or null | Newest llama.cpp build number, null when unknown. |
| `sources` | array of string | Source URLs. |
| `n_outliers` | int | Rows removed as outliers for this key (they are not in the median). |

## Coefficients

`coefficients.tg` and `coefficients.pp` have this layout:

| field | meaning |
|---|---|
| `test_kind` | `"tg"` or `"pp"`. |
| `method` | Text: Huber M-estimate (IRLS, c = 1.345) on log(tps), weights 1 / rows-per-comment. |
| `design_columns`, `design_rank` | Design matrix size and rank (real tg: 162 columns). |
| `intercept` | Log-speed at the reference point. |
| `log_size_slope` | Slope on `ln(size_gib / reference_size_gib)`. |
| `reference_size_gib` | `3.56` (size of llama 7B Q4_0 in the corpus). |
| `references` | Reference level per categorical: `gpu_config`, `api`, `depth_b`, `fa`. Real tg: `RX 7900 XTX`, `CUDA`, `"0"`, `"1"`. |
| `terms` | Map `"<field>=<level>"` to a log-speed offset. Only non-reference levels appear. Keys look like `gpu_config=RTX 5060 Ti`, `api=Vulkan`, `depth_b=4096`, `fa=unknown`. |
| `levels` | For each categorical, the sorted non-reference levels seen in training (strings). |
| `scale_log` | Huber scale on the log residuals. Informational. |
| `n_rows`, `n_comments` | Training size. |

Tokens and quant are not regression terms. The regression is fitted over all tokens and quants of its test kind.

### Prediction

Inputs: `size_gib = model_bytes / 2^30`, and a row with the categorical levels `gpu_config`, `api`, `depth_b`, `fa`.

```
logp = intercept + log_size_slope * ln(size_gib / reference_size_gib)
for c in [gpu_config, api, depth_b, fa]:
    v = str(row[c])
    if v == references[c]:            # reference level: no term
        continue
    if v not in levels[c]:            # unseen level
        return None
    logp += terms[f"{c}={v}"]
tps_pred = exp(logp)
```

The Python implementation is `airig_model.fit.predict`. `depth_b` is compared as a string (`"4096"`).

### Levels

- `gpu_config`: canonical GPU name, after the GPU canonicalisation below.
- `api`: canonical API name (`canon_api`: first non-RPC/BLAS token of the backend list, lower-cased then mapped via the table `cuda, rocm, vulkan, sycl, metal, mtl, cpu, opencl, openvino, rpc, blas`, unknown tokens kept as typed).
- `depth_b`: `0` for no depth. Otherwise the nearest power of two: `2^round(log2(depth))`. Real levels: 4096, 8192, 16384, 32768, 65536 (plus the reference 0). Example: depth 3000 gives 4096; depth 6000 gives 8192; depth 8192 gives 8192.
- `fa`: `"1"` for on/true, `"0"` for off/false, `"unknown"` otherwise (including missing).

### Unseen levels

If a query's `gpu_config`, `api`, `depth_b` or `fa` is not in `levels` and is not the reference, the regression returns `None`. A `None` from the regression means no estimate. Nothing is extrapolated. The query-level result is then `null` (see Query).

## Query

A query is what the caller passes in. The Rust and Python sides read the same fields.

| field | type | meaning |
|---|---|---|
| `gpu` | string | Raw GPU name, e.g. `NVIDIA GeForce RTX 5060 Ti` (canonicalised before lookup). |
| `backend` | string | Raw backend string, e.g. `CUDA`, `cuda`, `RPC,Vulkan`. Canonicalised with `canon_api`. |
| `model_family` | string | llama-bench family, e.g. `llama`. Lower-cased. |
| `params_b` | float | Model size in billions, e.g. `7.0`. `model_id = family + "-" + label`, label = `f"{params_b:g}"` with `.` replaced by `p`, plus `b`. `7.0 -> 7b`, `1.5 -> 1p5b`. |
| `model_bytes` | int | Model file size in bytes. `size_gib = model_bytes / 2^30`. |
| `quant` | string | Quant bucket, uppercased, e.g. `Q4_0`. |
| `test_kind` | string | `tg` or `pp`. |
| `depth` | int or null | Context depth in tokens. Bucketed as above. Null or 0 gives bucket 0. |
| `fa` | bool or null | Flash attention on/off. Null means unknown. |
| `tokens` | int or null | Token count. Null means the default: `tg` gives 128, `pp` gives 512. |

Limit: `params_b` is one number, so MoE sizes such as `35B.A3B` (`model_id = qwen35moe-35b-a3b`) cannot be queried.

### Lookup order

1. **Cell lookup.** Match the cell key `(gpu_config, api, model_id, quant, test_kind, tokens, depth_b)`.
   - If `fa` is given (true or false), the cell must have that `fa` exactly. No fallback.
   - If `fa` is None, prefer the `fa = "1"` cell, then the `fa = "0"` cell, then any other cell for the key. "Any" means the one with the highest `n_comments`, ties broken by `fa` string ascending.
   - A hit gives tier `measured`: `tps = tps_median`, `low = tps_p25`, `high = tps_p75`. Measured cells are not gated.
2. **Regression.** Only if there is no cell hit. The query row uses `fa = "unknown"` when `fa` is None. Then:
   - Look up `m_kind = backtest.regression.by_test_kind["test_kind=<kind>"].mdape` and `m_api = backtest.regression.by_api["api=<api>"].mdape`.
   - **Hide gate.** If either MdAPE is null or missing, or `max(m_kind, m_api) > 0.35` (threshold `GATE`, default 0.35), the result is `null`.
   - Otherwise predict with the formula above. If the prediction is `None` (unseen level), the result is `null`. If it is a number, the result is tier `estimated`.
3. Otherwise the result is `null`. The caller falls back to its own estimate. `rough` is not produced by this crate.

### Interval rule for estimates

With `m = m_kind` (the MdAPE of the query's test kind, not the max):

```
low  = tps / (1 + m)
high = tps * (1 + m)
```

This is log-symmetric around the point estimate. It uses MdAPE and not p90: the p90 APE is above 1 for pp (1.53 in v0), so a p90 band would be wider than the estimate itself.

## Backtest

`backtest` holds grouped 10-fold out-of-sample errors. Folds are whole comments, seed 0. Held-out rows exclude outliers.

- `method`: text.
- `folds`: 10.
- `regression`: the fitted model (`fit.predict`).
- `reference_scaling`: a baseline. It scales the GPU's measured llama-7B Q4_0 speed on the same API by the size ratio. Only tg128 and pp512 at depth 0 are scored. It is not used by the lookup.

Each of `regression` and `reference_scaling` has three tables: `overall` (one row), `by_api` (rows `api=<API>`) and `by_test_kind` (rows `test_kind=<kind>`).

Each row:

| field | meaning |
|---|---|
| `group` | e.g. `api=CUDA`, `test_kind=tg`, `overall`. |
| `n_heldout` | Held-out rows in the group. |
| `n_predicted` | Rows the model could predict (the rest hit an unseen level). |
| `coverage` | `n_predicted / n_heldout`, 3 decimals. |
| `mdape` | Median of `|pred - measured| / measured`, 4 decimals. Null when nothing was predicted. |
| `p90_ape` | 90th percentile of the same. Can exceed 1. |

Real v0 values: `test_kind=tg` mdape 0.1327; `test_kind=pp` mdape 0.2658; `api=CUDA` 0.2536; `api=CPU` 0.5522; `api=OpenCL` and `api=OpenVINO` null (no predictions).

The backtest has marginals only: no joint (api x kind) table. The gate therefore uses the max of two marginals, not the MdAPE of the pair.

## GPU canonicalisation

Source: `model/airig_model/resolve.py::canon_gpu`. Pseudo-code, same order of steps:

```
def canon_gpu(raw):
    s = collapse_whitespace(raw.strip())
    s = strip_prefix(s, /^(NVIDIA|AMD|Intel|Apple)\s+/i)
    s = strip_prefix(s, /^(GeForce|Tesla|Quadro)\s+/i)
    s = strip_prefix(s, /^Radeon\s+(?=RX\b)/i)            # "Radeon RX 7900" -> "RX 7900"
    s = insert_space(s, /^(RTX|GTX|RX)(?=\d)/i)           # "RTX3090" -> "RTX 3090"
    s = insert_space(s, /(\d)(XTX|XT|Ti|TI|SUPER|Super|GRE)\b/)   # "7800XT" -> "7800 XT"
    s = insert_space(s, /^(M\d)(Max|Pro|Ultra)$/i)        # "M2Max" -> "M2 Max"
    s = collapse_whitespace(s).strip()
    if s.lower() in ALIASES: return ALIASES[s.lower()]
    words = [TOKEN_CASE.get(w.lower(), w) for w in s.split(" ")]
    s = join(words, " ")
    return ALIASES.get(s.lower(), s)

ALIASES = {"strix halo": "Radeon 8060S", "strixhalo": "Radeon 8060S", "dgx spark": "GB10"}
TOKEN_CASE = {rtx: RTX, gtx: GTX, rx: RX, xt: XT, xtx: XTX, gre: GRE, ti: Ti, super: SUPER,
              arc: Arc, pro: Pro, max: Max, ultra: Ultra, xe: Xe, amd: AMD}
```

Notes:
- `insert_space(s, re)` replaces the match with the first group and a space. The `(\d)(XTX|...)` rule replaces every match.
- `\b` in the Python rule is a word boundary. The Rust port must use the same boundary (end of string or a non-word character).
- Rules marked `/i` match case-insensitively: the vendor and GeForce/Tesla/Quadro prefixes, the Radeon prefix, the RTX/GTX/RX split and the `M\d` split. The `(\d)(XTX|...)` rule is case-sensitive.

### Examples (from `canon_gpu`)

| # | input | output |
|---|---|---|
| 1 | `NVIDIA GeForce RTX 5060 Ti` | `RTX 5060 Ti` |
| 2 | `NVIDIA GeForce RTX 4070 Ti SUPER` | `RTX 4070 Ti SUPER` |
| 3 | `NVIDIA GeForce RTX 4070 ti super` | `RTX 4070 Ti SUPER` |
| 4 | `RTX3090` | `RTX 3090` |
| 5 | `RX 7800XT` | `RX 7800 XT` |
| 6 | `Radeon RX 7900 XTX` | `RX 7900 XTX` |
| 7 | `Tesla V100` | `V100` |
| 8 | `M2Max` | `M2 Max` |
| 9 | `Strix Halo` | `Radeon 8060S` |
| 10 | `DGX Spark` | `GB10` |
| 11 | `  NVIDIA   GeForce   GTX 1080 ` | `GTX 1080` |
| 12 | `AMD Radeon RX 6800 XT` | `RX 6800 XT` |
| 13 | `Apple M4 Max` | `M4 Max` |
| 14 | `Intel Arc A770` | `Arc A770` |
| 15 | `GeForce RTX 3060 Laptop GPU` | `RTX 3060 Laptop GPU` |

## Backend canonicalisation

`canon_api(raw)`: split on commas, trim, lower-case. Drop `rpc` and `blas` unless they are the only tokens. Take the first token and map it with the API table (`cuda`->`CUDA`, `rocm`->`ROCm`, `vulkan`->`Vulkan`, `sycl`->`SYCL`, `metal`/`mtl`->`Metal`, `cpu`->`CPU`, `opencl`->`OpenCL`, `openvino`->`OpenVINO`, `rpc`->`RPC`, `blas`->`BLAS`). Unknown tokens keep the trimmed raw text. Example: `RPC,Vulkan` -> `Vulkan`.

## Parity file

`crates/rig-pack/tests/parity.json` has the shape `{"pack": {...}, "cases": [...]}`:

- `pack`: a fixture pack with the same keys as the real pack (`fixture: true`). It has 6 cells, coefficients for 2 GPUs (`RX 7900 XTX` as reference, `RTX 5060 Ti` as a term) and 2 APIs (`CUDA` as reference, `Vulkan` as a term), and a backtest where Vulkan's MdAPE is 0.42 (gated) and CUDA's is 0.2.
- `cases`: 21 items `{query, expected}`. `expected` is `{tps, low, high, tier}` or `null`. Tiers: `measured` or `estimated`. The values come from the Python code (`export_parity.predict_query`, which calls `fit.predict`, `canon_gpu`, `canon_api`, `depth_bucket`).

Cases cover: exact cell hit (fa 1, fa 0), fa None preferring fa 1, fa None falling back to fa 0 and to any, pp default tokens, explicit tokens with no cell, depth bucketing (3000 to 4096), regression for tg, pp and depth, unseen depth (null), unseen GPU (null), gate hiding (null), gate not applied to cells, canonicalised name (`NVIDIA GeForce RTX 5060 Ti`), backend list (`RPC,Vulkan`), CPU (null) and pp with explicit tokens.

Regenerate with `cd model && uv run python -m airig_model.export_parity`. `model/tests/test_export_parity.py` fails if the committed file is stale.

## v1

`data/pack/pack-v1.json` (built by the v1 builder) has `"version": "v1"`. `crates/rig-pack` reads it through
`AnyPack::from_slice`, which picks the reader by major version. `Pack::from_slice` refuses v1 on purpose: a v1
file parsed as v0 would silently give an empty pack.

### Top-level keys

`version`, `generated_at`, `input`, `fixture`, `newest_build`, `catalog`, `model`, `vendor_api_means`,
`vendor_api_distribution`, `gpus`, `aliases`, `cells`, `backtest`, `lambda_gpu_selection`, `resolution`, `sanity`.
The reader uses `version`, `fixture`, `model`, `vendor_api_means`, `gpus`, `aliases`, `cells` and `backtest`.

- `model`: `intercept`, `log_size_slope`, `reference_size_gib` (3.56), `references` (`depth_b` = `"0"`, `fa` = `"1"`),
  `depth` (`"8192"`, `"16384"` log offsets), `fa` (`"0"`, `"unknown"` log offsets), `n_rows`, `n_gpus`, and the
  ridge penalties `lambda_gpu`, `lambda_va`.
- `vendor_api_means`: keyed `"<vendor>|<api>"` (for example `"nvidia|CUDA"`), each `{efficiency_mean, rows}`.
  `efficiency_mean` = `exp(intercept + va term)`.
- `gpus`: a list of `{canonical_id, name, vendor, vram_gb, bandwidth_gbs, n, efficiency_term}`. `efficiency_term`
  is the log offset of a GPU seen in training, or `null`.
- `aliases`: `match_key(raw GPU name)` to `canonical_id`.
- `cells`: `{canonical_id: [cell, ...]}`. A cell has the v0 fields (`api`, `model_id`, `quant`, `test_kind`,
  `tokens`, `depth_b`, `fa`, `tps_median`, `tps_p25`, `tps_p75`, `n_comments`, `n_rows`, `newest_date`, ...).
  The reader puts `gpu_config` = the map key into each cell.
- `backtest.cv10.overall.pred1.mdape` (0.119) and `backtest.logo.overall.pred1.mdape` (0.1831): the Near and
  Rough interval widths and their hide gates.

### GPU matching

`match_key(raw)`: lowercase, remove the words `nvidia`, `geforce` and `apple` (whole words), then keep only
`[a-z0-9]`. `NVIDIA GeForce RTX 5060 Ti`, `RTX 5060 Ti` and `nvidia geforce rtx 5060ti` all give `rtx5060ti`.
The alias gives the canonical id. A raw name with no alias is unseen.

### Query order

`PackV1::query(q, gate, spec)` and `AnyPack::query(q, gate, spec)` answer in this order:

1. **Measured.** The alias gives a canonical id; `pick_cell` finds the cell as in v0 (same fa preference).
   Needs no spec. Tier `measured`, interval `[p25, p75]`.
2. **Near.** The GPU is seen (its `efficiency_term` is not `null`). Needs the caller's `GpuSpec`. Tier `near`.
3. **Rough.** The GPU is unseen. Needs the spec. Tier `rough`.
4. Otherwise `None`.

Paths 2 and 3 use the same formula, with the GPU term 0 for Rough:

```
logeff = ln(efficiency_mean[vendor|api]) + gpu_term
       + log_size_slope * ln(size_gib / reference_size_gib)
       + depth[depth_b] + fa[fa_level]          (reference levels add 0)
tps    = exp(logeff) * bandwidth_gbs * 1e9 / (size_gib * 2^30)
```

- `vendor` is `GpuSpec.vendor` lower-cased. A missing `vendor|api` key, an unseen depth or fa level, or a missing
  or non-positive bandwidth gives `None`.
- `size_gib = model_bytes / 2^30`. Depth bucket and fa level are as in v0 (`depth_bucket`, `fa_level`).
- The physics path is not specific to test kind: `tg` and `pp` both use it.
- Interval: `[tps / (1 + m), tps * (1 + m)]`, with `m` = cv10 MdAPE for Near and logo MdAPE for Rough.
  `n` = `model.n_rows`. `newest` = `None`.

### Hide gate

`Gate::threshold` (default 0.35) applies per path. Near is hidden when the cv10 MdAPE is above it; Rough is
hidden when the logo MdAPE is above it. A hidden path returns `None`; it does not fall through to the other path.
Measured cells are never gated.

### Rust API

- `rig_pack::AnyPack`: `load`, `from_slice`, `version`, `query(&Query, &Gate, Option<&GpuSpec>) -> Option<AnyEstimate>`.
- `rig_pack::AnyEstimate {tps, low, high, tier: AnyTier, n, newest, note}`.
- `rig_pack::AnyTier`: `Measured`, `Near`, `Rough` (v1), `Estimated` (v0 regression). `query::Tier` is unchanged.
- `rig_pack::GpuSpec {name, vendor, bandwidth_gbs: Option<f64>}`, supplied by the caller from its catalog.
- `rig_pack::PackV1`: `load`, `from_slice`, `query`, `mdape_cv10`, `mdape_logo`.
- `rig_pack::match_key(&str) -> String`.

### Parity file

`crates/rig-pack/tests/parity_v1.json` has the shape `{"pack": {...}, "cases": [...]}`. `pack` is a small v1
fixture (`fixture: true`) with three GPUs: `fixture-gpu-a` (NVIDIA, term 0.12), `fixture-gpu-b` (AMD, term -0.2)
and `fixture-gpu-c` (term `null`, so unseen). The model constants (intercept, slope, depth and fa terms, MdAPEs
0.119 and 0.1831) are the real ones. `cases` has 25 items `{query, spec, expected}`. `expected` is
`{tps, low, high, tier}` or `null`; tiers are `measured`, `near`, `rough`. Values come from
`export_parity.predict_v1`, the Python reference.

`crates/rig-pack/tests/parity_v1.rs` checks all 25 cases at 1e-9 relative, the tier, and the per-path gate.
The `#[ignore]`d test `real_pack_v1_rtx_5060_ti_tg_near` runs on `data/pack/pack-v1.json` when that file is present
(`cargo test -p rig-pack -- --ignored`). Query: `NVIDIA GeForce RTX 5060 Ti`, CUDA, 3.56 B params, tg, depth 0,
fa true. Expected Near, about 88.3 tok/s (within 1%).

## v1.1

A v1.1 pack is a v1-version file with `"formula": "v1.1"` at the top level. `"version"` stays `"v1"`, so a reader
that picks by version alone (`AnyPack::from_slice`) would send it to `PackV1`. Check `formula` first. The real file is
`data/pack/pack-v1.1.json`. The formula replaces the v1 regression for every row that has a bytes-per-token from the
architecture. Rows without one fall back to the v1 block embedded in the pack (`fallback_v1`).

### Top-level keys

`version` ("v1"), `formula` ("v1.1"), `generated_at`, `input`, `fixture`, `model`, `vendor_api_means`, `gpus`,
`aliases`, `cells` (same shape as v1), `backtest`. `moe_mdape` (top level, the MoE interval) is also top level.
`catalog_model_ids` (see below). `moe_mdape` (top level, the MoE interval) is also top level.

### catalog_model_ids

`catalog_model_ids`: `{hf_id: [model_id, ...]}`. Maps a `catalog/models.json` `hf_id` to the `model_id` strings its
measured cells carry (`cells[*].model_id`, e.g. `gpt-oss-20b`, `qwen3-8b`). A cell's `model_id` is the normalised
`family-size` of the corpus string, not the id a catalog entry gives, so a reader looks cells up through this map.
A list, because several corpus spellings can resolve to one catalog model. Corpus rows are grouped by the arch that
`resolve_arch` gives them (family alias, params within 15%). Seed rows use their `hf_id` directly. The Llama-2-7B
reference arch has no catalog entry and is skipped. Only hf_ids with at least one id that occurs in `cells` are
listed, and the lists are sorted. Built by `airig_model/catalog_ids.py`.
`fallback_v1` is NOT top level: it sits at `model.fallback_v1` (see Model). A reader that looks at the top level
finds nothing and sends every fallback row to None.

### Model

`model` holds scalars and small maps: `intercept`, `log_size_slope`, `moe_multiplier`, `reference_size_gib` (3.56),
`references` (`{"fa": "1"}`), `fa` (`{"0": term, "unknown": term}`), and `fallback_v1` (the embedded v1 block, below). The pack has no `va` map.
The Rust reader takes `fallback_v1` from `model.fallback_v1` only; the fixture uses the same layout as the real pack.

`vendor_api_means` is `{"<vendor>|<api>": {efficiency_mean, rows}}`. Each entry gives the v1.1 vendor|api term:

    va[vendor|api] = ln(vendor_api_means[vendor|api].efficiency_mean) - model.intercept

The Rust side must compute this at load time. `fallback_v1.va` is different: it already stores the log terms, so
it is used as-is. Do not apply the subtraction to it.

`gpus[]` holds `canonical_id`, `name`, `vendor`, `vram_gb`, `bandwidth_gbs`, `n`, `efficiency_term`. The term is the
v1.1 per-GPU log term, or `null` when the GPU is unseen. `aliases` maps `match_key(raw name)` to `canonical_id`.

`backtest`: `folds` (10), and `cv10` and `logo`, each `{"all": {"v1_1": {"mdape"}, "v1": {"mdape"}}}`. The v1 entries
are the MdAPEs of the fallback model, used when a row is routed to `fallback_v1`.

`fallback_v1` is a v1 model block: `intercept`, `log_size_slope`, `reference_size_gib`, `references`
(`{"depth_b": "0", "fa": "1"}`), `depth` (keyed by bucket string, e.g. "8192"), `fa`, `va` (log terms, see above) and
`gpu` (canonical_id to log term, only for seen GPUs). Its per-GPU terms are separate from the v1.1 terms.

### Query

A query carries the v1 fields (`gpu`, `backend`, `model_family`, `params_b`, `model_bytes`, `quant`, `test_kind`,
`depth`, `fa`, `tokens`) and also:

- `moe` (bool): from the catalog MoE flag. Python falls back to a name regex only for seed rows; Rust must receive
  the flag.
- `arch` (object or null): the caller's architecture from the catalog, with these keys (Python names):
  `num_hidden_layers`, `hidden_size`, `num_key_value_heads`, `head_dim`, `sliding_window`, `layer_types_count`
  (a map `{"full_attention": n, "sliding_attention": m, ...}`; the catalog keeps it under `extra`), `num_experts`,
  `num_experts_per_tok`, `active_params_b`, `params_b`, `moe_intermediate_size`, `moe_bytes`. Any key may be absent or null.
  `moe_bytes` is `{dense_bytes, expert_bytes, file_bytes}` from the GGUF header (commit ab75353): the bytes of the
  non-expert tensors, the expert tensors, and the measured quant's whole file. Null when no GGUF split exists.
- `type_k`, `type_v` (strings or null): KV cache types. Null means f16.
- `spec` (`GpuSpec`): `name`, `vendor`, `bandwidth_gbs`. Required for any non-measured answer.

`model_bytes` becomes `size_gib = model_bytes / 2^30`. `depth` is raw tokens, not a bucket (see Routing).

### Routing

Order, first match wins:

1. Measured cell, looked up as in v1 (alias, then `lookup_cell`). Never gated. Tier `measured`.
2. No `spec`: null.
3. Route is chosen by `v11_terms(arch, moe, depth, size_gib, type_k, type_v)`. It returns `(active_share, kv_bytes, bytes_per_token)`
   or nothing (fallback):
   - `arch` absent: if `moe` or `depth > 0`, fallback. Otherwise `active_share = 1`, `kv_bytes = 0`.
   - `arch` present: `active_share` (below) must exist, else fallback. If `depth > 0`, `kv_bytes` (below) must exist,
     else fallback. At depth 0, `kv_bytes = 0`.
   - `depth` is rounded to an integer; null, NaN or 0 counts as 0.
   - `size_gib` NaN: fallback.
4. Tier and MdAPE: `seen` = the GPU's `efficiency_term` is not null. Near if seen, Rough if not.
   **MoE rows are always Rough** (`moe` true, any GPU, either route). Their `m` is the top-level `moe_mdape`: the
   v1.1 cv10 MdAPE on the MoE held-out rows (`backtest.cv10.moe.v1_1.mdape`, 0.5297 in the current build).
   Otherwise the MdAPE `m` comes from `backtest`: route `v1.1` uses the `v1_1` column (cv10 for Near, logo for
   Rough); route `fallback` uses the `v1` column (cv10 for Near, logo for Rough).
5. Gate: if `m > 0.35`, return null. The gate does not fall through to another route. **The gate does not apply to
   MoE rows**: they are always shown, as Rough, with the wide interval from `moe_mdape` (above 0.35 by design).
6. Predict (below). If it returns null, the answer is null.
7. Interval: `low = tps / (1 + m)`, `high = tps * (1 + m)`. For MoE rows `m = moe_mdape`.

Why MoE is Rough: the corpus has 72 MoE rows over mixed backends, and the owner's seed is still 40-50% under for
MoE. v1.1 MoE MdAPE is 0.53 (v1 is 0.84 on the same rows), so v1.1 is kept, but the estimate is too noisy to call
Near.

Null, not a fallback, when: the vendor|api key is missing from `vendor_api_means`; `fa` is not `"1"` and not a key of
`model.fa` (`"0"` or `"unknown"`); or the fallback's depth bucket is not in `fallback_v1.depth` (the only buckets
in the fixture are 8192 and 16384, so depth 4096 with no arch is null).

### Prediction

For route `v1.1`:

    active_share, kv_bytes, bpt = v11_terms(...)
    logeff = intercept + log_size_slope * ln(size_gib / reference_size_gib)
    if fa != references.fa:   logeff += model.fa[fa]          # fa is "1", "0", or "unknown" (query fa None)
    if moe:                   logeff += ln(moe_multiplier)
    logeff += va[vendor|api]                                   # va as above; this includes the intercept once
    logeff += gpu_term                                         # 0 if the GPU is unseen
    tps = exp(logeff) * bandwidth_gbs * 1e9 / bpt

For route `fallback`: `predict_physics(fallback_v1, row)`, the v1 formula with `fallback_v1` terms
(`depth` looked up by `depth_b`, `fa` by the same rule, `va` and `gpu` from `fallback_v1`, and a missing `gpu`
entry counts as 0).

### Intervals (v1.1, optional key)

Top-level `intervals` = `{"rule": "tps*exp(q10)..tps*exp(q90)", "tiers": {...}}`. Written by `build_v1_1` only; no other
key changes, and the point estimate does not use it. Absent in packs built before T6: readers must treat it as optional.

Residual `r = ln(actual / predicted)` on the held-out rows that v1.1 predicted. Tiers:

- `dense_seen`, `depth_seen`, `moe_seen`: from the grouped 10-fold held-out rows (`backtest` cv10 rows).
- `dense_unseen`, `depth_unseen`, `moe_unseen`: from the leave-one-GPU-out held-out rows.
- dense = not MoE and KV depth 0; depth = not MoE and depth > 0; moe = MoE row.

Per tier: `n` (residual rows), `q10`, `q25`, `q50`, `q75`, `q90` (quantiles of `r`, 4 decimals), `coverage_n`
(held-out rows counted), `coverage80` and `coverage50` (share of held-out rows inside the q10..q90 and q25..q75 band).
Coverage is out of fold: each fold (seen) or each GPU (unseen) is scored against the quantiles of the other folds
or GPUs in the same tier. A tier with one group only has no coverage (null).

Usable gate: `usable = n >= 60 and 0.72 <= coverage80 <= 0.88`. A tier that is not usable gives no range. The
band for a prediction `tps` is `tps*exp(q10)..tps*exp(q90)`. Real numbers: `docs/model/intervals-report.md`.

Pooled depth tiers (`depth_seen`, `depth_unseen`): when the depth tier alone is not usable, it is replaced by a pooled
tier built from the matching dense tier's out-of-fold residuals plus the depth rows (`dense_seen`+`depth_seen`, or
`dense_unseen`+`depth_unseen`). Its `n`, `q*` and `coverage*` are pooled values. Extra fields on a pooled tier only:
`pooled_from` (the dense tier key), `subset_n` (depth rows in the pool) and `subset_coverage80` (share of those depth
rows inside the pooled q10..q90 band, scored out of fold). Such a tier is usable when
`n >= 60`, `0.72 <= coverage80 <= 0.88` and `subset_coverage80 >= 0.65` (the subset gate is lenient because the subset is
small). Tiers without these fields follow the plain gate above. Readers must ignore unknown fields.
The `intervals.rule` text states both gates.

### Bytes per token

    bpt = active_share * size_gib * 2^30 + kv_bytes

`active_share`:

- no `num_experts`: 1.
- `moe_bytes` with `dense_bytes`, `expert_bytes`, `file_bytes` set and `num_experts_per_tok` and `num_experts` non-zero:
  `min(1, (dense_bytes + expert_bytes * k / n) / file_bytes)`, with `k = num_experts_per_tok`, `n = num_experts`. The share
  is a ratio over the file it was measured on (`file_bytes`), so it is not tied to the query's `model_bytes`; the
  bytes per token then scale it by `size_gib`. This wins over the two rules below.
- `active_params_b` and `params_b` both set: `min(1, active_params_b / params_b)`.
- else, if `num_hidden_layers`, `num_experts`, `num_experts_per_tok`, `hidden_size`, `moe_intermediate_size` and
  `params_b` are all set: `inactive = L * (E - k) * 3 * h * mi / 1e9` (SwiGLU gate, up, down), then
  `clip((params_b - inactive) / params_b, 0, 1)`.
- else null (fallback).

`kv_bytes` (only when depth > 0; null if `head_dim`, `num_key_value_heads` or `num_hidden_layers` is missing):

    per_tok_layer = num_key_value_heads * head_dim * (B(type_k) + B(type_v))
    B(t): f32 4; f16 2; bf16 2; q8_0 34/32; q5_1 24/32; q5_0 22/32; q4_1 20/32; q4_0 18/32; iq4_nl 18/32.
          null or any other string counts as 2 (f16).

    no layer_types_count:     kv = num_hidden_layers * depth * per_tok_layer     (sliding_window ignored)
    with layer_types_count:   kv = per_tok_layer * sum over kinds:
                                 full_attention:    n * depth
                                 sliding_attention: n * min(depth, sliding_window or depth)
                                 any other kind:    0

Units: `size_gib` GiB, `depth` tokens, bytes for `bpt` and `kv_bytes`, `bandwidth_gbs` in GB/s (1e9 bytes),
`tps` tokens per second. `efficiency_mean` and terms are natural logs (see `va`).

### Engine factors

`engine_factors` is optional. It holds the speed of other engines relative to llama.cpp. A reader multiplies its
llama.cpp Q4_K_M prediction by the factor. No other field depends on it.

- `baseline`: engine, version and format of the llama.cpp runs.
- `gpu_ids`: the cards that we measured. A reader applies the factors only to cards of the same chip generation.
- `rows`: one per setup, kind, engine, format and split:
  - `setup`: `one_gpu`, `two_gpus`, or `gpu_ram` (one card, with experts in system RAM).
  - `kind`: `dense` or `moe`. A reader never uses a dense factor for a MoE model, or the reverse.
  - `split`: `layer` or `tensor` on two cards, else null.
  - `baseline_format`: the llama.cpp format of the paired runs. It is `q4_k_m`, or `iq3_s` for the 3-bit 27B on one card.
  - `version` and `models`: the engine version, and the models that the row covers.
  - `tg`: one entry per measured depth, with `depth`, `factor`, `min`, `max` and `n_models`. No entry when a depth was not measured.
  - `pp512`: the same for prompt reading, without `depth`. It can be null.
  - `tg_drafting`: the same as `tg`, for the engine with drafting on against llama.cpp with drafting off. Empty when not measured.

llama.cpp has a row of its own only where it ran with drafting.

`model/airig_model/engine_factors.py` pairs runs of the same sweep, model, setup and depth, and of the same card on
`one_gpu`. The test must match too, but tg128 and tg256 count as one test. On two cards the baseline is the llama.cpp
layer split. It takes the median over the cards for each model, then the geometric mean over the models. `min` and `max`
are the lowest and highest single ratio.

Limits:

- The runs cover one card type (RTX 5060 Ti). Many rows come from one model, as `models` shows.
- A `gpu_ram` factor depends on how much of the model is in RAM. We measured one model on a 16 GB card, with about a
  third of it in RAM. The Rust reader uses the factor only when at least half of the layers are on the card.
- The `gpu_ram` rows have one depth (4096). Another build disturbed the rest of the llama.cpp run with a full card.
- The PC ran two one-card jobs at a time.
- The formats differ, so a factor covers the engine and its format together.
- The one-card Basalt run used our own patch. The official 0.8.0 does not load Qwen3.5 9B.

### Parity file

`crates/rig-pack/tests/parity_v11.json` has the shape `{"pack": {...}, "cases": [...]}`. The file is written by
`cd model && uv run python -m airig_model.export_parity --formula v1.1` (the default run does not touch it). The
`pack` is a fixture with `formula: "v1.1"`, real v1.1 constants and MdAPEs (0.1268, 0.1845, and the v1 values 0.1275,
0.1909 for the fallback), and per-GPU terms that differ from `fallback_v1`, so mixing them fails.

`cases` has 33 items `{name, input, expected}`. `input` is `{query, spec, arch, type_k, type_v}`, with `query.moe`
set. `expected` is `{tps, low, high, tier, route, bytes_per_token, active_share, kv_bytes}` or `null`. `route` is
`cell`, `v1.1` or `fallback`; `bytes_per_token`, `active_share` and `kv_bytes` are null on `cell` and `fallback`.
The fixture pack has `moe_mdape` (0.5297). MoE cases are tier `rough` with `route` `v1.1` or `fallback`.

Cases by path: measured (4: fa 1, fa None, pp on ROCm, canonical name); Near v1.1 (dense depth 0 with and without fa 0 or
pp, ROCm, arch depth 4096 and 16000, sliding window above and below the window, sliding window without layer types,
q8_0 KV); Near fallback (arch absent at depth 8192, head_dim null at depth 8192, the depth bucket absent at 32768 is null); Rough v1.1 (dense
depth 0, arch depth 8192 with Vulkan, null-term GPU); Rough MoE (any GPU, interval from `moe_mdape`: MoE via
`moe_bytes` at depth 0 and 4096, MoE via `moe_bytes` with a different quant file size (2^30 x 20 file), MoE via
`active_params_b`, MoE via expert shape, MoE without arch, MoE with no share source); Rough fallback (arch absent depth 8192);
Near fallback arch-less dense depth 8192 on a 7B row (reads `model.fallback_v1`); null (no spec, unknown
vendor, unknown API, unseen depth level 4096 with no arch, depth bucket 32768).

Tolerance for Rust: 1e-9 relative (Python is exact to 1e-12).
