# Pack v1 report (generated 2026-12-15T04:08:34+00:00)

Numbers are from 2026-12-15. The current pack is described in `docs/model/intervals-report.md`.

Pack v1 (part a, Python only): GPU mentions resolved to catalog canonical ids, and a bandwidth-normalised tg speed model. Built by `cd model && uv run python -m airig_model build --pack-version 1`. Pack: `data/pack/pack-v1.json` (856291 bytes). v0 output and v0 report are unchanged.

## 1. Resolution

|  | v0 (rule-based names) | v1 (catalog Matcher) |
|---|---|---|
| rows | 7008 | 7008 |
| CPU rows | 84 | 84 |
| non-CPU rows | 6924 | 6924 |
| GPU resolved (non-CPU) | 4499 | 4358 |
| GPU resolved % (non-CPU) | 64.98% | 62.94% |
| distinct GPUs |  | 129 |

v1 resolution rules: ambiguous=695, backend_vendor=118, cpu=84, mention=4240, no_mention=1703, unmatched=168
Multi-GPU rows (v1): 26. Unresolved comments (v1): 308.

## 2. Sanity filters (D19)

Ignored rows never enter cells, fits or backtests. Counts per reason:

| reason | rows |
|---|---|
| tg_over_bandwidth | 39 |
| pp_over_fp16 | 2 |
| total | 41 |

Flags (kept rows): unchecked=2016, moe_unchecked=113

Ten most extreme ignored rows (ceiling ratio):

| reason | kind | tps | size GiB | params B | gpu | bw GB/s | fp16 TF | ratio | source |
|---|---|---|---|---|---|---|---|---|---|
| pp_over_fp16 | pp | 6760.29 | 10.81 | 20.91 | nvidia-rtx-pro-4500-32gb | 896.0 | 54.94 | 5.146 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| tg_over_bandwidth | tg | 22.83 | 12.55 | 6.74 | apple-m1-16gb | 68.25 |  | 4.508 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7921945 |
| pp_over_fp16 | pp | 5812.88 | 10.81 | 20.91 | nvidia-rtx-pro-4500-32gb | 896.0 | 54.94 | 4.425 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| tg_over_bandwidth | tg | 39.6 | 6.67 | 6.74 | apple-m1-16gb | 68.25 |  | 4.155 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7921945 |
| tg_over_bandwidth | tg | 60.4 | 3.56 | 6.74 | apple-m1-16gb | 68.25 |  | 3.383 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7921945 |
| tg_over_bandwidth | tg | 24.31 | 12.55 | 6.74 | apple-m2-24gb | 102.4 |  | 3.199 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7667693 |
| tg_over_bandwidth | tg | 240.75 | 10.81 | 20.91 | nvidia-rtx-pro-4500-32gb | 896.0 | 54.94 | 3.119 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| tg_over_bandwidth | tg | 233.97 | 10.81 | 20.91 | nvidia-rtx-pro-4500-32gb | 896.0 | 54.94 | 3.031 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| tg_over_bandwidth | tg | 41.79 | 6.67 | 6.74 | apple-m2-24gb | 102.4 |  | 2.923 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7664186 |
| tg_over_bandwidth | tg | 40.85 | 6.67 | 6.74 | apple-m2-24gb | 102.4 |  | 2.857 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7667693 |

Ten pp rows nearest the threshold (ratio 4, log distance; both sides, kept and ignored):

| reason | model | tps | size GiB | gpu | fp16 TF | ratio | source |
|---|---|---|---|---|---|---|---|
| pp_over_fp16 | gpt-oss-20b | 5812.88 | 10.81 | nvidia-rtx-pro-4500-32gb | 54.94 | 4.425 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| kept | llama-7b | 3757.32 | 3.56 | nvidia-rtx-3500-ada-12gb | 15.82 | 3.202 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14463481 |
| pp_over_fp16 | gpt-oss-20b | 6760.29 | 10.81 | nvidia-rtx-pro-4500-32gb | 54.94 | 5.146 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| kept | llama-7b | 26840.74 | 3.56 | nvidia-rtx-pro-6000-96gb | 126.0 | 2.872 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-16420189 |
| kept | llama-7b | 3353.26 | 3.56 | nvidia-rtx-3500-ada-12gb | 15.82 | 2.857 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14463481 |
| kept | llama-7b | 26467.24 | 3.56 | nvidia-rtx-pro-6000-96gb | 126.0 | 2.832 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-16420189 |
| kept | llama-7b | 2250.14 | 3.56 | nvidia-rtx-2000-ada-16gb | 12.0 | 2.528 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14033569 |
| kept | llama-7b | 2237.16 | 3.56 | nvidia-rtx-2000-ada-16gb | 12.0 | 2.513 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14033569 |
| kept | llama-7b | 1245.35 | 3.56 | nvidia-rtx-a1000-8gb | 6.737 | 2.492 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-19601067 |
| kept | llama-7b | 1513.67 | 3.56 | intel-arc-a380-6gb | 8.192 | 2.491 | https://github.com/ggml-org/llama.cpp/discussions/23313#discussioncomment-17288632 |

All 39 tg_over_bandwidth rows, by GPU then model (ratio = tps x bytes / bandwidth):

| gpu | model | tps | size GiB | bw GB/s | ratio | source |
|---|---|---|---|---|---|---|
| amd-rx-7900-xtx-24gb | gemma4-31b | 32.35 | 30.38 | 960.0 | 1.099 | https://github.com/ggml-org/llama.cpp/discussions/15021#discussioncomment-18122692 |
| amd-rx-7900-xtx-24gb | llama-7b | 310.91 | 3.56 | 960.0 | 1.238 | https://github.com/ggml-org/llama.cpp/discussions/15021#discussioncomment-16217730 |
| amd-rx-7900-xtx-24gb | llama-7b | 308.88 | 3.56 | 960.0 | 1.23 | https://github.com/ggml-org/llama.cpp/discussions/15021#discussioncomment-16217730 |
| amd-rx-7900-xtx-24gb | llama-7b | 298.5 | 3.56 | 960.0 | 1.189 | https://github.com/ggml-org/llama.cpp/discussions/15021#discussioncomment-16218055 |
| amd-rx-7900-xtx-24gb | llama-7b | 278.22 | 3.56 | 960.0 | 1.108 | https://github.com/ggml-org/llama.cpp/discussions/15021#discussioncomment-16218055 |
| apple-m1-16gb | llama-7b | 22.83 | 12.55 | 68.25 | 4.508 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7921945 |
| apple-m1-16gb | llama-7b | 39.6 | 6.67 | 68.25 | 4.155 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7921945 |
| apple-m1-16gb | llama-7b | 60.4 | 3.56 | 68.25 | 3.383 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7921945 |
| apple-m2-24gb | llama-7b | 24.31 | 12.55 | 102.4 | 3.199 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7667693 |
| apple-m2-24gb | llama-7b | 41.79 | 6.67 | 102.4 | 2.923 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7664186 |
| apple-m2-24gb | llama-7b | 40.85 | 6.67 | 102.4 | 2.857 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7667693 |
| apple-m2-24gb | llama-7b | 64.55 | 3.56 | 102.4 | 2.41 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7664186 |
| apple-m2-24gb | llama-7b | 63.29 | 3.56 | 102.4 | 2.363 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-7667693 |
| nvidia-m40-24gb | gpt-oss-20b | 46.99 | 10.81 | 288.0 | 1.894 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-15012301 |
| nvidia-m40-24gb | gpt-oss-20b | 44.32 | 10.81 | 288.0 | 1.786 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-15012301 |
| nvidia-rtx-3090-24gb | qwen35-27b | 77.24 | 18.46 | 936.2 | 1.635 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 77.01 | 18.46 | 936.2 | 1.63 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 76.99 | 18.46 | 936.2 | 1.63 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 76.89 | 18.46 | 936.2 | 1.628 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.98 | 18.46 | 936.2 | 1.609 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.82 | 18.46 | 936.2 | 1.605 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.76 | 18.46 | 936.2 | 1.604 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.34 | 18.46 | 936.2 | 1.595 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.2 | 18.46 | 936.2 | 1.592 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.18 | 18.46 | 936.2 | 1.592 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.12 | 18.46 | 936.2 | 1.59 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 75.02 | 18.46 | 936.2 | 1.588 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 74.88 | 18.46 | 936.2 | 1.585 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 74.76 | 18.46 | 936.2 | 1.583 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 74.75 | 18.46 | 936.2 | 1.583 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 74.61 | 18.46 | 936.2 | 1.58 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 74.48 | 18.46 | 936.2 | 1.577 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-3090-24gb | qwen35-27b | 74.4 | 18.46 | 936.2 | 1.575 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-18332268 |
| nvidia-rtx-4000-ada-20gb | llama-7b | 35.42 | 12.55 | 360.0 | 1.326 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-8196421 |
| nvidia-rtx-4000-ada-20gb | llama-7b | 50.75 | 6.67 | 360.0 | 1.01 | https://github.com/ggml-org/llama.cpp/discussions/4167#discussioncomment-8196421 |
| nvidia-rtx-4070-ti-12gb | llama-7b | 132.85 | 3.56 | 504.2 | 1.007 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-13964341 |
| nvidia-rtx-4070-ti-12gb | llama-7b | 132.26 | 3.56 | 504.2 | 1.003 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-13964341 |
| nvidia-rtx-pro-4500-32gb | gpt-oss-20b | 240.75 | 10.81 | 896.0 | 3.119 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |
| nvidia-rtx-pro-4500-32gb | gpt-oss-20b | 233.97 | 10.81 | 896.0 | 3.031 | https://github.com/ggml-org/llama.cpp/discussions/15013#discussioncomment-14964129 |

## 3. Fit

tg dense single-GPU rows passing filters: 1863; dropped for no catalog bandwidth: 134; fitted rows: 1595, GPUs: 120, comments: 411. Intercept -0.581, log-size slope 0.039 (reference 3.56 GiB), ridge lambda_gpu 0.3, lambda_va 1.0, residual sd (log) 0.219.

Depth and fa effects (log, vs reference): depth 16384: -0.172, depth 4096: -0.047, depth 8192: -0.451; fa 0: -0.017, fa unknown: -0.043

## 4. Efficiency distribution per vendor|api (tg, fit rows)

efficiency = tps x bytes / (bandwidth x 1e9). Median and IQR across rows.

| vendor|api | rows | GPUs | median | p25 | p75 |
|---|---|---|---|---|---|
| nvidia|CUDA | 545 | 58 | 0.635 | 0.546 | 0.739 |
| amd|Vulkan | 340 | 22 | 0.668 | 0.577 | 0.752 |
| amd|ROCm | 222 | 18 | 0.575 | 0.510 | 0.651 |
| apple|Metal | 194 | 25 | 0.768 | 0.677 | 0.820 |
| intel|SYCL | 131 | 7 | 0.661 | 0.374 | 0.764 |
| nvidia|Vulkan | 112 | 27 | 0.547 | 0.265 | 0.655 |
| intel|Vulkan | 24 | 6 | 0.349 | 0.316 | 0.552 |
| apple|Vulkan | 20 | 8 | 0.503 | 0.380 | 0.654 |
| amd|Metal | 3 | 1 | 0.734 | 0.726 | 0.735 |
| intel|OpenCL | 2 | 1 | 0.292 | 0.285 | 0.298 |
| apple|ROCm | 1 | 1 | 0.801 | 0.801 | 0.801 |
| intel|OpenVINO | 1 | 1 | 0.395 | 0.395 | 0.395 |

## 5. Backtest (tg, dense, single-GPU, outliers excluded)

tg, dense, single-GPU, outliers excluded; grouped 10-fold by comment (seed 0); 10-fold lambda_gpu chosen by nested grouped CV on each training fold; leave-one-GPU-out uses lambda_gpu 0.3 and has no v0 column (n/a); MdAPE = median |pred - tps| / tps; large = size > 10 GiB.

| setting | model | held-out rows | predicted | coverage | MdAPE | p90 APE |
|---|---|---|---|---|---|---|
| 10-fold by comment, all | v0 regression | 1595 | 1374 | 86.1% | 9.1% | 36.1% |
| 10-fold by comment, all | v1 physics | 1595 | 1574 | 98.7% | 11.7% | 38.4% |
| 10-fold, size > 10 GiB | v0 regression | 153 | 137 | 89.5% | 4.2% | 32.0% |
| 10-fold, size > 10 GiB | v1 physics | 153 | 150 | 98.0% | 11.4% | 33.3% |
| leave-one-GPU-out, all | v0 regression | 1595 | n/a | n/a | n/a | n/a |
| leave-one-GPU-out, all | v1 physics | 1595 | 1576 | 98.8% | 18.3% | 67.2% |
| leave-one-GPU-out, size > 10 GiB | v0 regression | 153 | n/a | n/a | n/a | n/a |
| leave-one-GPU-out, size > 10 GiB | v1 physics | 153 | 151 | 98.7% | 24.8% | 34.5% |

v0 cannot predict an unseen gpu_config (coverage 0 by construction). lambda_gpu is chosen by nested grouped CV; fixed-lambda 10-fold MdAPE by lambda_gpu: 0.01: 12.3%, 0.03: 12.3%, 0.1: 12.1%, 0.3: 11.7%, 1.0: 12.1%, 3.0: 12.6%, 10.0: 14.2%, 30.0: 15.5%, 100.0: 16.2%.

## 6. Predicted tg for RTX 5060 Ti

CUDA, depth 0, fa on, tg128. Catalog bandwidth 448 GB/s. Bare "RTX 5060 Ti" maps to the 16 GB entry (Matcher default: largest memory). The 8 GB entry is shown for comparison.

| variant | model GiB | GPU term | v1 tg tps | v0 tg tps |
|---|---|---|---|---|
| 8 GB | 3.56 | unseen (vendor|api mean) | 69.8 | n/a (unseen config) |
| 8 GB | 9.0 | unseen (vendor|api mean) | 28.6 | n/a (unseen config) |
| 8 GB | 19.8 | unseen (vendor|api mean) | 13.4 | n/a (unseen config) |
| 16 GB | 3.56 | seen | 88.1 | 90.5 |
| 16 GB | 9.0 | seen | 36.1 | 40.1 |
| 16 GB | 19.8 | seen | 16.9 | 20.1 |

## 7. Notes

- MoE rows are excluded from the physics fit (active parameters are not in the row) and flagged.
- Multi-GPU rows are excluded from the fit (one bandwidth does not describe a split run); they stay in cells.
- The v0 comparison refits the v0 regression on the same rows; the shipped v0 backtest is in data/pack/pack-v0.json.
- Seed rows (data/seed/2026-12-15-llm.jsonl, status ok only, 140 rows) are ingested as one comment group (SEED-2026-12-15-llm), so they carry the weight of one comment in the fit and form one fold. Single-GPU seed rows (gpu0, gpu1) enter the fit and the cells; split rows enter the cells only as `2x <gpu>`. A cell is one median over both GPU indices. Seed build numbers are local build counts (llama.cpp build 30, commit 969d733) and no corpus row carries that commit, so seed rows have no build number and an unknown era. The MoE flag for seed rows comes from catalog/models.json (num_experts), not MOE_RE.
- Before seed ingest (commit 783cd5c): 10-fold by comment, all: v1 physics MdAPE 11.9% on 1558 rows; leave-one-GPU-out 18.3% on 1558 rows. The formula is unchanged; only the rows changed.
- Unseen-GPU prediction multiplies the vendor|api mean by the depth, fa and size terms, so it is not a bare mean.


## 8. Seed check (5060 Ti 16 GB, CUDA, depth 0, tg128)

Measured = pack cell (median over gpu0 and gpu1, plus any corpus rows with the same key). In-fit = physics prediction from the model fitted with the seed rows. Held-out = physics prediction from a refit without the seed rows. Physics prediction does not use the cell. MoE rows have no physics prediction yet (MoE term is a later step).

| model | quant | class | seed rows | Measured tg128 (cell) | cell rows | physics in-fit | physics held-out | held-out vs Measured % |
|---|---|---|---|---|---|---|---|---|
| gemma3-12b | Q4_K_M | dense | 2 | 45.3 | 2 | 47.3 | 47.4 | 4.6 |
| gpt-oss-20b | Q4_K_M | MoE | 2 | 114.7 | 2 | n/a (MoE) | n/a (MoE) |  |
| llama-13b | Q4_K_M | dense | 2 | 25.9 | 2 | 24.7 | 24.8 | -4.2 |
| llama-8b | Q4_K_M | dense | 2 | 74.2 | 2 | 69.1 | 69.3 | -6.7 |
| qwen3-14b | Q4_K_M | dense | 2 | 39.8 | 2 | 38.7 | 38.7 | -2.6 |
| qwen3-8b | Q4_K_M | dense | 2 | 72.3 | 2 | 67.7 | 67.8 | -6.1 |
| qwen3-8b | Q8_0 | dense | 2 | 44.5 | 2 | 39.9 | 40.0 | -10.1 |

<!-- v1.1 start -->
## 9. v1.1 (MoE active share, depth KV bytes, MoE multiplier)

v1.1 is the same physics as v1 with two changes. Bytes per token use the active share of the weights (MoE expert shape) and the KV bytes of the arch at the row depth. MoE rows get one multiplier. Rows without a resolved arch use the embedded v1 block. Pack: `data/pack/pack-v1.1.json` (version v1, formula v1.1, generated 2026-12-15T04:47:46+00:00). v1 output is unchanged.

### 9.1 Backtest (tg128, single-GPU, outliers excluded)

tg, single-GPU, outliers excluded, usable; grouped 10-fold by comment (seed 0), lambda_gpu chosen by nested grouped CV in each training fold; leave-one-GPU-out uses the full-data lambda_gpu of each model. Both models are scored on the same held-out rows; v1 is fitted on dense rows only and has no MoE term. MdAPE = median |pred - tps| / tps; p90 = 90th percentile APE; coverage = share of held-out rows a model predicts.. Held-out rows: 1661. Scored on each model's own predictable rows; coverage is the share of held-out rows each model can predict.

| setting | subset | held-out rows | v1 MdAPE | v1 p90 | v1 coverage | v1.1 MdAPE | v1.1 p90 | v1.1 coverage |
|---|---|---|---|---|---|---|---|---|
| 10-fold by comment | all | 1661 | 12.8% | 49.4% | 98.4% | 12.8% | 47.8% | 99.2% |
| 10-fold by comment | dense depth0 | 1567 | 12.4% | 39.0% | 99.7% | 12.3% | 38.8% | 99.7% |
| 10-fold by comment | depth>0 | 38 | 19.7% | 93.2% | 44.7% | 10.7% | 52.2% | 78.9% |
| 10-fold by comment | MoE | 72 | 83.9% | 90.5% | 81.9% | 53.0% | 54.8% | 86.1% |
| 10-fold by comment | > 10 GiB | 223 | 17.9% | 85.5% | 94.2% | 16.4% | 53.3% | 95.5% |
| leave-one-GPU-out | all | 1661 | 19.1% | 85.2% | 98.2% | 18.9% | 68.1% | 99.0% |
| leave-one-GPU-out | dense depth0 | 1567 | 18.4% | 67.2% | 99.6% | 18.2% | 68.9% | 99.6% |
| leave-one-GPU-out | depth>0 | 38 | 17.9% | 94.9% | 44.7% | 25.4% | 60.6% | 78.9% |
| leave-one-GPU-out | MoE | 72 | 85.2% | 86.8% | 81.9% | 53.4% | 62.5% | 86.1% |
| leave-one-GPU-out | > 10 GiB | 223 | 31.6% | 85.3% | 94.2% | 26.5% | 57.7% | 95.5% |

Same-rows comparison for depth>0 (both models predicted, n=17): 10-fold v1 19.7% vs v1.1 11.3%; leave-one-GPU-out v1 17.9% vs v1.1 26.0%. v1.1 is worse on the leave-one-GPU-out depth>0 rows.

### 9.2 MoE multiplier

The MoE multiplier is 0.441 (log space, applied to MoE rows only). The grouped check gives a global multiplier of 0.441 on the 72 MoE rows (62 predicted): MdAPE 53.0%.

There is no per-family term. In grouped CV a per-family multiplier gives MdAPE 77.4% against 53.0% for the global one (62 rows, 4 families: qwen35moe 42, gpt-oss 26, glm4moe 2, qwen3moe 2). The in-sample family multipliers differ (glm4moe 0.33, gpt-oss 1.82, qwen35moe 1.68, qwen3moe 0.99), but grouped CV says the per-family fit hurts, so it is not shipped.

### 9.3 Seed checks (RTX 5060 Ti 16 GB, CUDA, fa on, tg128)

Measured is the median of the two single-GPU indices (or the split run). In-fit is the v1.1 refit with the seed rows. Held-out is the refit without the seed comment group. The pack lambda_gpu is used for both. The in-fit refit reproduces the pack intercept.

| case | depth | measured tg128 (tps) | physics in-fit | physics held-out | held-out vs measured |
|---|---|---|---|---|---|
| qwen3-8b Q4_K_M | 0 | 72.3 | 70.0 | 68.4 | -5.3% |
| qwen3-8b Q4_K_M | 4096 | 63.4 | 62.5 | 61.1 | -3.6% |
| qwen3-8b Q4_K_M | 16384 | 47.4 | 47.3 | 46.2 | -2.5% |
| gemma-3-12b Q4_K_M | 0 | 45.3 | 49.4 | 48.4 | +6.8% |
| gemma-3-12b Q4_K_M | 4096 | 42.3 | 45.6 | 44.7 | +5.6% |
| gemma-3-12b Q4_K_M | 16384 | 38.9 | 41.4 | 40.5 | +4.1% |
| gpt-oss-20b Q4_K_M | 0 | 114.7 | 60.7 | 58.1 | -49.3% |
| gpt-oss-20b Q4_K_M | 4096 | 107.4 | 58.4 | 56.0 | -47.9% |
| gpt-oss-20b Q4_K_M | 16384 | 101.6 | 52.7 | 50.5 | -50.3% |
| qwen3-30b-a3b split vs 0.9 x single | 0 | 117.0 | 72.7 | 69.8 | -40.3% |
| qwen3-30b-a3b split vs 0.9 x single | 4096 | 88.2 | 61.0 | 58.5 | -33.6% |
| qwen3-30b-a3b split vs 0.9 x single | 16384 | 75.3 | 41.1 | 39.4 | -47.6% |

- qwen3-8b Q4_K_M is within about 5% at all three depths. gemma-3-12b Q4_K_M is over by 4 to 7%.
- gpt-oss-20b on one GPU is under-predicted by about 50% at all depths, in-fit and held-out. This is the active share bias (header share 0.233; the expert-shape fallback was 0.201) and is open.
- The qwen3-30b-a3b split rows are under-predicted by 34 to 48% against 0.9 x the single-GPU prediction. The split runs are measured higher than that base. The 60 split seed rows are dropped as unresolved_gpu in the v1.1 frame, so they are not in the cells.
- The MoE misses are the same sign in-fit and held-out, so the seed group is not what causes them.

### 9.4 Known gaps

- llama-2-7b: arch skipped (gated), so its rows take the v1 fallback.
- gpt-oss active share 0.233 (header) still biases MoE predictions low (see 9.3).
- Leave-one-GPU-out depth>0 is worse for v1.1 (n=17 both-scored rows, see 9.1).
- MoE held-out MdAPE is 53% (10-fold) and 53% (LOGO), up from 39% and 38% with the expert-shape share (see 9.6).

### 9.5 Recommendation

v1.1 replaces v1 as default once the Rust reader passes parity.

Open before the switch: the MoE seed checks in 9.3 are off by about half, so the MoE term needs a decision first.

### 9.6 MoE bytes (GGUF header split, commit ab75353)

Dense bytes are the non-expert tensors (attention, router, shared experts, token_embd, output) at their stored quant. Expert bytes are the `_exps` tensors. token_embd stays in dense bytes, following the dense convention (bpt = file bytes). Active share = (dense + expert x k/n) / file bytes. The old share is active_params / params, else the expert-shape fallback.

Catalog split, Q4_K_M (GiB; `catalog/models.json` moe_bytes):

| model | dense | expert | file | k/n | share (header) | share (old) |
|---|---|---|---|---|---|---|
| gemma-4-26B-A4B-it | 2.40 | 13.37 | 15.78 | -/128 | 0.155 | 0.155 |
| granite-4.0-h-small | 2.90 | 15.33 | 18.23 | 10/72 | 0.276 | 0.273 |
| Mistral-Small-4-119B | 2.91 | 65.78 | 68.70 | 4/128 | 0.072 | 0.059 |
| gpt-oss-120b | 1.57 | 56.88 | 58.46 | 4/128 | 0.057 | 0.049 |
| gpt-oss-20b | 1.33 | 9.48 | 10.83 | 4/32 | 0.233 | 0.201 |
| Qwen3-235B-A22B | 4.52 | 127.86 | 132.39 | 8/128 | 0.095 | 0.094 |
| Qwen3-30B-A3B (and -Instruct-2507, Coder) | 0.93 | 16.35 | 17.28 | 8/128 | 0.113 | 0.098 |
| Qwen3-Next-80B-A3B | 1.58 | 43.59 | 45.17 | 10/512 | 0.054 | 0.037 |
| Qwen3.5-35B-A3B (and 3.6) | 2.37 | 18.12 | 20.50 | 8/256 | 0.143 | 0.083 |
| GLM-4.5-Air | 4.96 | 62.99 | 67.96 | 8/128 | 0.131 | 0.135 |
| GLM-4.7-Flash | 1.43 | 15.62 | 17.05 | 4/64 | 0.141 | 0.148 |

Multiplier: 0.322 (expert-shape shares) to 0.441 (header shares). Grouped 10-fold MoE MdAPE 38.8% to 53.0%; leave-one-GPU-out 37.7% to 53.4%.

Seed checks, held-out error vs measured (old share, then header share):

| case | depth | old | new |
|---|---|---|---|
| qwen3-8b Q4_K_M | 0 | -4.8% | -5.3% |
| qwen3-8b Q4_K_M | 16384 | -2.1% | -2.5% |
| gemma-3-12b Q4_K_M | 0 | +8.1% | +6.8% |
| gemma-3-12b Q4_K_M | 16384 | +5.4% | +4.1% |
| gpt-oss-20b Q4_K_M | 0 | -56.3% | -49.3% |
| gpt-oss-20b Q4_K_M | 4096 | -55.3% | -47.9% |
| gpt-oss-20b Q4_K_M | 16384 | -58.0% | -50.3% |
| qwen3-30b-a3b split vs 0.9 x single | 0 | -48.6% | -40.3% |
| qwen3-30b-a3b split vs 0.9 x single | 4096 | -44.1% | -33.6% |
| qwen3-30b-a3b split vs 0.9 x single | 16384 | -57.6% | -47.6% |

In-fit and held-out predictions differ by 2 to 4% at every depth, so the seed group is still not the cause. The qwen3-8b dense control (depth 0) moves from -4.8% to -5.3%; its bytes are dense, so the move comes from the refit.

Grouped 10-fold MoE breakdown (62 predicted rows, p11 global multiplier, MdAPE, old then new):

| api | n | old | new |
|---|---|---|---|
| CUDA | 44 | 38.7% | 53.0% |
| ROCm/HIP | 11 | 57.0% | 51.9% |
| SYCL | 4 | 205.3% | 140.5% |
| Vulkan | 3 | 433.9% | 265.7% |
| Metal | 0 | - | - |
| CPU | 0 | - | - |

| family | n | old | new |
|---|---|---|---|
| qwen35moe | 42 | 38.7% | 53.0% |
| gpt-oss | 16 | 57.1% | 50.7% |
| glm4moe | 2 | 177.4% | 294.8% |
| qwen3moe | 2 | 11.1% | 2.4% |

Worst 10 MoE rows (new, all over-predicted):

| gpu | api | model | measured tg | predicted | APE |
|---|---|---|---|---|---|
| amd-rx-7900-xtx-24gb | Vulkan | glm4moe-106b-a12b | 10.35 | 49.1 | 374% |
| amd-rx-6700-xt-12gb | Vulkan | qwen35moe-35b-a3b | 9.99 | 36.53 | 266% |
| amd-rx-6700-xt-12gb | Vulkan | qwen35moe-35b-a3b | 9.99 | 36.22 | 263% |
| intel-arc-pro-b70-32gb | SYCL | qwen35moe-35b-a3b | 23.08 | 81.23 | 252% |
| intel-arc-pro-b70-32gb | SYCL | qwen35moe-35b-a3b | 24.33 | 81.95 | 237% |
| amd-rx-7900-xtx-24gb | ROCm | glm4moe-106b-a12b | 13.61 | 42.9 | 215% |
| nvidia-rtx-5060-ti-16gb | CUDA | gpt-oss-20b | 107.34 | 48.43 | 55% |
| nvidia-rtx-5060-ti-16gb | CUDA | gpt-oss-20b | 120.58 | 55.7 | 54% |
| amd-radeon-8060s | ROCm | gpt-oss-120b | 47.49 | 22.19 | 53% |
| nvidia-rtx-3090-24gb | CUDA | qwen35moe-35b-a3b | 148.79 | 69.54 | 53% |

Reading (agent): the header shares raise gpt-oss toward its measured speed, but they raise qwen35moe more (0.083 to 0.143), and that is 42 of the 62 CV rows, so the pooled multiplier moves up and the CUDA MdAPE gets worse. The worst rows are non-CUDA qwen35moe and glm4moe, over-predicted 2 to 4.7 times, which the one global multiplier does not cover.

Decision (lead): keep the GGUF-header MoE bytes (MoE MdAPE 53% vs 84% under v1). MoE predictions are Rough, never Near, with the interval from `moe_mdape` (0.5297); the 35% gate does not apply to them. `build --pack-version 1` now writes `data/pack/pack-v1.1.json` by default; `pack-v1.json` is kept as is (sha256 cec62e1d…).

<!-- v1.1 end -->
