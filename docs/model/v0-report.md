# airig model v0: build report

Generated 2026-12-16T06:55:44+00:00 by `uv run python -m airig_model build` (model/).
Input: `data/parsed/llamacpp.jsonl`, 7132 rows from 806 comments, sha256 `e84aa8e8994a5cd3`. Pack: `data/pack/pack-v0.json` (936 KiB). Output is generated; do not edit by hand.

## 1. GPU resolution

Rules in order: `dev` names a GPU; exactly one distinct GPU in the comment; several GPUs narrowed to one vendor by the compute API; otherwise unresolved. Backend CPU rows get config `CPU`.

| rule | rows |
|---|---|
| ambiguous | 610 |
| backend_vendor | 152 |
| cpu | 84 |
| llm | 427 |
| mention | 4375 |
| no_mention | 1484 |

- Rows with a GPU or CPU config: 5038 of 7132 (70.6%).
- Unresolved: 2094 rows in 237 comments (kept, for later LLM extraction).
- Multi-GPU rows (device list with several entries): 38, 4 multi-GPU configs such as `2x RX 7900 XTX`.
- Split-mode rows (layer/row/tensor) without a device list, kept as `<GPU> (split, count unknown)`: 110.
- Distinct single GPUs: 174; distinct GPU configs: 182.

## 2. Usable rows and cells

| drop reason | rows |
|---|---|
| no_backend | 300 |
| no_size | 8 |
| unresolved_gpu | 2094 |

- Usable rows: 4730. Outlier rows (outside 1.5 x IQR, cells with n>=4): 154 (marked, excluded from cell stats and from the fit).
- Cells: 2146 (pp: 1117, tg: 1029).

## 3. Top 20 GPUs by comments

| # | GPU | vendor | comments | rows | usable comments |
|---|---|---|---|---|---|
| 1 | RX 7900 XTX | AMD | 42 | 442 | 42 |
| 2 | RX 9070 XT | AMD | 32 | 178 | 32 |
| 3 | GB10 | NVIDIA | 22 | 386 | 22 |
| 4 | Radeon 8060S | AMD | 21 | 117 | 20 |
| 5 | RTX 5090 | NVIDIA | 13 | 84 | 13 |
| 6 | RX 470 | AMD | 13 | 48 | 13 |
| 7 | Arc Pro B70 | Intel | 11 | 161 | 11 |
| 8 | RTX 3060 | NVIDIA | 11 | 60 | 11 |
| 9 | intel-arc-a770-16gb | Intel | 11 | 72 | 11 |
| 10 | M2 | Apple | 10 | 70 | 10 |
| 11 | RX 7800 XT | AMD | 9 | 108 | 9 |
| 12 | A100 | NVIDIA | 8 | 118 | 8 |
| 13 | RX 6900 XT | AMD | 8 | 46 | 8 |
| 14 | RX 7900 XT | AMD | 8 | 52 | 8 |
| 15 | Radeon 890M | AMD | 8 | 56 | 8 |
| 16 | V100 | NVIDIA | 8 | 186 | 8 |
| 17 | Arc A770 | Intel | 6 | 103 | 6 |
| 18 | M1 | Apple | 6 | 30 | 6 |
| 19 | RTX 3090 | NVIDIA | 6 | 232 | 6 |
| 20 | RX 580 | AMD | 6 | 20 | 6 |

## 4. Fitted speed model

log(tps) ~ gpu_config + api + depth bucket + fa + log(size / 3.56 GiB), Huber M-estimate, weights 1/rows-per-comment.

| test | rows | comments | tps at reference (exp intercept) | size slope | residual scale (log) | reference levels |
|---|---|---|---|---|---|---|
| tg | 2213 | 575 | 176.04 | -0.66 | 0.055 | gpu_config=RX 7900 XTX, api=CUDA, depth_b=0, fa=1 |
| pp | 2363 | 570 | 4088.44 | -0.293 | 0.114 | gpu_config=RX 7900 XTX, api=CUDA, depth_b=0, fa=1 |

The tps value is the reference config (most common GPU config, api, depth and fa) at 3.56 GiB. Term-level coefficients are in the pack.

## 5. Backtest

grouped 10-fold by comment (seed 0); held-out rows exclude outliers; MdAPE = median |pred - measured| / measured.

### Regression (fitted model)

| group | held-out rows | coverage | MdAPE | P90 APE |
|---|---|---|---|---|
| overall | 4576 | 83.7% | 17.8% | 94.8% |
| api=CPU | 84 | 100.0% | 54.7% | 122.7% |
| api=CUDA | 1757 | 73.8% | 23.9% | 125.9% |
| api=Metal | 429 | 82.3% | 17.7% | 78.1% |
| api=OpenCL | 6 | 0.0% | - | - |
| api=OpenVINO | 4 | 50.0% | 27.8% | 40.2% |
| api=ROCm | 565 | 93.3% | 10.5% | 48.9% |
| api=SYCL | 363 | 89.5% | 23.2% | 117.9% |
| api=Vulkan | 1368 | 90.8% | 14.8% | 88.8% |
| test_kind=pp | 2363 | 83.7% | 25.9% | 150.4% |
| test_kind=tg | 2213 | 83.6% | 13.1% | 71.6% |

### Reference scaling (llama-7B Q4_0, by size)

| group | held-out rows | coverage | MdAPE | P90 APE |
|---|---|---|---|---|
| overall | 457 | 67.2% | 35.3% | 82.2% |
| api=CPU | 12 | 100.0% | 57.5% | 287.5% |
| api=CUDA | 98 | 49.0% | 75.2% | 81.5% |
| api=Metal | 74 | 13.5% | 15.2% | 48.4% |
| api=ROCm | 28 | 78.6% | 59.7% | 93.1% |
| api=SYCL | 208 | 87.5% | 32.3% | 77.2% |
| api=Vulkan | 37 | 89.2% | 27.7% | 90.2% |
| test_kind=pp | 241 | 66.8% | 62.2% | 80.7% |
| test_kind=tg | 216 | 67.6% | 12.8% | 89.2% |

## 6. Limits of v0

- `dev` values are backend device indexes (`Vulkan1`, `CUDA0`), not GPU names, so the `dev` rule matches no rows; the API narrows vendors instead.
- Model size comes from `size_gib` per row; active parameters of MoE models are not used.
- Reference scaling scales by size for both pp and tg, as the design says; pp is compute-bound, so expect larger errors there.
- The `fa` and depth terms are fitted on whatever settings the comments used; unseen levels are not predicted.
- No uncertainty intervals yet; the backtest errors are the only error measure.
