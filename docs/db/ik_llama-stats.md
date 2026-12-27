# ik_llama.cpp import stats

Source: `docs/sources/ik_llama.md` (9 discussions with parsed rows, 27 fetched). Output of
`arb-import llamacpp --engine ik_llama.cpp data/raw/github data/parsed/ik_llama.jsonl`.
The "Parse" and "GPU resolution" tables below predate the sweep parser; see the sweep section.
Not loaded into the pack or the site yet.

GPU resolution: `model/airig_model/resolve.py` `resolve_gpu_v1` with `Matcher` over
`catalog/gpus.json`, using each row's `backend`, `dev`, `sm` and `hardware_mentions`.

## Sweep tables (llama-sweep-bench), parsed

Each `llama-sweep-bench` data line gives two rows: `pp` (tokens = PP, tps = S_PP) and `tg`
(tokens = TG, tps = S_TG), both at `depth` = N_KV. `bench` = `sweep`. Model comes from the nearest
prose line above the table in the same comment (a token with a parameter count such as `120B`);
`null` otherwise. `backend`, `size_gib` and `ngl` are not taken from prose and stay `null`.
Unmodeled columns (`B`, `T_PP s`, `T_TG s`, `T s`, `S t/s`) go to `extra`.

| metric | before | after |
|---|---:|---:|
| rows | 554 | 6426 |
| tables | 32 | 128 |
| comments with tables | 21 | 67 |
| rows with hardware mention in the comment | 6 | 3530 |
| `sweep_bench_skipped` failures | 96 | 0 (removed) |

Sweep rows: 5872 (2936 data lines x 2). Llama-bench rows: 554, unchanged.

| metric | value |
|---|---:|
| sweep rows with model | 636 (10.8 %) |
| all rows with model | 1009 (llama-bench 373, sweep 636) |
| sweep rows with GPU resolved (`mention`) | 3140 |
| all rows with GPU resolved | 3146 (before: 6) |
| all rows, `cpu` / `no_mention` / `ambiguous` | 339 / 2557 / 384 |

GPU resolution inherits the comment's hardware mentions, so every sweep row of a comment that names
a GPU resolves to it. Model for 5236 sweep rows is `null`: no prose model line with a parameter count.

Failures after the change: `header_missing_column` 6 (was 5; one is a comparison table
whose timing headers carry `(llama.cpp)` / `(ik_llama.cpp)` suffixes), `empty_table` 5 (was 4; inferred:
a sweep header with no data lines), `cell_count` 1, `test_format` 21.

Note: the llama-bench model count (373) differs from the 422 implied by the earlier 132 "no model
cell" figure below. Not investigated; the current file is the reference.

## Parse

| metric | value |
|---|---:|
| files (discussions fetched) | 27 |
| comments (top-level and replies) | 900 |
| comments with parsed tables | 21 |
| tables parsed | 32 |
| rows | 554 |
| rows with build number | 35 |
| rows with hardware mention in the comment | 6 |

Failures (one per failed table, or per row for `test_format` and `tps_format`):

| reason | count |
|---|---:|
| `sweep_bench_skipped` | 96 |
| `test_format` | 21 |
| `header_missing_column` | 5 |
| `empty_table` | 4 |
| `cell_count` | 1 |

`sweep_bench_skipped` is the biggest gap: those tables hold about 2,900 PP/TG data rows that
are not imported.

## GPU resolution

| metric | value |
|---|---:|
| rows, CPU backend (`cpu` rule) | 339 |
| rows, GPU resolved | 6 |
| rows, GPU not resolved (`no_mention`) | 209 |
| rows, GPU resolved, share of all rows | 1.1 % |
| rows, GPU resolved, share of non-CPU rows | 2.8 % |

Resolution rules seen: `cpu` 339, `no_mention` 209, `mention` 6. No `dev` or `ambiguous`
results.

Top GPUs (resolved rows):

| GPU (catalog id) | rows |
|---|---:|
| apple-m1-ultra-128gb | 4 |
| nvidia-rtx-3060-12gb | 2 |

Top models (`model` column, most common first; 132 rows have no model cell):

| model | rows |
|---|---:|
| llama 8B Q8_0 | 25 |
| qwen3moe ?B Q2_K - Medium | 20 |
| gemma3 27B Q4_K - Medium | 14 |
| gemma3 12B Q4_0 | 6 |
| qwen3moe ?B IQ3_K - 3.4325 bpw | 6 |
| Q2_K_R4 | 3 |
| IQ2_K_R4 | 3 |
| qwen3moe 235B.A22B IQ4_XS - 4.25 bpw | 2 |
| qwen3moe ?B IQ4_XS - 4.25 bpw | 2 |
| qwen3moe ?B Q4_K - Medium | 2 |

Rows by discussion: 1028 (422), 1544 (57), 459 (18), 25 (17), 334 (14), 258 (12), 385 (8),
656 (4), 666 (2).

The GPU share is low because most posts name no GPU in the text, and the backend column
alone does not give a card. Resolving the rest needs the `dev` field, which is almost always
empty in these tables.
