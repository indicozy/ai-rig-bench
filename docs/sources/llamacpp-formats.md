# llama.cpp GitHub benchmark discussions: comment formats

Raw comments are fetched with `tools/fetch-gh-discussions.sh OWNER/REPO NUMBER...` into
`data/raw/github/<repo>-<number>.jsonl` (gitignored; one object per comment or reply with
`id, url, parent_id, author, createdAt, updatedAt, body`). This doc records only metadata
and structure, no quoted post text.

Counts: "top" = top-level comments (equals the API `comments.totalCount`, verified for every
discussion); "objects" = top-level comments plus replies. Dates are the first and last
`createdAt` seen in the fetched objects. Fetched 2026-12-15.

## Discussions fetched

| # | Title | URL | Top | Objects | Date range | Authors |
|---|-------|-----|----:|--------:|-----------|--------:|
| 4167 | Performance of llama.cpp on Apple Silicon M-series | https://github.com/ggml-org/llama.cpp/discussions/4167 | 99 | 287 | 2023-11-22 .. 2026-12-12 | 122 |
| 4508 | Performance of llama.cpp on Apple Silicon A-series | https://github.com/ggml-org/llama.cpp/discussions/4508 | 21 | 60 | 2023-12-17 .. 2025-12-22 | 31 |
| 8273 | Performance of llama.cpp on Snapdragon X Elite/Plus | https://github.com/ggml-org/llama.cpp/discussions/8273 | 19 | 136 | 2024-07-23 .. 2026-05-11 | 26 |
| 10879 | Performance of llama.cpp with Vulkan | https://github.com/ggml-org/llama.cpp/discussions/10879 | 329 | 818 | 2024-12-18 .. 2026-12-09 | 180 |
| 14356 | Performance of llama.cpp on Android device | https://github.com/ggml-org/llama.cpp/discussions/14356 | 2 | 4 | 2025-07-08 .. 2025-07-12 | 2 |
| 14640 | Performance of llama.cpp on AMD GPU (MI300X) | https://github.com/ggml-org/llama.cpp/discussions/14640 | 1 | 2 | 2025-07-16 .. 2025-08-01 | 1 |
| 15013 | Performance of llama.cpp on Nvidia CUDA | https://github.com/ggml-org/llama.cpp/discussions/15013 | 137 | 243 | 2025-08-01 .. 2026-12-14 | 90 |
| 15021 | Performance of llama.cpp on AMD ROCm (HIP) | https://github.com/ggml-org/llama.cpp/discussions/15021 | 81 | 221 | 2025-08-01 .. 2026-12-07 | 77 |
| 16578 | Performance of llama.cpp on NVIDIA DGX Spark | https://github.com/ggml-org/llama.cpp/discussions/16578 | 32 | 151 | 2025-10-14 .. 2026-03-31 | 41 |
| 18005 | Performance of llama.cpp on NVIDIA Grace Hopper GH200 (+optimizations) | https://github.com/ggml-org/llama.cpp/discussions/18005 | 3 | 9 | 2025-12-14 .. 2025-12-30 | 6 |
| 23313 | Performance of llama.cpp on Intel GPU with SYCL backend | https://github.com/ggml-org/llama.cpp/discussions/23313 | 41 | 144 | 2026-05-21 .. 2026-11-24 | 35 |
| 30069 | Performance of llama.cpp on Arm CPUs | https://github.com/ggml-org/llama.cpp/discussions/30069 | 1 | 2 | 2026-10-07 .. 2026-10-07 | 2 |

Totals: 766 top-level comments, 2077 objects (1311 replies).

Not fetched (seen in search, judged not hardware result collections): #29460 "llama-bench"
(2 comments), #20421 (single Nemotron 3 thread), #27111 (CPU slowdown report), #16250
(SoC analysis), #18030 (batch-mode thread, 2 comments; could be added if wanted).

Search note: `gh api graphql` discussion search with `in:title` and the phrase
"Performance of llama.cpp" returned the list above. The search is fuzzy, so titles were
checked individually by number.

## Format survey

Shares are per object (top-level plus replies), counted with regexes over all 2077 objects.
Treat them as approximate.

- **llama-bench markdown table**: about 40% of objects (about 820 of 2077). Almost all come
  from CUDA, Vulkan, ROCm and Apple threads. Most are the default `llama-bench` table, often
  pasted with the `-p/-n` tests as separate rows.
- **Build line**: about 32% of objects (about 670). Usually `build: <short hash> (<build number>)`
  or `build <hash> (<number>)`, pasted under the table or in the log header.
- **Raw log lines**: a `ggml_`/`llama_` prefix regex hits about 32% of objects, but most of those
  are inside pasted tables or build blocks. Standalone log dumps (for example `ggml_cuda_init: found N
  CUDA devices` with device names and compute capability) are less common; not measured separately.
- **Screenshots or images**: about 2% (46 objects, markdown images or user-attachment links).
  Their numbers are not machine-readable, so such posts need manual handling or are skipped.
- **Free text only**: the rest. Common in the Apple, Snapdragon, Android, GH200, MI300X and
  Arm CPU threads, where the numbers are usually in prose ("pp512 ~150, tg128 ~30").
- **Batched-bench table**: rare (16578 only, 3 objects). Columns are PP, TG, B, N_KV, T_PP s,
  S_PP t/s, T_TG s, S_TG t/s.

Hardware and engine fields that show up in prose: GPU or SoC name (RTX/GTX, RX/Radeon, MI300X,
Apple M-series or A-series chip, Adreno/Snapdragon, Intel Arc or iGPU), backend name (CUDA,
Vulkan, ROCm/HIP, Metal, SYCL, CPU), OS or driver, RAM, build hash, model and quant name, and
flags such as `-ngl`, `-fa`, `-t`/threads, `-ub`, `-ctk/-ctv`, `-ncmoe`. Context depth (`d=`/
depth) is also common in newer posts. Usually they are not in a fixed key-value shape.

Column headers vary by thread and llama.cpp version. Recurring variants (counts are
table header rows across all fetched threads):

- `model | size | params | backend | ngl | threads | sm | test | t/s` (about 500 header rows across all threads)
- same plus `fa` (about 130) or `fa | dev` (about 50)
- `model | size | params | backend | threads | test | t/s` (older builds with no `ngl`)
- wider variants adding `n_ubatch`, `mmap`, `type_k | type_v`, `main_gpu`, `sm`

`test` values are `pp<N>` (prompt processing) and `tg<N>` (token generation). The `t/s`
cell is `mean ± stddev`.

## Short structure examples (paraphrased, numbers only)

1. Standard llama-bench table, one model, two test rows:
   `model | size | params | backend | ngl | threads | sm | test | t/s`, then `pp512` and
   `tg128` rows with a mean ± stddev in t/s.
2. Tuning-flag variant: the same table with `fa`, `n_ubatch`, or `type_k | type_v` columns added,
   so one post sweeps several configs.
3. Build stamp: a line `build: <short hash> (<number>)` below the table, sometimes without the colon.
4. Batched-bench table (16578 only): `PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s`
   with one row per batch/context setting.
5. Free-text post: a hardware sentence ("RTX-class card, Vulkan backend, ~N t/s prompt,
   ~N t/s gen"), a pasted device line from the log, and sometimes a screenshot instead of a table.

## Parser notes

- Find table headers by a header row followed by a `|---|` separator row. Parse `t/s` as
  `mean ± stddev`.
- Keep the `build:` line with the table it sits under, since builds differ across posts.
- Prose hardware fields need a regex or manual pass. They are not in a fixed structure.
- Screenshot-only posts have no parseable numbers.
