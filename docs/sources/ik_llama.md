# ik_llama.cpp discussions: llama-bench sources

Repo: `ikawrakow/ik_llama.cpp`. Fetched with `tools/fetch-gh-discussions.sh ikawrakow/ik_llama.cpp <n>...`
into `data/raw/github/ik_llama.cpp-<n>.jsonl`. Parsed with
`arb-import llamacpp --engine ik_llama.cpp data/raw/github data/parsed/ik_llama.jsonl`.
Raw and parsed files are under the gitignored `data/`.

## How the discussions were chosen

1. GraphQL `search(type: DISCUSSION)` on the repo, three queries:
   - `"llama-bench" pp512 t/s`: 18 hits.
   - `sweep-bench`: 43 hits (broad; includes many non-bench threads).
   - `"| model" "t/s"`: 106 hits (too broad, not used for selection).
2. Seeds from `research/12-scout-engines-b.md`: #1544, #1028, #2213, #164.
3. Candidate set: 27 discussions with a `t/s` or `N_KV` table in the title or in the search hits.
   Fetched in full (top-level comments and replies, count-checked by the script).
4. Kept for the stats: discussions where the parser produced at least one row. Nine qualify.

Fetched with zero parsed rows (18): 164, 223, 286, 357, 477, 632, 646, 1043, 1247, 1380,
1434, 1621, 1737, 2143, 2213, 2615, 3143, 399. Most hold only `llama-sweep-bench` tables or
speed-only prose. The raw files stay in `data/raw/github/`.

Parsed-row discussions (9):

| discussion | topic (short) | rows |
|---:|---|---:|
| 1028 | ik_llama.cpp vs ZenDNN | 422 |
| 1544 | Speed benchmarks of various LLMs | 57 |
| 459 | qwen3 metrics on ancient hardware | 18 |
| 25 | CPU prompt processing speed for large contexts | 17 |
| 334 | iq4_ks on gemma-3-27b | 14 |
| 258 | Quick-start guide from llama.cpp | 12 |
| 385 | Qwen3 235B on Xeon Scalable | 8 |
| 656 | IQ4_KSS vs IQ4_XS | 4 |
| 666 | QWEN3-30B-2507 on Ryzen 7 8745HS | 2 |

Small discussions (`656`, `666`) are kept because their rows are plain llama-bench tables.

## Not covered

- `llama-sweep-bench` tables (header with `N_KV`, columns `S_PP t/s` and `S_TG t/s`) are parsed:
  each data line gives a `pp` and a `tg` row at its `N_KV` depth, `bench` = `sweep`. Across the
  27 fetched discussions that is 96 tables and 2,936 data lines (5,872 rows). Their model comes
  only from a prose line above the table (often missing). See `docs/db/ik_llama-stats.md`.
- Prose-only speed reports (no table) are not used.
