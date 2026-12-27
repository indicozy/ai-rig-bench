# llama.cpp comment parse: stats and samples

Output of `arb-import llamacpp data/raw/github data/parsed/llamacpp.jsonl` (crate
`crates/arb-import`). Numbers only. The sample rows keep numeric fields plus the `pp`/`tg`
kind and drop text, URLs, model names and comment ids.

## Stats

```json
{
  "files": 12,
  "comments": 2077,
  "duplicate_comments": 0,
  "comments_with_tables": 817,
  "tables": 1408,
  "rows": 6868,
  "rows_with_build": 5418,
  "rows_with_hardware": 5119,
  "failures": {
    "cell_count": 2,
    "empty_table": 17,
    "header_missing_column": 14,
    "test_format": 50,
    "tps_format": 39
  }
}
```

Failure reasons (one count per failed table row, or per table for header problems):

- `cell_count`: row has a different number of cells than its header.
- `test_format`: `test` cell is not `pp<N>` or `tg<N>`, with an optional `@ d<N>` depth. Mostly
  combined tests such as `pp+tg`, and `key=value` cells.
- `tps_format`: `t/s` cell is not `mean` or `mean ± stddev` (`+` is also accepted).
- `header_missing_column`: table has `test` but no `t/s` (pivoted or custom layout), or `t/s`
  but no `test`.
- `empty_table`: bench header with no data rows.
- `bad_json_line`: input line is not a JSON comment object.

## Sweep tables (llama-sweep-bench)

`llama-sweep-bench` tables (header with `N_KV`) are parsed, not skipped. Each data line gives a `pp`
row (tokens = PP, tps = S_PP) and a `tg` row (tokens = TG, tps = S_TG), both at `depth` = N_KV, with
`bench` = `sweep`. Model is the nearest prose line above the table naming a parameter count (for
example `120B`), else `null`.

| metric | before | after |
|---|---:|---:|
| rows | 6868 | 7132 |
| tables | 1408 | 1419 |
| comments with tables | 817 | 818 |
| sweep rows | 0 | 264 (132 data lines x 2) |
| sweep rows with model | 0 | 216 |
| sweep rows with GPU resolved (`mention`) | 0 | 168 |
| all rows with model | n/a (not recorded) | 7080 |
| all rows with GPU resolved | n/a (not recorded) | 4454 |

Before-values for `rows`, `tables` and `comments_with_tables` are from the stats above; the failure
counts above are unchanged by the sweep parser for this source.

## Sample rows

Five rows from `data/parsed/llamacpp.jsonl` (lines 1, 1400, 2800, 4200, 5600), numeric fields only:

```json
{"discussion":10879,"test_kind":"pp","tokens":512,"depth":null,"tps_mean":137.1,"tps_stddev":0.44,"size_gib":3.56,"params_b":6.74,"ngl":100,"threads":8,"build_number":4351,"hardware_mention_count":0}
{"discussion":10879,"test_kind":"pp","tokens":512,"depth":null,"tps_mean":3641.55,"tps_stddev":9.05,"size_gib":3.56,"params_b":6.74,"ngl":100,"threads":null,"build_number":6570,"hardware_mention_count":2}
{"discussion":15013,"test_kind":"pp","tokens":512,"depth":null,"tps_mean":406.94,"tps_stddev":0.25,"size_gib":3.56,"params_b":6.74,"ngl":99,"threads":null,"build_number":6106,"hardware_mention_count":0}
{"discussion":15013,"test_kind":"tg","tokens":128,"depth":null,"tps_mean":112.36,"tps_stddev":8.0,"size_gib":3.56,"params_b":6.74,"ngl":99,"threads":null,"build_number":9253,"hardware_mention_count":1}
{"discussion":16578,"test_kind":"tg","tokens":32,"depth":32768,"tps_mean":49.7,"tps_stddev":0.39,"size_gib":20.09,"params_b":34.66,"ngl":99,"threads":null,"build_number":8580,"hardware_mention_count":1}
```
