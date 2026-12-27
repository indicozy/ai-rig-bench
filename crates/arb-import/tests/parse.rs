//! Synthetic fixtures only. None of these strings come from real posts.

use arb_import::{BenchRow, RawComment, hardware_mentions, ingest, parse_comment, parse_report};

const STD: &str = "\
Some intro text.

| model | size | params | backend | ngl | test | t/s |
| ----- | ---: | -----: | ------- | --: | ---: | --: |
| synth 1B Q4_0 | 0.50 GiB | 1.10 B | CUDA | 99 | pp512 | 1234.56 ± 7.89 |
| synth 1B Q4_0 | 0.50 GiB | 1.10 B | CUDA | 99 | tg128 | 45.67 ± 0.12 |

build: abcd1234 (4321)
";

#[test]
fn standard_header_parses_both_rows() {
    let rows = parse_comment(STD);
    assert_eq!(rows.len(), 2);
    let pp = &rows[0];
    assert_eq!(pp.model.as_deref(), Some("synth 1B Q4_0"));
    assert_eq!(pp.backend.as_deref(), Some("CUDA"));
    assert_eq!(pp.ngl, Some(99));
    assert_eq!(pp.test_kind, "pp");
    assert_eq!(pp.tokens, 512);
    assert_eq!(pp.depth, None);
    assert_eq!(pp.size_gib, Some(0.5));
    assert_eq!(pp.params_b, Some(1.1));
    assert_eq!(rows[1].test_kind, "tg");
    assert_eq!(rows[1].tokens, 128);
}

#[test]
fn tps_mean_and_stddev_split() {
    let rows = parse_comment(STD);
    assert_eq!(rows[0].tps_mean, 1234.56);
    assert_eq!(rows[0].tps_stddev, Some(7.89));
    assert_eq!(rows[1].tps_mean, 45.67);
    assert_eq!(rows[1].tps_stddev, Some(0.12));
}

#[test]
fn bare_tps_has_no_stddev() {
    let body = "| model | test | t/s |\n|---|---|---|\n| m | tg64 | 12.5 |\n";
    let rows = parse_comment(body);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].tps_mean, 12.5);
    assert_eq!(rows[0].tps_stddev, None);
}

#[test]
fn build_line_is_captured_from_table_below() {
    let rows = parse_comment(STD);
    assert!(rows.iter().all(|r| r.build_hash.as_deref() == Some("abcd1234")));
    assert!(rows.iter().all(|r| r.build_number == Some(4321)));
}

#[test]
fn build_line_without_colon_is_captured() {
    let body = "| model | test | t/s |\n|---|---|---|\n| m | pp8 | 9 ± 1 |\n\nbuild 0f00ba4 (77)\n";
    let rows = parse_comment(body);
    assert_eq!(rows[0].build_number, Some(77));
    assert_eq!(rows[0].build_hash.as_deref(), Some("0f00ba4"));
}

#[test]
fn flag_columns_and_unknown_columns_are_handled() {
    let body = "\
| model | size | params | backend | ngl | fa | ts | test | t/s |
|---|---|---|---|--:|--:|---|---|---|
| m | 2.00 GiB | 3.00 B | Vulkan | 100 | 1 | 1.0/2.0 | pp512 | 100.0 ± 1.0 |
";
    let rows = parse_comment(body);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].fa.as_deref(), Some("1"));
    assert_eq!(rows[0].extra.get("ts").map(String::as_str), Some("1.0/2.0"));
}

#[test]
fn wide_header_variant_maps_all_known_columns() {
    let body = "\
| model | size | params | backend | ngl | sm | n_ubatch | fa | mmap | type_k | type_v | dev | main_gpu | test | t/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m | 1024.00 MiB | 500.00 M | CUDA | 99 | layer | 512 | 1 | 0 | q8_0 | q4_0 | CUDA0 | 0 | tg32 | 88.00 ± 0.50 |
";
    let rows = parse_comment(body);
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!(r.size_gib, Some(1.0));
    assert_eq!(r.params_b, Some(0.5));
    assert_eq!(r.sm.as_deref(), Some("layer"));
    assert_eq!(r.n_ubatch, Some(512));
    assert_eq!(r.mmap.as_deref(), Some("0"));
    assert_eq!(r.type_k.as_deref(), Some("q8_0"));
    assert_eq!(r.type_v.as_deref(), Some("q4_0"));
    assert_eq!(r.dev.as_deref(), Some("CUDA0"));
    assert_eq!(r.main_gpu, Some(0));
    assert!(r.extra.is_empty());
}

#[test]
fn threads_variant_without_ngl() {
    let body = "\
| model | size | params | backend | threads | test | t/s |
|---|---|---|---|--:|---|---|
| m | 3.00 GiB | 7.00 B | CPU | 8 | pp512 | 55.5 ± 0.1 |
";
    let rows = parse_comment(body);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].threads, Some(8));
    assert_eq!(rows[0].ngl, None);
    assert_eq!(rows[0].backend.as_deref(), Some("CPU"));
}

#[test]
fn depth_from_test_cell() {
    let body = "\
| model | backend | test | t/s |
|---|---|---|---|
| m | CUDA | pp512 @ d4096 | 900.00 ± 3.00 |
| m | CUDA | tg128 @ d4096 | 30.00 ± 0.20 |
| m | CUDA | tg128 | 40.00 ± 0.20 |
";
    let rows = parse_comment(body);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].tokens, 512);
    assert_eq!(rows[0].depth, Some(4096));
    assert_eq!(rows[1].test_kind, "tg");
    assert_eq!(rows[1].depth, Some(4096));
    assert_eq!(rows[2].depth, None);
}

#[test]
fn broken_table_reports_failures_by_reason() {
    let body = "\
| model | backend | test | t/s |
|---|---|---|---|
| good | CUDA | pp512 | 10.0 ± 1.0 |
| short | CUDA | pp512 |
| badtps | CUDA | tg128 | fast |
| badtest | CUDA | pg512,128 | 5.0 |
| garbage | CUDA | tg128 | n/a ± ? |
";
    let report = parse_report(body);
    assert_eq!(report.tables, 1);
    assert_eq!(report.rows.len(), 1);
    let reasons: Vec<&str> = report.failures.iter().map(|f| f.reason).collect();
    assert_eq!(reasons, vec!["cell_count", "tps_format", "test_format", "tps_format"]);
}

#[test]
fn table_without_test_column_is_a_failure() {
    let body = "| model | t/s |\n|---|---|\n| m | 1.0 |\n";
    let report = parse_report(body);
    assert_eq!(report.tables, 1);
    assert!(report.rows.is_empty());
    assert_eq!(report.failures[0].reason, "header_missing_column");
}

#[test]
fn table_inside_code_fence_is_parsed() {
    let body = "\
Pasted output:

```
| model | backend | test | t/s |
|---|---|---|---|
| fenced 2B | Metal | pp256 | 300.00 ± 2.00 |
```

build: 0123abcd (999)
";
    let rows = parse_comment(body);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].model.as_deref(), Some("fenced 2B"));
    assert_eq!(rows[0].build_number, Some(999));
}

#[test]
fn non_bench_table_is_ignored() {
    let body = "| x | y |\n|---|---|\n| 1 | 2 |\n";
    let report = parse_report(body);
    assert_eq!(report.tables, 0);
    assert!(report.rows.is_empty());
    assert!(report.failures.is_empty());
}

#[test]
fn hardware_mentions_from_prose() {
    let found = hardware_mentions(
        "Ran on an RTX 4090 and a GTX 1080 Ti, plus RX 7900 XTX. Also M2 Max and Snapdragon X Elite.",
    );
    for want in ["RTX 4090", "GTX 1080 Ti", "RX 7900 XTX", "M2 Max", "Snapdragon X Elite"] {
        assert!(found.iter().any(|f| f == want), "missing {want} in {found:?}");
    }
}

#[test]
fn ingest_fills_provenance_and_body_is_not_serialized() {
    let raw = RawComment {
        id: "synthetic-id-1".into(),
        url: "https://example.invalid/owner/repo/discussions/4242#discussioncomment-1".into(),
        created_at: "2026-01-02T03:04:05Z".into(),
        body: STD.into(),
    };
    let report = ingest(&raw);
    assert_eq!(report.rows.len(), 2);
    let row: &BenchRow = &report.rows[0];
    assert_eq!(row.discussion, Some(4242));
    assert_eq!(row.comment_id, "synthetic-id-1");
    assert_eq!(row.created_at, "2026-01-02T03:04:05Z");
    assert!(row.source_url.contains("discussions/4242"));
    let json = serde_json::to_string(row).unwrap();
    assert!(!json.contains("Some intro text"));
    assert!(!json.contains("body"));
}

#[test]
fn import_dir_writes_rows_and_counts_failures() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("import-fixture");
    std::fs::create_dir_all(&dir).unwrap();
    let body = STD.replace('\n', "\\n");
    let line = format!(
        "{{\"id\":\"c1\",\"url\":\"https://example.invalid/discussions/7\",\"parent_id\":null,\"author\":\"a\",\"createdAt\":\"2026-01-01T00:00:00Z\",\"updatedAt\":\"2026-01-01T00:00:00Z\",\"body\":\"{body}\"}}"
    );
    std::fs::write(dir.join("synthetic-7.jsonl"), format!("{line}\nnot json\n")).unwrap();
    let mut out = Vec::new();
    let stats = arb_import::import_dir(&dir, "synthetic", &mut out).unwrap();
    assert_eq!(stats.files, 1);
    assert_eq!(stats.comments, 1);
    assert_eq!(stats.rows, 2);
    assert_eq!(stats.rows_with_build, 2);
    assert_eq!(stats.failures.get("bad_json_line"), Some(&1));
    assert_eq!(String::from_utf8(out).unwrap().lines().count(), 2);
}

#[test]
fn pivoted_table_with_test_but_no_tps_column_is_a_failure() {
    let body = "| params | test | CPU Q8 | GPU Q8 |\n|---|---|---|---|\n| 1.0 B | pp1 | 2.0 | 3.0 |\n";
    let report = parse_report(body);
    assert_eq!(report.tables, 0);
    assert!(report.rows.is_empty());
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].reason, "header_missing_column");
}

#[test]
fn plus_separator_between_mean_and_stddev() {
    let body = "| model | test | t/s |\n|---|---|---|\n| m | pp512 | 1154.28 + 15.70 |\n";
    let rows = parse_comment(body);
    assert_eq!(rows[0].tps_mean, 1154.28);
    assert_eq!(rows[0].tps_stddev, Some(15.70));
}

#[test]
fn sweep_bench_table_yields_pp_and_tg_rows_per_depth() {
    let body = "Synthetic model Alpha-7B-Q4 on a test rig.\n\n\
                |    PP |     TG |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |\n\
                |-------|--------|--------|----------|----------|----------|----------|\n\
                |  2048 |    128 |      0 |    2.000 |  1024.00 |    1.000 |   128.00 |\n\
                |  2048 |    128 |   4096 |    2.500 |   819.20 |    1.250 |   102.40 |\n";
    let report = parse_report(body);
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert_eq!(report.tables, 1);
    assert_eq!(report.rows.len(), 4);
    let (pp0, tg0, pp1, tg1) = (
        &report.rows[0],
        &report.rows[1],
        &report.rows[2],
        &report.rows[3],
    );
    assert_eq!(pp0.bench, "sweep");
    assert_eq!(
        (pp0.test_kind.as_str(), pp0.tokens, pp0.depth, pp0.tps_mean),
        ("pp", 2048, Some(0), 1024.00)
    );
    assert_eq!(
        (tg0.test_kind.as_str(), tg0.tokens, tg0.depth, tg0.tps_mean),
        ("tg", 128, Some(0), 128.00)
    );
    assert_eq!(
        (pp1.test_kind.as_str(), pp1.depth, pp1.tps_mean),
        ("pp", Some(4096), 819.20)
    );
    assert_eq!(
        (tg1.test_kind.as_str(), tg1.depth, tg1.tps_mean),
        ("tg", Some(4096), 102.40)
    );
    assert_eq!(pp0.extra.get("t_pp s").map(String::as_str), Some("2.000"));
    assert_eq!(tg0.extra.get("t_tg s").map(String::as_str), Some("1.000"));
    assert_eq!(pp0.model.as_deref(), Some("Alpha-7B-Q4"));
    assert_eq!(tg1.model.as_deref(), Some("Alpha-7B-Q4"));
    assert_eq!(pp0.ngl, None);
    assert!(!pp0.extra.contains_key("t_tg s"));
    assert!(!pp0.extra.contains_key("s_tg t/s"));
}

#[test]
fn sweep_bench_without_model_mention_keeps_rows_with_null_model() {
    let body = "| PP | TG | N_KV | S_PP t/s | S_TG t/s |\n\
                |---:|---:|---:|---:|---:|\n\
                | 512 | 128 | 0 | 426.67 | 41.29 |\n";
    let report = parse_report(body);
    assert_eq!(report.rows.len(), 2);
    assert!(
        report
            .rows
            .iter()
            .all(|r| r.model.is_none() && r.bench == "sweep")
    );
}

#[test]
fn sweep_bench_missing_column_is_a_header_failure() {
    let body = "| PP | TG | N_KV | S_PP t/s |\n\
                |---:|---:|---:|---:|\n\
                | 512 | 128 | 0 | 426.67 |\n";
    let report = parse_report(body);
    assert!(report.rows.is_empty());
    assert_eq!(report.failures[0].reason, arb_import::R_HEADER_MISSING);
}

#[test]
fn import_dir_reads_only_the_engine_prefix_and_tags_rows() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("engine-fixture");
    std::fs::create_dir_all(&dir).unwrap();
    let body = STD.replace('\n', "\\n");
    let line = format!(
        "{{\"id\":\"c2\",\"url\":\"https://example.invalid/discussions/9\",\"parent_id\":null,\"author\":\"a\",\"createdAt\":\"2026-01-01T00:00:00Z\",\"updatedAt\":\"2026-01-01T00:00:00Z\",\"body\":\"{body}\"}}"
    );
    std::fs::write(dir.join("ik_llama.cpp-9.jsonl"), format!("{line}\n")).unwrap();
    std::fs::write(dir.join("llama.cpp-9.jsonl"), format!("{line}\n")).unwrap();
    let mut out = Vec::new();
    let stats = arb_import::import_dir(&dir, "ik_llama.cpp", &mut out).unwrap();
    assert_eq!(stats.files, 1);
    assert_eq!(stats.rows, 2);
    for l in String::from_utf8(out).unwrap().lines() {
        let row: BenchRow = serde_json::from_str(l).unwrap();
        assert_eq!(row.engine, "ik_llama.cpp");
        assert_eq!(row.discussion, Some(9));
    }
}

#[test]
fn sweep_model_ignores_licence_and_config_words() {
    let body = "Synthetic notes: licence apache-2.0, cache 825bpw-200w-q5_0-kv-graph-1kb.\n\n\
                | PP | TG | N_KV | S_PP t/s | S_TG t/s |\n\
                |---:|---:|---:|---:|---:|\n\
                | 512 | 128 | 0 | 426.67 | 41.29 |\n";
    let report = parse_report(body);
    assert_eq!(report.rows.len(), 2);
    assert!(report.rows.iter().all(|r| r.model.is_none()));
}
