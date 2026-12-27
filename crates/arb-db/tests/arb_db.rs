//! Integration tests: migrations, loader idempotence and the public export's privacy rules.
//! Fixture: tests/fixtures/llamacpp_synthetic.jsonl (5 synthetic rows, 2 discussions, 4 comments).

use arb_db::{export, load, migrate, publish};
use rusqlite::{Connection, params};
use serde_json::Value;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

const SENTINEL: &str = "SENTINEL-RAW-BODY-7f3a91";
const SENTINEL_AUTHOR: &str = "SENTINEL-AUTHOR-42";
const DECIDED: &str = "D2, 2026-12-15";
const LICENCE: &str = "GitHub ToS D.3: numbers + link; text not republished";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llamacpp_synthetic.jsonl")
}

fn load_fixture(conn: &mut Connection) -> load::LoadReport {
    let file = File::open(fixture()).expect("fixture exists");
    load::load_llamacpp(conn, BufReader::new(file)).expect("load succeeds")
}

/// Load the fixture and plant the sentinel text in every raw document (body and author).
fn loaded_db() -> Connection {
    let mut conn = arb_db::open_in_memory().unwrap();
    load_fixture(&mut conn);
    conn.execute(
        "UPDATE raw_document SET content = ?1, author_handle = ?2",
        params![SENTINEL, SENTINEL_AUTHOR],
    )
    .unwrap();
    conn
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

/// Export into a per-test directory under the cargo target tmp dir; returns the directory.
fn export_to(conn: &Connection, name: &str) -> PathBuf {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&out);
    export::export(conn, &out).unwrap();
    out
}

/// Every exported file as text, concatenated.
fn exported_text(dir: &Path) -> String {
    let mut all = String::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        all.push_str(&fs::read_to_string(&path).unwrap());
    }
    all
}

fn jsonl_rows(dir: &Path, view: &str) -> Vec<Value> {
    fs::read_to_string(dir.join(format!("{view}.jsonl")))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

// (a) migrations

#[test]
fn migrations_apply_to_empty_db_and_are_idempotent() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("migrations-empty.sqlite");
    let _ = fs::remove_file(&dir);
    let mut conn = Connection::open(&dir).unwrap();
    assert_eq!(migrate::migrate(&mut conn).unwrap(), migrate::latest_version());
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(version as usize, migrate::latest_version());
    let tables_before = count(&conn, "SELECT COUNT(*) FROM sqlite_master");
    // second run: nothing to apply, schema unchanged
    assert_eq!(migrate::migrate(&mut conn).unwrap(), migrate::latest_version());
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM sqlite_master"), tables_before);
    for view in export::PUBLIC_VIEWS {
        assert_eq!(count(&conn, &format!("SELECT COUNT(*) FROM {view}")), 0, "{view} starts empty");
    }
    let _ = fs::remove_file(&dir);
}

#[test]
fn publish_mode_accepts_numbers_and_rejects_unknown_values() {
    let mut conn = arb_db::open_in_memory().unwrap();
    let err = conn.execute("INSERT INTO source (slug, kind, name, publish_mode) VALUES ('x', 'repo_table', 'x', 'full')", []);
    assert!(err.is_err(), "'full' is retired");
    conn.execute("INSERT INTO source (slug, kind, name, publish_mode) VALUES ('x', 'repo_table', 'x', 'numbers')", [])
        .unwrap();
    assert!(publish::set_publish_mode(&mut conn, "x", "public", LICENCE, DECIDED).is_err());
    assert!(publish::set_publish_mode(&mut conn, "missing", "numbers", LICENCE, DECIDED).is_err());
}

// (b) loader

#[test]
fn loader_run_twice_gives_same_counts() {
    let mut conn = arb_db::open_in_memory().unwrap();
    let first = load_fixture(&mut conn);
    assert_eq!(first.lines, 5);
    assert_eq!(first.inserted, 5);
    let counts_after_first = (
        count(&conn, "SELECT COUNT(*) FROM result"),
        count(&conn, "SELECT COUNT(*) FROM raw_document"),
        count(&conn, "SELECT COUNT(*) FROM engine_version"),
        count(&conn, "SELECT COUNT(*) FROM model"),
        count(&conn, "SELECT COUNT(*) FROM settings"),
        count(&conn, "SELECT COUNT(*) FROM hw_config"),
    );
    assert_eq!(counts_after_first.0, 5);
    assert_eq!(counts_after_first.1, 4, "four distinct comments");

    let second = load_fixture(&mut conn);
    assert_eq!(second.inserted, 0);
    assert_eq!(second.already_present, 5);
    let counts_after_second = (
        count(&conn, "SELECT COUNT(*) FROM result"),
        count(&conn, "SELECT COUNT(*) FROM raw_document"),
        count(&conn, "SELECT COUNT(*) FROM engine_version"),
        count(&conn, "SELECT COUNT(*) FROM model"),
        count(&conn, "SELECT COUNT(*) FROM settings"),
        count(&conn, "SELECT COUNT(*) FROM hw_config"),
    );
    assert_eq!(counts_after_first, counts_after_second);
}

// (c) numbers: no raw text, no private columns

#[test]
fn numbers_export_has_no_private_columns_and_no_sentinel() {
    let mut conn = loaded_db();
    // a formula-like model name must come out neutralised in CSV
    conn.execute("UPDATE model SET name = '=HYPERLINK(\"x\")' WHERE name LIKE 'Synthetic-7B%'", []).unwrap();
    let updated = publish::set_publish_mode(&mut conn, load::LLAMACPP_SOURCE_SLUG, "numbers", LICENCE, DECIDED).unwrap();
    assert_eq!(updated, 5);
    let dir = export_to(&conn, "export-numbers");

    let text = exported_text(&dir);
    assert!(!text.contains(SENTINEL), "raw body leaked");
    assert!(!text.contains(SENTINEL_AUTHOR), "author leaked");
    assert!(text.contains("'=HYPERLINK"), "formula text not neutralised in CSV");

    for view in export::PUBLIC_VIEWS {
        let header = fs::read_to_string(dir.join(format!("{view}.csv"))).unwrap();
        let header = header.lines().next().unwrap();
        for column in header.split(',') {
            for banned in ["body", "author", "content"] {
                assert!(!column.contains(banned), "{view} has column {column}");
            }
        }
        for row in jsonl_rows(&dir, view) {
            for key in row.as_object().unwrap().keys() {
                for banned in ["body", "author", "content"] {
                    assert!(!key.contains(banned), "{view} has key {key}");
                }
            }
        }
    }

    let rows = jsonl_rows(&dir, "public_result");
    assert_eq!(rows.len(), 5);
    assert!(rows.iter().all(|r| r["publish_mode"] == "numbers"));
    assert!(rows.iter().all(|r| r["tps_mean"].is_number()), "numbers mode keeps measurements");
    assert!(rows.iter().all(|r| r["source_url"].as_str().unwrap().starts_with("https://github.com/")));
    assert_eq!(jsonl_rows(&dir, "public_source").len(), 1);
}

#[test]
fn csv_export_does_not_change_jsonl_text() {
    let mut conn = loaded_db();
    conn.execute("UPDATE model SET name = '-cmd' WHERE name LIKE 'Synthetic-7B%'", []).unwrap();
    publish::set_publish_mode(&mut conn, load::LLAMACPP_SOURCE_SLUG, "numbers", LICENCE, DECIDED).unwrap();
    let dir = export_to(&conn, "export-jsonl-text");
    let csv = fs::read_to_string(dir.join("public_result.csv")).unwrap();
    assert!(csv.contains(",'-cmd,") || csv.contains(",'-cmd\n"), "csv keeps the guard");
    let rows = jsonl_rows(&dir, "public_result");
    assert!(rows.iter().any(|r| r["model_name"] == "-cmd"), "jsonl value is untouched");
}

// (d) link_only: url and model/hardware only

#[test]
fn link_only_drops_numeric_columns() {
    let mut conn = loaded_db();
    publish::set_publish_mode(&mut conn, load::LLAMACPP_SOURCE_SLUG, "link_only", LICENCE, DECIDED).unwrap();
    let dir = export_to(&conn, "export-link-only");
    let rows = jsonl_rows(&dir, "public_result");
    assert_eq!(rows.len(), 5, "rows are listed with their link");
    for row in &rows {
        assert_eq!(row["publish_mode"], "link_only");
        assert!(row["source_url"].is_string());
        assert!(row["model_name"].is_string());
        for numeric in ["tokens", "depth", "tps_mean", "tps_stddev", "peak_vram_mb", "power_w", "row_weight", "ngl", "ctx_size", "n_threads", "n_batch", "settings_extra", "extra"] {
            assert!(row[numeric].is_null(), "{numeric} must be null in link_only, got {}", row[numeric]);
        }
    }
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM public_result WHERE tps_mean IS NOT NULL"), 0);
    let text = exported_text(&dir);
    assert!(!text.contains(SENTINEL));
}

// (e) blocked: nothing exported

#[test]
fn blocked_exports_nothing() {
    let conn = loaded_db();
    // the loader's default source publish_mode is 'blocked'
    let dir = export_to(&conn, "export-blocked");
    assert!(jsonl_rows(&dir, "public_source").is_empty());
    assert!(jsonl_rows(&dir, "public_result").is_empty());
    assert!(jsonl_rows(&dir, "public_quality_score").is_empty());
    assert!(!exported_text(&dir).contains("discussions/9001"));
}
