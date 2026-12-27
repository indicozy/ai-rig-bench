//! Counts per table, unresolved rows and rows per backend. Reads no private text.

use anyhow::Result;
use rusqlite::Connection;
use std::fmt::Write;

const TABLES: &[&str] = &[
    "source", "raw_document", "result", "engine", "engine_version", "model", "model_variant", "settings",
    "hw_config", "hw_config_item", "machine", "result_gpu", "task", "quality_score",
];

/// Markdown report of the database state.
pub fn stats(conn: &Connection) -> Result<String> {
    let mut out = String::from("# arb.sqlite stats\n\n## Rows per table\n\n| table | rows |\n|---|---:|\n");
    for table in TABLES {
        let n: i64 = conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))?;
        writeln!(out, "| {table} | {n} |")?;
    }
    let unresolved: i64 = conn.query_row("SELECT COUNT(*) FROM result WHERE hw_config_id IS NULL", [], |r| r.get(0))?;
    let unmatched: i64 =
        conn.query_row("SELECT COUNT(*) FROM hw_config_item WHERE accelerator_id IS NULL", [], |r| r.get(0))?;
    writeln!(out, "\n## Unresolved\n\n- results with hardware mentions != 1 (hw_config NULL): {unresolved}")?;
    writeln!(out, "- hardware items not matched to an accelerator catalog entry: {unmatched}")?;
    out.push_str("\n## Rows per backend (raw engine_version.backend)\n\n| backend | rows |\n|---|---:|\n");
    let mut stmt = conn.prepare(
        "SELECT COALESCE(ev.backend, '(null)'), COUNT(*) FROM result r
         JOIN engine_version ev ON ev.id = r.engine_version_id GROUP BY 1 ORDER BY 2 DESC, 1",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(0)?;
        let n: i64 = row.get(1)?;
        writeln!(out, "| {name} | {n} |")?;
    }
    Ok(out)
}
