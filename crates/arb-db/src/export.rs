//! Public export: writes each `public_*` view as CSV and JSONL. Views are the only read path (tech-design 8.6).
//! TODO: Parquet (DuckDB-friendly) once the analytics work needs it (decision D17).

use anyhow::{Result, bail};
use rusqlite::{Connection, types::ValueRef};
use serde_json::{Map, Value, json};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Views written by `export`. Every one is defined in migrations/0002_public_views.sql.
pub const PUBLIC_VIEWS: &[&str] = &["public_source", "public_result", "public_quality_score"];

/// Column names that must never appear in an export.
const PRIVATE_COLUMN_MARKERS: &[&str] = &["body", "author", "content", "origin_key", "notes_private"];

/// Export every public view to `<out>/<view>.csv` and `<out>/<view>.jsonl`. Returns (view, rows) pairs.
pub fn export(conn: &Connection, out: &Path) -> Result<Vec<(String, usize)>> {
    fs::create_dir_all(out)?;
    let mut written = Vec::new();
    for view in PUBLIC_VIEWS {
        let mut stmt = conn.prepare(&format!("SELECT * FROM {view}"))?;
        let columns: Vec<String> = stmt.column_names().iter().map(ToString::to_string).collect();
        for column in &columns {
            if PRIVATE_COLUMN_MARKERS.iter().any(|m| column.contains(m)) {
                bail!("{view}.{column} is a private column and must not be exported");
            }
        }
        let mut csv = BufWriter::new(File::create(out.join(format!("{view}.csv")))?);
        let mut jsonl = BufWriter::new(File::create(out.join(format!("{view}.jsonl")))?);
        writeln!(csv, "{}", columns.iter().map(|c| csv_field(c)).collect::<Vec<_>>().join(","))?;
        let mut rows = stmt.query([])?;
        let mut count = 0;
        while let Some(row) = rows.next()? {
            let mut cells = Vec::with_capacity(columns.len());
            let mut object = Map::new();
            for (i, name) in columns.iter().enumerate() {
                let value = row.get_ref(i)?;
                cells.push(match value {
                    ValueRef::Null => String::new(),
                    ValueRef::Integer(v) => v.to_string(),
                    ValueRef::Real(v) => v.to_string(),
                    ValueRef::Text(t) => csv_field(&csv_text(&String::from_utf8_lossy(t))),
                    ValueRef::Blob(_) => bail!("{view}.{name}: blob columns are not exported"),
                });
                object.insert(name.clone(), json_cell(name, value));
            }
            writeln!(csv, "{}", cells.join(","))?;
            writeln!(jsonl, "{}", Value::Object(object))?;
            count += 1;
        }
        csv.flush()?;
        jsonl.flush()?;
        written.push(((*view).to_string(), count));
    }
    Ok(written)
}

/// JSON value of one cell. Columns named *extra* hold JSON text, which is embedded as an object.
fn json_cell(name: &str, value: ValueRef) -> Value {
    match value {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(v) => json!(v),
        ValueRef::Real(v) => json!(v),
        ValueRef::Text(t) => {
            let text = String::from_utf8_lossy(t).into_owned();
            if name.ends_with("extra") {
                serde_json::from_str(&text).unwrap_or(Value::String(text))
            } else {
                Value::String(text)
            }
        }
        ValueRef::Blob(_) => Value::Null,
    }
}

/// Text cells that spreadsheets would run as formulas get a leading single quote (CSV formula injection).
/// Applies to CSV only; JSONL values are left as they are.
fn csv_text(text: &str) -> String {
    match text.chars().next() {
        Some('=' | '+' | '-' | '@' | '\t' | '\r') => format!("'{text}"),
        _ => text.to_string(),
    }
}

/// RFC 4180 quoting: wrap in quotes when the field holds a comma, quote, or line break.
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::{csv_field, csv_text};

    #[test]
    fn formula_prefixes_are_neutralised_before_quoting() {
        assert_eq!(csv_field(&csv_text("=HYPERLINK(\"x\")")), "\"'=HYPERLINK(\"\"x\"\")\"");
        assert_eq!(csv_field(&csv_text("-cmd")), "'-cmd");
        assert_eq!(csv_text("+1"), "'+1");
        assert_eq!(csv_text("@SUM(A1)"), "'@SUM(A1)");
        assert_eq!(csv_text("\tx"), "'\tx");
        assert_eq!(csv_text("Llama-3 8B"), "Llama-3 8B");
    }
}
