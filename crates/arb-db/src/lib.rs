//! arb-db: the SQLite schema of record for ai-perf-db, the llama.cpp loader and the public export.
//!
//! Private columns (raw_document.content, raw_document.author_handle, machine.origin_key,
//! machine.notes_private) are never read by the export; exports go through the `public_*` views only.

pub mod export;
pub mod load;
pub mod migrate;
pub mod publish;
pub mod stats;

use anyhow::{Context, Result};
use rusqlite::Connection;
use std::path::Path;

/// Open (or create) the database file, enable WAL and foreign keys, apply pending migrations.
pub fn open(path: &Path) -> Result<Connection> {
    let mut conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    migrate::migrate(&mut conn)?;
    Ok(conn)
}

/// In-memory database with all migrations applied (tests and dry runs).
pub fn open_in_memory() -> Result<Connection> {
    let mut conn = Connection::open_in_memory()?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    migrate::migrate(&mut conn)?;
    Ok(conn)
}

/// SHA-256 as lowercase hex.
pub(crate) fn sha256_hex(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}
