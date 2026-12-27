//! Numbered SQL migrations, applied in order; the schema version lives in `PRAGMA user_version`.

use anyhow::{Result, bail};
use rusqlite::Connection;

/// (version = index + 1, SQL). Add new migrations at the end; never edit an applied one.
const MIGRATIONS: &[&str] = &[
    include_str!("../migrations/0001_schema.sql"),
    include_str!("../migrations/0002_public_views.sql"),
    include_str!("../migrations/0003_publish_numbers.sql"),
];

/// Latest schema version this build knows.
pub fn latest_version() -> usize {
    MIGRATIONS.len()
}

/// Apply every migration above the database's `user_version`. Returns the version reached.
pub fn migrate(conn: &mut Connection) -> Result<usize> {
    let current: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    let current = usize::try_from(current)?;
    if current > MIGRATIONS.len() {
        bail!("database schema version {current} is newer than this build ({})", MIGRATIONS.len());
    }
    for (index, sql) in MIGRATIONS.iter().enumerate().skip(current) {
        let version = index + 1;
        // Table rebuilds need foreign keys off (SQLite 12-step procedure). PRAGMA foreign_keys is a no-op
        // inside a transaction, so it is set here; the rebuilt tables are then verified before commit.
        let fk_before: i64 = conn.query_row("PRAGMA foreign_keys", [], |r| r.get(0))?;
        conn.pragma_update(None, "foreign_keys", "OFF")?;
        let result = (|| -> Result<()> {
            let tx = conn.transaction()?;
            tx.execute_batch(sql)?;
            let violations: i64 = tx.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| r.get(0))?;
            if violations > 0 {
                bail!("migration {version}: {violations} foreign key violations");
            }
            tx.pragma_update(None, "user_version", version)?;
            tx.commit()?;
            Ok(())
        })();
        conn.pragma_update(None, "foreign_keys", fk_before)?;
        result?;
    }
    Ok(MIGRATIONS.len())
}
