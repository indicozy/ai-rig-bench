//! Publish-mode decisions per source. A decision is written to the source row and copied onto its results,
//! so the public views (which read `source.publish_mode`) and the result rows agree.

use anyhow::{Result, bail};
use rusqlite::{Connection, params};

/// Values accepted by `source.publish_mode`.
pub const MODES: &[&str] = &["numbers", "link_only", "blocked"];

/// Set the publish mode of one source, with its licence note and decision reference.
/// Returns the number of result rows updated. Fails when the slug is unknown or the mode is not in `MODES`.
pub fn set_publish_mode(conn: &mut Connection, slug: &str, mode: &str, licence: &str, decided: &str) -> Result<usize> {
    if !MODES.contains(&mode) {
        bail!("publish mode '{mode}' is not one of {MODES:?}");
    }
    let tx = conn.transaction()?;
    let changed = tx.execute(
        "UPDATE source SET publish_mode = ?2, licence = ?3, publish_mode_decided = ?4 WHERE slug = ?1",
        params![slug, mode, licence, decided],
    )?;
    if changed == 0 {
        bail!("no source with slug '{slug}'");
    }
    let results = tx.execute(
        "UPDATE result SET publish_mode = ?2, licence = ?3
         WHERE source_id = (SELECT id FROM source WHERE slug = ?1)",
        params![slug, mode, licence],
    )?;
    tx.commit()?;
    Ok(results)
}
