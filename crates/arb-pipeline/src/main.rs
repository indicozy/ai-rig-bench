//! arb-pipeline: load parsed rows into arb.sqlite, export the public views, print stats.

use anyhow::{Context, Result};
use arb_db::{export, load, publish, stats};
use clap::{Parser, Subcommand};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

mod site;

#[derive(Parser)]
#[command(name = "arb-pipeline", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Load data/parsed/llamacpp.jsonl into the database (idempotent).
    LoadLlamacpp {
        input: PathBuf,
        #[arg(long)]
        db: PathBuf,
    },
    /// Set a source's publish mode (numbers | link_only | blocked), its licence note and decision reference.
    SetPublish {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        slug: String,
        #[arg(long)]
        mode: String,
        #[arg(long)]
        licence: String,
        #[arg(long)]
        decided: String,
    },
    /// Write the public views as CSV and JSONL.
    Export {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Render the public pages (/, /gpus/, /gpu/<slug>/) as static HTML.
    Site {
        /// Data pack (v1.1 JSON).
        #[arg(long)]
        pack: PathBuf,
        /// Parsed measured rows (resolved-rows.csv).
        #[arg(long)]
        rows: PathBuf,
        /// Output folder; created if missing, existing files are overwritten.
        #[arg(long)]
        out: PathBuf,
        /// Public origin for canonical links.
        #[arg(long, default_value = "https://ai-rig-bench.indicozy.dev")]
        origin: String,
    },
    /// Print counts per table, unresolved rows and rows per backend (markdown).
    Stats {
        #[arg(long)]
        db: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::LoadLlamacpp { input, db } => {
            let mut conn = arb_db::open(&db)?;
            let file =
                File::open(&input).with_context(|| format!("opening {}", input.display()))?;
            let report = load::load_llamacpp(&mut conn, BufReader::new(file))?;
            println!("{report:?}");
        }
        Command::SetPublish {
            db,
            slug,
            mode,
            licence,
            decided,
        } => {
            let mut conn = arb_db::open(&db)?;
            let rows = publish::set_publish_mode(&mut conn, &slug, &mode, &licence, &decided)?;
            println!("{slug}: publish_mode {mode}, {rows} result rows updated");
        }
        Command::Export { db, out } => {
            let conn = arb_db::open(&db)?;
            for (view, rows) in export::export(&conn, &out)? {
                println!("{view}: {rows} rows");
            }
        }
        Command::Site {
            pack,
            rows,
            out,
            origin,
        } => {
            let report = site::run(&site::Opts {
                pack,
                rows,
                out,
                origin,
            })?;
            println!(
                "site: {} gpu pages of {} catalog cards, {} files, {} bytes",
                report.gpu_pages, report.catalog_gpus, report.files, report.bytes
            );
            println!("data as of: {}", report.generated_at);
            let l = &report.load;
            println!(
                "rows: {} read, {} usable, {} unmapped gpu rows ({} distinct names), {} other device counts, {} bad",
                l.rows,
                l.usable,
                l.unmapped_rows,
                l.unmapped_names.len(),
                l.other_devices,
                l.bad
            );
        }
        Command::Stats { db } => {
            let conn = arb_db::open(&db)?;
            print!("{}", stats::stats(&conn)?);
        }
    }
    Ok(())
}
