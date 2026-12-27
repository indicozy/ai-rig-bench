use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "arb-import", about = "Import benchmark results from raw fetched comments")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Parse llama-bench tables from `*.jsonl` comment dumps into normalized rows (JSONL).
    Llamacpp {
        /// Directory with fetched `*.jsonl` files.
        input: PathBuf,
        /// Output JSONL file, one BenchRow per line.
        output: PathBuf,
        /// Engine tag for every row. Only files named `<engine>-*.jsonl` are read.
        #[arg(long, default_value = "llama.cpp")]
        engine: String,
    },
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().cmd {
        Cmd::Llamacpp { input, output, engine } => {
            if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
            let file = File::create(&output)
                .with_context(|| format!("creating {}", output.display()))?;
            let mut out = BufWriter::new(file);
            let stats = arb_import::import_dir(&input, &engine, &mut out)?;
            out.flush()?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
    }
    Ok(())
}
