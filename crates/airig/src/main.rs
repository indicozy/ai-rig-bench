//! airig: find the models your machine can run, with the configuration and expected speed.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use rig_list::ListOpts;
use rig_pack::AnyPack;
use rig_tui::{App, Meta, Screen, ack};

mod install;
mod mcp;
use rig_types::{ListDocument, Measured, Rig};
use serde_json::Value;

/// The model catalog and GPU table, compiled in so the binary works without the repo.
const MODELS_JSON: &str = include_str!("../../../catalog/models.json");
const GPUS_JSON: &str = include_str!("../../../catalog/gpus.json");
/// The v1.1 speed pack, compiled in so the binary works without the repo. Used when no pack file is on disk.
const BUNDLED_PACK: &[u8] = include_bytes!("../../../catalog/pack-v1.1.json");
/// Repo-relative pack used while developing, next to the other data files.
const DEV_PACK_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/pack");
const LIST_SCHEMA: &str = "airig-list/1";

#[derive(Parser)]
#[command(
    name = "airig",
    version,
    about = "Models your machine can run, and how fast"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Use the bundled sample rig and entries instead of this machine.
    #[arg(long, global = true)]
    demo: bool,
    /// Skip the ~2 s RAM bandwidth measurement.
    #[arg(long, global = true)]
    no_probe: bool,
    /// Load the speed data pack from PATH (default: a pack file in the user data dir or the repo data/pack, else the one built into airig).
    #[arg(long, global = true, value_name = "PATH")]
    pack: Option<PathBuf>,
    /// Record the acknowledgement of DISCLAIMER.md without asking (for scripts).
    #[arg(long, global = true, hide = true)]
    accept_disclaimer: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Install a model from the list (`airig list` shows the ids). Prints the plan and asks y/N.
    Install {
        /// The entry id, as `airig list` shows it.
        id: String,
        /// After the install, run the plan's start command.
        #[arg(long)]
        start: bool,
        /// Skip the prompt. Refused for plans that download an engine.
        #[arg(long)]
        yes: bool,
    },
    /// Remove what an install wrote, after showing the paths and asking y/N.
    Uninstall {
        /// The id that `airig install` used.
        id: String,
    },
    /// Serve the read-only MCP tools on stdio (for Claude Code and other agents).
    Mcp {
        /// Reserved: installing through MCP is not available yet.
        #[arg(long)]
        allow_install: bool,
    },
    /// List the models this rig can run, best first.
    List {
        /// Print the list as JSON (schema airig-list/1) instead of opening the TUI.
        #[arg(long)]
        json: bool,
    },
    /// Detect this machine and print the rig.
    Detect {
        /// Print the rig as JSON.
        #[arg(long)]
        json: bool,
        /// Print the sysfs values detection reads, as text to paste into a report.
        #[arg(long, conflicts_with = "json")]
        raw: bool,
    },
    /// Measure this machine's RAM bandwidth (about 2 s) and print it.
    Probe {
        /// Print the RamProbe as JSON instead of a summary.
        #[arg(long)]
        json: bool,
    },
    /// Print one TUI screen as text, rendered at a fixed size (for review without a terminal).
    Snapshot {
        /// Which screen to render.
        #[arg(value_enum)]
        screen: ScreenArg,
        #[arg(long, default_value_t = 120)]
        width: u16,
        #[arg(long, default_value_t = 40)]
        height: u16,
        /// Select a table row (1-based, in list order) for the Detail screen.
        #[arg(long)]
        entry: Option<usize>,
        /// Keep the colours as ANSI escape sequences.
        #[arg(long)]
        ansi: bool,
        /// Render the real list for this machine instead of the demo fixture.
        #[arg(long)]
        real: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum ScreenArg {
    List,
    Detail,
    Install,
    Prompt,
    /// The Install plan with the disclaimer modal open.
    Ack,
    /// The install progress screen, stopped mid-download at step 2 of 3.
    Job,
    /// The list with one entry installed and the `u` uninstall prompt open.
    Uninstall,
}

impl From<ScreenArg> for Screen {
    fn from(s: ScreenArg) -> Self {
        match s {
            ScreenArg::List => Screen::List,
            ScreenArg::Detail => Screen::Detail,
            ScreenArg::Install => Screen::InstallPlan,
            ScreenArg::Prompt => Screen::AgentPrompt,
            ScreenArg::Ack => Screen::InstallPlan,
            ScreenArg::Job | ScreenArg::Uninstall => Screen::List,
        }
    }
}

/// The interactive app for the demo fixture, with the stored disclaimer acknowledgement loaded.
/// Runs the TUI for a real list. Enter then y on the install plan installs on a worker thread and shows progress.
fn run_live(app: App) -> Result<(), String> {
    let hooks = rig_tui::events::Hooks {
        install: install::tui_install,
        uninstall: install::tui_uninstall,
        is_installed: install::tui_installed,
    };
    rig_tui::run_with_hooks(app.with_live_install(), hooks).map_err(|e| e.to_string())
}

fn demo_app() -> App {
    App::new(rig_tui::demo_document()).with_ack_file(ack::default_ack_path())
}

/// The interactive app for a real list, with the stored disclaimer acknowledgement loaded.
fn real_app(doc: ListDocument, meta: Meta) -> App {
    App::new(doc)
        .with_meta(meta)
        .with_ack_file(ack::default_ack_path())
}

/// Detects this machine, and measures its RAM bandwidth unless `no_probe`.
/// `announce` prints the "reading your hardware" and "measuring memory" notes on stderr; snapshots pass false.
fn detect_rig(no_probe: bool, announce: bool) -> Rig {
    if announce {
        eprintln!("airig: reading your hardware…");
    }
    let mut rig = rig_detect::detect();
    if !no_probe {
        if announce {
            eprintln!("measuring memory…");
        }
        let p = rig_probe::ram_bandwidth(&rig_probe::ProbeOpts::default());
        rig.measured = Some(Measured {
            ram_read_gbs: p.ram_read_gbs as f32,
            ram_copy_gbs: p.ram_copy_gbs as f32,
            threads_used: p.threads_used as u32,
            probe_ms: p.probe_ms as u32,
            probe_version: p.probe_version,
            busy: p.busy,
        });
    }
    rig
}

/// The data pack to use: `--pack` (one file, any version), else the first pack file that exists in
/// `pack_candidates()`, else the pack built into the binary. A named or found file that cannot be read or
/// parsed is an error; the built-in pack always loads.
fn find_pack(flag: Option<&Path>) -> Result<(AnyPack, String), String> {
    find_pack_in(flag, &pack_candidates())
}

/// `find_pack` with the disk candidates given, so tests can choose them.
fn find_pack_in(flag: Option<&Path>, candidates: &[PathBuf]) -> Result<(AnyPack, String), String> {
    let disk = match flag {
        Some(p) => Some(p.to_path_buf()),
        None => candidates.iter().find(|p| p.is_file()).cloned(),
    };
    match disk {
        Some(path) => {
            let bytes = std::fs::read(&path).map_err(|e| format!("cannot read pack {}: {e}", path.display()))?;
            load_pack(&bytes, &path.display().to_string())
        }
        None => load_pack(BUNDLED_PACK, "built-in pack"),
    }
}

/// Parse a pack of either version and label it `pack <version> · <generated date>`.
fn load_pack(bytes: &[u8], source: &str) -> Result<(AnyPack, String), String> {
    let pack = AnyPack::from_slice(bytes).map_err(|e| format!("cannot load pack {source}: {e}"))?;
    let generated_at = serde_json::from_slice::<Value>(bytes)
        .ok()
        .and_then(|v| v.get("generated_at").and_then(Value::as_str).map(String::from));
    let date = generated_at.as_deref().and_then(|s| s.get(..10)).unwrap_or("undated");
    let version = match pack {
        AnyPack::V11(_) => "v1.1",
        _ => pack.version(),
    };
    let label = format!("pack {version} · {date}");
    Ok((pack, label))
}

/// Pack files on disk in search order: the user data dir, then the repo dev dir; v1.1, v1, then v0 in each.
fn pack_candidates() -> Vec<PathBuf> {
    let user = match std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        Some(dir) => Some(PathBuf::from(dir)),
        None => std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")),
    };
    user.map(|b| b.join("airig"))
        .into_iter()
        .chain(std::iter::once(PathBuf::from(DEV_PACK_DIR)))
        .flat_map(|dir| ["pack-v1.1.json", "pack-v1.json", "pack-v0.json"].map(|f| dir.join(f)))
        .collect()
}

/// The list for this machine: detect, probe (unless `no_probe`), then rank the catalog.
fn real_list(no_probe: bool, pack_flag: Option<&Path>, announce: bool) -> Result<(ListDocument, Meta), String> {
    let mut rig = detect_rig(no_probe, announce);
    let (pack, label) = find_pack(pack_flag)?;
    let models: Value = serde_json::from_str(MODELS_JSON).expect("bundled models.json is JSON");
    let gpus: Value = serde_json::from_str(GPUS_JSON).expect("bundled gpus.json is JSON");
    let entries = rig_list::build_list(&rig, &models, &gpus, Some(&pack), &ListOpts::default());
    rig.notes = rig_list::rig_notes(&rig);
    let doc = ListDocument {
        schema: LIST_SCHEMA.to_string(),
        rig,
        entries,
    };
    Ok((doc, Meta { demo: false, pack: Some(label) }))
}

/// Run the RAM probe and print it: a short summary, or the JSON record with `--json`.
fn print_probe(json: bool) {
    let ram = rig_probe::ram_bandwidth(&rig_probe::ProbeOpts::default());
    if json {
        println!("{}", ram.to_json());
        return;
    }
    println!(
        "ram read:  best {:.1} GB/s, median {:.1} GB/s",
        ram.ram_read_gbs, ram.ram_read_median_gbs
    );
    println!(
        "ram copy:  best {:.1} GB/s, median {:.1} GB/s",
        ram.ram_copy_gbs, ram.ram_copy_median_gbs
    );
    println!(
        "threads {}, buffer {} MiB, {} passes read / {} copy, {} ms",
        ram.threads_used, ram.buffer_mib, ram.passes_read, ram.passes_copy, ram.probe_ms
    );
    if ram.busy {
        println!("note    machine busy during the probe (load or GPU use high): the read may be low");
    }
    match rig_probe::gpu_bandwidth() {
        Some(gbs) => println!("gpu bandwidth: {gbs:.1} GB/s"),
        None => println!("gpu bandwidth: not implemented yet"),
    }
}

/// The detected rig as text: one line per GPU, then RAM, then the measurement if any.
fn print_rig(rig: &Rig) {
    if rig.gpus.is_empty() {
        println!("GPUs    none detected");
    }
    for (i, g) in rig.gpus.iter().enumerate() {
        println!("GPU{i}    {} ({} MB VRAM)", g.name, g.vram_mb);
    }
    for g in &rig.other_gpus {
        println!("other   {} ({})", g.name, g.reason);
    }
    println!("CPU     {}", rig.cpu.name);
    println!("RAM     {:.1} GB", rig.ram_gb);
    match &rig.measured {
        Some(m) => println!("RAM bw  {:.1} GB/s read (measured)", m.ram_read_gbs),
        None => println!("RAM bw  not measured (--no-probe)"),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let accept = cli.accept_disclaimer;
    let no_probe = cli.no_probe;
    let pack_flag = cli.pack.clone();
    let result: Result<(), String> = if accept {
        match ack::default_ack_path() {
            Some(path) => ack::check_or_accept(&path, true),
            None => Err("no config directory: set HOME or XDG_CONFIG_HOME".into()),
        }
    } else {
        Ok(())
    }
    .and_then(|()| match cli.command {
        None if cli.demo => rig_tui::run(demo_app()).map_err(|e| e.to_string()),
        None => {
            let (doc, meta) = real_list(no_probe, pack_flag.as_deref(), true)?;
            run_live(real_app(doc, meta))
        }
        Some(Command::List { json }) if cli.demo => {
            if json {
                println!("{}", rig_tui::list_json(&rig_tui::demo_document()));
                Ok(())
            } else {
                rig_tui::run(demo_app()).map_err(|e| e.to_string())
            }
        }
        Some(Command::List { json }) => {
            let (doc, meta) = real_list(no_probe, pack_flag.as_deref(), true)?;
            if json {
                println!("{}", rig_tui::list_json(&doc));
                Ok(())
            } else {
                run_live(real_app(doc, meta))
            }
        }
        Some(Command::Install { id, start, yes }) => real_list(no_probe, pack_flag.as_deref(), true)
            .and_then(|(doc, _)| install::install_cmd(&doc, &id, start, yes)),
        Some(Command::Uninstall { id }) => install::uninstall_cmd(&id),
        Some(Command::Mcp { allow_install }) => mcp::run(cli.demo, pack_flag.clone(), allow_install),
        Some(Command::Detect { raw: true, .. }) => {
            println!(
                "# airig {} raw dump: sysfs values only, no serial numbers, no host or user names",
                env!("CARGO_PKG_VERSION")
            );
            print!("{}", rig_detect::raw::raw_dump_system());
            Ok(())
        }
        Some(Command::Detect { json, .. }) => {
            let rig = detect_rig(no_probe, true);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rig).expect("Rig always serializes")
                );
            } else {
                print_rig(&rig);
            }
            Ok(())
        }
        Some(Command::Probe { json }) => {
            print_probe(json);
            Ok(())
        }
        Some(Command::Snapshot {
            screen: ScreenArg::Ack,
            width,
            height,
            entry: _,
            ansi,
            real,
        }) => {
            if real {
                let (doc, meta) = real_list(no_probe, pack_flag.as_deref(), false)?;
                print!("{}", rig_tui::snapshot_ack_app(App::new(doc).with_meta(meta), width, height, ansi));
            } else {
                print!("{}", rig_tui::snapshot_ack(width, height, ansi));
            }
            Ok(())
        }
        Some(Command::Snapshot {
            screen,
            width,
            height,
            entry,
            ansi,
            real,
        }) => {
            let mut app = if real {
                let (doc, meta) = real_list(no_probe, pack_flag.as_deref(), false)?;
                App::new(doc).with_meta(meta)
            } else {
                App::new(rig_tui::demo_document())
            };
            match screen {
                ScreenArg::Job => {
                    let id = app.selected_id().unwrap_or_default();
                    app.job = Some(rig_tui::demo_job(&id));
                }
                ScreenArg::Uninstall => rig_tui::demo_uninstall(&mut app),
                _ => {}
            }
            rig_tui::snapshot_app(app, screen.into(), entry, width, height, ansi)
                .map(|text| print!("{text}"))
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("airig: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falls_back_to_built_in_pack_when_no_file_exists() {
        let missing = [PathBuf::from("/nonexistent-airig-test/pack-v1.1.json")];
        let (pack, label) = find_pack_in(None, &missing).expect("built-in pack loads");
        assert!(matches!(pack, AnyPack::V11(_)));
        assert_eq!(label, "pack v1.1 · 2026-12-20");
    }

    #[test]
    fn disk_file_wins_over_built_in() {
        let dir = std::env::temp_dir().join(format!("airig-pack-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pack-v1.1.json");
        // The built-in pack with another generated_at, so the label shows which copy loaded.
        let mut v: Value = serde_json::from_slice(BUNDLED_PACK).unwrap();
        v["generated_at"] = Value::String("1999-01-02T00:00:00+00:00".into());
        std::fs::write(&file, serde_json::to_vec(&v).unwrap()).unwrap();
        let result = find_pack_in(None, &[dir.join("missing.json"), file]);
        let _ = std::fs::remove_dir_all(&dir);
        let (_, label) = result.expect("disk pack loads");
        assert_eq!(label, "pack v1.1 · 1999-01-02");
    }

    #[test]
    fn named_pack_that_is_missing_is_an_error() {
        let missing = PathBuf::from("/nonexistent-airig-test/named.json");
        assert!(find_pack_in(Some(&missing), &[]).is_err());
    }
}
