//! `airig install` and `airig uninstall`, and the install run the TUI calls on Enter then y.
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rig_install::{Config, Progress};
use rig_tui::ack;
use rig_tui::plan::{self, Plan, Step};
use rig_types::ListDocument;

/// True when the plan unpacks an archive that one of its own downloads fetched (an engine).
pub fn has_engine_download(plan: &Plan) -> bool {
    let srcs: Vec<&str> = plan
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Extract { src, .. } => Some(src.as_str()),
            _ => None,
        })
        .collect();
    plan.steps
        .iter()
        .any(|s| matches!(s, Step::Download { dest, .. } if srcs.contains(&dest.as_str())))
}

/// The rule for `--yes` and for a run without a terminal. `tty` is true when stdin is a terminal.
pub fn gate(plan: &Plan, yes: bool, tty: bool) -> Result<(), String> {
    if yes && has_engine_download(plan) {
        return Err(
            "--yes is refused: this plan downloads an engine. Run it in a terminal and answer y".into(),
        );
    }
    if !yes && !tty {
        return Err("not a terminal, so nothing was installed. Pass --yes to install without a prompt \
                    (plans that download an engine always need a terminal)"
            .into());
    }
    Ok(())
}

/// Asks `question [y/N]` and reads one line. Only `y` or `yes` says yes. End of input says no.
pub fn ask_yes(input: &mut dyn BufRead, out: &mut dyn Write) -> io::Result<bool> {
    write!(out, "Install? [y/N] ")?;
    out.flush()?;
    let mut line = String::new();
    input.read_line(&mut line)?;
    let answer = line.trim().to_ascii_lowercase();
    Ok(answer == "y" || answer == "yes")
}

/// The plan as text: what it does, the disk it needs, and the paths `uninstall` would remove.
pub fn print_plan(plan: &Plan, out: &mut dyn Write) -> io::Result<()> {
    writeln!(out, "{} {} on {} ({})", plan.model, plan.quant, plan.engine, plan.mode.label())?;
    writeln!(out, "id: {}", plan.slug)?;
    if !plan.backend_note.is_empty() {
        writeln!(out, "backend: {}", plan.backend_note)?;
    }
    for (i, step) in plan.steps.iter().enumerate() {
        writeln!(out, "  {}. {}", i + 1, step.title())?;
        if let Step::Download { url, bytes, size_gb, sha256, .. } = step {
            writeln!(out, "       url: {url}")?;
            writeln!(out, "       size: {size_gb:.2} GB ({bytes} bytes)")?;
            writeln!(out, "       sha256: {}", short_sha(sha256))?;
        }
    }
    match plan.disk_free_gb {
        Some(free) => writeln!(out, "disk: needs {:.1} GB, {:.1} GB free", plan.disk_needed_gb, free)?,
        None => writeln!(out, "disk: needs {:.1} GB", plan.disk_needed_gb)?,
    }
    if !plan.uninstall.is_empty() {
        writeln!(out, "uninstall removes:")?;
        for p in &plan.uninstall {
            writeln!(out, "  {p}")?;
        }
    }
    Ok(())
}

/// The first 16 hex digits of a SHA-256 and an ellipsis; the placeholder for an unpinned hash as is.
fn short_sha(sha256: &str) -> String {
    if sha256 == plan::NOT_PINNED {
        return sha256.to_owned();
    }
    let head: String = sha256.chars().take(16).collect();
    format!("{head}…")
}

/// Draws the one-line progress on `out` (stderr in the CLI). Keeps the failed step for the error.
pub struct Line<'a> {
    out: &'a mut dyn Write,
    label: String,
    i: usize,
    n: usize,
    step_start: Option<Instant>,
    /// The first byte count of this step and when it was seen, for the rate.
    base: Option<(u64, Instant)>,
    failed: Option<String>,
}

impl<'a> Line<'a> {
    pub fn new(out: &'a mut dyn Write) -> Self {
        Self { out, label: String::new(), i: 0, n: 0, step_start: None, base: None, failed: None }
    }

    /// The failed step as `step i/n (label): error`, if a step failed.
    pub fn failed(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    pub fn event(&mut self, ev: Progress) {
        // Progress output is best effort: a closed stderr must not stop the install.
        let _ = match ev {
            Progress::StepStart { i, n, label } => {
                self.i = i;
                self.n = n;
                self.label = label;
                self.step_start = Some(Instant::now());
                self.base = None;
                write!(self.out, "\r\x1b[K[{i}/{n}] {}", self.label)
            }
            Progress::Bytes { done, total } => {
                let (base, since) = *self.base.get_or_insert((done, Instant::now()));
                let secs = since.elapsed().as_secs_f64();
                let mb = 1e6;
                let rate = if secs > 0.0 { (done - base) as f64 / mb / secs } else { 0.0 };
                write!(
                    self.out,
                    "\r\x1b[K[{}/{}] {}  {:.1}/{:.1} MB  {:.1} MB/s",
                    self.i,
                    self.n,
                    self.label,
                    done as f64 / mb,
                    total as f64 / mb,
                    rate
                )
            }
            Progress::StepDone { i, note } => {
                let note = note.map(|n| format!("  ({n})")).unwrap_or_default();
                writeln!(self.out, "\r\x1b[K[{i}/{}] {} done{note}", self.n, self.label)
            }
            Progress::StepFailed { i, error } => {
                self.failed = Some(format!("install failed at step {i}/{} ({}): {error}", self.n, self.label));
                writeln!(self.out, "\r\x1b[K[{i}/{}] {} FAILED", self.n, self.label)
            }
        };
        let _ = self.out.flush();
    }
}

/// Runs a confirmed plan with the progress line on `out`. Returns the error, named by step.
pub fn run_plan(plan: &Plan, cfg: &Config, out: &mut dyn Write) -> Result<(), String> {
    let mut line = Line::new(out);
    let result = rig_install::execute(plan, rig_install::confirm(plan), cfg, &mut |ev| line.event(ev));
    if let Some(step) = line.failed() {
        return Err(step.to_string());
    }
    let done = result.map_err(|e| e.to_string())?;
    writeln!(out, "installed {} files under {}", done.written.len(), cfg.root.display()).ok();
    for note in &done.notes {
        writeln!(out, "  {note}").ok();
    }
    Ok(())
}

/// How long `airig install --start` waits for llama-server to answer on /health.
const HEALTH_WAIT: Duration = Duration::from_secs(120);
/// Pause between two /health polls.
const HEALTH_POLL: Duration = Duration::from_secs(1);

/// One blocking `GET /health` on `addr` over a plain TcpStream. True only when the status line
/// says 200. Any connect, write or read failure counts as not healthy.
fn health_ok(addr: SocketAddr) -> bool {
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_secs(2)) else {
        return false;
    };
    let timeout = Some(Duration::from_secs(5));
    if stream.set_read_timeout(timeout).is_err() || stream.set_write_timeout(timeout).is_err() {
        return false;
    }
    let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut status = String::new();
    if BufReader::new(stream).read_line(&mut status).is_err() {
        return false;
    }
    status.split_whitespace().nth(1) == Some("200")
}

/// Polls `health_ok` every `poll` until it passes or `wait` is used up. True when it passed.
fn wait_for_health(addr: SocketAddr, wait: Duration, poll: Duration) -> bool {
    let deadline = Instant::now() + wait;
    loop {
        if health_ok(addr) {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        std::thread::sleep(poll.min(deadline - now));
    }
}

/// `airig install <id> [--start] [--yes]`.
pub fn install_cmd(doc: &ListDocument, id: &str, start: bool, yes: bool) -> Result<(), String> {
    let ack_path = ack::default_ack_path().ok_or("no config directory: set HOME or XDG_CONFIG_HOME")?;
    ack::check_or_accept(&ack_path, false)?;
    let i = plan::entry_ids(doc)
        .iter()
        .position(|x| x == id)
        .ok_or_else(|| format!("no entry with id {id}; `airig list` shows the ids"))?;
    let mut plan = plan::build(doc, &doc.entries[i])?;
    let cfg = Config::from_env().map_err(|e| e.to_string())?;
    // The disk the install writes to is the one that holds the install root, not the home disk.
    plan.disk_free_gb = rig_install::free_gb_at(&cfg.root);
    let mut stdout = io::stdout();
    print_plan(&plan, &mut stdout).map_err(|e| e.to_string())?;
    gate(&plan, yes, io::stdin().is_terminal())?;
    if !yes {
        let mut input = io::stdin().lock();
        let ok = ask_yes(&mut input, &mut stdout).map_err(|e| e.to_string())?;
        if !ok {
            writeln!(stdout, "not installed").ok();
            return Ok(());
        }
    }
    run_plan(&plan, &cfg, &mut io::stderr())?;
    if start {
        match &plan.optional_start {
            Some(argv) => {
                let mut start_plan = plan.clone();
                start_plan.steps = vec![Step::Run { argv: argv.clone() }];
                run_plan(&start_plan, &cfg, &mut io::stderr())?;
                let addr = SocketAddr::from(([127, 0, 0, 1], plan::LLAMA_PORT));
                if wait_for_health(addr, HEALTH_WAIT, HEALTH_POLL) {
                    println!("service is up on http://127.0.0.1:{}", plan::LLAMA_PORT);
                } else {
                    return Err(format!(
                        "service did not answer 200 on http://127.0.0.1:{}/health within {} s; see `journalctl --user -u airig-{}`",
                        plan::LLAMA_PORT,
                        HEALTH_WAIT.as_secs(),
                        plan.slug
                    ));
                }
            }
            None => eprintln!("airig: this plan has no start command; nothing was started"),
        }
    }
    Ok(())
}

/// Shows what `uninstall <id>` would remove, asks y/N, removes it, and prints what was removed.
/// Returns the removed paths (empty when the user said no).
pub fn uninstall_with(
    cfg: &Config,
    id: &str,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
) -> Result<Vec<PathBuf>, String> {
    let listed = rig_install::listed(id, cfg)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("nothing is installed for {id}"))?;
    writeln!(out, "uninstall {id} removes:").map_err(|e| e.to_string())?;
    for p in &listed {
        writeln!(out, "  {}", p.display()).map_err(|e| e.to_string())?;
    }
    if !ask_yes(input, out).map_err(|e| e.to_string())? {
        writeln!(out, "not removed").map_err(|e| e.to_string())?;
        return Ok(Vec::new());
    }
    let removed = rig_install::uninstall(id, cfg).map_err(|e| e.to_string())?;
    writeln!(out, "removed {} paths:", removed.len()).map_err(|e| e.to_string())?;
    for p in &removed {
        writeln!(out, "  {}", p.display()).map_err(|e| e.to_string())?;
    }
    Ok(removed)
}

/// `airig uninstall <id>` on the real install root.
pub fn uninstall_cmd(id: &str) -> Result<(), String> {
    let cfg = Config::from_env().map_err(|e| e.to_string())?;
    let stdin = io::stdin();
    uninstall_with(&cfg, id, &mut stdin.lock(), &mut io::stdout()).map(|_| ())
}

/// The installer hook for the TUI: runs a confirmed plan and maps its progress to the TUI's type.
pub fn tui_install(
    plan: &Plan,
    on: &mut dyn FnMut(rig_tui::events::Progress),
) -> Result<String, String> {
    let cfg = Config::from_env().map_err(|e| e.to_string())?;
    let result = rig_install::execute(plan, rig_install::confirm(plan), &cfg, &mut |ev| {
        on(map_progress(ev))
    });
    let done = result.map_err(|e| e.to_string())?;
    Ok(format!("{} files under {}", done.written.len(), cfg.root.display()))
}

fn map_progress(ev: rig_install::Progress) -> rig_tui::events::Progress {
    use rig_tui::events::Progress as T;
    match ev {
        rig_install::Progress::StepStart { i, n, label } => T::StepStart { i, n, label },
        rig_install::Progress::Bytes { done, total } => T::Bytes { done, total },
        rig_install::Progress::StepDone { i, note } => T::StepDone { i, note },
        rig_install::Progress::StepFailed { i, error } => T::StepFailed { i, error },
    }
}

/// The uninstall hook for the TUI: the same removal `airig uninstall` does, after the TUI's own y.
pub fn tui_uninstall(id: &str) -> Result<usize, String> {
    let cfg = Config::from_env().map_err(|e| e.to_string())?;
    rig_install::uninstall(id, &cfg).map(|r| r.len()).map_err(|e| e.to_string())
}

/// Whether `id` has an install manifest under the install root.
pub fn tui_installed(id: &str) -> bool {
    Config::from_env()
        .ok()
        .and_then(|cfg| rig_install::listed(id, &cfg).ok().flatten())
        .is_some()
}
