//! Executes the typed steps of a `rig_tui::plan::Plan` safely.
//!
//! Rules, each enforced in code and covered by a test in `src/tests.rs`:
//! - Downloads start only at pinned Hugging Face or allow-listed GitHub release URLs, over
//!   https, and follow at most five redirects to known CDN hosts (`allow`).
//! - A download streams to `<dest>.part`, hashes while writing, resumes with `Range`, and is
//!   deleted when the byte count or SHA-256 does not match. `NOT_PINNED` is refused.
//! - Writes stay under the install root, plus the one systemd unit path (`paths`).
//! - `Run` takes argv only, never a shell or a privilege escalator, with cwd = the root.
//! - Every written path is recorded in `<root>/manifests/<id>.json` for `uninstall`.
//! - `execute` needs a `Confirmed` token, which only `confirm` creates.

pub mod allow;
mod extract;
mod disk;
mod download;
mod exec;
mod manifest;
mod paths;
#[cfg(test)]
mod tests;

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rig_tui::plan::{Plan, Step};

pub use allow::AllowList;
pub use disk::free_gb_at;

/// Why an install stopped.
#[derive(Debug)]
pub enum InstallError {
    /// A rule refused the plan or a step before its side effects.
    Refused(String),
    /// The step kind is not executed by this crate yet.
    Unsupported(&'static str),
    /// The bytes or SHA-256 did not match the pin; the partial file was deleted.
    Integrity(String),
    /// HTTP or transport failure.
    Network(String),
    /// A program or manifest operation failed.
    Failed(String),
    Io(io::Error),
}

impl fmt::Display for InstallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(m) => write!(f, "refused: {m}"),
            Self::Unsupported(k) => write!(f, "unsupported step: {k}"),
            Self::Integrity(m) => write!(f, "integrity: {m}"),
            Self::Network(m) => write!(f, "network: {m}"),
            Self::Failed(m) => write!(f, "failed: {m}"),
            Self::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for InstallError {}

impl From<io::Error> for InstallError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, InstallError>;

/// Where installs write, and which hosts downloads may use.
#[derive(Debug, Clone)]
pub struct Config {
    pub root: PathBuf,
    /// Used to expand `~/` and to find the one systemd unit path.
    pub home: PathBuf,
    pub allow: AllowList,
}

impl Config {
    /// The default install root: `$XDG_DATA_HOME/airig`, else `~/.local/share/airig`.
    pub fn from_env() -> Result<Self> {
        let home = std::env::var_os("HOME")
            .filter(|h| !h.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| InstallError::Refused("HOME is not set".into()))?;
        let data = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|d| d.is_absolute());
        let root = match data {
            Some(d) => d.join("airig"),
            None => home.join(".local/share/airig"),
        };
        Ok(Self::new(root, home))
    }

    /// A config with the public download policy and an explicit root and home.
    pub fn new(root: PathBuf, home: PathBuf) -> Self {
        Self { root, home, allow: AllowList::default_policy() }
    }
}

/// Proof that the user confirmed one plan. Only [`confirm`] creates it.
#[derive(Debug)]
pub struct Confirmed {
    plan_id: String,
    _private: (),
}

/// Creates the confirmation token for `plan`. The token is bound to the plan's id.
pub fn confirm(plan: &Plan) -> Confirmed {
    Confirmed { plan_id: plan.slug.clone(), _private: () }
}

/// What an install wrote, and what it skipped (each skip is also a line in `notes`).
#[derive(Debug, Default)]
pub struct Installed {
    pub written: Vec<PathBuf>,
    /// One line per skipped step, e.g. "engine already present ... skipped" or
    /// "<path> already present, verified".
    pub notes: Vec<String>,
}

/// One checked step, with every path already resolved.
enum Action {
    Download { url: String, dest: PathBuf, part: PathBuf, bytes: u64, sha256: String },
    Write { path: PathBuf, body: String },
    Extract { src: PathBuf, dest: PathBuf, format: extract::Format },
    Run { argv: Vec<String> },
    /// A step that is not run; the note is logged in `Installed::notes`.
    Skip { note: String },
}

/// What [`execute`] reports while it runs. Step numbers `i` start at 1 and go up to `n`.
#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    StepStart { i: usize, n: usize, label: String },
    /// Bytes of the download in the current step. Sent at most about every 100 ms.
    Bytes { done: u64, total: u64 },
    /// `note` is the skip note of the step, when the step was skipped or verified.
    StepDone { i: usize, note: Option<String> },
    StepFailed { i: usize, error: String },
}

/// Runs `plan`. All steps are checked before the first side effect.
/// `progress` gets one `StepStart` and one `StepDone` or `StepFailed` per step.
pub fn execute(
    plan: &Plan,
    token: Confirmed,
    cfg: &Config,
    progress: &mut dyn FnMut(Progress),
) -> Result<Installed> {
    if token.plan_id != plan.slug {
        return Err(InstallError::Refused("the confirmation is for a different plan".into()));
    }
    paths::check_id(&plan.slug)?;
    let actions = check_steps(plan, cfg)?;
    fs::create_dir_all(&cfg.root)?;
    let mut manifest = manifest::Manifest::open(&cfg.root, &plan.slug)?;
    let mut written = Vec::new();
    let mut notes = Vec::new();
    // Downloads that finished their hash check in this run; an extract source must be one.
    let mut completed: Vec<PathBuf> = Vec::new();
    let n = actions.len();
    for (idx, action) in actions.into_iter().enumerate() {
        let i = idx + 1;
        progress(Progress::StepStart { i, n, label: plan.steps[idx].title() });
        let notes_before = notes.len();
        let result = (|| -> Result<()> {
            match action {
                Action::Skip { note } => notes.push(note),
                Action::Download { dest, bytes, sha256, .. } if download::already_verified(&dest, bytes, &sha256)? => {
                    // Listed in the manifest so that `uninstall` removes it, as the plan says.
                    manifest.record(&dest)?;
                    notes.push(format!("{} already present, verified", dest.display()));
                    completed.push(dest);
                }
                Action::Download { url, dest, part, bytes, sha256 } => {
                    manifest.record(&dest)?;
                    manifest.record(&part)?;
                    let mut on_bytes = |done, total| progress(Progress::Bytes { done, total });
                    download::fetch(
                        &download::agent(),
                        &cfg.allow,
                        &url,
                        &dest,
                        &part,
                        (bytes, &sha256),
                        &mut on_bytes,
                    )?;
                    completed.push(dest.clone());
                    written.push(dest);
                }
                Action::Extract { src, dest, format } => {
                    if !completed.contains(&src) || !manifest.contains(&src) {
                        return Err(InstallError::Refused(format!(
                            "{} was not downloaded and verified by this plan",
                            src.display()
                        )));
                    }
                    let mut made = Vec::new();
                    let result = extract::extract(&src, &dest, format, extract::Limits::default(), &mut made);
                    for p in &made {
                        manifest.stage(p);
                    }
                    let saved = manifest.flush();
                    result?;
                    saved?;
                    written.extend(made);
                }
                Action::Write { path, body } => {
                    manifest.record(&path)?;
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&path, body)?;
                    written.push(path);
                }
                Action::Run { argv } => exec::run(&argv, &cfg.root, &plan.slug)?,
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                let note = (notes.len() > notes_before).then(|| notes[notes.len() - 1].clone());
                progress(Progress::StepDone { i, note });
            }
            Err(e) => {
                progress(Progress::StepFailed { i, error: e.to_string() });
                return Err(e);
            }
        }
    }
    Ok(Installed { written, notes })
}

fn check_steps(plan: &Plan, cfg: &Config) -> Result<Vec<Action>> {
    let mut out = Vec::new();
    // The `dest` of each earlier download, as written in the plan.
    let mut downloads: Vec<String> = Vec::new();
    let engine = engine_present(plan, cfg);
    // The archive sources of the extract steps that unpack an engine already on disk.
    let skipped_srcs = engine_extract_srcs(plan, cfg, engine.as_deref());
    for step in &plan.steps {
        match step {
            Step::Download { dest, .. } if skipped_srcs.contains(dest) => {
                out.push(Action::Skip {
                    note: format!("engine already present, skipped download of {dest}"),
                });
            }
            Step::Extract { src, .. } if skipped_srcs.contains(src) => {
                out.push(Action::Skip { note: format!("engine already present, skipped extract of {src}") });
            }
            Step::Download { url, dest, bytes, sha256, .. } => {
                downloads.push(dest.clone());
                download::check_pin(sha256)?;
                cfg.allow.validate_initial(url)?;
                let dest = paths::resolve(dest, cfg, &plan.slug)?;
                let part = download::part_path(&dest);
                paths::refuse_symlink(&part)?;
                out.push(Action::Download {
                    url: url.clone(),
                    dest,
                    part,
                    bytes: *bytes,
                    sha256: sha256.clone(),
                });
            }
            Step::Extract { src, dest } => {
                extract::format_of(src)?;
                if !downloads.contains(src) {
                    return Err(InstallError::Refused(format!(
                        "extract source {src} is not the dest of an earlier download in this plan"
                    )));
                }
                let src_path = paths::resolve(src, cfg, &plan.slug)?;
                let dest_path = extract::check_dest(dest, cfg)?;
                out.push(Action::Extract { src: src_path, dest: dest_path, format: extract::format_of(src)? });
            }
            Step::WriteFile { path, content, .. } => {
                let path = paths::resolve(path, cfg, &plan.slug)?;
                let mut body = content.join("\n");
                body.push('\n');
                out.push(Action::Write { path, body });
            }
            Step::Run { argv } => {
                exec::check_argv(argv, &cfg.root, &plan.slug)?;
                out.push(Action::Run { argv: argv.clone() });
            }
            Step::EnginePull { .. } | Step::Health { .. } => {
                return Err(InstallError::Unsupported(step.kind()));
            }
        }
    }
    Ok(out)
}

/// The engine binary of `plan` (`engine_check`, under the root) when it is already a regular file.
fn engine_present(plan: &Plan, cfg: &Config) -> Option<PathBuf> {
    let rel = plan.engine_check.as_ref()?;
    let bin = cfg.root.join(rel);
    let meta = fs::symlink_metadata(&bin).ok()?;
    (meta.is_file() && !meta.file_type().is_symlink()).then_some(bin)
}

/// The `src` of each extract step whose `dest` holds the engine binary, when that binary is present.
fn engine_extract_srcs(plan: &Plan, cfg: &Config, engine: Option<&Path>) -> Vec<String> {
    let Some(bin) = engine else {
        return Vec::new();
    };
    plan.steps
        .iter()
        .filter_map(|s| match s {
            Step::Extract { src, dest } => {
                let dir = extract::check_dest(dest, cfg).ok()?;
                bin.starts_with(&dir).then(|| src.clone())
            }
            _ => None,
        })
        .collect()
}

/// The paths the manifest of `id` lists, or `None` when nothing is installed for `id`.
/// It removes nothing: the CLI shows these before `uninstall`.
pub fn listed(id: &str, cfg: &Config) -> Result<Option<Vec<PathBuf>>> {
    paths::check_id(id)?;
    manifest::read(&cfg.root, id)
}

/// Removes exactly the paths recorded in the manifest for `id`, then the manifest.
/// Returns the paths that were removed.
pub fn uninstall(id: &str, cfg: &Config) -> Result<Vec<PathBuf>> {
    paths::check_id(id)?;
    let listed = manifest::read(&cfg.root, id)?
        .ok_or_else(|| InstallError::Refused(format!("no manifest for {id}")))?;
    let mut files = Vec::with_capacity(listed.len());
    let mut dirs = Vec::new();
    for p in &listed {
        let raw = p
            .to_str()
            .ok_or_else(|| InstallError::Refused("manifest path is not UTF-8".into()))?;
        // `resolve` refuses symlinks and directories at the leaf, so for those the parent is
        // resolved and the leaf name is kept as it is (the link itself, never what it points to).
        let kind = fs::symlink_metadata(raw).ok().map(|m| (m.file_type().is_symlink(), m.is_dir()));
        match kind {
            Some((true, _)) | Some((_, true)) => {
                let parent = p.parent().and_then(Path::to_str).ok_or_else(|| {
                    InstallError::Refused(format!("{raw} has no parent directory"))
                })?;
                let name = p.file_name().ok_or_else(|| InstallError::Refused(format!("{raw} has no name")))?;
                let parent = paths::canonical(Path::new(parent))?;
                if !parent.starts_with(paths::canonical(&cfg.root)?) {
                    return Err(InstallError::Refused(format!("{raw} is outside the install root")));
                }
                let t = parent.join(name);
                if matches!(kind, Some((false, true))) {
                    dirs.push(t);
                } else {
                    files.push(t);
                }
            }
            _ => files.push(paths::resolve(raw, cfg, id)?),
        }
    }
    let mut removed = Vec::new();
    for t in files {
        match fs::remove_file(&t) {
            Ok(()) => removed.push(t),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    // Deepest directories first; a directory that still holds other files is kept.
    for d in dirs.into_iter().rev() {
        let empty = match fs::read_dir(&d) {
            Ok(mut it) => it.next().is_none(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => return Err(e.into()),
        };
        if empty {
            fs::remove_dir(&d)?;
            removed.push(d);
        }
    }
    manifest::remove(&cfg.root, id)?;
    Ok(removed)
}

/// The manifest file for `id` under `root`.
pub fn manifest_path(root: &Path, id: &str) -> PathBuf {
    manifest::path_for(root, id)
}
