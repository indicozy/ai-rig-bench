//! `Run` steps: argv only, no shell, no privilege escalation, cwd = the install root.
//!
//! Allowlist. A run may execute only:
//! (a) a binary whose canonical path is under the install root, given as an absolute path; or
//! (b) `systemctl --user <verb> [airig-<slug>.service]`, with `systemctl` resolved from
//!     `/usr/bin` or `/bin`. `daemon-reload` takes no unit; the other verbs take exactly the
//!     plan's own unit.
//! Everything else is refused, including shells, sudo, env, python and curl.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::{InstallError, Result};

/// The `systemctl --user` verbs a plan may run.
const SYSTEMCTL_VERBS: &[&str] = &["daemon-reload", "start", "stop", "enable", "disable", "status"];

fn refused(msg: impl Into<String>) -> InstallError {
    InstallError::Refused(msg.into())
}

/// Confirm time: validates argv without running it and returns the program path that would be
/// executed. A root binary gets only a lexical check here, because an earlier step of the same
/// plan may create it and it need not exist yet. `run` repeats the full canonical check.
pub fn check_argv(argv: &[String], root: &Path, slug: &str) -> Result<PathBuf> {
    let first = argv.first().ok_or_else(|| refused("empty argv"))?;
    if first == "systemctl" {
        return check_systemctl(argv, slug);
    }
    check_root_binary_lexical(first, root)
}

/// Run time, just before spawning: the full check, on the canonical program path.
fn check_argv_at_run(argv: &[String], root: &Path, slug: &str) -> Result<PathBuf> {
    let first = argv.first().ok_or_else(|| refused("empty argv"))?;
    if first == "systemctl" {
        return check_systemctl(argv, slug);
    }
    check_root_binary(first, root)
}

/// Lexical only: an absolute path with no `..` component, under the configured root.
fn check_root_binary_lexical(first: &str, root: &Path) -> Result<PathBuf> {
    let raw = Path::new(first);
    if !raw.is_absolute() {
        return Err(refused(format!(
            "{first:?} is not an absolute path; only binaries under the install root may run"
        )));
    }
    if raw.components().any(|c| c == Component::ParentDir) {
        return Err(refused(format!("{first:?} contains `..`, which is refused")));
    }
    if !raw.starts_with(root) {
        return Err(refused(format!("{first:?} is outside the install root")));
    }
    Ok(raw.to_path_buf())
}

/// Run time: an absolute path whose canonical form (symlinks resolved) lies under the canonical
/// root, and which is an existing file.
fn check_root_binary(first: &str, root: &Path) -> Result<PathBuf> {
    let raw = Path::new(first);
    if !raw.is_absolute() {
        return Err(refused(format!(
            "{first:?} is not an absolute path; only binaries under the install root may run"
        )));
    }
    let root = fs::canonicalize(root).map_err(|e| refused(format!("install root: {e}")))?;
    let program = fs::canonicalize(raw).map_err(|e| refused(format!("{first:?}: {e}")))?;
    if !program.starts_with(&root) {
        return Err(refused(format!(
            "{first:?} resolves to {} which is outside the install root",
            program.display()
        )));
    }
    if !program.is_file() {
        return Err(refused(format!("{first:?} is not a file")));
    }
    Ok(program)
}

/// `systemctl` from `/usr/bin` or `/bin`, with `--user`, an allowed verb, and the plan's unit.
fn check_systemctl(argv: &[String], slug: &str) -> Result<PathBuf> {
    let found = ["/usr/bin/systemctl", "/bin/systemctl"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
        .ok_or_else(|| refused("systemctl is not in /usr/bin or /bin"))?;
    let program = fs::canonicalize(&found)?;
    let dirs: Vec<PathBuf> = ["/usr/bin", "/bin"]
        .iter()
        .filter_map(|d| fs::canonicalize(d).ok())
        .collect();
    let in_system_dir = program.parent().is_some_and(|p| dirs.iter().any(|d| d == p));
    if !in_system_dir || program.file_name().and_then(|n| n.to_str()) != Some("systemctl") {
        return Err(refused(format!("systemctl resolves to {}, not /usr/bin or /bin", program.display())));
    }

    if argv.get(1).map(String::as_str) != Some("--user") {
        return Err(refused("systemctl is only allowed with --user"));
    }
    let verb = argv.get(2).map(String::as_str).ok_or_else(|| refused("systemctl needs a verb"))?;
    if !SYSTEMCTL_VERBS.contains(&verb) {
        return Err(refused(format!("systemctl --user {verb} is not allowed")));
    }
    if verb == "daemon-reload" {
        if argv.len() != 3 {
            return Err(refused("systemctl --user daemon-reload takes no further arguments"));
        }
    } else {
        let unit = format!("airig-{slug}.service");
        if argv.len() != 4 || argv[3] != unit {
            return Err(refused(format!("systemctl --user {verb} must name exactly {unit}")));
        }
    }
    Ok(program)
}

/// Runs argv with the install root as the working directory and waits for it to exit.
pub fn run(argv: &[String], root: &Path, slug: &str) -> Result<()> {
    let program = check_argv_at_run(argv, root, slug)?;
    let status = Command::new(&program)
        .args(&argv[1..])
        .current_dir(root)
        .status()
        .map_err(|e| InstallError::Failed(format!("{}: {e}", argv[0])))?;
    if status.success() {
        Ok(())
    } else {
        Err(InstallError::Failed(format!("{} exited with {status}", argv[0])))
    }
}
