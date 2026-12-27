//! Write-path rules: the install root, plus the one systemd unit path.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::{Config, InstallError, Result};

/// A plan id is used in file names, so it must be a plain slug.
pub fn check_id(id: &str) -> Result<()> {
    let ok = !id.is_empty()
        && id.len() <= 80
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_');
    if ok {
        Ok(())
    } else {
        Err(InstallError::Refused(format!("plan id {id:?} is not a plain slug")))
    }
}

/// Expands `~/` and resolves relative paths under the root. Rejects any `..` segment.
pub(crate) fn expand(raw: &str, cfg: &Config) -> Result<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(InstallError::Refused("empty or NUL path".into()));
    }
    if raw.split('/').any(|s| s == "..") {
        return Err(InstallError::Refused(format!("{raw} contains '..'")));
    }
    let p = if let Some(rest) = raw.strip_prefix("~/") {
        cfg.home.join(rest)
    } else if Path::new(raw).is_absolute() {
        PathBuf::from(raw)
    } else {
        cfg.root.join(raw)
    };
    Ok(p)
}

/// Canonical form of `p`: the deepest existing ancestor is canonicalised, and the
/// components below it are appended as written. Symlinks above the leaf are followed.
pub fn canonical(p: &Path) -> Result<PathBuf> {
    let mut rest: Vec<&OsStr> = Vec::new();
    let mut cur = p;
    loop {
        match fs::symlink_metadata(cur) {
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let name = cur
                    .file_name()
                    .ok_or_else(|| InstallError::Refused(format!("cannot resolve {}", p.display())))?;
                rest.push(name);
                cur = cur
                    .parent()
                    .ok_or_else(|| InstallError::Refused(format!("cannot resolve {}", p.display())))?;
            }
            Err(e) => return Err(e.into()),
        }
    }
    let mut out = fs::canonicalize(cur)?;
    for name in rest.iter().rev() {
        out.push(name);
    }
    Ok(out)
}

/// Refuses a path whose final component is a symlink or a directory.
pub fn refuse_symlink(p: &Path) -> Result<()> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.file_type().is_symlink() => {
            Err(InstallError::Refused(format!("{} is a symlink", p.display())))
        }
        Ok(m) if m.is_dir() => Err(InstallError::Refused(format!("{} is a directory", p.display()))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Resolves a write target for plan `id`. Returns the canonical path to write.
///
/// Allowed: anything under the canonical install root, and exactly
/// `<home>/.config/systemd/user/airig-<id>.service`.
pub fn resolve(raw: &str, cfg: &Config, id: &str) -> Result<PathBuf> {
    let lexical = expand(raw, cfg)?;
    if !lexical.is_absolute() {
        return Err(InstallError::Refused(format!("{raw} is not an absolute path")));
    }
    refuse_symlink(&lexical)?;
    let canon = canonical(&lexical)?;
    if canon.starts_with(canonical(&cfg.root)?) {
        return Ok(canon);
    }
    let unit = canonical(&cfg.home)?
        .join(".config/systemd/user")
        .join(format!("airig-{id}.service"));
    if canon == unit {
        return Ok(canon);
    }
    Err(InstallError::Refused(format!(
        "{raw} is outside the install root {}",
        cfg.root.display()
    )))
}
