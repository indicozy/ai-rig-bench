//! Archive extraction for `Extract` steps: `.tar.gz` and `.zip` files that this plan downloaded
//! and hash-checked. Every entry is checked before it is written, and every path made is listed
//! in `made` so the caller can record it in the manifest.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use crate::{paths, Config, InstallError, Result};

/// Total uncompressed bytes one archive may expand to.
pub const MAX_BYTES: u64 = 2 << 30;
/// Entries (files, directories and links) one archive may hold.
pub const MAX_ENTRIES: u64 = 10_000;

const S_IFMT: u32 = 0o170_000;
const S_IFREG: u32 = 0o100_000;
const S_IFDIR: u32 = 0o040_000;
const S_IFLNK: u32 = 0o120_000;

/// The caps applied to one extraction. Tests pass smaller ones.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub bytes: u64,
    pub entries: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self { bytes: MAX_BYTES, entries: MAX_ENTRIES }
    }
}

/// The archive formats this step reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    TarGz,
    Zip,
}

/// The format named by the source file name. Other names are refused.
pub fn format_of(src: &str) -> Result<Format> {
    if src.ends_with(".tar.gz") {
        Ok(Format::TarGz)
    } else if src.ends_with(".zip") {
        Ok(Format::Zip)
    } else {
        Err(refused(format!("{src} is not a .tar.gz or .zip archive")))
    }
}

/// The destination directory of an extract step: under the canonical install root, not the root
/// itself, not inside `manifests/`, and not a symlink. Returns the canonical path.
pub fn check_dest(raw: &str, cfg: &Config) -> Result<PathBuf> {
    let lexical = paths::expand(raw, cfg)?;
    if !lexical.is_absolute() {
        return Err(refused(format!("{raw} is not an absolute path")));
    }
    if matches!(fs::symlink_metadata(&lexical), Ok(m) if m.file_type().is_symlink()) {
        return Err(refused(format!("{raw} is a symlink")));
    }
    let root = paths::canonical(&cfg.root)?;
    let canon = paths::canonical(&lexical)?;
    if !canon.starts_with(&root) || canon == root || canon.starts_with(root.join("manifests")) {
        return Err(refused(format!("{raw} is not a directory under the install root")));
    }
    Ok(canon)
}

fn refused(msg: impl Into<String>) -> InstallError {
    InstallError::Refused(msg.into())
}

fn archive_err(e: impl std::fmt::Display) -> InstallError {
    InstallError::Failed(format!("archive: {e}"))
}

/// Extracts `src` into `dest` (created if missing). `dest` must be a canonical path from
/// [`check_dest`]. Every path created is pushed to `made`, even when an error stops the run.
pub fn extract(src: &Path, dest: &Path, format: Format, limits: Limits, made: &mut Vec<PathBuf>) -> Result<()> {
    if !dest.exists() {
        fs::create_dir_all(dest)?;
        made.push(dest.to_path_buf());
    }
    let root = fs::canonicalize(dest)?;
    let file = File::open(src)?;
    let mut budget = Budget::new(limits);
    match format {
        Format::TarGz => {
            // The cap covers the whole decompressed stream, headers and padding included.
            let stream = Capped {
                inner: flate2::read::GzDecoder::new(file),
                left: limits.bytes.saturating_add(STREAM_OVERHEAD),
            };
            extract_tar(stream, &root, &mut budget, made).map_err(cap_refused)
        }
        Format::Zip => extract_zip(file, &root, &mut budget, made),
    }
}

/// Extra decompressed bytes allowed on top of the content cap, for tar headers and padding.
const STREAM_OVERHEAD: u64 = 64 << 20;
const CAP_MSG: &str = "decompressed archive stream exceeds the size cap";

/// Counts every byte the decompressed stream produces and errors once `left` runs out.
struct Capped<R> {
    inner: R,
    left: u64,
}

impl<R: Read> Read for Capped<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        let n64 = n as u64;
        if n64 > self.left {
            return Err(io::Error::new(io::ErrorKind::InvalidData, CAP_MSG));
        }
        self.left -= n64;
        Ok(n)
    }
}

/// The stream cap trips inside tar parsing; report that as a refusal, not an I/O failure.
fn cap_refused(e: InstallError) -> InstallError {
    match e {
        InstallError::Io(io)
            if io.kind() == io::ErrorKind::InvalidData && io.get_ref().is_some_and(|r| r.to_string() == CAP_MSG) =>
        {
            refused(CAP_MSG)
        }
        other => other,
    }
}

/// What is left of the size and entry caps.
struct Budget {
    bytes: u64,
    entries: u64,
}

impl Budget {
    fn new(limits: Limits) -> Self {
        Self { bytes: limits.bytes, entries: limits.entries }
    }

    fn entry(&mut self) -> Result<()> {
        if self.entries == 0 {
            return Err(refused("archive has more entries than the cap allows"));
        }
        self.entries -= 1;
        Ok(())
    }

    /// Refuses a file whose declared size is already past the cap.
    fn declared(&self, size: u64) -> Result<()> {
        if size > self.bytes {
            return Err(refused("archive expands past the size cap"));
        }
        Ok(())
    }

    /// Copies counting the bytes actually produced, so a lying header cannot pass.
    fn copy<R: Read, W: Write>(&mut self, from: &mut R, to: &mut W) -> Result<()> {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = from.read(&mut buf)?;
            if n == 0 {
                return Ok(());
            }
            let n64 = n as u64;
            if n64 > self.bytes {
                return Err(refused("archive expands past the size cap"));
            }
            self.bytes -= n64;
            to.write_all(&buf[..n])?;
        }
    }
}

/// Relative path of an entry: normal components only. Absolute paths and `..` are refused.
fn entry_rel(name: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for c in name.components() {
        match c {
            Component::Normal(s) => {
                let s = s.to_str().ok_or_else(|| refused("entry name is not UTF-8"))?;
                out.push(s.to_owned());
            }
            Component::CurDir => {}
            _ => return Err(refused(format!("entry {} is absolute or contains `..`", name.display()))),
        }
    }
    Ok(out)
}

/// The plain name a symlink or hard link may point at: exactly one normal path component, with
/// no `/`, no `..`, no `.`, not empty. Such a target is always a sibling of the entry, so it
/// cannot leave the directory the entry sits in.
fn plain_name(target: &Path) -> Result<&str> {
    let refuse = || refused(format!("link target {} is not a plain file name in the same directory", target.display()));
    let s = target.to_str().ok_or_else(refuse)?;
    if s.is_empty() || s.contains('/') || s.contains('\\') {
        return Err(refuse());
    }
    let mut comps = target.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(s),
        _ => Err(refuse()),
    }
}

/// Walks the directory components `dirs` down from `root`. Each existing component must be a
/// real directory: a symlink is refused, so nothing is ever written through one. Missing
/// directories are created and recorded in `created` when it is given, and refused otherwise.
fn walk_dirs(root: &Path, dirs: &[String], mut created: Option<&mut Vec<PathBuf>>) -> Result<PathBuf> {
    let mut cur = root.to_path_buf();
    for d in dirs {
        cur.push(d);
        match fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() => {
                return Err(refused(format!("{} is a symlink; entries are never written through one", cur.display())));
            }
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(refused(format!("{} is not a directory", cur.display()))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => match created.as_mut() {
                Some(made) => {
                    fs::create_dir(&cur)?;
                    made.push(cur.clone());
                }
                None => return Err(refused(format!("{} does not exist", cur.display()))),
            },
            Err(e) => return Err(e.into()),
        }
    }
    Ok(cur)
}

/// The path of `rel` under `root`. Missing parent directories are created one by one; every
/// existing component on the way must be a real directory. An existing symlink at the final
/// path is refused, so no entry ever overwrites or writes through a symlink.
fn place(root: &Path, rel: &[String], made: &mut Vec<PathBuf>) -> Result<PathBuf> {
    let Some((name, dirs)) = rel.split_last() else {
        return Err(refused("an entry names the destination itself"));
    };
    let cur = walk_dirs(root, dirs, Some(made))?.join(name);
    match fs::symlink_metadata(&cur) {
        Ok(m) if m.file_type().is_symlink() => {
            Err(refused(format!("{} is an existing symlink", cur.display())))
        }
        _ => Ok(cur),
    }
}

/// Creates the symlink `at` -> `target`. Defence in depth: once made, the link must still
/// resolve under `root`, otherwise it is removed and the entry refused.
fn make_link(root: &Path, target: &Path, at: &Path, made: &mut Vec<PathBuf>) -> Result<()> {
    make_symlink(target, at)?;
    made.push(at.to_path_buf());
    if matches!(fs::canonicalize(at), Ok(real) if !real.starts_with(root)) {
        fs::remove_file(at)?;
        return Err(refused(format!("symlink {} resolves outside the destination", at.display())));
    }
    Ok(())
}

fn make_dir(root: &Path, rel: &[String], made: &mut Vec<PathBuf>) -> Result<()> {
    let target = place(root, rel, made)?;
    if !target.is_dir() {
        fs::create_dir(&target)?;
        made.push(target);
    }
    Ok(())
}

/// Writes a regular file. Only the exec bit survives, and only for files that had one; the
/// setuid and setgid bits never do.
fn write_file<R: Read>(
    root: &Path,
    rel: &[String],
    mode: u32,
    from: &mut R,
    budget: &mut Budget,
    made: &mut Vec<PathBuf>,
) -> Result<()> {
    let target = place(root, rel, made)?;
    if target.is_dir() {
        return Err(refused(format!("{} is a directory", target.display())));
    }
    let mut out = File::create(&target)?;
    budget.copy(from, &mut out)?;
    drop(out);
    let exec = mode & 0o111 != 0;
    set_mode(&target, if exec { 0o755 } else { 0o644 })?;
    made.push(target);
    Ok(())
}

#[cfg(unix)]
fn set_mode(p: &Path, mode: u32) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(p, fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn set_mode(_p: &Path, _mode: u32) -> io::Result<()> {
    Ok(())
}

#[cfg(unix)]
fn make_symlink(target: &Path, link: &Path) -> Result<()> {
    std::os::unix::fs::symlink(target, link)?;
    Ok(())
}

#[cfg(not(unix))]
fn make_symlink(_target: &Path, _link: &Path) -> Result<()> {
    Err(refused("symlinks cannot be made on this platform"))
}

fn extract_tar<R: Read>(reader: R, root: &Path, budget: &mut Budget, made: &mut Vec<PathBuf>) -> Result<()> {
    use tar::EntryType;
    let mut archive = tar::Archive::new(reader);
    for entry in archive.entries()? {
        let mut entry = entry?;
        budget.entry()?;
        let rel = entry_rel(&entry.path()?)?;
        let kind = entry.header().entry_type();
        let mode = entry.header().mode()?;
        let size = entry.header().size()?;
        let link = entry.link_name()?.map(|c| c.into_owned());
        match kind {
            EntryType::Regular | EntryType::Continuous => {
                budget.declared(size)?;
                write_file(root, &rel, mode, &mut entry, budget, made)?;
            }
            EntryType::Directory => make_dir(root, &rel, made)?,
            EntryType::Symlink => {
                let target = link.ok_or_else(|| refused("symlink entry has no target"))?;
                plain_name(&target)?;
                let at = place(root, &rel, made)?;
                make_link(root, &target, &at, made)?;
            }
            EntryType::Link => {
                let target = link.ok_or_else(|| refused("hard link has no target"))?;
                let name = plain_name(&target)?;
                let Some((_, dirs)) = rel.split_last() else {
                    return Err(refused("an entry names the destination itself"));
                };
                // The link must name a regular file already extracted into the same directory.
                let src = walk_dirs(root, dirs, None)?.join(name);
                let meta = fs::symlink_metadata(&src)
                    .map_err(|_| refused("hard link target is not an extracted file"))?;
                if !meta.is_file() || !fs::canonicalize(&src)?.starts_with(root) {
                    return Err(refused("hard link target is not an extracted file inside the destination"));
                }
                let at = place(root, &rel, made)?;
                fs::hard_link(&src, &at)?;
                made.push(at);
            }
            other => {
                return Err(refused(format!("entry {} has type {other:?}, which is refused", rel.join("/"))));
            }
        }
    }
    Ok(())
}

fn extract_zip(file: File, root: &Path, budget: &mut Budget, made: &mut Vec<PathBuf>) -> Result<()> {
    let mut zip = zip::ZipArchive::new(file).map_err(archive_err)?;
    for i in 0..zip.len() {
        budget.entry()?;
        let mut f = zip.by_index(i).map_err(archive_err)?;
        let name = f.name().map_err(archive_err)?;
        let rel = entry_rel(Path::new(name.as_ref()))?;
        let mode = f.unix_mode().unwrap_or(0o644);
        let kind = mode & S_IFMT;
        if f.is_dir() || kind == S_IFDIR {
            make_dir(root, &rel, made)?;
        } else if kind == 0 || kind == S_IFREG {
            budget.declared(f.size())?;
            write_file(root, &rel, mode, &mut f, budget, made)?;
        } else if kind == S_IFLNK {
            return Err(refused("symlinks in zip archives are refused"));
        } else {
            return Err(refused(format!("entry {} is a device, FIFO or socket, which is refused", rel.join("/"))));
        }
    }
    Ok(())
}
