//! Pinned, resumable download to `<dest>.part`, verified before the rename.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rig_tui::plan::NOT_PINNED;
use sha2::{Digest, Sha256};

use crate::allow::AllowList;
use crate::{InstallError, Result};

const MAX_REDIRECTS: u32 = 5;
const CHUNK: usize = 64 * 1024;

/// `<dest>.part`
pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// Refuses a step whose hash is not a pinned 64-digit lowercase SHA-256.
pub fn check_pin(sha256: &str) -> Result<()> {
    if sha256 == NOT_PINNED {
        return Err(InstallError::Refused("sha256 is not pinned; the download is refused".into()));
    }
    let ok = sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if ok {
        Ok(())
    } else {
        Err(InstallError::Refused("sha256 is not 64 lowercase hex digits".into()))
    }
}

/// An agent that does not follow redirects itself and does not turn HTTP errors into errors.
pub fn agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build();
    ureq::Agent::new_with_config(config)
}

/// True when `dest` is already a regular file of exactly `bytes` bytes whose SHA-256 is `sha256`.
/// Hashes the file, so it is only called for a file that is about to be skipped. A missing file,
/// a symlink or any other type is `false`, and so is a size or hash mismatch (the file is kept).
pub fn already_verified(dest: &Path, bytes: u64, sha256: &str) -> Result<bool> {
    let meta = match fs::symlink_metadata(dest) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    if !meta.is_file() || meta.len() != bytes {
        return Ok(false);
    }
    check_pin(sha256)?;
    let mut hasher = Sha256::new();
    hash_into(dest, &mut hasher)?;
    let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok(digest == sha256)
}

/// Downloads `url` to `dest` and checks `pin` = (bytes, sha256). `dest` and `part` must already
/// be resolved by the path rules.
pub fn fetch(
    agent: &ureq::Agent,
    allow: &AllowList,
    url: &str,
    dest: &Path,
    part: &Path,
    pin: (u64, &str),
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    let (bytes, sha256) = pin;
    check_pin(sha256)?;
    let mut url = allow.validate_initial(url)?;
    let mut hasher = Sha256::new();
    let mut have = match fs::metadata(part) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
        Err(e) => return Err(e.into()),
    };
    if have > bytes {
        fs::remove_file(part)?;
        have = 0;
    }

    // The .part is created or opened only once the redirect chain is resolved and the final
    // response is 200 or 206, so a refused redirect or an error leaves no new file behind.
    let mut file: Option<File> = None;
    if have < bytes {
        let mut redirects = 0u32;
        loop {
            let mut req = agent.get(&url);
            if have > 0 {
                req = req.header("Range", format!("bytes={have}-"));
            }
            let mut resp = req.call().map_err(|e| InstallError::Network(e.to_string()))?;
            let status = resp.status().as_u16();
            match status {
                301 | 302 | 303 | 307 | 308 => {
                    redirects += 1;
                    if redirects > MAX_REDIRECTS {
                        return Err(InstallError::Refused("more than 5 redirects".into()));
                    }
                    let location = resp
                        .headers()
                        .get("location")
                        .and_then(|v| v.to_str().ok())
                        .ok_or_else(|| InstallError::Network("redirect without Location".into()))?
                        .to_owned();
                    url = allow.validate_redirect(&location, &url)?;
                    continue;
                }
                200 => {
                    // The server sent the whole file: start over.
                    ensure_parent(dest)?;
                    file = Some(File::create(part)?);
                    hasher = Sha256::new();
                    have = 0;
                }
                206 => {
                    if have == 0 {
                        return Err(InstallError::Network("206 without a Range request".into()));
                    }
                    let range = resp
                        .headers()
                        .get("content-range")
                        .and_then(|v| v.to_str().ok())
                        .and_then(range_start);
                    if range != Some(have) {
                        fs::remove_file(part)?;
                        return Err(InstallError::Network("Content-Range does not continue the .part".into()));
                    }
                    hash_into(part, &mut hasher)?;
                    file = Some(OpenOptions::new().append(true).open(part)?);
                }
                416 => {
                    fs::remove_file(part)?;
                    return Err(InstallError::Network("range not satisfiable; the .part was removed".into()));
                }
                other => return Err(InstallError::Network(format!("HTTP {other}"))),
            }
            let out = file
                .as_mut()
                .ok_or_else(|| InstallError::Network("no body file opened".into()))?;
            let mut body = resp.body_mut().as_reader();
            stream(&mut body, out, &mut hasher, &mut have, bytes, progress)?;
            break;
        }
    }
    let mut file = match file {
        Some(f) => f,
        None => {
            // Nothing was requested: the existing .part is already the pinned prefix.
            if have > 0 {
                hash_into(part, &mut hasher)?;
            }
            ensure_parent(dest)?;
            OpenOptions::new().append(true).create(true).open(part)?
        }
    };
    file.flush()?;
    drop(file);

    let len = fs::metadata(part)?.len();
    let digest = hex::encode(hasher.finalize());
    if len != bytes || digest != sha256 {
        fs::remove_file(part)?;
        return Err(InstallError::Integrity(format!(
            "expected {bytes} bytes sha256 {sha256}, got {len} bytes sha256 {digest}; the partial file was deleted"
        )));
    }
    fs::rename(part, dest)?;
    Ok(())
}

/// Copies body bytes to `file` and `hasher` until `bytes` are in the file. Bytes past the
/// pinned size are not read, so the final check sees the pinned prefix.
fn stream(
    body: &mut impl Read,
    file: &mut File,
    hasher: &mut Sha256,
    have: &mut u64,
    bytes: u64,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    let mut buf = vec![0u8; CHUNK];
    // Byte progress is reported at most every 100 ms, and always at the start and the end.
    let mut last: Option<Instant> = None;
    progress(*have, bytes);
    loop {
        let room = bytes.saturating_sub(*have);
        if room == 0 {
            return Ok(());
        }
        let want = room.min(CHUNK as u64) as usize;
        let n = body
            .read(&mut buf[..want])
            .map_err(|e| InstallError::Network(format!("body: {e}")))?;
        if n == 0 {
            return Ok(());
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        *have += n as u64;
        if last.is_none_or(|t| t.elapsed() >= Duration::from_millis(100)) || *have == bytes {
            progress(*have, bytes);
            last = Some(Instant::now());
        }
    }
}

fn ensure_parent(dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn hash_into(path: &Path, hasher: &mut Sha256) -> Result<()> {
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        hasher.update(&buf[..n]);
    }
}

/// The first byte of `bytes START-END/TOTAL`.
fn range_start(value: &str) -> Option<u64> {
    value.strip_prefix("bytes ")?.split('-').next()?.parse().ok()
}
