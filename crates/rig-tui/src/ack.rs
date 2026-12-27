//! The disclaimer acknowledgement: a per-user file that records which version of DISCLAIMER.md
//! the user accepted, and the day they accepted it. A new version asks again.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Bump when DISCLAIMER.md changes in a way the user should accept again.
pub const DISCLAIMER_VERSION: u32 = 1;

const FILE_NAME: &str = "ack";
const TAG: &str = "airig-disclaimer";

/// `$XDG_CONFIG_HOME/airig/ack`, or `$HOME/.config/airig/ack` when XDG_CONFIG_HOME is unset or
/// not an absolute path. `None` when neither variable gives a base directory.
pub fn default_ack_path() -> Option<PathBuf> {
    ack_path_from(std::env::var_os("XDG_CONFIG_HOME"), std::env::var_os("HOME"))
}

/// The path rule of `default_ack_path`, with the variables passed in.
pub fn ack_path_from(xdg: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    let base = match xdg.map(PathBuf::from).filter(|p| p.is_absolute()) {
        Some(p) => p,
        None => PathBuf::from(home?).join(".config"),
    };
    Some(base.join("airig").join(FILE_NAME))
}

/// True when the file at `path` records acceptance of the current `DISCLAIMER_VERSION`.
pub fn is_current(path: &Path) -> bool {
    is_current_for(path, DISCLAIMER_VERSION)
}

/// True when the file at `path` records acceptance of `version`.
pub fn is_current_for(path: &Path, version: u32) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    let wanted = format!("{TAG}={version}");
    text.lines().any(|line| line.trim() == wanted)
}

/// Writes the acknowledgement for `version`, accepted on the UTC day of `unix_secs`.
pub fn write_ack_for(path: &Path, version: u32, unix_secs: u64) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let (y, m, d) = civil_from_days((unix_secs / 86_400) as i64);
    let body = format!("{TAG}={version}\naccepted={y:04}-{m:02}-{d:02}\n");
    fs::write(path, body)
}

/// Records acceptance of the current disclaimer, today.
pub fn accept(path: &Path) -> io::Result<()> {
    write_ack_for(path, DISCLAIMER_VERSION, now_secs())
}

/// The non-interactive check for commands that install or benchmark. With `accept_flag` (the
/// `--accept-disclaimer` option) it records the acknowledgement; otherwise it requires one.
pub fn check_or_accept(path: &Path, accept_flag: bool) -> Result<(), String> {
    if accept_flag {
        return accept(path).map_err(|e| format!("cannot write {}: {e}", path.display()));
    }
    if is_current(path) {
        return Ok(());
    }
    Err(format!(
        "read DISCLAIMER.md, then run `airig` and answer y, or pass --accept-disclaimer \
         (acknowledgement file: {})",
        path.display()
    ))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe as i64 + era * 400;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory under the system temp dir, removed when dropped.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "airig-ack-{name}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn path_prefers_absolute_xdg_then_home() {
        let p = ack_path_from(Some("/x/cfg".into()), Some("/home/u".into())).unwrap();
        assert_eq!(p, PathBuf::from("/x/cfg/airig/ack"));
        let p = ack_path_from(Some("rel".into()), Some("/home/u".into())).unwrap();
        assert_eq!(p, PathBuf::from("/home/u/.config/airig/ack"));
        let p = ack_path_from(None, Some("/home/u".into())).unwrap();
        assert_eq!(p, PathBuf::from("/home/u/.config/airig/ack"));
        assert!(ack_path_from(None, None).is_none());
    }

    #[test]
    fn civil_dates_match_known_days() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_802), (2026, 12, 15));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[test]
    fn ack_file_is_written_with_version_and_date_and_is_current() {
        let tmp = TempDir::new("write");
        let path = tmp.0.join("nested").join("airig").join("ack");
        assert!(!is_current(&path));
        // 2026-12-15 00:00:00 UTC plus some hours.
        write_ack_for(&path, DISCLAIMER_VERSION, 20_802 * 86_400 + 3_600).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, "airig-disclaimer=1\naccepted=2026-12-15\n");
        assert!(is_current(&path));
    }

    #[test]
    fn version_bump_asks_again() {
        let tmp = TempDir::new("bump");
        let path = tmp.0.join("ack");
        write_ack_for(&path, 1, 0).unwrap();
        assert!(is_current_for(&path, 1));
        assert!(!is_current_for(&path, 2));
    }

    #[test]
    fn accept_flag_writes_the_file_and_without_it_the_check_fails() {
        let tmp = TempDir::new("check");
        let path = tmp.0.join("ack");
        assert!(check_or_accept(&path, false).is_err());
        assert!(!path.exists());
        check_or_accept(&path, true).unwrap();
        assert!(path.exists());
        assert!(check_or_accept(&path, false).is_ok());
    }
}
