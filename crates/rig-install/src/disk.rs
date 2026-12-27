//! Free space on the filesystem that holds the install root.

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Free space in GB (10^9 bytes, as the plan prints sizes) on the filesystem that holds `root`.
///
/// `root` may not exist yet: the nearest existing ancestor is asked instead, which is the
/// filesystem the install will write to. `None` for a relative path or when `statvfs` fails.
pub fn free_gb_at(root: &Path) -> Option<f32> {
    if !root.is_absolute() {
        return None;
    }
    let mut existing = root;
    while !existing.exists() {
        existing = existing.parent()?;
    }
    let path = CString::new(existing.as_os_str().as_bytes()).ok()?;
    // SAFETY: `path` is a valid NUL-terminated string and `st` is a plain C struct that
    // statvfs fills in; it is read only after the call reports success.
    let st = unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(path.as_ptr(), &mut st) != 0 {
            return None;
        }
        st
    };
    // Space available to unprivileged users: f_bavail blocks of f_frsize bytes.
    let bytes = st.f_bavail as f64 * st.f_frsize as f64;
    Some((bytes / 1e9) as f32)
}
