//! `airig detect --raw`: the sysfs values that detection reads, one `path<TAB>value` line each, for an
//! AMD owner to paste into a report. Every `cardN` is listed, whatever its vendor.
//!
//! Nothing here is an identifier: the files in [`RAW_ALLOW`] never name serials, unique ids, product
//! names or FRU ids, and no host, user, home or PCI address is printed.

use crate::{CommandRunner, SystemHost, SystemProbe, PROBE_TIMEOUT};
use crate::parse::parse_ldconfig;

/// Files under `/sys/class/drm/cardN/` (relative paths). `device/hwmon/hwmon*/` stands for each
/// hwmon folder. `in1_input` and `freq2_input` print `present` or `absent`, never a value.
const RAW_ALLOW: &[&str] = &[
    "device/vendor",
    "device/device",
    "device/revision",
    "device/uevent",
    "device/subsystem_vendor",
    "device/subsystem_device",
    "device/mem_info_vram_total",
    "device/mem_info_vram_used",
    "device/mem_info_vis_vram_total",
    "device/mem_info_gtt_total",
    "device/max_link_speed",
    "device/max_link_width",
    "device/current_link_speed",
    "device/current_link_width",
    "device/../vendor",
    "device/../../vendor",
    "device/../max_link_speed",
    "device/../max_link_width",
    "device/../../max_link_speed",
    "device/../../max_link_width",
    "device/../../current_link_speed",
    "device/../../current_link_width",
    "device/../../../max_link_speed",
    "device/../../../max_link_width",
    "device/hwmon/hwmon*/in1_input",
    "device/hwmon/hwmon*/freq2_input",
    "device/hwmon/hwmon*/power1_cap",
    "device/hwmon/hwmon*/power1_cap_default",
    "device/hwmon/hwmon*/power1_cap_min",
    "device/hwmon/hwmon*/power1_cap_max",
    "device/hwmon/hwmon*/temp1_input",
    "device/pp_dpm_mclk",
    "device/pp_dpm_sclk",
];

/// Files whose only printed fact is whether they exist.
const PRESENCE_ONLY: &[&str] = &["in1_input", "freq2_input"];

/// Vulkan ICD folders; their file names are printed.
const ICD_DIRS: &[&str] = &["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"];

/// Folders checked for libvulkan.so.1 when `ldconfig -p` does not list it.
const LIB_DIRS: &[&str] = &["/usr/lib64", "/usr/lib", "/usr/lib/x86_64-linux-gnu"];

/// The raw dump of this machine (the lines after the header that `airig detect --raw` prints).
pub fn raw_dump_system() -> String {
    raw_dump(&SystemHost)
}

/// The raw dump read through `host`: one `path<TAB>value` line per value, each ending in a newline.
/// Missing files are skipped.
pub fn raw_dump<H: CommandRunner + SystemProbe>(host: &H) -> String {
    let mut lines: Vec<String> = Vec::new();

    let osrelease = host.read_file("/proc/sys/kernel/osrelease").map(|t| tidy(&t, |_| true));
    if let Some(v) = osrelease.filter(|v| !v.is_empty()) {
        lines.push(format!("/proc/sys/kernel/osrelease\t{v}"));
    }
    let pretty = host.read_file("/etc/os-release").and_then(|t| {
        t.lines()
            .find_map(|l| l.trim().strip_prefix("PRETTY_NAME="))
            .map(|v| tidy(v.trim_matches('"'), |_| true))
    });
    if let Some(name) = pretty.filter(|v| !v.is_empty()) {
        lines.push(format!("/etc/os-release:PRETTY_NAME\t{name}"));
    }
    lines.push(format!("libvulkan.so.1\t{}", yes_no(vulkan_loader(host))));
    for dir in ICD_DIRS {
        let mut names = host.list_dir(dir);
        names.sort();
        if !names.is_empty() {
            lines.push(format!("{dir}\t{}", names.join(" | ")));
        }
    }

    for card in card_names(host) {
        let base = format!("/sys/class/drm/{card}");
        for rel in RAW_ALLOW {
            for rel in expand_hwmon(host, &base, rel) {
                let abs = format!("{base}/{rel}");
                let label = format!("{card}/{rel}");
                let (parent, file) = rel.rsplit_once('/').unwrap_or(("", rel.as_str()));
                if PRESENCE_ONLY.contains(&file) {
                    // The folder listing, not a read: the driver refuses sensor reads while the GPU sleeps.
                    let here = host.list_dir(&format!("{base}/{parent}"));
                    let state = if here.iter().any(|n| n == file) { "present" } else { "absent" };
                    lines.push(format!("{label}\t{state}"));
                    continue;
                }
                let Some(text) = host.read_file(&abs) else { continue };
                let value = if file == "uevent" {
                    tidy(&text, |l| l.starts_with("DRIVER=") || l.starts_with("PCI_ID="))
                } else {
                    tidy(&text, |_| true)
                };
                if !value.is_empty() {
                    lines.push(format!("{label}\t{value}"));
                }
            }
        }
    }

    let mut connectors: Vec<String> = host
        .list_dir("/sys/class/drm")
        .into_iter()
        .filter(|n| is_connector(n))
        .collect();
    connectors.sort();
    for name in connectors {
        let status = host
            .read_file(&format!("/sys/class/drm/{name}/status"))
            .map(|t| tidy(&t, |_| true));
        if let Some(v) = status.filter(|v| !v.is_empty()) {
            lines.push(format!("{name}/status\t{v}"));
        }
    }

    lines.iter().map(|l| format!("{l}\n")).collect()
}

fn yes_no(found: bool) -> &'static str {
    if found {
        "yes"
    } else {
        "no"
    }
}

/// Removes NUL bytes, keeps the lines that pass `keep`, trims each, and joins them with ` | `.
fn tidy(text: &str, keep: impl Fn(&str) -> bool) -> String {
    text.replace('\0', "")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && keep(l))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// `cardN` names under /sys/class/drm (not connectors), in card order.
fn card_names<H: SystemProbe>(host: &H) -> Vec<String> {
    let mut cards: Vec<(u64, String)> = host
        .list_dir("/sys/class/drm")
        .into_iter()
        .filter_map(|name| {
            let digits = name.strip_prefix("card")?;
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            Some((digits.parse().ok()?, name))
        })
        .collect();
    cards.sort();
    cards.into_iter().map(|(_, name)| name).collect()
}

/// `cardN-<connector>` names: the connector status files live there.
fn is_connector(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("card") else { return false };
    match rest.split_once('-') {
        Some((digits, connector)) => {
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && !connector.is_empty()
        }
        None => false,
    }
}

/// Replaces `device/hwmon/hwmon*/` with each hwmon folder that exists, in name order.
fn expand_hwmon<H: SystemProbe>(host: &H, base: &str, rel: &str) -> Vec<String> {
    let Some(rest) = rel.strip_prefix("device/hwmon/hwmon*/") else {
        return vec![rel.to_string()];
    };
    let mut dirs: Vec<String> = host
        .list_dir(&format!("{base}/device/hwmon"))
        .into_iter()
        .filter(|h| h.starts_with("hwmon"))
        .collect();
    dirs.sort();
    dirs.into_iter()
        .map(|h| format!("device/hwmon/{h}/{rest}"))
        .collect()
}

/// libvulkan.so.1 from `ldconfig -p`, or from the library folders.
fn vulkan_loader<H: CommandRunner + SystemProbe>(host: &H) -> bool {
    let in_ldconfig = host
        .run("/usr/sbin/ldconfig", &["-p"], PROBE_TIMEOUT)
        .is_some_and(|t| parse_ldconfig(&t).iter().any(|n| n == "libvulkan.so.1"));
    in_ldconfig
        || LIB_DIRS
            .iter()
            .any(|d| host.list_dir(d).iter().any(|n| n == "libvulkan.so.1"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    /// Reads sysfs from a folder laid out like the fixtures (`sys/...`, with `..` stored as `_up`).
    struct FolderHost {
        dir: PathBuf,
    }

    impl FolderHost {
        fn on_disk(&self, path: &str) -> PathBuf {
            let rel: Vec<&str> = path
                .trim_start_matches('/')
                .split('/')
                .map(|s| if s == ".." { "_up" } else { s })
                .collect();
            self.dir.join(rel.join("/"))
        }
    }

    impl CommandRunner for FolderHost {
        fn run(&self, _program: &str, _args: &[&str], _timeout: Duration) -> Option<String> {
            None
        }
    }

    impl SystemProbe for FolderHost {
        fn read_file(&self, path: &str) -> Option<String> {
            if !path.starts_with("/sys/") {
                return None;
            }
            std::fs::read_to_string(self.on_disk(path)).ok()
        }

        fn port_open(&self, _port: u16, _timeout: Duration) -> bool {
            false
        }

        fn home_dir(&self) -> Option<String> {
            None
        }

        fn list_dir(&self, path: &str) -> Vec<String> {
            if !path.starts_with("/sys/") {
                return Vec::new();
            }
            let Ok(rd) = std::fs::read_dir(self.on_disk(path)) else {
                return Vec::new();
            };
            let mut names: Vec<String> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    fn fixture_dir(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures").join(name)
    }

    fn copy_tree(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.path().is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), &target).unwrap();
            }
        }
    }

    /// A temp folder that is removed when the test ends, pass or fail.
    struct TempTree(PathBuf);

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const RX7900XTX_DUMP: &str = "\
libvulkan.so.1\tno
card0/device/vendor\t0x1002
card0/device/revision\t0xc8
card0/device/uevent\tDRIVER=amdgpu | PCI_ID=1002:744C
card0/device/mem_info_vram_total\t25753026560
card0/device/current_link_speed\t16.0 GT/s PCIe
card0/device/current_link_width\t16
card0/device/hwmon/hwmon8/in1_input\tabsent
card0/device/hwmon/hwmon8/freq2_input\tpresent
card0/device/hwmon/hwmon8/power1_cap\t290000000
card0/device/hwmon/hwmon8/power1_cap_default\t290000000
card0/device/hwmon/hwmon8/power1_cap_min\t261000000
card0/device/hwmon/hwmon8/power1_cap_max\t333000000
card0/device/hwmon/hwmon8/temp1_input\t53000
card0/device/pp_dpm_mclk\t0: 96Mhz | 1: 456Mhz | 2: 772Mhz | 3: 1249Mhz *
card0/device/pp_dpm_sclk\t0: 500Mhz | 1: 31Mhz * | 2: 2219Mhz
";

    #[test]
    fn rx7900xtx_fixture_gives_expected_lines() {
        let host = FolderHost { dir: fixture_dir("amd-rx7900xtx") };
        assert_eq!(raw_dump(&host), RX7900XTX_DUMP);
    }

    #[test]
    fn planted_identifiers_are_not_in_the_dump() {
        let tree = TempTree(std::env::temp_dir().join(format!("airig-raw-planted-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&tree.0);
        copy_tree(&fixture_dir("amd-rx7900xtx"), &tree.0);
        let device = tree.0.join("sys/class/drm/card0/device");
        std::fs::write(device.join("unique_id"), "UNIQ-PLANTED-9f3a\n").unwrap();
        std::fs::write(device.join("serial_number"), "SERIAL-PLANTED-77c1\n").unwrap();

        let dump = raw_dump(&FolderHost { dir: tree.0.clone() });
        assert!(!dump.contains("UNIQ-PLANTED"));
        assert!(!dump.contains("SERIAL-PLANTED"));
        assert_eq!(dump, RX7900XTX_DUMP);
    }

    #[test]
    fn allow_list_has_no_identifier_files() {
        for path in RAW_ALLOW {
            for word in ["unique", "serial", "product", "fru"] {
                assert!(!path.contains(word), "{path} names {word}");
            }
        }
    }

    #[test]
    fn dump_has_no_pci_address() {
        let host = FolderHost { dir: fixture_dir("amd-rx7900xtx") };
        assert!(!raw_dump(&host).contains("0000:"));
    }

    #[test]
    fn connector_names_are_recognised() {
        assert!(is_connector("card1-DP-1"));
        assert!(is_connector("card0-HDMI-A-1"));
        assert!(!is_connector("card0"));
        assert!(!is_connector("renderD128"));
        assert!(!is_connector("card-DP-1"));
    }
}
