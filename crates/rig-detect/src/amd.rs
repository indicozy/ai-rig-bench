//! Pure parsers for AMD GPU sysfs values, and the AMD name table (`catalog/amdgpu-ids.tsv`).
//! No file reads here: the callers read the files and pass the text in.

use std::sync::OnceLock;

/// The name table: `device<TAB>revision<TAB>name`, lower-case hex, from libdrm (see catalog/README.md).
const TABLE: &str = include_str!("../../../catalog/amdgpu-ids.tsv");

/// Trims whitespace and NUL bytes (sysfs values end with a newline; some LACT trees have NULs).
pub fn clean(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || c == '\0')
}

/// `0x1002\n` -> 0x1002. The `0x` prefix is optional.
pub fn hex_id(s: &str) -> Option<u16> {
    let t = clean(s);
    u16::from_str_radix(t.strip_prefix("0x").unwrap_or(t), 16).ok()
}

/// `0xc8\n` -> 0xc8. The `0x` prefix is optional.
pub fn hex_rev(s: &str) -> Option<u8> {
    let t = clean(s);
    u8::from_str_radix(t.strip_prefix("0x").unwrap_or(t), 16).ok()
}

/// Bytes to MiB, rounded down: `25753026560` -> `24560`.
pub fn bytes_to_mb(s: &str) -> Option<u32> {
    let bytes: u64 = clean(s).parse().ok()?;
    u32::try_from(bytes / 1_048_576).ok()
}

/// Microwatts to watts, rounded to the nearest: `304000000` -> `304`.
pub fn microwatts_to_w(s: &str) -> Option<u32> {
    let uw: u64 = clean(s).parse().ok()?;
    u32::try_from((uw + 500_000) / 1_000_000).ok()
}

/// Millidegrees Celsius to whole degrees (divided by 1000): `54000` -> `54`.
pub fn millideg_to_c(s: &str) -> Option<u32> {
    let md: u64 = clean(s).parse().ok()?;
    u32::try_from(md / 1000).ok()
}

/// PCIe generation from `max_link_speed` / `current_link_speed`, e.g. `16.0 GT/s PCIe` -> 4.
pub fn link_gen(s: &str) -> Option<u8> {
    let t = clean(s);
    let t = t.strip_suffix("PCIe").unwrap_or(t).trim();
    match t {
        "2.5 GT/s" => Some(1),
        "5.0 GT/s" => Some(2),
        "8.0 GT/s" => Some(3),
        "16.0 GT/s" => Some(4),
        "32.0 GT/s" => Some(5),
        "64.0 GT/s" => Some(6),
        _ => None,
    }
}

/// The `DRIVER=` line of a `device/uevent` file, e.g. `amdgpu`.
pub fn uevent_driver(s: &str) -> Option<&str> {
    s.lines()
        .find_map(|line| line.strip_prefix("DRIVER="))
        .map(clean)
        .filter(|v| !v.is_empty())
}

/// The `PCI_ID=` line of a `device/uevent` file, e.g. `PCI_ID=1002:744C` -> (0x1002, 0x744c).
pub fn uevent_pci_id(s: &str) -> Option<(u16, u16)> {
    let value = s.lines().find_map(|line| line.strip_prefix("PCI_ID="))?;
    let (vendor, device) = clean(value).split_once(':')?;
    Some((hex_id(vendor)?, hex_id(device)?))
}

/// What the name table says about a device id and revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameHit {
    /// The device and revision are in the table.
    Exact(&'static str),
    /// The revision is not in the table, but every revision of this device has the same name.
    OneNameForDevice(&'static str),
    /// Unknown device, or several names for the device and the revision is not known.
    Unknown,
}

struct Row {
    device: u16,
    rev: u8,
    name: &'static str,
}

fn rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        TABLE
            .lines()
            .filter(|line| !line.starts_with('#'))
            .filter_map(|line| {
                let mut f = line.split('\t');
                let device = u16::from_str_radix(f.next()?, 16).ok()?;
                let rev = u8::from_str_radix(f.next()?, 16).ok()?;
                let name = f.next()?;
                Some(Row { device, rev, name })
            })
            .collect()
    })
}

/// Looks up a device id and revision in the name table.
pub fn lookup_name(device: u16, rev: u8) -> NameHit {
    let rows = rows();
    if let Some(row) = rows.iter().find(|r| r.device == device && r.rev == rev) {
        return NameHit::Exact(row.name);
    }
    let mut same_device = rows.iter().filter(|r| r.device == device);
    match same_device.next() {
        None => NameHit::Unknown,
        Some(first) if same_device.all(|r| r.name == first.name) => {
            NameHit::OneNameForDevice(first.name)
        }
        Some(_) => NameHit::Unknown,
    }
}

/// The name to show for a card: the table name when it is known, else `AMD Radeon (1002:<dev> rev <rev>)`.
pub fn display_name(device: u16, rev: u8) -> String {
    match lookup_name(device, rev) {
        NameHit::Exact(name) | NameHit::OneNameForDevice(name) => name.to_string(),
        NameHit::Unknown => format!("AMD Radeon (1002:{device:04x} rev {rev:02x})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_trims_whitespace_and_nul() {
        assert_eq!(clean("16.0 GT/s PCIe\0\n"), "16.0 GT/s PCIe");
        assert_eq!(clean("  x \t"), "x");
        assert_eq!(clean("\0\0"), "");
    }

    #[test]
    fn hex_helpers_accept_good_and_reject_bad() {
        assert_eq!(hex_id("0x1002\n"), Some(0x1002));
        assert_eq!(hex_id("744C"), Some(0x744c));
        assert_eq!(hex_id("0x10020"), None);
        assert_eq!(hex_id("zz"), None);
        assert_eq!(hex_rev("0xc8\n"), Some(0xc8));
        assert_eq!(hex_rev("0x100"), None);
        assert_eq!(hex_rev(""), None);
    }

    #[test]
    fn bytes_to_mb_floors() {
        assert_eq!(bytes_to_mb("25753026560\n"), Some(24560));
        assert_eq!(bytes_to_mb("1048575"), Some(0));
        assert_eq!(bytes_to_mb("-1"), None);
        assert_eq!(bytes_to_mb("abc"), None);
    }

    #[test]
    fn microwatts_round_to_watts() {
        assert_eq!(microwatts_to_w("304000000\n"), Some(304));
        assert_eq!(microwatts_to_w("120499999"), Some(120));
        assert_eq!(microwatts_to_w("120500000"), Some(121));
        assert_eq!(microwatts_to_w("x"), None);
    }

    #[test]
    fn millidegrees_become_degrees() {
        assert_eq!(millideg_to_c("54000\n"), Some(54));
        assert_eq!(millideg_to_c("54999"), Some(54));
        assert_eq!(millideg_to_c("hot"), None);
    }

    #[test]
    fn link_gen_reads_speed_text() {
        assert_eq!(link_gen("2.5 GT/s\n"), Some(1));
        assert_eq!(link_gen("16.0 GT/s PCIe\0\n"), Some(4));
        assert_eq!(link_gen("64.0 GT/s PCIe"), Some(6));
        assert_eq!(link_gen("12.0 GT/s"), None);
        assert_eq!(link_gen(""), None);
    }

    #[test]
    fn uevent_driver_and_pci_id() {
        let uevent = "DRIVER=amdgpu\nPCI_CLASS=30000\nPCI_ID=1002:744C\nPCI_SUBSYS_ID=1002:0E3A\n";
        assert_eq!(uevent_driver(uevent), Some("amdgpu"));
        assert_eq!(uevent_pci_id(uevent), Some((0x1002, 0x744c)));
        assert_eq!(uevent_driver("PCI_ID=1002:744C\n"), None);
        assert_eq!(uevent_driver("DRIVER=\n"), None);
        assert_eq!(uevent_pci_id("PCI_ID=1002\n"), None);
        assert_eq!(uevent_pci_id("PCI_ID=zz:744C\n"), None);
    }

    #[test]
    fn known_cards_have_their_names() {
        assert_eq!(lookup_name(0x744c, 0xc8), NameHit::Exact("AMD Radeon RX 7900 XTX"));
        assert_eq!(lookup_name(0x7550, 0xc0), NameHit::Exact("AMD Radeon RX 9070 XT"));
        assert_eq!(lookup_name(0x15bf, 0xdd), NameHit::Exact("AMD Radeon 780M Graphics"));
        // The table says 880M for 150e rev c4; 890M is rev c1.
        assert_eq!(lookup_name(0x150e, 0xc4), NameHit::Exact("AMD Radeon 880M Graphics"));
        assert_eq!(lookup_name(0x150e, 0xc1), NameHit::Exact("AMD Radeon 890M Graphics"));
    }

    #[test]
    fn unknown_revision_uses_one_name_only_when_the_device_has_one() {
        // 744c has several names (7900 XTX, XT, GRE, 7900M): no guess.
        assert_eq!(lookup_name(0x744c, 0xff), NameHit::Unknown);
        // Find a device with one name and check an unlisted revision.
        let one = rows()
            .iter()
            .find(|r| rows().iter().filter(|x| x.device == r.device).all(|x| x.name == r.name))
            .expect("table has a single-name device");
        assert_eq!(
            lookup_name(one.device, 0xff),
            NameHit::OneNameForDevice(one.name)
        );
        assert_eq!(lookup_name(0xffff, 0), NameHit::Unknown);
    }

    #[test]
    fn display_name_falls_back_to_the_id() {
        assert_eq!(display_name(0x744c, 0xff), "AMD Radeon (1002:744c rev ff)");
        assert_eq!(display_name(0x744c, 0xc8), "AMD Radeon RX 7900 XTX");
        assert_eq!(display_name(0xffff, 0x00), "AMD Radeon (1002:ffff rev 00)");
    }

    #[test]
    fn table_is_complete_and_named() {
        assert!(rows().len() >= 700, "rows: {}", rows().len());
        assert!(rows().iter().all(|r| !r.name.trim().is_empty()));
        assert!(TABLE.lines().filter(|l| !l.starts_with('#')).all(|l| l.split('\t').count() == 3));
    }
}
