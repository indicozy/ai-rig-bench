//! Every AMD product name in `catalog/amdgpu-ids.tsv` against the catalog and the v1.1 pack.
//!
//! The reviewed answers live in `tests/amd-names.tsv` (`name`, catalog id or `-`, pack id or
//! `-`). Run with `UPDATE_AMD_NAMES=1` to rewrite that file, then review the diff by hand.

use std::collections::BTreeSet;

use rig_list::{gpu_entry_vendor, pack_gpu_name};
use rig_pack::v11::PackV11;
use serde_json::Value;

/// Names from 2019 on (the regex of ticket 3, rule d) with no catalog id. Each has a reason.
/// Not matched by loosening the matcher: the catalog has no such entry, or only a different SKU.
const KNOWN_MISSING: &[(&str, &str)] = &[
    ("AMD Radeon 740M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 760M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 780M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 820M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 840M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 860M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 880M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD Radeon 890M Graphics", "built-in APU: the catalog has no bandwidth for it, so no speed entry"),
    ("AMD FirePro W7000", "no entry in catalog/gpus.json for this card"),
    ("AMD Radeon Pro W7400", "no entry in catalog/gpus.json for this card"),
    ("AMD Radeon Pro W7900D", "no entry in catalog/gpus.json (the W7900 entries are not the D variant)"),
    ("ATI FirePro W5000", "no entry in catalog/gpus.json for this card"),
    ("AMD Radeon RX 5500XTB", "no entry in catalog/gpus.json for this cut-down SKU"),
    ("AMD Radeon RX 5700B", "no entry in catalog/gpus.json for this cut-down SKU"),
    ("AMD Radeon RX 5700XTB", "no entry in catalog/gpus.json for this cut-down SKU"),
    ("AMD Radeon RX 5600 OEM", "the catalog has the retail RX 5600 (6 GB) only; the OEM name is not an alias, so not guessed"),
    ("AMD Radeon RX 5700 XT 50th Anniversary", "the catalog has the 50th Anniversary card, but its alias has the word Edition; not matched by loosening"),
    ("AMD Radeon RX 6500", "the catalog has the RX 6500 XT only; the plain RX 6500 SKU is not in it"),
    ("AMD Radeon RX 6600 LE", "no entry in catalog/gpus.json for the LE SKU"),
    ("AMD Radeon RX 9060 XT LP", "no entry in catalog/gpus.json for the low-profile SKU"),
];

fn repo(path: &str) -> String {
    std::fs::read_to_string(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// Distinct product names of the table, sorted, with their device ids.
fn table_names() -> BTreeSet<String> {
    repo("catalog/amdgpu-ids.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| l.split('\t').nth(2).map(str::to_string))
        .collect()
}

/// Same normalisation as the matcher: lower case, single spaces.
fn norm(s: &str) -> String {
    s.split_whitespace().map(str::to_lowercase).collect::<Vec<_>>().join(" ")
}

/// Drop a leading `amd `, then a leading `radeon `, then a trailing ` graphics`, and ` series` for RX cards.
fn strip(s: &str) -> &str {
    let s = s.strip_prefix("amd ").unwrap_or(s);
    let s = s.strip_prefix("radeon ").unwrap_or(s);
    let s = s.strip_suffix(" graphics").unwrap_or(s);
    if s.starts_with("rx ") { s.strip_suffix(" series").unwrap_or(s) } else { s }
}

/// Remove a trailing `-<n>gb` (the VRAM variant of an id).
fn without_gb(id: &str) -> &str {
    if let Some((head, tail)) = id.rsplit_once('-') {
        if tail.strip_suffix("gb").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) {
            return head;
        }
    }
    id
}

/// The 2019-on rule of ticket 3 (rule d), written out by hand so that no regex crate is needed.
fn is_2019_on(name: &str) -> bool {
    let b = name.as_bytes();
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    // RX followed by a model number in one of the listed ranges (no end anchor, as in the regex).
    let rx = name.match_indices("RX ").any(|(i, _)| {
        let Some(d) = b.get(i + 3..i + 7) else { return false };
        let ok = |x: u8, lo: u8, hi: u8| (lo..=hi).contains(&x);
        (d[0] == b'5' && ok(d[1], b'5', b'7') && d[2..] == *b"00")
            || (d[0] == b'6' && ok(d[1], b'4', b'9') && (d[2] == b'0' || d[2] == b'5') && d[3] == b'0')
            || (d[0] == b'7' && ok(d[1], b'6', b'9') && d[2..] == *b"00")
            || (d[0] == b'9' && d[1] == b'0' && (d[2] == b'6' || d[2] == b'7') && d[3] == b'0')
    });
    // [6-8][0-9]0M Graphics with a word boundary before the digits.
    let igpu = (0..b.len().saturating_sub(12)).any(|i| {
        let s = &b[i..];
        (i == 0 || !word(b[i - 1]))
            && matches!(s[0], b'6'..=b'8')
            && s[1].is_ascii_digit()
            && s[2] == b'0'
            && &s[3..13] == b"M Graphics"
    });
    let pro_w = name.match_indices("Pro W").any(|(i, _)| {
        let d = &b[(i + 5).min(b.len())..];
        d.len() >= 4 && matches!(d[0], b'5'..=b'7') && d[1].is_ascii_digit() && &d[2..4] == b"00"
    });
    rx || igpu || name.contains("8050S") || name.contains("8060S") || pro_w || name.contains("AI PRO R9")
}

fn lookup(gpus: &Value, id: &str) -> Vec<(String, Vec<String>)> {
    gpus["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["canonical_id"] == id)
        .map(|e| {
            let aliases = e["aliases"].as_array().unwrap().iter().map(|a| a.as_str().unwrap().to_string()).collect();
            (e["vendor"].as_str().unwrap().to_string(), aliases)
        })
        .collect()
}

struct Answer {
    name: String,
    catalog: Option<String>,
    vendor: Option<String>,
    pack: Option<String>,
}

fn answers(gpus: &Value, pack: &PackV11) -> Vec<Answer> {
    table_names()
        .into_iter()
        .map(|name| {
            let canon = pack_gpu_name(&name);
            let entry = gpu_entry_vendor(&name, 0, Some("amd"), gpus);
            let pid = pack.gpu_id(&canon).map(str::to_string);
            Answer {
                catalog: entry.as_ref().map(|c| c.canonical_id.clone()),
                vendor: entry.as_ref().map(|c| c.vendor.clone()),
                pack: pid,
                name,
            }
        })
        .collect()
}

fn fixture_path() -> String {
    format!("{}/tests/amd-names.tsv", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn names_match_only_amd_cards_and_the_reviewed_table() {
    let gpus: Value = serde_json::from_str(&repo("catalog/gpus.json")).unwrap();
    let pack = PackV11::load(format!("{}/../../catalog/pack-v1.1.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let all = answers(&gpus, &pack);

    // a: a match is always an AMD entry; b: a catalog id and a pack id name the same card.
    for a in &all {
        if let Some(v) = &a.vendor {
            assert_eq!(v, "amd", "{}: matched a {v} entry", a.name);
        }
        if let (Some(c), Some(p)) = (&a.catalog, &a.pack) {
            assert_eq!(without_gb(c), without_gb(p), "{}: catalog {c} and pack {p} differ", a.name);
        }
    }

    // c: the reviewed table.
    let mut lines = String::new();
    for a in &all {
        lines.push_str(&format!(
            "{}\t{}\t{}\n",
            a.name,
            a.catalog.as_deref().unwrap_or("-"),
            a.pack.as_deref().unwrap_or("-")
        ));
    }
    if std::env::var_os("UPDATE_AMD_NAMES").is_some() {
        std::fs::write(fixture_path(), &lines).unwrap();
    }
    let reviewed = std::fs::read_to_string(fixture_path()).expect("tests/amd-names.tsv");
    assert_eq!(reviewed.lines().count(), all.len(), "one line per table name");
    for (got, want) in lines.lines().zip(reviewed.lines()) {
        assert_eq!(got, want, "reviewed answer changed");
    }

    // d: every 2019-on name has a catalog id, or a reason in KNOWN_MISSING.
    for a in all.iter().filter(|a| is_2019_on(&a.name)) {
        let known = KNOWN_MISSING.iter().find(|(n, _)| *n == a.name);
        match (&a.catalog, known) {
            (None, Some((_, reason))) => assert!(!reason.is_empty(), "{}: empty reason", a.name),
            (None, None) => panic!("{}: 2019 on, no catalog id, not in KNOWN_MISSING", a.name),
            (Some(_), Some(_)) => panic!("{}: has a catalog id; remove it from KNOWN_MISSING", a.name),
            (Some(_), None) => {}
        }
    }

    // f: a catalog id is only given through an alias equal to the stripped name.
    for a in all.iter().filter(|a| a.catalog.is_some()) {
        let id = a.catalog.as_deref().unwrap();
        let want = strip(&norm(&a.name)).to_string();
        let ok = lookup(&gpus, id).iter().any(|(_, al)| al.iter().any(|x| strip(&norm(x)) == want));
        assert!(ok, "{}: {id} has no alias equal to the name", a.name);
    }
}

fn answer_for(name: &str, vram_mb: u32) -> (Option<String>, Option<String>) {
    let gpus: Value = serde_json::from_str(&repo("catalog/gpus.json")).unwrap();
    let pack = PackV11::load(format!("{}/../../catalog/pack-v1.1.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let entry = gpu_entry_vendor(name, vram_mb, Some("amd"), &gpus).map(|c| c.canonical_id);
    let pid = pack.gpu_id(&pack_gpu_name(name)).map(str::to_string);
    (entry, pid)
}

#[test]
fn fixed_names() {
    assert_eq!(answer_for("AMD Radeon RX 7900 XT", 20480).0.as_deref(), Some("amd-rx-7900-xt-20gb"));
    assert_eq!(answer_for("AMD Radeon RX 7900 XTX", 24576).0.as_deref(), Some("amd-rx-7900-xtx-24gb"));
    assert_eq!(answer_for("AMD Radeon RX 7900 XTX", 24576).1.as_deref(), Some("amd-rx-7900-xtx-24gb"));
    let (entry, pid) = answer_for("AMD Radeon 890M Graphics", 0);
    assert_eq!(pid.as_deref(), Some("amd-radeon-890m"));
    assert!(entry.is_none(), "890M has no bandwidth in the catalog, so no speed entry");
    for name in [
        "AMD Radeon R7 M260",
        "AMD Radeon HD 7970M",
        "AMD Radeon HD 7800M Series",
        "AMD Radeon Pro V520",
        "AMD Radeon Pro W7900D",
        "AMD Radeon Instinct MI25x2",
    ] {
        let (entry, pid) = answer_for(name, 0);
        assert!(entry.is_none() && pid.is_none(), "{name}: wrong match {entry:?} / {pid:?}");
    }
}

#[test]
fn rx_series_names_match_the_plain_card() {
    let gpus: Value = serde_json::from_str(&repo("catalog/gpus.json")).unwrap();
    let id = |name: &str, mb: u32| gpu_entry_vendor(name, mb, Some("amd"), &gpus).map(|c| c.canonical_id);
    assert_eq!(id("AMD Radeon RX 580 Series", 8192).as_deref(), Some("amd-rx-580-8gb"));
    assert_eq!(id("AMD Radeon RX 570 Series", 4096).as_deref(), Some("amd-rx-570-4gb"));
    assert_eq!(id("AMD Radeon RX Series", 8192), None);
    assert_eq!(id("AMD Radeon HD 7800M Series", 2048), None);
}
