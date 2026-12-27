//! Golden snapshot tests: every screen at its fixed sizes, rendered from `demo_document()`
//! and compared with the text files in `tests/golden/`.
//!
//! Update the goldens after an intended change (writes the files instead of checking them):
//!   `UPDATE_GOLDEN=1 CARGO_BUILD_JOBS=12 cargo test -p rig-tui --test golden`
//! Then check them (this is the default run):
//!   `CARGO_BUILD_JOBS=12 cargo test -p rig-tui --test golden`

use std::fs;
use std::path::PathBuf;

use rig_tui::app::{App, Screen};
use rig_tui::{demo_document, demo_job, snapshot, snapshot_ack, snapshot_app, snapshot_with};

/// Compares `text` with `tests/golden/{name}.txt`, or writes it when `UPDATE_GOLDEN=1`.
fn check(name: &str, text: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(format!("{name}.txt"));
    if std::env::var("UPDATE_GOLDEN").as_deref() == Ok("1") {
        fs::create_dir_all(path.parent().expect("golden dir")).expect("create golden dir");
        fs::write(&path, text).expect("write golden file");
        return;
    }
    let expected = fs::read_to_string(&path).unwrap_or_else(|_| {
        panic!("missing golden {}: run with UPDATE_GOLDEN=1", path.display())
    });
    if expected == text {
        return;
    }
    let exp: Vec<&str> = expected.lines().collect();
    let act: Vec<&str> = text.lines().collect();
    let mut diff = Vec::new();
    for i in 0..exp.len().max(act.len()) {
        let e = exp.get(i).copied().unwrap_or("<missing>");
        let a = act.get(i).copied().unwrap_or("<missing>");
        if e != a {
            diff.push(format!("line {}:\n  golden: {e}\n  actual: {a}", i + 1));
            if diff.len() == 20 {
                break;
            }
        }
    }
    panic!("golden {name} differs:\n{}", diff.join("\n"));
}

/// Every snapshot fills exactly `height` lines and no line is wider than `width` columns.
fn structure(text: &str, width: u16, height: u16) {
    assert_eq!(text.lines().count(), usize::from(height), "line count");
    for (i, line) in text.lines().enumerate() {
        let w = line.chars().count();
        assert!(w <= usize::from(width), "line {} is {w} wide (max {width}): {line}", i + 1);
    }
}

/// In the list pane, no row's text runs into its right border: the character before the first
/// border after column 0 is never a letter or digit. Rows start after the header (line 9).
fn list_clip(name: &str, text: &str) {
    for (i, line) in text.lines().enumerate().skip(9) {
        let chars: Vec<char> = line.chars().collect();
        let border = chars.iter().enumerate().skip(1).find(|(_, c)| **c == '│');
        if let Some((j, _)) = border {
            let before = chars[j - 1];
            assert!(
                !before.is_alphanumeric(),
                "{name}: line {} runs into the border at column {j}: {line}",
                i + 1
            );
        }
    }
}

/// Pins the env vars the screens read paths from (install root, ack file) to `/home/user`, so the
/// goldens do not depend on the machine or the caller's HOME. Every test calls it before rendering.
fn fixed_home() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: runs once, before any test in this binary reads these variables.
        unsafe {
            std::env::set_var("HOME", "/home/user");
            std::env::remove_var("XDG_DATA_HOME");
            std::env::remove_var("XDG_CONFIG_HOME");
        }
    });
}

fn golden(name: &str, text: String, width: u16, height: u16) {
    structure(&text, width, height);
    if name.starts_with("list") {
        list_clip(name, &text);
    }
    // The list, detail, install and prompt screens all end with the quit key.
    if ["list", "detail", "install", "prompt"].iter().any(|p| name.starts_with(p)) {
        let last = text.lines().last().unwrap_or_default();
        assert!(last.contains("q quit"), "{name}: last line has no `q quit`: {last}");
    }
    check(name, &text);
}

#[test]
fn list_120x36() {
    fixed_home();
    golden("list_120x36", snapshot(Screen::List, 120, 36), 120, 36);
}

#[test]
fn list_100x30() {
    fixed_home();
    golden("list_100x30", snapshot(Screen::List, 100, 30), 100, 30);
}

#[test]
fn list_empty_120x36() {
    fixed_home();
    let mut app = App::new(demo_document());
    app.search = "xyz".to_string();
    let text = snapshot_app(app, Screen::List, None, 120, 36, false).expect("empty list");
    golden("list-empty-120x36", text, 120, 36);
}

#[test]
fn list_80x24() {
    fixed_home();
    golden("list_80x24", snapshot(Screen::List, 80, 24), 80, 24);
}

#[test]
fn list_60x16() {
    fixed_home();
    golden("list_60x16", snapshot(Screen::List, 60, 16), 60, 16);
}

#[test]
fn detail_120x36_entry1() {
    fixed_home();
    let text = snapshot_with(Screen::Detail, Some(1), 120, 36, false).expect("entry 1");
    golden("detail_120x36_entry1", text, 120, 36);
}

#[test]
fn detail_120x36_entry3() {
    fixed_home();
    let text = snapshot_with(Screen::Detail, Some(3), 120, 36, false).expect("entry 3");
    golden("detail_120x36_entry3", text, 120, 36);
}

#[test]
fn install_120x36() {
    fixed_home();
    let text = snapshot_with(Screen::InstallPlan, Some(3), 120, 36, false).expect("entry 3");
    golden("install_120x36", text, 120, 36);
}

#[test]
fn prompt_120x36() {
    fixed_home();
    let text = snapshot_with(Screen::AgentPrompt, Some(3), 120, 36, false).expect("entry 3");
    golden("prompt_120x36", text, 120, 36);
}

#[test]
fn ack_120x36() {
    fixed_home();
    golden("ack_120x36", snapshot_ack(120, 36, false), 120, 36);
}

#[test]
fn job_120x36() {
    fixed_home();
    let mut app = App::new(demo_document());
    app.job = Some(demo_job("qwen3-14b-q4km"));
    let text = snapshot_app(app, Screen::List, None, 120, 36, false).expect("job screen");
    golden("job_120x36", text, 120, 36);
}

fn overlay_app(overlay: rig_tui::Overlay) -> App {
    let mut app = App::new(rig_tui::demo_document());
    app.overlay = Some(overlay);
    app
}

#[test]
fn help_120x36() {
    fixed_home();
    let app = overlay_app(rig_tui::Overlay::Help);
    let text = snapshot_app(app, Screen::List, None, 120, 36, false).expect("help");
    golden("help-120x36", text, 120, 36);
}

#[test]
fn help_80x24() {
    fixed_home();
    let app = overlay_app(rig_tui::Overlay::Help);
    let text = snapshot_app(app, Screen::List, None, 80, 24, false).expect("help");
    golden("help-80x24", text, 80, 24);
}

#[test]
fn rig_120x36() {
    fixed_home();
    let app = overlay_app(rig_tui::Overlay::Rig);
    let text = snapshot_app(app, Screen::List, None, 120, 36, false).expect("rig");
    golden("rig-120x36", text, 120, 36);
}

#[test]
fn list_nopack_120x36() {
    fixed_home();
    let mut app = App::new(demo_document());
    app.meta = rig_tui::app::Meta { demo: false, pack: None };
    let text = snapshot_app(app, Screen::List, None, 120, 36, false).expect("nopack list");
    golden("list-nopack-120x36", text, 120, 36);
}

#[test]
fn list_nogpu_120x36() {
    fixed_home();
    let mut doc = demo_document();
    doc.rig.gpus.clear();
    let text = snapshot_app(App::new(doc), Screen::List, None, 120, 36, false).expect("nogpu list");
    golden("list-nogpu-120x36", text, 120, 36);
}
