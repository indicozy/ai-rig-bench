//! ratatui + crossterm frontend for airig. Screen 1 is the rig header and the ranked model
//! table, and Detail (entered with Enter) shows one entry in full; InstallPlan and AgentPrompt
//! are stubs for later phases.

pub mod ack;
pub mod app;
pub mod events;
pub mod plan;
pub mod prompt;
pub mod theme;
pub mod ui;

use std::io;

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::style::{Color, Modifier};
use rig_types::ListDocument;

use crate::events::{Hooks, Msg};
use std::sync::mpsc;

pub use app::{Action, App, Meta, Overlay, Screen};

const DEMO_JSON: &str = include_str!("../fixtures/demo.json");

/// The sample rig and entries shown until real detection and prediction exist.
pub fn demo_document() -> ListDocument {
    serde_json::from_str(DEMO_JSON).expect("bundled demo.json matches the list schema")
}

/// The `airig list --json` document: pretty-printed, with the schema tag first.
pub fn list_json(doc: &ListDocument) -> String {
    serde_json::to_string_pretty(doc).expect("ListDocument serialises to JSON")
}

/// Renders `screen` into a `width` x `height` buffer and returns it as plain text, one line per
/// row, with trailing spaces removed. Colours are not kept.
pub fn snapshot(screen: Screen, width: u16, height: u16) -> String {
    snapshot_with(screen, None, width, height, false).expect("no entry was asked for")
}

/// Like `snapshot`, but can select a table row and keep the colours.
///
/// `entry` is 1-based and counts the rows in the order the list shows them (the default sort
/// and filter). `ansi` writes the colours as SGR escape sequences instead of dropping them.
pub fn snapshot_with(
    screen: Screen,
    entry: Option<usize>,
    width: u16,
    height: u16,
    ansi: bool,
) -> Result<String, String> {
    snapshot_app(App::new(demo_document()), screen, entry, width, height, ansi)
}

/// `snapshot_with` for any app state, such as the real list built by `airig`.
pub fn snapshot_app(
    mut app: App,
    screen: Screen,
    entry: Option<usize>,
    width: u16,
    height: u16,
    ansi: bool,
) -> Result<String, String> {
    app.screen = screen;
    if let Some(n) = entry {
        let rows = app.visible().len();
        if n == 0 || n > rows {
            return Err(format!(
                "--entry {n} is out of range: the list has {rows} rows"
            ));
        }
        app.selected = n - 1;
    }
    Ok(render(&app, width, height, ansi))
}

/// The Install plan with the disclaimer modal open, as it looks before the first install.
pub fn snapshot_ack(width: u16, height: u16, ansi: bool) -> String {
    snapshot_ack_app(App::new(demo_document()), width, height, ansi)
}

/// `snapshot_ack` for any app state.
pub fn snapshot_ack_app(mut app: App, width: u16, height: u16, ansi: bool) -> String {
    app.screen = Screen::InstallPlan;
    app.ack_prompt = Some(Action::Install);
    render(&app, width, height, ansi)
}

fn render(app: &App, width: u16, height: u16, ansi: bool) -> String {
    let mut terminal =
        Terminal::new(TestBackend::new(width, height)).expect("TestBackend cannot fail");
    terminal
        .draw(|frame| ui::draw(frame, app))
        .expect("TestBackend cannot fail");
    let buffer = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..height {
        let cells: Vec<&ratatui::buffer::Cell> = (0..width).map(|x| &buffer[(x, y)]).collect();
        if ansi {
            out.push_str(&ansi_row(&cells));
        } else {
            let line: String = cells.iter().map(|c| c.symbol()).collect();
            out.push_str(line.trim_end());
        }
        out.push('\n');
    }
    out
}

/// One row as text with SGR escapes. Cells that share a style are written without a new escape;
/// trailing cells with the default style are dropped.
fn ansi_row(cells: &[&ratatui::buffer::Cell]) -> String {
    let plain = |c: &ratatui::buffer::Cell| {
        c.fg == Color::Reset && c.bg == Color::Reset && c.modifier.is_empty()
    };
    let end = cells
        .iter()
        .rposition(|c| !plain(c) || c.symbol() != " ")
        .map_or(0, |i| i + 1);
    let mut out = String::new();
    let mut current: Option<(Color, Color, Modifier)> = None;
    for cell in &cells[..end] {
        let style = (cell.fg, cell.bg, cell.modifier);
        if current != Some(style) {
            out.push_str("\x1b[0m");
            out.push_str(&sgr(style.0, style.1, style.2));
            current = Some(style);
        }
        out.push_str(cell.symbol());
    }
    if current.is_some() {
        out.push_str("\x1b[0m");
    }
    out
}

/// The SGR parameters for one foreground, background and modifier set, as an escape sequence.
fn sgr(fg: Color, bg: Color, modifier: Modifier) -> String {
    let mut codes: Vec<String> = Vec::new();
    for (flag, code) in [
        (Modifier::BOLD, "1"),
        (Modifier::DIM, "2"),
        (Modifier::ITALIC, "3"),
        (Modifier::UNDERLINED, "4"),
        (Modifier::REVERSED, "7"),
        (Modifier::CROSSED_OUT, "9"),
    ] {
        if modifier.contains(flag) {
            codes.push(code.to_string());
        }
    }
    if let Some(c) = color_codes(fg, 30) {
        codes.push(c);
    }
    if let Some(c) = color_codes(bg, 40) {
        codes.push(c);
    }
    if codes.is_empty() {
        String::new()
    } else {
        format!("\x1b[{}m", codes.join(";"))
    }
}

/// `base` is 30 for foreground and 40 for background.
fn color_codes(color: Color, base: u8) -> Option<String> {
    let named = |offset: u8| Some((base + offset).to_string());
    let bright = |offset: u8| Some((base + 60 + offset).to_string());
    let ext = |n: u8| format!("{};5;{n}", base + 8);
    match color {
        Color::Reset => None,
        Color::Black => named(0),
        Color::Red => named(1),
        Color::Green => named(2),
        Color::Yellow => named(3),
        Color::Blue => named(4),
        Color::Magenta => named(5),
        Color::Cyan => named(6),
        Color::Gray => named(7),
        Color::DarkGray => bright(0),
        Color::LightRed => bright(1),
        Color::LightGreen => bright(2),
        Color::LightYellow => bright(3),
        Color::LightBlue => bright(4),
        Color::LightMagenta => bright(5),
        Color::LightCyan => bright(6),
        Color::White => bright(7),
        Color::Indexed(n) => Some(ext(n)),
        Color::Rgb(r, g, b) => Some(format!("{};2;{r};{g};{b}", base + 8)),
    }
}

/// Runs the interactive app on the real terminal until the user quits, with no installer.
pub fn run(app: App) -> io::Result<()> {
    run_with_hooks(app, Hooks::none())
}

/// Runs the app on one event queue: key presses and ticks from input threads, and messages from
/// the install worker. Every message is followed by a redraw. A confirmed install runs on a
/// worker thread and shows the progress screen; a confirmed uninstall runs on the loop thread.
pub fn run_with_hooks(mut app: App, hooks: Hooks) -> io::Result<()> {
    let (tx, rx) = mpsc::channel::<Msg>();
    events::spawn_input(tx.clone());
    events::spawn_ticks(tx.clone(), events::TICK);
    app.refresh_installed(hooks.is_installed);

    let mut terminal = ratatui::init();
    let result = (|| -> io::Result<()> {
        while !app.quit {
            terminal.draw(|frame| ui::draw(frame, &app))?;
            let Ok(msg) = rx.recv() else { break };
            match msg {
                Msg::Key(key) => app.handle_key(key),
                Msg::Tick => {}
                Msg::Task(task) => {
                    let finished = matches!(task, events::Task::Finished(_));
                    if let Some(job) = app.job.as_mut() {
                        job.apply(task);
                        if finished {
                            let id = job.id.clone();
                            if (hooks.is_installed)(&id) {
                                app.installed.insert(id);
                            } else {
                                app.installed.remove(&id);
                            }
                        }
                    }
                }
            }
            if app.install_go {
                app.install_go = false;
                start_install(&mut app, hooks, tx.clone());
            }
            run_uninstall(&mut app, hooks);
        }
        Ok(())
    })();
    ratatui::restore();
    result
}

/// Runs a confirmed uninstall (set by `u` and `y`) through the hook and reports the result.
fn run_uninstall(app: &mut App, hooks: Hooks) {
    if let Some(id) = app.uninstall_go.take() {
        match (hooks.uninstall)(&id) {
            Ok(n) => {
                app.installed.remove(&id);
                app.notice = Some(format!("Removed {n} paths for {id}"));
            }
            Err(e) => app.notice = Some(format!("Uninstall failed: {e}")),
        }
    }
}

/// An install stopped at step 2 of 3 with 40% of its download done, for the snapshot.
pub fn demo_job(id: &str) -> app::Job {
    app::Job {
        id: id.to_string(),
        step: Some((2, 3, "Download model".to_string())),
        bytes: Some((4 << 30, 10 << 30)),
        log: vec!["[1] Fetch manifest done".to_string()],
        failed: None,
        outcome: None,
    }
}

/// The list with the selected entry installed and the `u` prompt open, for the snapshot.
pub fn demo_uninstall(app: &mut App) {
    if let Some(id) = app.selected_id() {
        app.installed.insert(id);
    }
    app.handle_key(crossterm::event::KeyEvent::from(crossterm::event::KeyCode::Char('u')));
}

/// Opens the progress screen for the selected plan and starts its install on a worker thread.
fn start_install(app: &mut App, hooks: Hooks, tx: mpsc::Sender<Msg>) {
    match ui::selected_plan(app) {
        Ok(plan) => {
            app.job = Some(app::Job::new(plan.slug.clone()));
            let install = hooks.install;
            events::spawn_task(tx, move |on| install(&plan, on));
        }
        Err(e) => app.notice = Some(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyCode;
    use rig_types::Mode;

    fn press(app: &mut App, code: KeyCode) {
        app.handle_key(crossterm::event::KeyEvent::from(code));
    }

    #[test]
    fn demo_entries_are_all_placeholders() {
        let doc = demo_document();
        assert_eq!(doc.schema, rig_types::LIST_SCHEMA);
        assert!(doc.entries.len() >= 15);
        assert!(doc.entries.iter().all(|e| e.placeholder));
        assert_eq!(doc.rig.gpus.len(), 2);
    }

    #[test]
    fn snapshot_shows_header_and_rows() {
        let text = snapshot(Screen::List, 120, 40);
        assert_eq!(text.lines().count(), 40);
        assert!(text.contains("PLACEHOLDER DATA"));
        assert!(text.contains("tok/s"));
        assert!(text.contains("tok/s"));
        assert!(text.contains("Qwen3 8B"));
        assert!(text.contains("Measured"));
    }

    #[test]
    fn install_paths_are_absolute_under_the_root() {
        let doc = demo_document();
        let e = &doc.entries[2];
        let plan = plan::build(&doc, e).expect("entry 3 has a pinned artifact");
        let md = prompt::agent_prompt(&doc, e, &plan);
        assert!(!md.contains("'~"));
        assert!(md.contains("/airig/models/"));
        // systemd does not expand `~` or `%h` for us here: the unit holds the resolved root.
        assert!(plan.steps.iter().any(|s| matches!(
            s,
            plan::Step::WriteFile { key_line, .. } if key_line.contains(" -m /") && key_line.contains("/airig/models/") && !key_line.contains("%h")
        )));
    }

    #[test]
    fn install_and_prompt_screens_render() {
        let text = snapshot_with(Screen::InstallPlan, Some(3), 120, 40, false).unwrap();
        assert!(text.contains("Install plan (dry run)"));
        assert!(text.contains("No admin rights needed"));
        let text = snapshot_with(Screen::AgentPrompt, Some(3), 120, 40, false).unwrap();
        assert!(text.contains("airig mcp"));
        assert!(text.contains("[c] copy (mock)"));
    }

    #[test]
    fn search_and_filter_narrow_the_table() {
        let mut app = App::new(demo_document());
        let total = app.visible().len();
        press(&mut app, KeyCode::Char('/'));
        for c in "gemma".chars() {
            press(&mut app, KeyCode::Char(c));
        }
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.visible().len(), 3);
        press(&mut app, KeyCode::Esc);
        assert_eq!(app.visible().len(), total);

        // f: all -> mode one_gpu -> ...
        press(&mut app, KeyCode::Char('f'));
        assert_eq!(app.filter().label(), "1 GPU");
        for &i in &app.visible() {
            assert_eq!(app.doc.entries[i].mode, Mode::OneGpu);
        }
    }

    #[test]
    fn speed_sort_puts_fastest_first_and_unknown_last() {
        let mut app = App::new(demo_document());
        press(&mut app, KeyCode::Char('s')); // rank -> speed
        let vis = app.visible();
        let speeds: Vec<Option<f32>> = vis
            .iter()
            .map(|&i| app.doc.entries[i].speed.prose.tok_s)
            .collect();
        assert_eq!(speeds.first().copied().flatten(), Some(200.0));
        let known: Vec<f32> = speeds.iter().flatten().copied().collect();
        assert!(
            known.windows(2).all(|w| w[0] >= w[1]),
            "known speeds are descending"
        );
        if let Some(p) = speeds.iter().position(|s| s.is_none()) {
            assert!(
                speeds[p..].iter().all(|s| s.is_none()),
                "unknown speeds come last"
            );
        }
    }

    #[test]
    fn navigation_clamps_and_q_quits() {
        let mut app = App::new(demo_document());
        press(&mut app, KeyCode::Char('k'));
        assert_eq!(app.selected, 0);
        press(&mut app, KeyCode::Char('G'));
        assert_eq!(app.selected, app.visible().len() - 1);
        press(&mut app, KeyCode::Char('j'));
        assert_eq!(app.selected, app.visible().len() - 1);
        press(&mut app, KeyCode::Char('q'));
        assert!(app.quit);
    }
}

#[cfg(test)]
mod screen_tests {
    use super::*;

    #[test]
    fn list_fits_120_columns_and_has_no_legend_row() {
        let text = snapshot(Screen::List, 120, 40);
        assert!(text.lines().all(|l| l.chars().count() <= 120));
        // The legend moved to help (T10); the list screen has no legend row any more.
        assert!(!text.contains("tier measured / near"));
        assert!(text.lines().any(|l| l.matches('│').count() >= 2), "list and detail panes");
        assert!(text.contains("1 GPU"));
        assert!(text.contains("2 GPUs"));
        assert!(text.contains("GPU+RAM"));
        assert!(text.contains("CPU"));
        assert!(text.contains("19 models · sort rank"));
    }

    #[test]
    fn entry_three_is_the_split_qwen_and_detail_shows_its_facts() {
        let text = snapshot_with(Screen::Detail, Some(3), 120, 48, false).unwrap();
        assert!(text.contains("Detail: Qwen3 30B-A3B Q4_K_M"));
        assert!(text.contains("Why this mode"));
        assert!(text.contains("GPU0"));
        assert!(text.contains("GPU1"));
        assert!(text.contains("Q3_K_M"));
        assert!(text.contains("Q5_K_M"));
        assert!(text.contains("https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF"));
        assert!(text.contains("context") || text.contains("Context"));
        assert!(text.contains("esc back"));
    }

    #[test]
    fn entry_out_of_range_is_an_error() {
        assert!(snapshot_with(Screen::Detail, Some(0), 120, 40, false).is_err());
        assert!(snapshot_with(Screen::Detail, Some(99), 120, 40, false).is_err());
    }

    #[test]
    fn ansi_output_keeps_colours_and_plain_text_drops_them() {
        let ansi = snapshot_with(Screen::List, None, 120, 40, true).unwrap();
        assert!(ansi.contains("32m"), "measured tier is green");
        assert!(ansi.contains("\x1b[0m"));
        let plain = snapshot_with(Screen::List, None, 120, 40, false).unwrap();
        assert!(!plain.contains('\x1b'));
        assert_eq!(plain.lines().count(), 40);
        assert_eq!(ansi.lines().count(), 40);
    }
}

#[cfg(test)]
mod disclaimer_tests {
    use super::*;
    use crossterm::event::{KeyCode, KeyEvent};
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn press(app: &mut App, code: KeyCode) {
        app.handle_key(KeyEvent::from(code));
    }

    /// A unique directory under the system temp dir, removed when dropped.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir = std::env::temp_dir()
                .join(format!("airig-tui-{name}-{}-{nanos}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn install_screen(path: Option<PathBuf>) -> App {
        let mut app = App::new(demo_document()).with_ack_file(path);
        app.screen = Screen::InstallPlan;
        app
    }

    #[test]
    fn first_install_asks_then_yes_records_the_acknowledgement() {
        let tmp = TempDir::new("first");
        let path = tmp.0.join("airig").join("ack");
        let mut app = install_screen(Some(path.clone()));
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.ack_prompt, Some(Action::Install));
        assert!(app.notice.is_none());
        press(&mut app, KeyCode::Char('n'));
        assert_eq!(app.ack_prompt, None);
        assert!(!path.exists());
        press(&mut app, KeyCode::Enter);
        press(&mut app, KeyCode::Char('y'));
        assert_eq!(app.ack_prompt, None);
        assert!(app.acknowledged);
        assert_eq!(app.notice.as_deref(), Some("Dry run: nothing was installed"));
        assert!(ack::is_current(&path));
    }

    #[test]
    fn a_later_run_with_the_ack_file_skips_the_modal() {
        let tmp = TempDir::new("later");
        let path = tmp.0.join("ack");
        ack::accept(&path).unwrap();
        let mut app = install_screen(Some(path));
        assert!(app.acknowledged);
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.ack_prompt, None);
        assert_eq!(app.notice.as_deref(), Some("Dry run: nothing was installed"));
    }

    #[test]
    fn a_version_bump_asks_again() {
        let tmp = TempDir::new("bump");
        let path = tmp.0.join("ack");
        ack::write_ack_for(&path, ack::DISCLAIMER_VERSION - 1, 0).unwrap();
        let mut app = install_screen(Some(path));
        assert!(!app.acknowledged);
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.ack_prompt, Some(Action::Install));
    }

    #[test]
    fn without_an_ack_file_the_choice_lasts_for_the_run_only() {
        let mut app = install_screen(None);
        press(&mut app, KeyCode::Enter);
        press(&mut app, KeyCode::Char('y'));
        assert!(app.acknowledged);
        press(&mut app, KeyCode::Esc);
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.ack_prompt, None);
        assert_eq!(app.notice.as_deref(), Some("Dry run: nothing was installed"));
    }

    #[test]
    fn modal_and_footer_render() {
        let text = snapshot_ack(120, 40, false);
        assert!(text.contains("[y] I understand  [n] cancel"));
        assert!(text.contains("Disclaimer"));
        assert!(text.contains("the authors are not liable"));
        let text = snapshot_with(Screen::InstallPlan, Some(3), 120, 40, false).unwrap();
        assert!(text.contains("At your own risk: see DISCLAIMER.md"));
    }
}

#[cfg(test)]
mod uninstall_tests {
    use super::*;
    use crossterm::event::KeyCode;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static UNINSTALLS: AtomicUsize = AtomicUsize::new(0);

    fn fake_uninstall(id: &str) -> Result<usize, String> {
        UNINSTALLS.fetch_add(1, Ordering::SeqCst);
        Ok(3)
    }

    fn fake_install(_: &crate::plan::Plan, _: &mut dyn FnMut(events::Progress)) -> Result<String, String> {
        Err("not used".to_string())
    }

    fn fake_hooks() -> Hooks {
        Hooks {
            install: fake_install,
            uninstall: fake_uninstall,
            is_installed: |_| true,
        }
    }

    #[test]
    fn the_uninstall_hook_runs_once_on_y_and_not_on_other_keys() {
        let mut app = App::new(demo_document());
        let id = app.selected_id().expect("the first demo entry builds a plan");
        app.installed.insert(id.clone());

        let before = UNINSTALLS.load(Ordering::SeqCst);
        app.handle_key(KeyCode::Char('u').into());
        app.handle_key(KeyCode::Char('x').into());
        run_uninstall(&mut app, fake_hooks());
        assert_eq!(UNINSTALLS.load(Ordering::SeqCst), before, "a cancelled prompt removes nothing");
        assert!(app.installed.contains(&id));

        app.handle_key(KeyCode::Esc.into()); // closes the "cancelled" notice
        app.handle_key(KeyCode::Char('u').into());
        app.handle_key(KeyCode::Char('y').into());
        run_uninstall(&mut app, fake_hooks());
        assert_eq!(UNINSTALLS.load(Ordering::SeqCst), before + 1);
        assert!(!app.installed.contains(&id));
        let expected = format!("Removed 3 paths for {id}");
        assert_eq!(app.notice.as_deref(), Some(expected.as_str()));
    }

    #[test]
    fn the_job_and_uninstall_snapshots_render_their_state() {
        let job = snapshot_app({
            let mut app = App::new(demo_document());
            app.job = Some(demo_job("demo-model"));
            app
        }, Screen::List, None, 120, 40, false)
        .expect("no entry asked for");
        assert!(job.contains("Download model"), "{job}");
        assert!(job.contains("step 2/3"), "{job}");
        assert!(job.contains("4295.0 / 10737.4 MB"), "{job}");

        let mut app = App::new(demo_document());
        demo_uninstall(&mut app);
        let text = snapshot_app(app, Screen::List, None, 120, 40, false).expect("no entry asked for");
        assert!(text.contains("Uninstall "), "{text}");
    }
}
