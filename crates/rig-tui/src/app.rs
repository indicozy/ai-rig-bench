//! Application state and key handling for the TUI. No drawing here: `ui` renders this state.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use rig_types::{ListDocument, ListEntry, Mode};

use crate::ack;
use crate::events::{Progress, Task};
use crate::plan;

/// Where the list came from, shown in the header. `demo` is the bundled sample (placeholder
/// data); `pack` is the label of the loaded data pack, `None` when no pack was found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Meta {
    pub demo: bool,
    pub pack: Option<String>,
}

/// The screens of the app. `List` and `Detail` read the rig; `InstallPlan` and `AgentPrompt` show
/// the plan for the selected entry (dry run: nothing is installed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    List,
    Detail,
    InstallPlan,
    AgentPrompt,
}

impl Screen {
    pub fn title(self) -> &'static str {
        match self {
            Screen::List => "Models",
            Screen::Detail => "Detail",
            Screen::InstallPlan => "Install plan (dry run)",
            Screen::AgentPrompt => "Agent prompt",
        }
    }
}

/// Actions that need the disclaimer acknowledged first. Benchmarks join this list later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Install,
}

/// Column the list is sorted by (`s` cycles through them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortKey {
    Rank,
    Speed,
    Size,
    Context,
    Model,
}

impl SortKey {
    pub fn next(self) -> SortKey {
        match self {
            SortKey::Rank => SortKey::Speed,
            SortKey::Speed => SortKey::Size,
            SortKey::Size => SortKey::Context,
            SortKey::Context => SortKey::Model,
            SortKey::Model => SortKey::Rank,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SortKey::Rank => "rank",
            SortKey::Model => "model",
            SortKey::Size => "size (big first)",
            SortKey::Context => "context (big first)",
            SortKey::Speed => "speed (fast first)",
        }
    }
}

/// Prose tok/s from which a model counts as fast for the `Fast` filter.
pub const FAST_TOK_S: f32 = 20.0;

/// One step of the `f` filter cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Filter {
    All,
    Mode(Mode),
    Fast,
    Installed,
}

impl Filter {
    pub fn label(&self) -> String {
        match self {
            Filter::All => "all".to_string(),
            Filter::Mode(m) => match m {
                Mode::OneGpu => "1 GPU",
                Mode::LayerSplit => "2 GPUs",
                Mode::PartialOffload => "GPU+RAM",
                Mode::Cpu => "CPU",
            }
            .to_string(),
            Filter::Fast => format!("fast (>= {FAST_TOK_S:.0} tok/s)"),
            Filter::Installed => "installed".to_string(),
        }
    }

    pub fn matches(&self, e: &ListEntry, installed: bool) -> bool {
        match self {
            Filter::All => true,
            Filter::Mode(m) => e.mode == *m,
            Filter::Fast => e.speed.prose.tok_s.is_some_and(|v| v >= FAST_TOK_S),
            Filter::Installed => installed,
        }
    }
}

/// One install shown on the progress screen. `outcome` is `None` while the worker runs.
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    /// The plan slug, which is also the install id.
    pub id: String,
    /// The step now running, as (i, n, label).
    pub step: Option<(usize, usize, String)>,
    /// Bytes of the download in the current step.
    pub bytes: Option<(u64, u64)>,
    /// One line per finished step.
    pub log: Vec<String>,
    /// The failed step, when one failed.
    pub failed: Option<String>,
    pub outcome: Option<Result<String, String>>,
}

impl Job {
    pub fn new(id: String) -> Self {
        Job {
            id,
            step: None,
            bytes: None,
            log: Vec::new(),
            failed: None,
            outcome: None,
        }
    }

    pub fn running(&self) -> bool {
        self.outcome.is_none()
    }

    /// Folds one message from the worker into the job.
    pub fn apply(&mut self, task: Task) {
        match task {
            Task::Progress(Progress::StepStart { i, n, label }) => {
                self.step = Some((i, n, label));
                self.bytes = None;
            }
            Task::Progress(Progress::Bytes { done, total }) => self.bytes = Some((done, total)),
            Task::Progress(Progress::StepDone { i, note }) => {
                let label = self.step_label(i);
                let note = note.map(|n| format!("  ({n})")).unwrap_or_default();
                self.log.push(format!("[{i}] {label} done{note}"));
            }
            Task::Progress(Progress::StepFailed { i, error }) => {
                let label = self.step_label(i);
                self.log.push(format!("[{i}] {label} FAILED"));
                self.failed = Some(format!("step {i} ({label}): {error}"));
            }
            Task::Finished(result) => self.outcome = Some(result),
        }
    }

    fn step_label(&self, i: usize) -> String {
        match &self.step {
            Some((si, _, label)) if *si == i => label.clone(),
            _ => format!("step {i}"),
        }
    }
}

pub struct App {
    pub doc: ListDocument,
    pub screen: Screen,
    pub sort: SortKey,
    /// `S` flips the sort order.
    pub reversed: bool,
    pub filters: Vec<Filter>,
    pub filter_idx: usize,
    pub search: String,
    pub searching: bool,
    /// Position in the visible (filtered and sorted) rows.
    pub selected: usize,
    pub quit: bool,
    /// A message box over the screen (dry-run and mock notices); any key closes it.
    pub notice: Option<String>,
    /// Lines scrolled down on the Install plan and Agent prompt screens.
    pub scroll: u16,
    /// True once the user has acknowledged the current DISCLAIMER.md (this run or an earlier one).
    pub acknowledged: bool,
    /// Where the acknowledgement is stored. `None` means it is kept for this run only.
    pub ack_file: Option<PathBuf>,
    /// The disclaimer modal, open while the user has to answer before `Action` may run.
    pub ack_prompt: Option<Action>,
    /// Header facts: demo badge or the data pack label.
    pub meta: Meta,
    /// True when Enter on the Install plan may really install (set by `with_live_install`).
    /// Otherwise installs are dry runs.
    pub live_install: bool,
    /// Waiting for the `y` that confirms an install; any other key cancels it.
    pub install_confirm: bool,
    /// Set by a confirmed `y`; the run loop then runs the install and clears it.
    pub install_go: bool,
    /// The install on the progress screen, while one runs or after it finished.
    pub job: Option<Job>,
    /// Plan slugs that have an install manifest. Refreshed by the run loop.
    pub installed: BTreeSet<String>,
    /// Waiting for the `y` that confirms an uninstall of this id; any other key cancels.
    pub uninstall_confirm: Option<String>,
    /// Set by a confirmed `y`; the run loop then removes the id and clears it.
    pub uninstall_go: Option<String>,
    /// The help (`?`) or rig (`r`) overlay on top of the screen. `esc` and `q` close it.
    pub overlay: Option<Overlay>,
    /// True when the list and the detail pane are both on screen (the wide layout).
    /// Set by the drawing code, which owns the layout.
    pub wide: Cell<bool>,
    /// `tab` gives the pane the keys: `j/k` then scroll it instead of moving the list.
    pub focus_pane: bool,
    /// Lines scrolled down in the detail pane.
    pub pane_scroll: u16,
}

/// Boxes drawn over the current screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overlay {
    Help,
    Rig,
}

impl App {
    pub fn new(doc: ListDocument) -> Self {
        let mut filters = vec![Filter::All];
        filters.extend(Mode::ALL.into_iter().map(Filter::Mode));
        filters.push(Filter::Fast);
        filters.push(Filter::Installed);
        let demo = doc.entries.iter().any(|e| e.placeholder);
        App {
            doc,
            screen: Screen::List,
            sort: SortKey::Rank,
            reversed: false,
            filters,
            filter_idx: 0,
            search: String::new(),
            searching: false,
            selected: 0,
            quit: false,
            notice: None,
            scroll: 0,
            acknowledged: false,
            ack_file: None,
            ack_prompt: None,
            meta: Meta { demo, pack: None },
            live_install: false,
            install_confirm: false,
            install_go: false,
            job: None,
            installed: BTreeSet::new(),
            uninstall_confirm: None,
            uninstall_go: None,
            overlay: None,
            wide: Cell::new(false),
            focus_pane: false,
            pane_scroll: 0,
        }
    }

    /// The plan slug of the selected entry, when it has a plan (the install id).
    pub fn selected_id(&self) -> Option<String> {
        let e = self.selected_entry()?;
        plan::build(&self.doc, e).ok().map(|p| p.slug)
    }

    /// True when the selected entry is installed, so `u` applies.
    pub fn selected_installed(&self) -> bool {
        self.selected_id()
            .is_some_and(|id| self.installed.contains(&id))
    }

    /// Re-reads which entries are installed through `is_installed`.
    pub fn refresh_installed(&mut self, is_installed: fn(&str) -> bool) {
        self.installed = self
            .doc
            .entries
            .iter()
            .filter_map(|e| plan::build(&self.doc, e).ok())
            .map(|p| p.slug)
            .filter(|slug| is_installed(slug))
            .collect();
    }

    /// Lets the Install plan really install (the run loop runs it through the installer hook).
    pub fn with_live_install(mut self) -> Self {
        self.live_install = true;
        self
    }

    /// Sets the header facts. Without this, `demo` is true only for placeholder entries.
    pub fn with_meta(mut self, meta: Meta) -> Self {
        self.meta = meta;
        self
    }

    /// Stores the acknowledgement at `path` (or nowhere when `None`) and reads it now.
    pub fn with_ack_file(mut self, path: Option<PathBuf>) -> Self {
        self.acknowledged = path.as_deref().is_some_and(ack::is_current);
        self.ack_file = path;
        self
    }

    /// Runs `action` if the disclaimer is acknowledged; otherwise opens the disclaimer modal.
    fn request(&mut self, action: Action) {
        if self.acknowledged {
            self.perform(action);
        } else {
            self.ack_prompt = Some(action);
        }
    }

    /// The action itself. Without `with_live_install` an install is a dry run: nothing is downloaded
    /// or written. With it, the install waits for a `y` first.
    fn perform(&mut self, action: Action) {
        match action {
            Action::Install if self.live_install => {
                self.install_confirm = true;
                self.notice =
                    Some("Install? press y to confirm, any other key cancels".to_string());
            }
            Action::Install => {
                self.notice = Some("Dry run: nothing was installed".to_string());
            }
        }
    }

    /// Records the acknowledgement for this run and in the ack file (if one is set).
    fn accept_disclaimer(&mut self) {
        self.acknowledged = true;
        let Some(path) = &self.ack_file else {
            return;
        };
        if let Err(e) = ack::accept(path) {
            self.notice = Some(format!("could not save to {}: {e}", path.display()));
        }
    }

    pub fn filter(&self) -> &Filter {
        &self.filters[self.filter_idx]
    }

    /// Indices into `doc.entries` of the rows that pass the filter and search, in sort order.
    pub fn visible(&self) -> Vec<usize> {
        let needle = self.search.to_lowercase();
        let mut idx: Vec<usize> = (0..self.doc.entries.len())
            .filter(|&i| {
                let e = &self.doc.entries[i];
                let hit = needle.is_empty()
                    || e.model.to_lowercase().contains(&needle)
                    || e.quant.to_lowercase().contains(&needle);
                let installed = matches!(self.filter(), Filter::Installed) && self.is_installed(e);
                hit && self.filter().matches(e, installed)
            })
            .collect();
        let entries = &self.doc.entries;
        match self.sort {
            SortKey::Rank => {}
            SortKey::Model => idx.sort_by_key(|&i| entries[i].model.to_lowercase()),
            SortKey::Size => {
                idx.sort_by(|&a, &b| entries[b].file_size_gb.total_cmp(&entries[a].file_size_gb))
            }
            SortKey::Context => {
                idx.sort_by_key(|&i| std::cmp::Reverse(entries[i].context.recommended))
            }
            SortKey::Speed => idx.sort_by(|&a, &b| {
                // Unknown speed sorts last.
                let sa = entries[a].speed.prose.tok_s.unwrap_or(-1.0);
                let sb = entries[b].speed.prose.tok_s.unwrap_or(-1.0);
                sb.total_cmp(&sa)
            }),
        }
        if self.reversed {
            idx.reverse();
        }
        idx
    }

    /// True when the entry's plan slug is in the installed set.
    pub fn is_installed(&self, e: &ListEntry) -> bool {
        plan::build(&self.doc, e).is_ok_and(|p| self.installed.contains(&p.slug))
    }

    pub fn selected_entry(&self) -> Option<&ListEntry> {
        let vis = self.visible();
        vis.get(self.selected).map(|&i| &self.doc.entries[i])
    }

    /// The `doc.entries` index under the cursor, if any.
    fn cursor_entry(&self) -> Option<usize> {
        self.visible().get(self.selected).copied()
    }

    /// Re-finds `keep` (a `doc.entries` index) after the visible rows changed, so the selection
    /// stays on the same model. Falls back to the top when it is filtered out.
    fn reselect(&mut self, keep: Option<usize>) {
        let vis = self.visible();
        self.selected = keep.and_then(|k| vis.iter().position(|&i| i == k)).unwrap_or(0);
    }

    /// Moves to `screen`, starting it at the top.
    fn open(&mut self, screen: Screen) {
        self.screen = screen;
        self.scroll = 0;
    }

    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.kind != KeyEventKind::Press {
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.quit = true;
            return;
        }
        if let Some(overlay) = self.overlay {
            // An overlay takes every key: esc and q close it, and its own key toggles it off.
            let toggles = match overlay {
                Overlay::Help => KeyCode::Char('?'),
                Overlay::Rig => KeyCode::Char('r'),
            };
            if matches!(key.code, KeyCode::Esc | KeyCode::Char('q')) || key.code == toggles {
                self.overlay = None;
            }
            return;
        }
        if let Some(job) = &self.job {
            // The worker owns the install until it finishes; only the finished screen takes keys.
            if job.running() {
                return;
            }
            match key.code {
                KeyCode::Esc | KeyCode::Enter => {
                    self.job = None;
                    self.screen = Screen::List;
                }
                KeyCode::Char('q') => self.quit = true,
                _ => {}
            }
            return;
        }
        if let Some(action) = self.ack_prompt {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.ack_prompt = None;
                    self.perform(action);
                    self.accept_disclaimer();
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => self.ack_prompt = None,
                _ => {}
            }
            return;
        }
        if self.searching {
            let keep = self.cursor_entry();
            match key.code {
                KeyCode::Char(c) => self.search.push(c),
                KeyCode::Backspace => {
                    self.search.pop();
                }
                KeyCode::Enter => self.searching = false,
                KeyCode::Esc => {
                    self.search.clear();
                    self.searching = false;
                }
                _ => {}
            }
            self.reselect(keep);
            return;
        }
        if let Some(id) = self.uninstall_confirm.take() {
            self.notice = None;
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => self.uninstall_go = Some(id),
                _ => self.notice = Some("Uninstall cancelled: nothing was removed".to_string()),
            }
            return;
        }
        if self.install_confirm {
            self.install_confirm = false;
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.notice = None;
                    self.install_go = true;
                }
                _ => self.notice = Some("Install cancelled: nothing was installed".to_string()),
            }
            return;
        }
        if self.notice.is_some() {
            self.notice = None;
            return;
        }
        if key.code == KeyCode::Char('q') {
            self.quit = true;
            return;
        }
        if matches!(self.screen, Screen::List | Screen::Detail) {
            match key.code {
                KeyCode::Char('?') => {
                    self.overlay = Some(Overlay::Help);
                    return;
                }
                KeyCode::Char('r') => {
                    self.overlay = Some(Overlay::Rig);
                    return;
                }
                _ => {}
            }
        }
        match (self.screen, key.code) {
            (Screen::InstallPlan, KeyCode::Enter) => {
                self.request(Action::Install);
                return;
            }
            (Screen::AgentPrompt, KeyCode::Char('c')) => {
                self.notice = Some("Mock: nothing was copied to the clipboard".to_string());
                return;
            }
            (Screen::Detail, KeyCode::Char('i')) => {
                self.open(Screen::InstallPlan);
                return;
            }
            (Screen::Detail, KeyCode::Char('p')) => {
                self.open(Screen::AgentPrompt);
                return;
            }
            _ => {}
        }
        if key.code == KeyCode::Esc {
            if self.screen != Screen::List {
                self.screen = Screen::List;
            } else {
                let keep = self.cursor_entry();
                self.search.clear();
                self.reselect(keep);
            }
            return;
        }
        if matches!(self.screen, Screen::InstallPlan | Screen::AgentPrompt) {
            match key.code {
                KeyCode::Char('j') | KeyCode::Down => self.scroll += 1,
                KeyCode::Char('k') | KeyCode::Up => self.scroll = self.scroll.saturating_sub(1),
                _ => {}
            }
            return;
        }
        if self.screen != Screen::List {
            return;
        }
        if self.focus_pane && self.wide.get() {
            match key.code {
                KeyCode::Char('j') | KeyCode::Down => self.pane_scroll += 1,
                KeyCode::Char('k') | KeyCode::Up => self.pane_scroll = self.pane_scroll.saturating_sub(1),
                KeyCode::Tab => self.focus_pane = false,
                _ => {}
            }
            if matches!(key.code, KeyCode::Char('j' | 'k') | KeyCode::Down | KeyCode::Up | KeyCode::Tab) {
                return;
            }
        }
        let n = self.visible().len();
        let moved = self.selected;
        match key.code {
            KeyCode::Tab if self.wide.get() => self.focus_pane = true,
            KeyCode::Char('j') | KeyCode::Down => {
                if self.selected + 1 < n {
                    self.selected += 1;
                }
            }
            KeyCode::Char('k') | KeyCode::Up => self.selected = self.selected.saturating_sub(1),
            KeyCode::Char('g') | KeyCode::Home => self.selected = 0,
            KeyCode::Char('G') | KeyCode::End => self.selected = n.saturating_sub(1),
            KeyCode::Char('s') => {
                let keep = self.cursor_entry();
                self.sort = self.sort.next();
                self.reselect(keep);
            }
            KeyCode::Char('S') => {
                let keep = self.cursor_entry();
                self.reversed = !self.reversed;
                self.reselect(keep);
            }
            KeyCode::Char('f') => {
                let keep = self.cursor_entry();
                self.filter_idx = (self.filter_idx + 1) % self.filters.len();
                self.reselect(keep);
            }
            KeyCode::Char('/') => self.searching = true,
            KeyCode::Enter => {
                if self.selected_entry().is_some() {
                    self.screen = Screen::Detail;
                }
            }
            KeyCode::Char('p') if self.selected_entry().is_some() => {
                self.open(Screen::AgentPrompt);
            }
            KeyCode::Char('i') if self.selected_entry().is_some() => {
                self.open(Screen::InstallPlan);
            }
            KeyCode::Char('u') if self.selected_installed() => {
                if let Some(id) = self.selected_id() {
                    self.notice = Some(format!(
                        "Uninstall {id}? Its installed files are removed. y to confirm, any other key cancels"
                    ));
                    self.uninstall_confirm = Some(id);
                }
            }
            _ => {}
        }
        if self.selected != moved {
            self.pane_scroll = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo_document;

    fn job() -> Job {
        Job::new("demo".to_string())
    }

    fn step(i: usize, n: usize, label: &str) -> Task {
        Task::Progress(Progress::StepStart {
            i,
            n,
            label: label.to_string(),
        })
    }

    #[test]
    fn job_follows_a_three_step_install_to_success() {
        let mut j = job();
        assert!(j.running());
        j.apply(step(1, 3, "Fetch manifest"));
        assert_eq!(j.step, Some((1, 3, "Fetch manifest".to_string())));
        j.apply(step(2, 3, "Download model"));
        j.apply(Task::Progress(Progress::Bytes {
            done: 40,
            total: 100,
        }));
        assert_eq!(j.bytes, Some((40, 100)));
        // A new step forgets the byte count of the one before.
        j.apply(Task::Progress(Progress::StepDone {
            i: 2,
            note: Some("4.1 GiB".to_string()),
        }));
        assert_eq!(
            j.log,
            vec!["[2] Download model done  (4.1 GiB)".to_string()]
        );
        j.apply(step(3, 3, "Write config"));
        assert_eq!(j.bytes, None);
        j.apply(Task::Progress(Progress::StepDone { i: 3, note: None }));
        j.apply(Task::Finished(Ok("installed".to_string())));
        assert!(!j.running());
        assert_eq!(j.outcome, Some(Ok("installed".to_string())));
        assert_eq!(j.failed, None);
        assert_eq!(j.log.len(), 2);
        assert_eq!(j.log[1], "[3] Write config done");
    }

    #[test]
    fn a_failed_step_is_logged_and_the_run_still_finishes() {
        let mut j = job();
        j.apply(step(1, 2, "Download model"));
        j.apply(Task::Progress(Progress::StepFailed {
            i: 1,
            error: "connection reset".to_string(),
        }));
        assert_eq!(j.log, vec!["[1] Download model FAILED".to_string()]);
        assert_eq!(
            j.failed.as_deref(),
            Some("step 1 (Download model): connection reset")
        );
        assert!(j.running(), "the worker has not reported Finished yet");
        j.apply(Task::Finished(Err("step 1 failed".to_string())));
        assert!(!j.running());
        assert_eq!(j.outcome, Some(Err("step 1 failed".to_string())));
    }

    #[test]
    fn a_done_step_without_a_start_falls_back_to_its_number() {
        let mut j = job();
        j.apply(Task::Progress(Progress::StepDone { i: 4, note: None }));
        assert_eq!(j.log, vec!["[4] step 4 done".to_string()]);
    }

    fn press(app: &mut App, code: KeyCode) {
        app.handle_key(KeyEvent::from(code));
    }

    #[test]
    fn u_on_an_installed_entry_asks_for_confirmation_and_y_queues_the_uninstall() {
        let mut app = App::new(demo_document());
        let id = app
            .selected_id()
            .expect("the first demo entry builds a plan");
        app.installed.insert(id.clone());
        press(&mut app, KeyCode::Char('u'));
        assert_eq!(app.uninstall_confirm.as_deref(), Some(id.as_str()));
        assert!(
            app.notice
                .as_deref()
                .unwrap_or("")
                .starts_with("Uninstall ")
        );
        assert_eq!(app.uninstall_go, None, "nothing is removed before y");
        press(&mut app, KeyCode::Char('y'));
        assert_eq!(app.uninstall_go.as_deref(), Some(id.as_str()));
        assert_eq!(app.uninstall_confirm, None);
    }

    #[test]
    fn any_other_key_cancels_the_uninstall() {
        let mut app = App::new(demo_document());
        let id = app.selected_id().unwrap();
        app.installed.insert(id);
        press(&mut app, KeyCode::Char('u'));
        press(&mut app, KeyCode::Char('n'));
        assert_eq!(app.uninstall_go, None);
        assert_eq!(app.uninstall_confirm, None);
        assert!(app.notice.as_deref().unwrap_or("").contains("cancelled"));
    }

    #[test]
    fn u_on_a_not_installed_entry_does_nothing() {
        let mut app = App::new(demo_document());
        assert!(!app.selected_installed());
        press(&mut app, KeyCode::Char('u'));
        assert_eq!(app.uninstall_confirm, None);
        assert_eq!(app.notice, None);
        assert_eq!(app.uninstall_go, None);
    }

    #[test]
    fn esc_after_a_finished_job_returns_to_the_list_but_not_while_running() {
        let mut app = App::new(demo_document());
        app.screen = Screen::InstallPlan;
        let mut j = job();
        j.apply(step(1, 1, "Download model"));
        app.job = Some(j);
        press(&mut app, KeyCode::Esc);
        assert!(app.job.is_some(), "Esc is ignored while the worker runs");
        assert_eq!(app.screen, Screen::InstallPlan);

        app.job
            .as_mut()
            .unwrap()
            .apply(Task::Finished(Ok("done".to_string())));
        press(&mut app, KeyCode::Esc);
        assert!(app.job.is_none());
        assert_eq!(app.screen, Screen::List);
    }

    #[test]
    fn capital_s_reverses_the_visible_order() {
        let mut app = App::new(demo_document());
        let before = app.visible();
        assert!(before.len() > 1);
        press(&mut app, KeyCode::Char('S'));
        assert!(app.reversed);
        let mut after = app.visible();
        after.reverse();
        assert_eq!(after, before);
    }

    #[test]
    fn fast_filter_hides_models_under_20_tok_s() {
        let mut app = App::new(demo_document());
        for _ in 0..20 {
            if matches!(app.filter(), Filter::Fast) {
                break;
            }
            press(&mut app, KeyCode::Char('f'));
        }
        assert!(matches!(app.filter(), Filter::Fast));
        let vis = app.visible();
        assert!(!vis.is_empty());
        assert!(vis.len() < app.doc.entries.len(), "the filter hides nothing");
        for i in vis {
            let v = app.doc.entries[i].speed.prose.tok_s;
            assert!(v.is_some_and(|v| v >= 20.0), "shown at {v:?} tok/s");
        }
    }

    #[test]
    fn selection_stays_on_the_same_model_across_a_sort_change() {
        let mut app = App::new(demo_document());
        app.selected = 2;
        let keep = app.cursor_entry();
        assert!(keep.is_some());
        press(&mut app, KeyCode::Char('s'));
        assert_eq!(app.cursor_entry(), keep);
    }
}

#[cfg(test)]
mod overlay_tests {
    use super::*;
    use crate::demo_document;

    fn press(app: &mut App, code: KeyCode) {
        app.handle_key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    #[test]
    fn question_mark_opens_help_and_esc_closes_it() {
        let mut app = App::new(demo_document());
        press(&mut app, KeyCode::Char('?'));
        assert_eq!(app.overlay, Some(Overlay::Help));
        press(&mut app, KeyCode::Esc);
        assert_eq!(app.overlay, None);
        assert_eq!(app.screen, Screen::List);
    }

    #[test]
    fn q_inside_an_overlay_closes_it_and_does_not_quit() {
        let mut app = App::new(demo_document());
        press(&mut app, KeyCode::Char('r'));
        assert_eq!(app.overlay, Some(Overlay::Rig));
        press(&mut app, KeyCode::Char('q'));
        assert_eq!(app.overlay, None);
        assert!(!app.quit);
        press(&mut app, KeyCode::Char('q'));
        assert!(app.quit);
    }

    #[test]
    fn keys_do_nothing_under_an_overlay() {
        let mut app = App::new(demo_document());
        press(&mut app, KeyCode::Char('?'));
        let before = app.selected;
        press(&mut app, KeyCode::Char('j'));
        assert_eq!(app.selected, before);
        assert_eq!(app.overlay, Some(Overlay::Help));
    }

    #[test]
    fn tab_moves_focus_to_the_pane_and_j_scrolls_it_not_the_list() {
        let mut app = App::new(demo_document());
        app.wide.set(true);
        press(&mut app, KeyCode::Tab);
        assert!(app.focus_pane);
        press(&mut app, KeyCode::Char('j'));
        assert_eq!(app.pane_scroll, 1);
        assert_eq!(app.selected, 0);
        press(&mut app, KeyCode::Tab);
        assert!(!app.focus_pane);
    }

    #[test]
    fn tab_does_nothing_in_the_narrow_layout() {
        let mut app = App::new(demo_document());
        press(&mut app, KeyCode::Tab);
        assert!(!app.focus_pane);
    }
}
