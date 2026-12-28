//! Drawing: the rig panel, the ranked model table with its detail pane, and the other screens.

use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Cell, Clear, Gauge, HighlightSpacing, Paragraph, Row, Table, TableState, Wrap,
};
use rig_types::{
    Basis, Gpu, Interval, ListEntry, Mode, OutputKind, RangeKind, Rig, SpeedFigure, Tier,
    VramBreakdown,
};

use crate::app::{App, Job, Overlay, Screen, SortKey};
use crate::plan::{self, EngineState, Plan, Step};
use crate::prompt;
use crate::theme::Theme;

const BAR_CELLS: usize = 40;

/// Cells in the short bars of the rig panel.
const RIG_BAR_CELLS: usize = 10;

/// How much room the screen has: picks the rig panel and the list/detail split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    /// Rig panel with one row per GPU and bars; list 58% beside the detail pane.
    Wide,
    /// Two-row rig panel; full-width list, `enter` opens the detail screen.
    Mid,
    /// One rig line; full-width list.
    Narrow,
}

fn fit(area: Rect) -> Fit {
    if area.width >= 110 && area.height >= 28 {
        Fit::Wide
    } else if area.width >= 80 && area.height >= 20 {
        Fit::Mid
    } else {
        Fit::Narrow
    }
}

pub fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    if area.width < 50 || area.height < 10 {
        let text = format!("airig needs at least 50x10 (now {}x{})", area.width, area.height);
        frame.render_widget(Paragraph::new(text), area);
        return;
    }
    let fit = fit(area);
    app.wide.set(fit == Fit::Wide);
    let rig_rows = match fit {
        Fit::Wide => {
            app.doc.rig.gpus.len() as u16
                + 4
                + u16::from(!app.doc.rig.notes.is_empty())
                + state_rows(app).len() as u16
        }
        Fit::Mid => 4,
        Fit::Narrow => 1,
    };
    let [rig, body, footer] = Layout::vertical([
        Constraint::Length(rig_rows),
        Constraint::Min(3),
        Constraint::Length(1),
    ])
    .areas(area);

    draw_rig(frame, rig, app, fit);
    if let Some(job) = &app.job {
        draw_job(frame, body, job);
        let text = if job.running() {
            " installing, keys are off   ctrl-c quit"
        } else {
            " esc back to models   q quit"
        };
        frame.render_widget(Paragraph::new(text).style(dim()), footer);
        return;
    }
    match app.screen {
        Screen::List => {
            if fit == Fit::Wide {
                let [list, pane] =
                    Layout::horizontal([Constraint::Percentage(58), Constraint::Percentage(42)])
                        .areas(body);
                draw_table(frame, list, app);
                draw_pane(frame, pane, app);
            } else {
                draw_table(frame, body, app);
            }
            draw_footer(frame, footer, app, fit);
        }
        Screen::Detail => {
            draw_detail(frame, body, app);
            let text = " esc back to models   q quit";
            frame.render_widget(Paragraph::new(text).style(dim()), footer);
        }
        Screen::InstallPlan => {
            draw_install(frame, body, app);
            let install = if app.live_install { "install" } else { "install (dry run)" };
            let text = format!(" [enter] {install}   j/k scroll   esc back   q quit   At your own risk: see DISCLAIMER.md");
            frame.render_widget(Paragraph::new(text).style(confirm_bar()), footer);
        }
        Screen::AgentPrompt => {
            draw_prompt(frame, body, app);
            let text = " [c] copy (mock)   j/k scroll   esc back   q quit";
            frame.render_widget(Paragraph::new(text).style(dim()), footer);
        }
    }
    if let Some(overlay) = app.overlay {
        match overlay {
            Overlay::Help => draw_help(frame, app),
            Overlay::Rig => draw_rig_overlay(frame, app),
        }
    }
    if app.ack_prompt.is_some() {
        draw_disclaimer(frame);
    } else if let Some(message) = &app.notice {
        draw_notice(frame, message);
    }
}

fn draw_disclaimer(frame: &mut Frame) {
    let area = frame.area();
    let width = 72.min(area.width);
    let height = 9.min(area.height);
    let rect = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, rect);
    let block = panel().title(" Disclaimer ");
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    let lines = vec![
        Line::from(
            "airig runs heavy benchmarks and installs software. You use it at your own risk; \
             the authors are not liable for damage to hardware, data loss or costs. \
             Full text: DISCLAIMER.md.",
        ),
        Line::default(),
        Line::from("[y] I understand  [n] cancel"),
    ];
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
}

fn confirm_bar() -> Style {
    Style::new().add_modifier(Modifier::REVERSED)
}

fn dim() -> Style {
    Theme::from_env().dim
}

/// A rounded box; every panel of the list screen uses it.
fn panel() -> Block<'static> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Theme::from_env().border)
}

/// `NVIDIA GeForce RTX 5060 Ti` is shown as `RTX 5060 Ti`; `AMD Radeon RX 7900 XTX` as `RX 7900 XTX`.
fn short_name(name: &str) -> &str {
    name.strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .or_else(|| name.strip_prefix("AMD Radeon "))
        .or_else(|| name.strip_prefix("AMD "))
        .unwrap_or(name)
}

/// The rig panel: the GPUs, the CPU and RAM, and the notes row. Narrow screens get one line.
fn draw_rig(frame: &mut Frame, area: Rect, app: &App, fit: Fit) {
    let rig = &app.doc.rig;
    if fit == Fit::Narrow {
        let text = format!("{}  ·  {}", gpu_summary(rig), cpu_summary(rig));
        frame.render_widget(Paragraph::new(text).style(Style::new().bold()), area);
        return;
    }
    let pack = if app.meta.demo {
        Line::from(" PLACEHOLDER DATA ").style(Style::new().fg(Color::Black).bg(Color::Yellow))
    } else {
        match &app.meta.pack {
            Some(label) => Line::from(format!(" {label} ")).style(dim()),
            None => Line::from(" no data pack: rough estimates only ")
                .style(Style::new().fg(Color::Black).bg(Color::Yellow)),
        }
    };
    let block = panel().title(" airig ").title(pack.right_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let lines = match fit {
        Fit::Wide => {
            let mut lines: Vec<Line<'static>> = rig
                .gpus
                .iter()
                .enumerate()
                .map(|(i, g)| gpu_row(i, g))
                .collect();
            lines.push(Line::from(format!("{}{}", cpu_summary(rig), ram_read_text(rig))));
            if let Some(note) = rig_note_line(rig, inner.width as usize) {
                lines.push(note);
            }
            lines.extend(state_rows(app));
            lines.push(Line::from(notes_text(rig)).style(dim()));
            lines
        }
        _ => vec![Line::from(gpu_summary(rig)), Line::from(cpu_summary(rig))],
    };
    frame.render_widget(Paragraph::new(lines), inner);
}

/// The yellow state rows under the rig notes: no data pack (live runs only) and no GPU.
fn state_rows(app: &App) -> Vec<Line<'static>> {
    let warn = Style::new().fg(Color::Yellow);
    let mut out = Vec::new();
    if !app.meta.demo && app.meta.pack.is_none() {
        out.push(Line::from(Span::styled(NO_PACK_NOTE, warn)));
    }
    if app.doc.rig.gpus.is_empty() {
        out.push(Line::from(Span::styled(NO_GPU_NOTE, warn)));
    }
    out
}

const NO_PACK_NOTE: &str = "! no data pack found: speeds are rough guesses — see airig --help";
const NO_GPU_NOTE: &str = "! no supported GPU found: this version lists models for NVIDIA cards and discrete AMD cards";

/// `GPUs 2x RTX 5060 Ti 16G · 150/180 W`: the first card's VRAM and power limit.
fn gpu_summary(rig: &Rig) -> String {
    let Some(first) = rig.gpus.first() else {
        return "no supported GPU found: this version lists models for NVIDIA cards and discrete AMD cards".to_string();
    };
    let mut names: Vec<&str> = Vec::new();
    for g in &rig.gpus {
        let n = short_name(&g.name);
        if !names.contains(&n) {
            names.push(n);
        }
    }
    let count = rig.gpus.len();
    let label = if count == 1 { "GPU" } else { "GPUs" };
    let prefix = if count == 1 { String::new() } else { format!("{count}x ") };
    format!(
        "{label} {prefix}{} {}G · {} W",
        names.join(" + "),
        whole_gb(first.vram_mb),
        power_text(first)
    )
}

fn cpu_summary(rig: &Rig) -> String {
    format!("CPU {} · {}", rig.cpu.name, ram_text(rig))
}

/// `64 GB DDR4-2933 x3 (2 ch) ~47 GB/s`: size, type and speed, module count, channels, and the
/// formula bandwidth (channels x 8 bytes x MT/s) when the speed is known.
fn ram_text(rig: &Rig) -> String {
    let mut s = format!("{:.0} GB", rig.ram_gb);
    let kind = rig
        .ram_modules
        .first()
        .map(|m| m.kind.as_str())
        .filter(|k| *k != "unknown");
    let speed = rig
        .ram_speed_mts
        .or_else(|| rig.ram_modules.iter().find_map(|m| m.configured_mts));
    match (kind, speed) {
        (Some(k), Some(mt)) => s.push_str(&format!(" {k}-{mt}")),
        (None, Some(mt)) => s.push_str(&format!(" {mt} MT/s")),
        (Some(k), None) => s.push_str(&format!(" {k}")),
        (None, None) => {}
    }
    if rig.ram_modules.len() > 1 {
        s.push_str(&format!(" x{}", rig.ram_modules.len()));
    }
    if let Some(ch) = rig.ram_channels {
        s.push_str(&format!(" ({ch} ch)"));
    }
    if let Some(mt) = speed {
        let channels = f32::from(rig.ram_channels.unwrap_or(2));
        s.push_str(&format!(" ~{:.0} GB/s", channels * 8.0 * mt as f32 / 1000.0));
    }
    s
}

/// `! 3 limits on this rig: GPU power 150/180 W · CPU turbo off   r details`: the rig-wide notes
/// in the warn colour. The hint stays when it fits; otherwise the line is cut to the width.
fn rig_note_line(rig: &Rig, width: usize) -> Option<Line<'static>> {
    if rig.notes.is_empty() {
        return None;
    }
    let theme = Theme::from_env();
    let text = format!("! {}", rig.notes.join("  "));
    let hint = "r details";
    let len = text.chars().count();
    if len + 3 + hint.len() <= width {
        let pad = width - len - hint.len();
        Some(Line::from(vec![
            Span::styled(text, theme.warn),
            Span::raw(" ".repeat(pad)),
            Span::styled(hint, dim()),
        ]))
    } else {
        Some(Line::from(Span::styled(fit_text(&text, width), theme.warn)))
    }
}

fn notes_text(rig: &Rig) -> String {
    let engines: Vec<&str> = rig
        .installed_engines
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    let driver = rig.driver.as_deref().unwrap_or("none");
    let disk = rig
        .disk_free_gb
        .map(|d| format!("   disk {d:.0} GB free"))
        .unwrap_or_default();
    format!(
        "{}   driver {}   engines: {}{disk}",
        rig.os,
        driver,
        engines.join(", ")
    )
}

/// `GPU0 RTX 5060 Ti 16G  VRAM [bar] used/total  PWR [bar] limit/default W  PCIe 4.0 x8`.
fn gpu_row(i: usize, g: &Gpu) -> Line<'static> {
    let theme = Theme::from_env();
    let mut spans = vec![
        Span::styled(format!("GPU{i} "), Style::new().bold()),
        Span::raw(format!("{} {}G  ", short_name(&g.name), whole_gb(g.vram_mb))),
        Span::raw("VRAM "),
    ];
    match g.vram_used_mb {
        Some(used) => {
            let frac = used as f32 / g.vram_mb.max(1) as f32;
            spans.push(bar_span(frac, theme));
            spans.push(Span::raw(format!(
                " {:.1}/{:.0} GB  ",
                mb_to_gb(used),
                mb_to_gb(g.vram_mb)
            )));
        }
        None => {
            spans.push(Span::styled("░".repeat(RIG_BAR_CELLS), theme.dim));
            spans.push(Span::raw(format!(" -/{:.0} GB  ", mb_to_gb(g.vram_mb))));
        }
    }
    spans.push(Span::raw("PWR "));
    if g.power_default_limit_w > 0 {
        let limit_frac = g.power_limit_w as f32 / g.power_default_limit_w as f32;
        spans.push(bar_span(limit_frac, theme));
    }
    spans.push(Span::raw(format!(
        " {} W  PCIe {}.0 x{}",
        power_text(g),
        g.pcie_gen,
        g.pcie_width
    )));
    if g.drives_display {
        spans.push(Span::styled("   display", theme.accent));
    }
    Line::from(spans)
}

/// `180/200` when the default limit is known, `180` when it is not.
fn power_text(g: &Gpu) -> String {
    if g.power_default_limit_w > 0 {
        format!("{}/{}", g.power_limit_w, g.power_default_limit_w)
    } else {
        g.power_limit_w.to_string()
    }
}

/// A bar of `RIG_BAR_CELLS` cells; yellow once it is over 90% full.
fn bar_span(frac: f32, theme: Theme) -> Span<'static> {
    let cells = (frac.clamp(0.0, 1.0) * RIG_BAR_CELLS as f32).round() as usize;
    let text = format!(
        "{}{}",
        "█".repeat(cells),
        "░".repeat(RIG_BAR_CELLS - cells)
    );
    let style = if frac > 0.9 { theme.warn } else { Style::new() };
    Span::styled(text, style)
}

/// The detail pane beside the list (wide screens): the selected entry, cut to the pane.
fn draw_pane(frame: &mut Frame, area: Rect, app: &App) {
    let (title, lines) = match app.selected_entry() {
        Some(e) => (
            format!(" {} · {} · {:.1} GB ", e.model, e.quant, e.file_size_gb),
            detail_lines(app, e),
        ),
        None => (" Detail ".to_string(), vec![Line::from("no model selected")]),
    };
    let block = panel().title(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }).scroll((app.pane_scroll, 0)), inner);
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &App, fit: Fit) {
    let text = if app.searching {
        format!(" /{}▏   enter keep   esc clear", app.search)
    } else if app.focus_pane && fit == Fit::Wide {
        " j/k scroll pane  tab back to list  ? help  q quit".to_string()
    } else {
        let mut keys = vec!["j/k move", "enter open"];
        if fit == Fit::Wide {
            keys.push("tab pane");
        }
        keys.extend(["/ search", "s sort", "f filter", "i install"]);
        if app.selected_installed() {
            keys.push("u uninstall");
        }
        keys.extend(["p prompt", "r rig"]);
        footer_text(&keys, area.width as usize)
    };
    frame.render_widget(Paragraph::new(text).style(dim()), area);
}

/// The context keys that fit in `width`, cut from the right. `? help  q quit` always stays.
fn footer_text(keys: &[&str], width: usize) -> String {
    const TAIL: &str = "? help  q quit";
    for shown in (0..=keys.len()).rev() {
        let mut text = String::from(" ");
        for key in &keys[..shown] {
            text.push_str(key);
            text.push_str("  ");
        }
        text.push_str(TAIL);
        if text.chars().count() <= width {
            return text;
        }
    }
    format!(" {TAIL}")
}

/// Every measurement behind the rig panel, one block per part: GPUs, RAM, CPU, software, notes.
pub fn rig_detail_lines(rig: &Rig) -> Vec<Line<'static>> {
    let opt = |v: Option<u32>, unit: &str| match v {
        Some(v) => format!("{v} {unit}"),
        None => "n/a".to_string(),
    };
    let mut out: Vec<Line<'static>> = vec![heading("GPUs")];
    if rig.gpus.is_empty() {
        out.push(Line::from(Span::styled("no supported GPU found: this version lists models for NVIDIA cards and discrete AMD cards", Style::new().fg(Color::Yellow))));
    }
    for (i, g) in rig.gpus.iter().enumerate() {
        out.push(Line::from(format!(
            "GPU {i}  {}  {:.0} GB VRAM  temp {}",
            g.name,
            g.vram_mb as f32 / 1024.0,
            opt(g.temp_c, "C")
        )));
        out.push(Line::from(format!(
            "  power now {} W · min {} · default {} W · max {}",
            g.power_limit_w,
            opt(g.power_min_limit_w, "W"),
            g.power_default_limit_w,
            opt(g.power_max_limit_w, "W")
        )));
        out.push(Line::from(format!(
            "  max clocks mem {} · sm {}",
            opt(g.clock_mem_max_mhz, "MHz"),
            opt(g.clock_sm_max_mhz, "MHz")
        )));
        let now = match (g.pcie_gen_current, g.pcie_width_current) {
            (Some(g), Some(w)) => format!("gen{g} x{w} now"),
            _ => "now n/a".to_string(),
        };
        out.push(Line::from(format!("  PCIe gen{} x{} max · {now}", g.pcie_gen, g.pcie_width)));
        let limits = if g.clock_limits.is_empty() { "none".to_string() } else { g.clock_limits.join(", ") };
        out.push(Line::from(format!("  active clock limits: {limits}")));
    }
    for o in &rig.other_gpus {
        out.push(Line::from(format!("other  {}: {}", o.name, o.reason)));
    }
    out.push(Line::default());
    out.push(heading("RAM"));
    out.push(Line::from(ram_text(rig)));
    if rig.ram_modules.is_empty() {
        out.push(Line::from("  modules: unknown (SMBIOS not readable)"));
    }
    for m in &rig.ram_modules {
        out.push(Line::from(format!(
            "  {:<22} {:>4.0} GB  {:<7} rated {}  running {}",
            m.locator,
            m.size_gb,
            m.kind,
            opt(m.speed_mts, "MT/s"),
            opt(m.configured_mts, "MT/s")
        )));
    }
    out.push(Line::default());
    out.push(heading("CPU"));
    out.push(Line::from(format!("{}  {} cores / {} threads", rig.cpu.name, rig.cpu.cores, rig.cpu.threads)));
    if let Some(s) = &rig.cpu_state {
        let turbo = match s.turbo {
            Some(true) => "on",
            Some(false) => "off",
            None => "n/a",
        };
        out.push(Line::from(format!(
            "  governor {} · turbo {turbo} · max {} · package power limit {}",
            s.governor.as_deref().unwrap_or("n/a"),
            opt(s.max_mhz, "MHz"),
            opt(s.power_limit_w, "W")
        )));
    }
    out.push(Line::default());
    out.push(heading("Software"));
    out.push(Line::from(format!("{}   driver {}   kernel {}", rig.os, rig.driver.as_deref().unwrap_or("none"), rig.kernel.as_deref().unwrap_or("n/a"))));
    let engines: Vec<&str> = rig.installed_engines.iter().map(|e| e.name.as_str()).collect();
    out.push(Line::from(format!(
        "engines: {}   disk {} GB free",
        if engines.is_empty() { "none".to_string() } else { engines.join(", ") },
        rig.disk_free_gb.map(|d| format!("{d:.0}")).unwrap_or_else(|| "n/a".to_string())
    )));
    out.push(Line::default());
    out.push(heading("Notes"));
    if rig.notes.is_empty() {
        out.push(Line::from("none"));
    }
    out.extend(rig.notes.iter().map(|n| Line::from(format!("! {n}"))));
    out.push(Line::default());
    out.push(Line::from(Span::styled("esc or q to close", dim())));
    out
}

/// A box of `w` x `h` centred in `area`, never larger than `area`.
fn centred(area: Rect, w: u16, h: u16) -> Rect {
    let width = w.min(area.width);
    let height = h.min(area.height);
    Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    }
}

/// The `?` help box: keys in two columns, the marker legend, and what the numbers mean.
fn draw_help(frame: &mut Frame, app: &App) {
    const KEYS: [&str; 5] = [
        "Move      j/k ↑/↓   g/G top/end     Open     enter",
        "Search    /         Sort  s / S     Filter   f",
        "Install   i         Agent prompt p  Rig      r",
        "Pane      tab       Back  esc       Quit     q",
        "Uninstall u (installed models)",
    ];
    const LEGEND: [&str; 2] = [
        "● measured on this card     ● estimate, card seen in data",
        "◐ rough estimate            ○ no data",
    ];
    const MEANING: [&str; 4] = [
        "\"8 of 10 similar runs\": we hid runs from the model, asked",
        "it to predict them, and 8 of 10 landed inside this range.",
        "\"estimated adjustment\": a correction for your rig's limits",
        "that rests on few measurements.",
    ];
    let rect = centred(frame.area(), 64, 22);
    frame.render_widget(Clear, rect);
    let block = panel().title(" Help ");
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    let pack = app.meta.pack.as_deref().unwrap_or("no data pack");
    let mut lines: Vec<Line<'static>> = KEYS.iter().map(|k| Line::from(*k)).collect();
    lines.push(Line::default());
    lines.extend(LEGEND.iter().map(|l| Line::from(*l)));
    lines.push(Line::default());
    lines.extend(MEANING.iter().map(|l| Line::from(*l)));
    lines.push(Line::default());
    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::raw(format!("{pack}   ")),
        Span::styled("esc to close", dim()),
    ]));
    frame.render_widget(Paragraph::new(lines), inner);
}

/// The `r` rig box: the full detection behind the rig panel. Filled in by the rig overlay step.
fn draw_rig_overlay(frame: &mut Frame, app: &App) {
    let rect = centred(frame.area(), frame.area().width, frame.area().height);
    frame.render_widget(Clear, rect);
    let block = panel().title(" Rig ");
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    let lines: Vec<Line<'static>> = rig_detail_lines(&app.doc.rig);
    frame.render_widget(Paragraph::new(lines), inner);
}

/// The install progress screen: the running step, a byte bar for its download, the finished
/// steps, and the outcome once the worker is done.
/// How many log lines the job box shows: all of them, or the last five once the install failed.
fn job_log_skip(job: &Job) -> usize {
    match job.outcome {
        Some(Err(_)) => job.log.len().saturating_sub(5),
        _ => 0,
    }
}

fn draw_job(frame: &mut Frame, area: Rect, job: &Job) {
    let failed = matches!(job.outcome, Some(Err(_)));
    let border = if failed { Theme::from_env().bad } else { Theme::from_env().border };
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(border)
        .title(format!(" Install {} ", job.id));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let [step, bar, log, outcome] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(2),
    ])
    .areas(inner);
    let step_text = match &job.step {
        Some((i, n, label)) => format!("step {i}/{n}: {label}"),
        None => "starting".to_string(),
    };
    frame.render_widget(Paragraph::new(step_text), step);
    let (ratio, label) = match job.bytes {
        Some((done, total)) if total > 0 => (
            (done as f64 / total as f64).clamp(0.0, 1.0),
            format!("{:.1} / {:.1} MB", done as f64 / 1e6, total as f64 / 1e6),
        ),
        Some((done, _)) => (0.0, format!("{:.1} MB", done as f64 / 1e6)),
        None => (0.0, String::new()),
    };
    let gauge = Gauge::default()
        .ratio(ratio)
        .label(label)
        .gauge_style(Style::default().fg(Color::Cyan));
    frame.render_widget(gauge, bar);
    let lines: Vec<Line> = job
        .log
        .iter()
        .skip(job_log_skip(job))
        .map(|l| Line::from(l.as_str()))
        .collect();
    frame.render_widget(Paragraph::new(lines), log);
    let (text, style) = match (&job.outcome, &job.failed) {
        (None, _) => ("working".to_string(), Style::default()),
        (Some(Ok(summary)), _) => (format!("installed: {summary}"), Style::default().fg(Color::Green)),
        (Some(Err(e)), failed) => {
            let detail = failed.clone().unwrap_or_else(|| e.clone());
            (format!("install failed: {detail}"), Style::default().fg(Color::Red))
        }
    };
    frame.render_widget(Paragraph::new(text).style(style).wrap(Wrap { trim: false }), outcome);
}

/// One column of the list table. The order here is the order on screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Col {
    Dot,
    Model,
    Quant,
    Tok,
    Range,
    Ctx,
    Mode,
    Vram,
}

impl Col {
    /// Fixed width in columns; the Model column takes what is left.
    fn width(self) -> u16 {
        match self {
            Col::Dot => 1,
            Col::Model => 0,
            Col::Quant => 6,
            Col::Tok => 6,
            Col::Range => 9,
            Col::Ctx => 5,
            Col::Mode => 8,
            Col::Vram => 10,
        }
    }

    fn header(self) -> &'static str {
        match self {
            Col::Dot | Col::Range => "",
            Col::Model => "Model",
            Col::Quant => "Quant",
            Col::Tok => "tok/s",
            Col::Ctx => "Ctx",
            Col::Mode => "Mode",
            Col::Vram => "VRAM",
        }
    }
}

/// The widest the Model column gets; anything wider goes to an empty spacer column.
const MODEL_MAX: u16 = 32;

/// The columns that fit a list pane `inner` columns wide: VRAM goes below 84, Mode below 50,
/// and Ctx with the range below 60.
fn list_columns(inner: u16) -> Vec<Col> {
    [Col::Dot, Col::Model, Col::Quant, Col::Tok, Col::Range, Col::Ctx, Col::Mode, Col::Vram]
        .into_iter()
        .filter(|c| match c {
            Col::Vram => inner >= 84,
            Col::Mode => inner >= 50,
            Col::Range | Col::Ctx => inner >= 60,
            _ => true,
        })
        .collect()
}

/// The column the sort key marks with an arrow in the header.
fn sorted_column(sort: SortKey) -> Col {
    match sort {
        SortKey::Rank | SortKey::Model => Col::Model,
        SortKey::Speed => Col::Tok,
        SortKey::Size => Col::Vram,
        SortKey::Context => Col::Ctx,
    }
}

/// Cuts `s` to `width` characters, ending a cut name with `…`.
fn fit_text(s: &str, width: usize) -> String {
    if s.chars().count() <= width {
        return s.to_string();
    }
    let kept: String = s.chars().take(width.saturating_sub(1)).collect();
    format!("{kept}…")
}

/// The line under the list title: counts, sort and filter.
fn list_status(app: &App) -> String {
    let shown = app.visible().len();
    let total = app.doc.entries.len();
    let count = if shown == total {
        format!("{total} models")
    } else {
        format!("{shown} of {total} models")
    };
    let order = if app.reversed { " (reversed)" } else { "" };
    let mut text = format!(
        "{count} · sort {}{order} · filter {}",
        app.sort.label(),
        app.filter().label()
    );
    if !app.search.is_empty() && !app.searching {
        text.push_str(&format!(" · \"{}\"", app.search));
    }
    text
}

fn draw_table(frame: &mut Frame, area: Rect, app: &App) {
    let block = panel().title(" Models ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let [status, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(inner);
    frame.render_widget(Paragraph::new(list_status(app)).style(dim()), status);

    let visible = app.visible();
    if visible.is_empty() {
        let text = if app.search.is_empty() {
            "no models match this filter — f cycles filters".to_string()
        } else {
            format!("no models match \"{}\" — esc clears", app.search)
        };
        let row = Rect { y: body.y + body.height / 2, height: 1, ..body };
        frame.render_widget(Paragraph::new(text).centered().style(dim()), row);
        return;
    }

    let cols = list_columns(inner.width);
    let sorted = sorted_column(app.sort);
    let arrow = if app.reversed { "▲" } else { "▼" };
    let header_cells: Vec<Cell> = cols
        .iter()
        .map(|&c| {
            let mut text = c.header().to_string();
            if c == sorted && !text.is_empty() {
                text.push_str(arrow);
            }
            Cell::from(text).style(Style::new().bold())
        })
        .collect();
    let header = Row::new(header_cells).style(Style::new().add_modifier(Modifier::UNDERLINED));

    // The Model column takes the width the fixed columns, the gaps and the highlight leave,
    // up to MODEL_MAX; the rest goes to an empty spacer column after the last one. The gaps
    // count one per column, the spacer's included, so the widths add up to the pane exactly.
    let fixed: u16 = cols.iter().map(|c| c.width()).sum();
    let gaps = cols.len() as u16;
    let free = inner.width.saturating_sub(HIGHLIGHT_COLS + fixed + gaps);
    let model_w = free.min(MODEL_MAX);
    let spacer_w = free - model_w;
    let mut widths: Vec<Constraint> = cols
        .iter()
        .map(|&c| match c {
            Col::Model => Constraint::Length(model_w),
            _ => Constraint::Length(c.width()),
        })
        .collect();
    widths.push(Constraint::Length(spacer_w));

    let rows: Vec<Row> = visible
        .into_iter()
        .map(|i| entry_row(&app.doc.entries[i], &app.doc.rig, &cols, model_w, app.is_installed(&app.doc.entries[i])))
        .collect();

    let table = Table::new(rows, widths)
        .header(header)
        .column_spacing(1)
        .highlight_spacing(HighlightSpacing::Always)
        .row_highlight_style(
            Style::new()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("> ");

    let mut state = TableState::default();
    state.select(Some(app.selected));
    frame.render_stateful_widget(table, body, &mut state);
}

/// Width of the `> ` highlight symbol, which the table always reserves.
const HIGHLIGHT_COLS: u16 = 2;

fn entry_row(e: &ListEntry, rig: &Rig, cols: &[Col], model_w: u16, installed: bool) -> Row<'static> {
    let prose = &e.speed.prose;
    let cells: Vec<Cell> = cols
        .iter()
        .map(|&c| match c {
            Col::Dot => Cell::from(Line::from(Span::styled(
                tier_dot(prose.tier),
                tier_dot_style(prose.tier),
            ))),
            Col::Model => {
                let mark = if installed { " ✓" } else { "" };
                let room = usize::from(model_w).saturating_sub(mark.chars().count());
                Cell::from(format!("{}{mark}", fit_text(&e.model, room)))
            }
            Col::Quant => Cell::from(fit_text(&e.quant, 6)),
            Col::Tok => {
                let text = prose.tok_s.map_or("-".to_string(), |v| match prose.range_kind {
                    RangeKind::Guess => format!("~{}", speed_value(v)),
                    _ => speed_value(v),
                });
                Cell::from(Line::from(text).right_aligned())
            }
            Col::Range => match (prose.interval, prose.range_kind != RangeKind::Guess) {
                (Some(iv), true) => Cell::from(Span::styled(
                    format!("({:.0}-{:.0})", iv.low, iv.high),
                    dim(),
                )),
                _ => Cell::from(""),
            },
            Col::Ctx => Cell::from(fmt_k(e.context.recommended)),
            Col::Mode => Cell::from(mode_text(e)),
            Col::Vram => Cell::from(vram_text(e, rig)),
        })
        .collect();
    Row::new(cells)
}

/// The confidence dot: `●` measured or near, `◐` rough, `○` unknown.
fn tier_dot(tier: Tier) -> &'static str {
    match tier {
        Tier::Measured | Tier::Near => "●",
        Tier::Rough => "◐",
        Tier::Unknown => "○",
    }
}

fn tier_dot_style(tier: Tier) -> Style {
    match tier {
        Tier::Measured => Style::new().fg(Color::Green),
        Tier::Near => Style::new().fg(Color::Cyan),
        Tier::Rough => Style::new().fg(Color::Yellow),
        Tier::Unknown => dim(),
    }
}

/// Human name of the placement: "1 GPU", "2 GPUs", "GPU+RAM" or "CPU".
pub fn mode_text(e: &ListEntry) -> String {
    match e.mode {
        Mode::LayerSplit => format!("{} GPUs", e.vram_per_gpu.len().max(2)),
        Mode::PartialOffload => "GPU+RAM".to_string(),
        _ => mode_name(e.mode).to_string(),
    }
}

/// Short name of a mode, for lists of alternatives.
fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::OneGpu => "1 GPU",
        Mode::LayerSplit => "GPU split",
        Mode::PartialOffload => "GPU+RAM offload",
        Mode::Cpu => "CPU",
    }
}

/// Number of cards the placement uses: none for CPU, all of them for a split.
fn gpus_used(e: &ListEntry, rig: &Rig) -> usize {
    match e.mode {
        Mode::Cpu => 0,
        Mode::LayerSplit => rig.gpus.len().max(1),
        Mode::OneGpu | Mode::PartialOffload => 1,
    }
}

/// "used/total" in GB over the cards the placement uses, e.g. "7.1/16".
fn vram_text(e: &ListEntry, rig: &Rig) -> String {
    let n = gpus_used(e, rig);
    if n == 0 {
        return "-".to_string();
    }
    let total: u32 = rig.gpus.iter().take(n).map(|g| g.vram_mb).sum();
    let used = total_mb(&e.vram);
    format!("{:.1}/{}", mb_to_gb(used), whole_gb(total))
}

fn total_mb(v: &VramBreakdown) -> u32 {
    v.weights_mb + v.kv_mb + v.overhead_mb
}

fn mb_to_gb(mb: u32) -> f32 {
    mb as f32 / 1024.0
}

fn speed_value(v: f32) -> String {
    if v < 10.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.0}")
    }
}

/// The speed block for one output kind: a sentence saying where the figure comes from,
/// then a range bar when the figure has a range.
fn speed_sentence(f: &SpeedFigure) -> Vec<Line<'static>> {
    let n = f.n_runs.map_or("?".to_string(), |n| n.to_string());
    let rng = f
        .interval
        .map(|iv| (format!("{:.0}", iv.low), format!("{:.0}", iv.high)));
    let likely = |v: f32| format!("Likely {} tok/s", speed_value(v));
    let (head, body) = match (f.range_kind, rng, f.tok_s) {
        (RangeKind::Spread, Some((lo, hi)), Some(v)) => (
            format!("Measured {} tok/s", speed_value(v)),
            format!(
                "median of {n} runs on {} machine(s) with this card; half of them {lo}-{hi}",
                f.n_machines.map_or("?".to_string(), |m| m.to_string())
            ),
        ),
        (RangeKind::Checked, Some((lo, hi)), Some(v)) => (
            likely(v),
            format!("8 of 10 similar runs land between {lo} and {hi} · from {n} runs"),
        ),
        (RangeKind::Typical, Some((lo, hi)), Some(v)) => (
            likely(v),
            format!("half of similar runs land between {lo} and {hi} · from {n} runs"),
        ),
        (RangeKind::Own, rng, Some(v)) => (
            likely(v),
            match rng {
                Some((lo, hi)) => {
                    format!("scaled to {n} measurements on this card model; about {lo}-{hi}")
                }
                None => format!("scaled to {n} measurements on this card model"),
            },
        ),
        (_, _, Some(v)) => (
            format!("Rough guess ~{} tok/s", speed_value(v)),
            "too few runs like this to give a checked range".to_string(),
        ),
        _ => (
            "Speed unknown".to_string(),
            "no data for this card and model yet".to_string(),
        ),
    };
    let mut lines = vec![
        Line::from(Span::styled(format!("  {head}"), Style::new().bold())),
        Line::from(format!("  {body}")),
    ];
    if let (Some(iv), Some(v)) = (f.interval, f.tok_s) {
        if f.range_kind != RangeKind::Guess {
            lines.push(Line::from(format!(
                "  {:.0} {} {:.0}",
                iv.low,
                range_bar(iv, v),
                iv.high
            )));
        }
    }
    lines
}

/// Bar width in cells, including the two end marks.
const RANGE_BAR_CELLS: usize = 30;

/// `├────●────┤` on a log scale from the interval's low to high, the dot at the estimate.
fn range_bar(iv: Interval, est: f32) -> String {
    let lo = f64::from(iv.low).max(0.1);
    let hi = f64::from(iv.high).max(lo);
    let t = if hi > lo {
        (f64::from(est).clamp(lo, hi).ln() - lo.ln()) / (hi.ln() - lo.ln())
    } else {
        0.5
    };
    let inner = RANGE_BAR_CELLS - 3;
    let pos = 1 + (t * inner as f64).round() as usize;
    let mut cells = vec!['─'; RANGE_BAR_CELLS];
    cells[0] = '├';
    cells[RANGE_BAR_CELLS - 1] = '┤';
    cells[pos.min(RANGE_BAR_CELLS - 2)] = '●';
    cells.into_iter().collect()
}

/// How the prose speed reads: words per second is tok/s x 0.75.
fn feel_line(tok_s: f32) -> String {
    let wps = tok_s * 0.75;
    if wps >= 15.0 {
        "faster than you can read".to_string()
    } else if wps >= 5.0 {
        "comfortable reading speed".to_string()
    } else {
        format!("slow: about {wps:.1} words a second")
    }
}

/// A key and one value on a row: the key in bold, a 10-cell column.
fn kv(key: &str, value: impl Into<Span<'static>>) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{key:<10}"), Style::new().bold()),
        value.into(),
    ])
}

fn basis_label(basis: Basis) -> &'static str {
    match basis {
        Basis::Calibrated => "calibrated",
        Basis::Calculated => "calculated",
    }
}

fn basis_style(basis: Basis) -> Style {
    match basis {
        Basis::Calibrated => Style::new().fg(Color::Cyan),
        Basis::Calculated => Style::new().fg(Color::LightBlue),
    }
}

/// 16384 -> "16k", 131072 -> "128k".
fn fmt_k(tokens: u32) -> String {
    if tokens >= 1024 {
        format!("{}k", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

fn heading(text: &str) -> Line<'static> {
    Line::from(Span::styled(text.to_string(), Style::new().bold()))
}

/// The `Adjusted for your rig` block: applied adjustments, then the ones only noted. Empty when
/// the entry has none. Long lines wrap in the pane.
fn adjustment_lines(e: &ListEntry) -> Vec<Line<'static>> {
    if e.adjustments.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    if e.adjustments.iter().any(|a| a.applied) {
        lines.push(heading("Adjusted for your rig"));
    }
    for a in e.adjustments.iter().filter(|a| a.applied) {
        lines.push(Line::from(format!("• {}: {}", a.cause, a.effect)));
        lines.push(Line::from(format!("  estimated adjustment · {}", a.evidence)).style(dim()));
    }
    let noted: Vec<_> = e.adjustments.iter().filter(|a| !a.applied).collect();
    if !noted.is_empty() {
        lines.push(Line::from("Noted, not applied").style(dim()));
        for a in noted {
            lines.push(Line::from(format!("• {}: {}", a.cause, a.effect)).style(dim()));
            lines.push(Line::from(format!("  {}", a.evidence)).style(dim()));
        }
    }
    lines.push(Line::default());
    lines
}

fn draw_detail(frame: &mut Frame, area: Rect, app: &App) {
    let block = match app.selected_entry() {
        Some(e) => panel().title(format!(" Detail: {} {} ", e.model, e.quant)),
        None => panel().title(" Detail "),
    };
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let lines = match app.selected_entry() {
        Some(e) => detail_lines(app, e),
        None => vec![Line::from("no model selected")],
    };
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
}

/// The Detail screen body for one entry, as plain lines.
pub fn detail_lines(app: &App, e: &ListEntry) -> Vec<Line<'static>> {
    let rig = &app.doc.rig;
    let mut lines = Vec::new();
    if e.placeholder {
        lines.push(Line::from(Span::styled(
            " PLACEHOLDER DATA ",
            Style::new().fg(Color::Black).bg(Color::Yellow),
        )));
    }
    lines.push(kv(
        "Model",
        if e.hf_id.is_empty() { e.model.clone() } else { e.hf_id.clone() },
    ));
    lines.push(kv("Quant", format!("{}   {} B params", e.quant, e.params)));
    lines.push(kv("File", format!("{:.1} GB", e.file_size_gb)));
    lines.push(Line::default());

    lines.push(heading("Speed"));
    let prose = e.speed.get(OutputKind::Prose);
    lines.extend(speed_sentence(prose));
    if prose.interval.is_some()
        && e.adjustments.iter().any(|a| a.applied && a.effect.contains("range widened"))
    {
        lines.push(Line::from(
            "  the low end includes an estimated adjustment for your rig (below)".to_string(),
        ));
    }
    if let Some(v) = prose.tok_s {
        lines.push(Line::from(format!("  {}", feel_line(v))));
    }
    for (kind, name) in [(OutputKind::Json, "JSON"), (OutputKind::Code, "Code")] {
        let f = e.speed.get(kind);
        if let (Some(v), false) = (f.tok_s, f.tier == Tier::Unknown) {
            let range = f
                .interval
                .map_or(String::new(), |iv| format!(", {:.0}-{:.0}", iv.low, iv.high));
            lines.push(Line::from(format!(
                "  {name:<6}{} tok/s, {}{range}",
                speed_value(v),
                f.tier.label()
            )));
        }
    }
    lines.push(Line::default());

    lines.extend(adjustment_lines(e));

    lines.push(heading("Fit at the recommended context"));
    lines.push(Line::from(vec![
        Span::styled("█ ", Style::new().fg(Color::Cyan)),
        Span::raw("weights  "),
        Span::styled("▓ ", Style::new().fg(Color::Yellow)),
        Span::raw("KV  "),
        Span::styled("▒ ", Style::new().fg(Color::Magenta)),
        Span::raw("overhead  "),
        Span::styled("░ ", dim()),
        Span::raw("free"),
    ]));
    for (i, g) in rig.gpus.iter().enumerate() {
        match e.vram_per_gpu.get(i) {
            Some(v) if v.weights_mb + v.kv_mb + v.overhead_mb > 0 => {
                lines.push(vram_bar(&format!("GPU{i}"), g.vram_mb, Some(v)));
            }
            _ => lines.push(Line::from(format!("{:<6}not used", format!("GPU{i}")))),
        }
    }
    if e.mode == Mode::Cpu {
        lines.push(Line::from(
            "CPU mode: the weights run from system RAM, no GPU memory is used.",
        ));
    }
    lines.push(kv(
        "Context",
        format!("{} tokens recommended", fmt_k(e.context.recommended)),
    ));
    lines.push(kv("Max ctx", format!("{} tokens", fmt_k(e.context.max))));
    lines.push(kv("Engine", e.engine.clone()));
    lines.push(kv("Mode", mode_text(e)));
    lines.push(kv(
        "Basis",
        Span::styled(basis_label(e.basis), basis_style(e.basis)),
    ));
    lines.push(Line::default());

    lines.push(heading("Why this mode"));
    lines.push(Line::from(
        e.why
            .clone()
            .unwrap_or_else(|| "No reason recorded.".to_string()),
    ));
    lines.push(Line::default());

    lines.push(heading("Other quants that fit"));
    if e.alternatives.is_empty() {
        lines.push(Line::from(
            "  none: no other quant of this model fits this rig",
        ));
    }
    for a in &e.alternatives {
        lines.push(Line::from(format!(
            "  {:<9}{:>6} GB  {:<16}{}",
            a.quant,
            format!("{:.1}", a.file_gb),
            mode_name(a.mode),
            a.prose
        )));
    }
    lines.push(Line::default());

    if !e.engines.is_empty() {
        lines.push(heading("Other engines, 4-bit (estimate)"));
        for s in &e.engines {
            let range = s.low.zip(s.high).map_or("-".to_string(), |(lo, hi)| format!("{lo:.0}-{hi:.0}"));
            let split = if s.split.as_deref() == Some("tensor") { ", tensor split" } else { "" };
            lines.push(Line::from(format!("  {} {}{split}", s.engine, s.format)));
            lines.push(Line::from(format!(
                "    {:.0} tok/s, range {range}, with drafting {}",
                s.tps,
                s.drafting_tps.map_or("-".to_string(), |d| format!("{d:.0}"))
            )));
        }
        lines.push(Line::from(
            "  Scaled from our runs on one or two RTX 5060 Ti. The engine must support the model, and a build in that format must exist.",
        ));
        lines.push(Line::default());
    }

    lines.push(heading("Sources"));
    for s in &e.sources {
        match s.strip_prefix("speed: ") {
            Some(method) => lines.push(Line::from(format!("  Method: {method}"))),
            None => lines.push(Line::from(format!("  {s}"))),
        }
    }
    lines
}

/// One GPU's memory as a bar split into weights, KV cache, overhead and free space.
/// VRAM in whole GB, rounded to nearest: 16311 MiB is 16.
pub fn whole_gb(mb: u32) -> u32 {
    (f64::from(mb) / 1024.0).round() as u32
}

/// The measured RAM read rate for the CPU line, with a note when the machine was busy.
fn ram_read_text(rig: &Rig) -> String {
    match &rig.measured {
        Some(m) if m.busy => format!(", {:.1} GB/s read (machine busy, may be low)", m.ram_read_gbs),
        Some(m) => format!(", {:.1} GB/s read", m.ram_read_gbs),
        None => String::new(),
    }
}

fn vram_bar(label: &str, total_mb: u32, v: Option<&VramBreakdown>) -> Line<'static> {
    let total = total_mb.max(1) as f32;
    let (w, kv, oh) = v.map_or((0, 0, 0), |v| (v.weights_mb, v.kv_mb, v.overhead_mb));
    let cells = |mb: u32| ((mb as f32 / total) * BAR_CELLS as f32).round() as usize;
    let w_c = cells(w).min(BAR_CELLS);
    let kv_c = cells(kv).min(BAR_CELLS - w_c);
    let oh_c = cells(oh).min(BAR_CELLS - w_c - kv_c);
    let free_c = BAR_CELLS - w_c - kv_c - oh_c;
    let used = w + kv + oh;
    let free = total_mb.saturating_sub(used);
    Line::from(vec![
        Span::styled(format!("{label:<6}"), Style::new().bold()),
        Span::raw("["),
        Span::styled("█".repeat(w_c), Style::new().fg(Color::Cyan)),
        Span::styled("▓".repeat(kv_c), Style::new().fg(Color::Yellow)),
        Span::styled("▒".repeat(oh_c), Style::new().fg(Color::Magenta)),
        Span::styled("░".repeat(free_c), dim()),
        Span::raw("]"),
        Span::raw(format!(
            " {:.1} / {:.1} GB used, {:.1} free (weights {:.1}, KV {:.1}, overhead {:.1})",
            mb_to_gb(used),
            mb_to_gb(total_mb),
            mb_to_gb(free),
            mb_to_gb(w),
            mb_to_gb(kv),
            mb_to_gb(oh)
        )),
    ])
}

/// The plan for the selected entry, or the reason there is none.
pub fn selected_plan(app: &App) -> Result<Plan, String> {
    match app.selected_entry() {
        Some(e) => plan::build(&app.doc, e),
        None => Err("no model selected".to_string()),
    }
}

fn install_title(app: &App) -> &'static str {
    if app.live_install { "Install plan" } else { "Install plan (dry run)" }
}

fn draw_install(frame: &mut Frame, area: Rect, app: &App) {
    let title = match app.selected_entry() {
        Some(e) => format!(" {}: {} {} ", install_title(app), e.model, e.quant),
        None => format!(" {} ", install_title(app)),
    };
    let block = panel().title(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let lines = match selected_plan(app) {
        Ok(p) => install_lines(&p),
        Err(e) => vec![Line::from(e)],
    };
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((app.scroll, 0)),
        inner,
    );
}

/// The Install plan body: engine, disk, the numbered steps, then the safety notes.
pub fn install_lines(plan: &Plan) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(
        "Dry run: nothing is downloaded or written until you confirm the real install.",
    )];
    lines.push(Line::default());
    let engine = match &plan.engine_state {
        EngineState::Installed { version: Some(v) } => format!("installed, version {v}"),
        EngineState::Installed { version: None } => "installed".to_string(),
        EngineState::Missing => "missing: install it before running this plan".to_string(),
    };
    lines.push(Line::from(format!("Engine: {} {engine}", plan.engine)));
    let disk = match plan.disk_free_gb {
        Some(free) => {
            let note = if free < plan.disk_needed_gb {
                " (not enough room)"
            } else {
                ""
            };
            format!("{:.1} GB free{note}", free)
        }
        None => "free space not measured".to_string(),
    };
    lines.push(Line::from(format!(
        "Disk: {:.1} GB needed, {disk}",
        plan.disk_needed_gb
    )));
    lines.push(Line::from(format!(
        "Mode: {}, context {} tokens",
        prompt::mode_words(plan.mode),
        plan.context
    )));
    lines.push(Line::default());
    lines.push(heading("Steps"));
    for (i, step) in plan.steps.iter().enumerate() {
        lines.push(Line::from(format!(
            "{}. [{}] {}",
            i + 1,
            step.kind(),
            step.title()
        )));
        match step {
            Step::Download {
                size_gb,
                sha256,
                dest,
                ..
            } => {
                let check = if sha256 == plan::NOT_PINNED {
                    "(download is not verified)".to_string()
                } else {
                    format!("sha256 pinned {}, checked before use", plan::short_hash(sha256))
                };
                lines.push(Line::from(format!("     size {size_gb:.1} GB, {check}")));
                lines.push(Line::from(format!("     to {dest}")));
            }
            Step::WriteFile { key_line, path, .. } => {
                lines.push(Line::from(format!("     {key_line}")));
                lines.push(Line::from(format!("     file {path}")));
            }
            _ => {}
        }
    }
    lines.push(Line::default());
    lines.push(Line::from(
        "No admin rights needed: everything goes in your user folders, nothing runs as root.",
    ));
    lines.push(Line::default());
    lines.push(heading("Uninstall"));
    for item in &plan.uninstall {
        lines.push(Line::from(format!("  removes {item}")));
    }
    lines
}

fn draw_prompt(frame: &mut Frame, area: Rect, app: &App) {
    let block = panel().title(" Agent prompt (Markdown) ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let text = match (app.selected_entry(), selected_plan(app)) {
        (Some(e), Ok(p)) => prompt::agent_prompt(&app.doc, e, &p),
        (_, Err(e)) => e,
        (None, Ok(_)) => "no model selected".to_string(),
    };
    frame.render_widget(
        Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .scroll((app.scroll, 0)),
        inner,
    );
}

/// A message box over the screen; any key closes it.
fn draw_notice(frame: &mut Frame, message: &str) {
    let area = frame.area();
    let width = (message.chars().count() as u16 + 6).min(area.width);
    let height = 5.min(area.height);
    let rect = Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, rect);
    let block = panel().title(" Notice ");
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    let lines = vec![
        Line::from(message.to_string()),
        Line::default(),
        Line::from(Span::styled("any key closes", dim())),
    ];
    frame.render_widget(Paragraph::new(lines).alignment(Alignment::Center), inner);
}

#[cfg(test)]
mod rounding_tests {
    use super::whole_gb;

    #[test]
    fn vram_rounds_to_nearest_gb() {
        assert_eq!(whole_gb(16311), 16);
        assert_eq!(whole_gb(16384), 16);
        assert_eq!(whole_gb(2 * 16311), 32);
        assert_eq!(whole_gb(8191), 8);
        assert_eq!(whole_gb(8192), 8);
    }
}

#[cfg(test)]
mod speed_sentence_tests {
    use super::speed_sentence;
    use rig_types::{Interval, RangeKind, SpeedFigure, Tier};

    fn fig(range_kind: RangeKind, interval: Option<(f32, f32)>, tok_s: Option<f32>) -> SpeedFigure {
        SpeedFigure {
            tok_s,
            tier: Tier::Near,
            interval: interval.map(|(low, high)| Interval { low, high }),
            n_machines: Some(3),
            newest: None,
            range_kind,
            n_runs: Some(10),
        }
    }

    fn texts(lines: &[ratatui::text::Line]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn speed_sentence_spread() {
        let t = texts(&speed_sentence(&fig(RangeKind::Spread, Some((68.0, 75.0)), Some(72.0))));
        assert_eq!(t[0], "  Measured 72 tok/s");
        assert_eq!(
            t[1],
            "  median of 10 runs on 3 machine(s) with this card; half of them 68-75"
        );
        assert!(t[2].starts_with("  68 ├") && t[2].ends_with("┤ 75"), "{}", t[2]);
    }

    #[test]
    fn speed_sentence_checked() {
        let t = texts(&speed_sentence(&fig(RangeKind::Checked, Some((31.0, 62.0)), Some(46.0))));
        assert_eq!(t[0], "  Likely 46 tok/s");
        assert_eq!(t[1], "  8 of 10 similar runs land between 31 and 62 · from 10 runs");
        assert!(t[2].starts_with("  31 ├") && t[2].ends_with("┤ 62"), "{}", t[2]);
    }

    #[test]
    fn speed_sentence_typical() {
        let t = texts(&speed_sentence(&fig(RangeKind::Typical, Some((34.0, 62.0)), Some(46.0))));
        assert_eq!(t[0], "  Likely 46 tok/s");
        assert_eq!(t[1], "  half of similar runs land between 34 and 62 · from 10 runs");
    }

    #[test]
    fn speed_sentence_own() {
        let t = texts(&speed_sentence(&fig(RangeKind::Own, Some((87.0, 107.0)), Some(97.0))));
        assert_eq!(t[0], "  Likely 97 tok/s");
        assert_eq!(
            t[1],
            "  scaled to 10 measurements on this card model; about 87-107"
        );
    }

    #[test]
    fn speed_sentence_guess_with_value() {
        let t = texts(&speed_sentence(&fig(RangeKind::Guess, None, Some(45.0))));
        assert_eq!(t.len(), 2);
        assert_eq!(t[0], "  Rough guess ~45 tok/s");
        assert_eq!(t[1], "  too few runs like this to give a checked range");
    }

    #[test]
    fn speed_sentence_guess_without_value() {
        let t = texts(&speed_sentence(&fig(RangeKind::Guess, None, None)));
        assert_eq!(t, vec!["  Speed unknown", "  no data for this card and model yet"]);
    }
}

#[cfg(test)]
mod state_tests {
    use super::*;

    fn app_with(demo: bool, pack: Option<&str>, no_gpu: bool) -> App {
        let mut doc = crate::demo_document();
        if no_gpu {
            doc.rig.gpus.clear();
        }
        let mut app = App::new(doc);
        app.meta = crate::app::Meta { demo, pack: pack.map(str::to_string) };
        app
    }

    fn text(lines: &[Line<'static>]) -> Vec<String> {
        lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect()).collect()
    }

    #[test]
    fn no_pack_row_only_for_live_runs_without_a_pack() {
        assert_eq!(text(&state_rows(&app_with(true, None, false))), Vec::<String>::new());
        assert_eq!(text(&state_rows(&app_with(false, Some("pack 1"), false))), Vec::<String>::new());
        assert_eq!(text(&state_rows(&app_with(false, None, false))), vec![NO_PACK_NOTE]);
    }

    #[test]
    fn short_name_strips_the_vendor_words() {
        assert_eq!(super::short_name("NVIDIA GeForce RTX 5060 Ti"), "RTX 5060 Ti");
        assert_eq!(super::short_name("NVIDIA RTX A2000"), "RTX A2000");
        assert_eq!(super::short_name("AMD Radeon RX 7900 XTX"), "RX 7900 XTX");
        assert_eq!(super::short_name("AMD Radeon Pro W7800"), "Pro W7800");
        assert_eq!(super::short_name("AMD Instinct MI300X"), "Instinct MI300X");
        assert_eq!(super::short_name("Intel Arc A770"), "Intel Arc A770");
    }

    #[test]
    fn no_gpu_row_only_without_gpus() {
        let has_gpu = app_with(true, None, false);
        assert!(!text(&state_rows(&has_gpu)).contains(&NO_GPU_NOTE.to_string()));
        let no_gpu = app_with(true, None, true);
        assert_eq!(text(&state_rows(&no_gpu)), vec![NO_GPU_NOTE]);
    }

    #[test]
    fn both_rows_stack_in_order() {
        let app = app_with(false, None, true);
        assert_eq!(text(&state_rows(&app)), vec![NO_PACK_NOTE, NO_GPU_NOTE]);
    }

    #[test]
    fn failed_job_keeps_last_five_lines() {
        let mut job = crate::demo_job("m");
        job.log = (1..=8).map(|i| format!("line {i}")).collect();
        assert_eq!(job_log_skip(&job), 0);
        job.outcome = Some(Err("disk full".into()));
        assert_eq!(job_log_skip(&job), 3);
        job.log.truncate(2);
        assert_eq!(job_log_skip(&job), 0);
    }
}
