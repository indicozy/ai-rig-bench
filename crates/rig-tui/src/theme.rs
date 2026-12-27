//! The TUI colours, in one place. `NO_COLOR` (set to any value) gives the plain theme.
//! Measured speeds keep their own bold green in `ui.rs`; everything else takes its style here.

use ratatui::style::{Color, Modifier, Style};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Theme {
    pub accent: Style,
    pub dim: Style,
    pub good: Style,
    pub warn: Style,
    pub bad: Style,
    pub border: Style,
    pub selected: Style,
}

impl Theme {
    /// The colour theme: one cyan accent, green/yellow/red for dots, bars and notes only.
    pub fn color() -> Self {
        Self {
            accent: Style::new().fg(Color::Cyan),
            dim: Style::new().fg(Color::DarkGray),
            good: Style::new().fg(Color::Green),
            warn: Style::new().fg(Color::Yellow),
            bad: Style::new().fg(Color::Red),
            border: Style::new().fg(Color::DarkGray),
            selected: Style::new().bg(Color::DarkGray).add_modifier(Modifier::BOLD),
        }
    }

    /// No colours at all; the selection keeps bold so it stays visible.
    pub fn plain() -> Self {
        Self {
            accent: Style::new(),
            dim: Style::new(),
            good: Style::new(),
            warn: Style::new(),
            bad: Style::new(),
            border: Style::new(),
            selected: Style::new().add_modifier(Modifier::BOLD),
        }
    }

    /// `plain()` when `NO_COLOR` is set, `color()` otherwise.
    pub fn from_env() -> Self {
        if std::env::var_os("NO_COLOR").is_some() {
            Self::plain()
        } else {
            Self::color()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_theme_has_no_colours() {
        let t = Theme::plain();
        for s in [t.accent, t.dim, t.good, t.warn, t.bad, t.border] {
            assert_eq!(s.fg, None);
            assert_eq!(s.bg, None);
        }
    }

    #[test]
    fn colour_theme_has_an_accent() {
        assert_eq!(Theme::color().accent.fg, Some(Color::Cyan));
    }
}
