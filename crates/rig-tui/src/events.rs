//! The TUI event queue. One std mpsc channel carries key presses, ticks and messages from
//! background tasks; the run loop takes one message at a time and redraws after each.
//!
//! rig-install depends on this crate, so the progress type here mirrors `rig_install::Progress`
//! and the airig binary maps between the two.

use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

use crossterm::event::{self, Event, KeyEvent};

use crate::plan::Plan;

/// How often a `Tick` is queued when nothing else happens.
pub const TICK: Duration = Duration::from_millis(250);

/// One message on the queue.
#[derive(Debug, Clone, PartialEq)]
pub enum Msg {
    Key(KeyEvent),
    Tick,
    Task(Task),
}

/// What a background task reports back to the run loop.
#[derive(Debug, Clone, PartialEq)]
pub enum Task {
    Progress(Progress),
    /// The last message of a task: `Ok` carries a one-line summary, `Err` the reason.
    Finished(Result<String, String>),
}

/// Install progress, the same shape as `rig_install::Progress`. Step numbers start at 1.
#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    StepStart { i: usize, n: usize, label: String },
    /// Bytes of the download in the current step.
    Bytes { done: u64, total: u64 },
    StepDone { i: usize, note: Option<String> },
    StepFailed { i: usize, error: String },
}

/// An installer: runs a plan, reports progress, returns a summary or the error.
pub type InstallFn = fn(&Plan, &mut dyn FnMut(Progress)) -> Result<String, String>;

/// The work the run loop can start. Plain fn pointers, so they can move to a worker thread.
#[derive(Clone, Copy)]
pub struct Hooks {
    /// Runs a confirmed plan. Reports progress through the callback; the `Ok` value is a summary.
    pub install: InstallFn,
    /// Removes what is installed for the id; returns how many paths were removed.
    pub uninstall: fn(&str) -> Result<usize, String>,
    /// True when the id has an install manifest.
    pub is_installed: fn(&str) -> bool,
}

impl Hooks {
    /// Hooks for a run without an installer: installs fail with a notice, nothing is installed.
    pub fn none() -> Self {
        Hooks {
            install: |_, _| Err("this run has no installer".to_string()),
            uninstall: |_| Err("this run has no installer".to_string()),
            is_installed: |_| false,
        }
    }
}

/// Forwards crossterm events to the queue. The thread ends when the receiver is gone, or when
/// the terminal fails; it stays blocked in `event::read` otherwise, and the process exit ends it.
pub fn spawn_input(tx: Sender<Msg>) {
    thread::spawn(move || {
        loop {
            match event::read() {
                Ok(Event::Key(key)) => {
                    if tx.send(Msg::Key(key)).is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
    });
}

/// Queues a `Tick` every `every` until the receiver is gone.
pub fn spawn_ticks(tx: Sender<Msg>, every: Duration) {
    thread::spawn(move || {
        loop {
            thread::sleep(every);
            if tx.send(Msg::Tick).is_err() {
                break;
            }
        }
    });
}

/// Starts `work` on a worker thread. Its progress and final result come back on `tx`.
pub fn spawn_task(
    tx: Sender<Msg>,
    work: impl FnOnce(&mut dyn FnMut(Progress)) -> Result<String, String> + Send + 'static,
) {
    thread::spawn(move || {
        let progress_tx = tx.clone();
        let result = work(&mut |p| {
            let _ = progress_tx.send(Msg::Task(Task::Progress(p)));
        });
        let _ = tx.send(Msg::Task(Task::Finished(result)));
    });
}
