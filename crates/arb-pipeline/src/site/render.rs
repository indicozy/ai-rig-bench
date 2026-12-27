//! Templates (compiled into the binary) and the plain view structs the pages are rendered from.
//! Every number is formatted here, so the templates only place text.

use anyhow::Result;
use minijinja::Environment;
use rig_types::{EngineSpeed, ListEntry, Mode, Tier};
use std::collections::{BTreeMap, BTreeSet};
use serde::Serialize;

use super::bands::Band;
use super::data::{Group, GroupKey};

/// A speed as a bar: the range (`lo`..`hi`) and the likely value (`at`), in tokens per second.
/// `place_bars` turns the raw figures into positions (percent of one table's scale) for the template.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Bar {
    pub lo: f64,
    pub hi: f64,
    pub at: f64,
    pub measured: bool,
    pub has_range: bool,
    pub x: f64,
    pub w: f64,
    pub tick: f64,
    /// Text alternative, with the same figures (and decimals) as the table cell.
    pub label: String,
}

impl Bar {
    /// `dp` is the number of decimals the table shows for this speed.
    pub fn new(lo: f64, hi: f64, at: f64, measured: bool, dp: usize) -> Bar {
        let lo = lo.min(at);
        let hi = hi.max(at);
        let has_range = hi > lo;
        let kind = if measured { "measured" } else { "estimate" };
        let mut label = format!("{at:.dp$} tokens per second, {kind}");
        if has_range {
            label.push_str(&format!(", range {lo:.dp$} to {hi:.dp$}"));
        }
        Bar { lo, hi, at, measured, has_range, x: 0.0, w: 0.0, tick: 0.0, label }
    }
}

/// Scale one table's bars to its largest figure, so bars in the same table compare.
pub fn place_bars(bars: &mut [&mut Option<Bar>]) {
    let max = bars
        .iter()
        .filter_map(|b| b.as_ref())
        .map(|b| b.hi)
        .fold(0.0_f64, f64::max);
    if max <= 0.0 {
        return;
    }
    let r2 = |v: f64| (v * 100.0).round() / 100.0;
    for b in bars.iter_mut().filter_map(|b| b.as_mut()) {
        b.x = r2(b.lo / max * 100.0);
        b.w = r2((b.hi - b.lo) / max * 100.0);
        // The tick is 0.6 units wide, so start it 0.3 before the value and keep it inside the box.
        b.tick = r2((b.at / max * 100.0 - 0.3).clamp(0.0, 99.4));
    }
}

/// One row of the runnable list.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ListRow {
    pub model: String,
    pub quant: String,
    pub mode: String,
    pub engine: String,
    pub tok_s: String,
    pub title: String,
    pub tier: String,
    pub interval: String,
    pub context: String,
    pub size_gb: String,
    pub bar: Option<Bar>,
}

/// Other engines on one model, for one setup.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EngineTable {
    pub title: String,
    pub model: String,
    pub rows: Vec<EngineLine>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EngineLine {
    pub engine: String,
    pub version: String,
    pub format: String,
    pub tok_s: String,
    pub interval: String,
    pub drafting: String,
    pub bar: Option<Bar>,
}

/// One table per setup and model kind, each for the first entry of that group with engine estimates.
/// `lists` are the runnable lists for one card and for two.
pub fn engine_tables(lists: &[&[ListEntry]], moe_ids: &BTreeSet<String>) -> Vec<EngineTable> {
    let groups = [
        (Mode::OneGpu, false, "One card"),
        (Mode::OneGpu, true, "One card, MoE model"),
        (Mode::PartialOffload, true, "One card plus system RAM, MoE model"),
        (Mode::LayerSplit, false, "Two of this card"),
        (Mode::LayerSplit, true, "Two of this card, MoE model"),
    ];
    let mut out = Vec::new();
    for (mode, moe, title) in groups {
        let mut all = lists.iter().flat_map(|l| l.iter());
        let hit = all.find(|e| !e.engines.is_empty() && e.mode == mode && moe_ids.contains(&e.hf_id) == moe);
        let Some(e) = hit else { continue };
        let rows = e.engines.iter().map(engine_line).collect();
        out.push(EngineTable { title: title.to_string(), model: e.model.clone(), rows });
    }
    out
}

fn engine_line(s: &EngineSpeed) -> EngineLine {
    let split = if s.split.as_deref() == Some("tensor") { ", tensor split" } else { "" };
    let t = f64::from(s.tps);
    let (lo, hi) = s.low.zip(s.high).map_or((t, t), |(l, h)| (f64::from(l), f64::from(h)));
    EngineLine {
        bar: Some(Bar::new(lo, hi, t, false, 1)),
        engine: s.engine.clone(),
        version: s.version.clone(),
        format: format!("{}{split}", s.format),
        tok_s: format!("{:.1}", s.tps),
        interval: s.low.zip(s.high).map_or_else(String::new, |(lo, hi)| format!("{lo:.1}–{hi:.1}")),
        drafting: s.drafting_tps.map_or_else(|| "–".to_string(), |v| format!("{v:.1}")),
    }
}

/// One line of measured results: one key, with its median and range.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MeasuredRow {
    pub model: String,
    pub model_slug: String,
    pub quant: String,
    pub test: String,
    pub tokens: u32,
    pub api: String,
    pub n: usize,
    pub excluded: usize,
    pub median: String,
    pub range: String,
    pub bar: Option<Bar>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MeasuredSection {
    pub title: String,
    pub rows: Vec<MeasuredRow>,
}

/// The data for one `/gpu/<slug>/` page.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct GpuPage {
    pub slug: String,
    pub name: String,
    pub vendor: String,
    pub vendor_label: String,
    pub indexable: bool,
    pub vram_gb: String,
    pub list: Vec<ListRow>,
    pub engines: Vec<EngineTable>,
    pub sections: Vec<MeasuredSection>,
}

/// One card in the `/gpus/` index.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct GpuLink {
    pub slug: String,
    pub name: String,
    pub vendor: String,
    pub vendor_label: String,
    pub vram_gb: String,
    pub list_count: usize,
    pub result_count: usize,
    pub indexable: bool,
}

/// One line of a model page: one GPU, one device count, one key.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModelLine {
    pub gpu_slug: String,
    pub gpu: String,
    pub devices: u8,
    pub quant: String,
    pub test: String,
    pub tokens: u32,
    pub api: String,
    pub n: usize,
    pub excluded: usize,
    pub median: String,
    pub range: String,
    pub bar: Option<Bar>,
}

/// One card in the home comparison: its median speed for the model that the comparison shows.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CompareRow {
    pub card: String,
    pub slug: String,
    pub quant: String,
    pub n: usize,
    pub median: String,
    pub bar: Bar,
}

/// The home comparison: one model at one quant, one bar per card.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Comparison {
    pub model: String,
    pub quant: String,
    pub rows: Vec<CompareRow>,
}

/// Most cards a comparison shows.
const COMPARE_MAX_CARDS: usize = 6;
/// A comparison needs at least this many cards.
const COMPARE_MIN_CARDS: usize = 3;

/// The home comparison. `cards` maps a canonical GPU id to its (name, slug).
///
/// One key for every bar: model, quant, `tg`, one card. Per card only the single group with the
/// most results is used, never pooled. The key covering the most cards wins, then the most
/// results, then the name. At most six cards (most results), shown fastest first.
pub fn comparison(
    groups: &BTreeMap<GroupKey, Group>,
    cards: &BTreeMap<String, (String, String)>,
) -> Option<Comparison> {
    // (model slug, quant) -> card id -> the best single-card group for that card.
    let mut best: BTreeMap<(String, String), BTreeMap<String, (&GroupKey, &Group)>> =
        BTreeMap::new();
    for (key, g) in groups {
        if key.test_kind != "tg" || key.devices != 1 || g.values.is_empty() {
            continue;
        }
        if !cards.contains_key(&key.gpu) {
            continue;
        }
        let cell = best
            .entry((key.model_slug.clone(), key.quant.clone()))
            .or_default();
        let slot = cell.entry(key.gpu.clone()).or_insert((key, g));
        if g.values.len() > slot.1.values.len() {
            *slot = (key, g);
        }
    }

    // Rank the keys: most cards, then most results, then name.
    let mut options: Vec<(usize, usize, String, String, &BTreeMap<String, (&GroupKey, &Group)>)> =
        best.iter()
            .map(|((_, quant), cell)| {
                let total: usize = cell.values().map(|(_, g)| g.values.len()).sum();
                let label = cell
                    .values()
                    .next()
                    .map(|(k, _)| k.model_label.clone())
                    .unwrap_or_default();
                (cell.len(), total, label, quant.clone(), cell)
            })
            .collect();
    options.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.cmp(&a.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    let (cell, label, quant) = match options.first() {
        Some((n, _, label, quant, cell)) if *n >= COMPARE_MIN_CARDS => {
            (*cell, label.clone(), quant.clone())
        }
        _ => return None,
    };

    // Most results first, then the card id, then keep six and show the fastest first.
    let mut picks: Vec<(&String, &GroupKey, &Group)> =
        cell.iter().map(|(gpu, (k, g))| (gpu, *k, *g)).collect();
    picks.sort_by(|a, b| {
        b.2.values.len()
            .cmp(&a.2.values.len())
            .then(a.0.cmp(b.0))
    });
    picks.truncate(COMPARE_MAX_CARDS);
    let mut rows: Vec<(f64, CompareRow)> = picks
        .iter()
        .map(|(gpu, _, g)| {
            let (name, slug) = &cards[*gpu];
            let m = g.median().unwrap_or(0.0);
            let (lo, hi) = g.range().unwrap_or((m, m));
            let row = CompareRow {
                card: name.clone(),
                slug: slug.clone(),
                quant: quant.clone(),
                n: g.values.len(),
                median: format!("{m:.1}"),
                bar: Bar::new(lo, hi, m, true, 1),
            };
            (m, row)
        })
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.card.cmp(&b.1.card)));
    let mut rows: Vec<CompareRow> = rows.into_iter().map(|(_, r)| r).collect();
    let mut bars: Vec<Option<Bar>> = rows.iter().map(|r| Some(r.bar.clone())).collect();
    place_bars(&mut bars.iter_mut().collect::<Vec<_>>());
    for (row, bar) in rows.iter_mut().zip(bars) {
        if let Some(b) = bar {
            row.bar = b;
        }
    }
    Some(Comparison {
        model: label,
        quant,
        rows,
    })
}

/// The data for one `/model/<slug>/` page.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ModelPage {
    pub slug: String,
    pub label: String,
    pub results: usize,
    pub indexable: bool,
    pub lines: Vec<ModelLine>,
}

pub fn environment() -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.add_template("base.html", include_str!("templates/base.html"))?;
    env.add_template("macros.html", include_str!("templates/macros.html"))?;
    env.add_template("home.html", include_str!("templates/home.html"))?;
    env.add_template("gpus.html", include_str!("templates/gpus.html"))?;
    env.add_template("gpu.html", include_str!("templates/gpu.html"))?;
    env.add_template("model.html", include_str!("templates/model.html"))?;
    env.add_template("page.html", include_str!("templates/page.html"))?;
    Ok(env)
}

pub fn render<S: Serialize>(env: &Environment<'_>, name: &str, ctx: &S) -> Result<String> {
    Ok(env
        .get_template(name)?
        .render(minijinja::value::Serde(ctx))?)
}

/// The placement label, as the app shows it.
pub fn mode_label(e: &ListEntry) -> String {
    match e.mode {
        Mode::OneGpu => "1 GPU",
        Mode::LayerSplit => return format!("{}-GPU split", e.vram_per_gpu.len().max(2)),
        Mode::PartialOffload => "GPU+RAM offload",
        Mode::Cpu => "CPU",
    }
    .to_string()
}

fn tier_label(t: Tier) -> String {
    t.label().to_string()
}

/// One list row. Measured figures keep their measured spread. Estimates get a range only when the
/// pack's band for their tier is usable (`band`); a rough guess is a tilde and no range.
pub fn list_row(e: &ListEntry, band: Option<Band>) -> ListRow {
    let fig = &e.speed.prose;
    let (tok_s, interval, title, bar) = match (fig.tier, fig.tok_s, band) {
        (Tier::Measured, tok, _) => {
            let bar = tok.map(|t| {
                let t = f64::from(t);
                let (lo, hi) = fig.interval.map_or((t, t), |i| (f64::from(i.low), f64::from(i.high)));
                Bar::new(lo, hi, t, true, 1)
            });
            let tok_s = tok.map_or_else(|| "–".to_string(), |v| format!("{v:.1}"));
            let interval = fig
                .interval
                .map_or_else(String::new, |i| format!("{:.1}–{:.1}", i.low, i.high));
            let title = match fig.n_machines {
                Some(n) => format!("measured on {n} machine(s)"),
                None => "measured".to_string(),
            };
            (tok_s, interval, title, bar)
        }
        (_, Some(tok), Some(b)) if b.usable && matches!(fig.tier, Tier::Near) => {
            let tok = f64::from(tok);
            let mut low = tok * b.low_ratio;
            let high = tok * b.high_ratio;
            // Keep a wider low end from the rig adjustments.
            if let Some(i) = fig.interval {
                low = low.min(f64::from(i.low));
            }
            let title = match b.k_of_10 {
                Some(k) => format!("{k} of 10 similar runs"),
                None => "no coverage check for this tier".to_string(),
            };
            let bar = Bar::new(low, high, tok, false, 0);
            (
                format!("{tok:.0}"),
                format!("{low:.0}-{high:.0}"),
                title,
                Some(bar),
            )
        }
        (_, Some(tok), _) => {
            // Rough guess, or a tier without a usable band: no range shown.
            let rounded = (f64::from(tok) / 5.0).round() * 5.0;
            // A tick only: there is no range to draw.
            let mut bar = Bar::new(rounded, rounded, rounded, false, 0);
            bar.label = format!("~{rounded:.0} tokens per second, rough estimate");
            (
                format!("~{rounded:.0}"),
                String::new(),
                "estimate; no checked range".to_string(),
                Some(bar),
            )
        }
        (_, None, _) => ("–".to_string(), String::new(), "no estimate".to_string(), None),
    };
    ListRow {
        model: e.model.clone(),
        quant: e.quant.clone(),
        mode: mode_label(e),
        engine: e.engine.clone(),
        tok_s,
        title,
        tier: tier_label(fig.tier),
        interval,
        context: e.context.recommended.to_string(),
        size_gb: format!("{:.1}", e.file_size_gb),
        bar,
    }
}

/// The label for a group's test kind.
fn test_label(kind: &str) -> String {
    match kind {
        "pp" => "prompt (pp)".to_string(),
        "tg" => "generation (tg)".to_string(),
        other => other.to_string(),
    }
}

pub fn measured_row(key: &GroupKey, g: &Group) -> MeasuredRow {
    let median = g
        .median()
        .map_or_else(|| "–".to_string(), |m| format!("{m:.1}"));
    let range = g
        .range()
        .map_or_else(|| "–".to_string(), |(lo, hi)| format!("{lo:.1}–{hi:.1}"));
    // Only text generation gets a bar; the other test kinds stay numbers.
    let bar = if key.test_kind == "tg" {
        g.median().map(|m| {
            let (lo, hi) = g.range().unwrap_or((m, m));
            Bar::new(lo, hi, m, true, 1)
        })
    } else {
        None
    };
    MeasuredRow {
        bar,
        model: key.model_label.clone(),
        model_slug: key.model_slug.clone(),
        quant: key.quant.clone(),
        test: test_label(&key.test_kind),
        tokens: key.tokens,
        api: key.api.clone(),
        n: g.values.len(),
        excluded: g.excluded,
        median,
        range,
    }
}
