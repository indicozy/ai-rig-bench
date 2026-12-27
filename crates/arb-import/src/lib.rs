//! Extracts llama-bench results from GitHub discussion comments.
//!
//! The parser works on markdown tables whose header has a `t/s` column and a `test`
//! column. Each data row becomes a [`BenchRow`]. Comment bodies are never stored: they
//! are read, parsed and dropped.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

pub const R_HEADER_MISSING: &str = "header_missing_column";
pub const R_EMPTY_TABLE: &str = "empty_table";
pub const R_CELL_COUNT: &str = "cell_count";
pub const R_TEST_FORMAT: &str = "test_format";
pub const R_TEST_KIND: &str = "test_kind";
pub const R_TPS_FORMAT: &str = "tps_format";
pub const R_BAD_JSON: &str = "bad_json_line";
/// `llama-sweep-bench` cell that is not an integer (PP, TG, N_KV) or a number (S_PP, S_TG).
pub const R_SWEEP_FORMAT: &str = "sweep_cell_format";

/// One comment as fetched by `tools/fetch-gh-discussions.sh`. Only `body` is parsed;
/// the other fields are used for provenance. Extra fields (such as author) are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct RawComment {
    pub id: String,
    pub url: String,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    pub body: String,
}

/// One llama-bench result row with provenance. No comment text is kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct BenchRow {
    /// Inference engine the discussion belongs to (`--engine`, e.g. `llama.cpp`).
    #[serde(default)]
    pub engine: String,
    /// Table family: `llama-bench` (`t/s` column) or `sweep` (`llama-sweep-bench`, `N_KV` column).
    #[serde(default)]
    pub bench: String,
    pub source_url: String,
    pub comment_id: String,
    pub created_at: String,
    pub discussion: Option<u64>,

    pub model: Option<String>,
    pub size_gib: Option<f64>,
    pub params_b: Option<f64>,
    pub backend: Option<String>,
    pub ngl: Option<u32>,
    pub threads: Option<u32>,
    pub sm: Option<String>,
    pub fa: Option<String>,
    pub n_ubatch: Option<u32>,
    pub n_batch: Option<u32>,
    pub mmap: Option<String>,
    pub type_k: Option<String>,
    pub type_v: Option<String>,
    pub dev: Option<String>,
    pub main_gpu: Option<u32>,

    /// Raw `test` cell, e.g. `pp512 @ d4096`.
    pub test: String,
    /// `pp` (prompt processing) or `tg` (token generation).
    pub test_kind: String,
    pub tokens: u32,
    pub depth: Option<u32>,

    pub tps_mean: f64,
    pub tps_stddev: Option<f64>,

    pub build_hash: Option<String>,
    pub build_number: Option<u32>,

    pub hardware_mentions: Vec<String>,
    /// Columns this parser does not model, keyed by normalized header name.
    pub extra: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub reason: &'static str,
    /// 0-based line index in the comment body.
    pub line: usize,
}

#[derive(Debug, Default, Clone)]
pub struct ParseReport {
    pub rows: Vec<BenchRow>,
    /// Number of tables with a `t/s` header (llama-bench candidates).
    pub tables: usize,
    pub failures: Vec<Failure>,
}

impl ParseReport {
    fn fail(&mut self, reason: &'static str, line: usize) {
        self.failures.push(Failure { reason, line });
    }
}

static RE_SEP_CELL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^:?-+:?$").unwrap());
static RE_TEST: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^([a-z]+)\s*(\d+)(?:\s*@\s*d(?:epth)?\s*=?\s*(\d+))?$").unwrap()
});
static RE_TPS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([0-9]+(?:\.[0-9]+)?)(?:\s*(?:±|\+/-|\+)\s*([0-9]+(?:\.[0-9]+)?))?$").unwrap()
});
static RE_SIZE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|KiB)$").unwrap());
static RE_PARAMS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([0-9]+(?:\.[0-9]+)?)\s*([BMK])$").unwrap());
static RE_BUILD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bbuild[:\s]+([0-9a-f]{4,})\s*\((\d+)\)").unwrap());
static RE_DISCUSSION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"/discussions/(\d+)").unwrap());

/// Hardware name patterns. Matching is case-sensitive, except where a pattern says otherwise.
const HW_PATTERNS: &[&str] = &[
    r"\b(?:RTX|GTX)\s?(?:PRO\s?)?\d{3,5}(?:\s?(?:Ti|SUPER|Super|Ada))?\b",
    r"\bRTX\s?A\d{3,4}\b",
    r"\bTitan\s?(?:RTX|Xp|V|X)\b",
    r"\b(?:A100|A6000|H100|H200|B200|GH200|GB10|L40S?|V100)\b",
    r"\bDGX\s?Spark\b",
    r"\bTesla\s?[A-Z]\d{2,3}\b",
    r"\bRX\s?\d{3,4}(?:\s?(?:XTX|XT|GRE))?\b",
    r"\bRadeon\s?(?:RX\s?|Pro\s?|PRO\s?)?\d{3,4}[A-Z]{0,2}(?:\s(?:XTX|XT|GRE))?\b",
    r"\bMI\d{3}[A-Z]?\b",
    r"\bStrix\s?Halo\b",
    r"\bRyzen\s?AI\s?(?:Max\+?\s?)?\d{3}\b",
    r"\bArc\s?(?:Pro\s?)?[ABC]\d{2,3}\b",
    r"\bData Center GPU (?:Max\s)?\d{3,4}\b",
    r"\bIris\s?Xe\b",
    r"\bM[1-9](?:\s?(?:Pro|Max|Ultra))?\b",
    r"\bA1\d(?:\s?(?:Pro|Bionic))?\b",
    r"\bSnapdragon(?:\s+(?:X(?:\s+(?:Elite|Plus))?|8(?:\s+(?:Gen\s?\d|Elite))?|\d{3,4}[A-Za-z]*))?",
    r"\bAdreno\s?\d{3,4}\b",
    r"\bJetson\s+(?:AGX\s+)?(?:Orin|Xavier|Thor)\b",
];

static HW_RES: LazyLock<Vec<Regex>> =
    LazyLock::new(|| HW_PATTERNS.iter().map(|p| Regex::new(p).unwrap()).collect());

/// Returns the sorted, de-duplicated hardware names mentioned in `text`.
pub fn hardware_mentions(text: &str) -> Vec<String> {
    let mut found = BTreeSet::new();
    for re in HW_RES.iter() {
        for m in re.find_iter(text) {
            found.insert(m.as_str().split_whitespace().collect::<Vec<_>>().join(" "));
        }
    }
    found.into_iter().collect()
}

/// Parses a comment body into rows. Provenance fields are left empty; use [`ingest`]
/// for rows with provenance.
pub fn parse_comment(body: &str) -> Vec<BenchRow> {
    parse_report(body).rows
}

/// Parses a fetched comment and fills in its provenance.
pub fn ingest(raw: &RawComment) -> ParseReport {
    let mut report = parse_report(&raw.body);
    let discussion = RE_DISCUSSION
        .captures(&raw.url)
        .and_then(|c| c[1].parse::<u64>().ok());
    for row in &mut report.rows {
        row.source_url = raw.url.clone();
        row.comment_id = raw.id.clone();
        row.created_at = raw.created_at.clone();
        row.discussion = discussion;
    }
    report
}

/// Parses a comment body. Tables inside code fences are parsed too, because pasted
/// llama-bench output is often fenced.
pub fn parse_report(body: &str) -> ParseReport {
    let lines: Vec<&str> = body.lines().collect();
    let builds = build_lines(&lines);
    let hw = hardware_mentions(body);
    let mut report = ParseReport::default();

    let mut i = 0;
    while i < lines.len() {
        if is_table_line(lines[i]) && i + 1 < lines.len() && is_separator(lines[i + 1]) {
            let header = split_cells(lines[i]);
            let mut end = i + 2;
            while end < lines.len() && is_table_line(lines[end]) {
                end += 1;
            }
            let has_tps = header.iter().any(|h| h.eq_ignore_ascii_case("t/s"));
            let has_test = header.iter().any(|h| h.eq_ignore_ascii_case("test"));
            if has_tps {
                report.tables += 1;
                let build = associate_build(&builds, i, end);
                parse_table(&header, &lines[i + 2..end], i + 2, build, &hw, &mut report);
            } else if has_test {
                // Pivoted or custom tables with a `test` column but no `t/s` column.
                report.fail(R_HEADER_MISSING, i);
            } else if header.iter().any(|h| h.eq_ignore_ascii_case("N_KV")) {
                // llama-sweep-bench: one line per KV depth, with a PP and a TG speed.
                report.tables += 1;
                let build = associate_build(&builds, i, end);
                let model = sweep_model(&lines[..i], &hw);
                parse_sweep_table(
                    &header,
                    &lines[i + 2..end],
                    i + 2,
                    build,
                    model,
                    &hw,
                    &mut report,
                );
            }
            i = end;
            continue;
        }
        i += 1;
    }
    report
}

/// Parses one bench table. `first_line` is the body line index of the first data row.
fn parse_table(
    header: &[String],
    rows: &[&str],
    first_line: usize,
    build: Option<(String, u32)>,
    hw: &[String],
    report: &mut ParseReport,
) {
    let col = |name: &str| header.iter().position(|h| h.eq_ignore_ascii_case(name));
    let (Some(test_col), Some(tps_col)) = (col("test"), col("t/s")) else {
        report.fail(R_HEADER_MISSING, first_line.saturating_sub(2));
        return;
    };
    let mut produced = 0usize;
    for (k, line) in rows.iter().enumerate() {
        let lineno = first_line + k;
        let cells = split_cells(line);
        if cells.iter().all(|c| c.is_empty()) {
            continue;
        }
        produced += 1;
        if cells.len() != header.len() {
            report.fail(R_CELL_COUNT, lineno);
            continue;
        }
        match build_row(header, &cells, test_col, tps_col) {
            Ok(mut row) => {
                if let Some((hash, num)) = &build {
                    row.build_hash = Some(hash.clone());
                    row.build_number = Some(*num);
                }
                row.hardware_mentions = hw.to_vec();
                row.bench = "llama-bench".to_string();
                report.rows.push(row);
            }
            Err(reason) => report.fail(reason, lineno),
        }
    }
    if produced == 0 {
        report.fail(R_EMPTY_TABLE, first_line.saturating_sub(2));
    }
}

/// Parses one `llama-sweep-bench` table. Each data line gives two rows: `pp` (tokens = PP,
/// tps = S_PP) and `tg` (tokens = TG, tps = S_TG), both at depth N_KV. `model` is the
/// comment's model mention shared by all rows of the table (or `None`).
fn parse_sweep_table(
    header: &[String],
    rows: &[&str],
    first_line: usize,
    build: Option<(String, u32)>,
    model: Option<String>,
    hw: &[String],
    report: &mut ParseReport,
) {
    let col = |name: &str| header.iter().position(|h| h.eq_ignore_ascii_case(name));
    let (Some(pp_col), Some(tg_col), Some(kv_col), Some(s_pp_col), Some(s_tg_col)) = (
        col("PP"),
        col("TG"),
        col("N_KV"),
        col("S_PP t/s"),
        col("S_TG t/s"),
    ) else {
        report.fail(R_HEADER_MISSING, first_line.saturating_sub(2));
        return;
    };
    let mut produced = 0usize;
    for (k, line) in rows.iter().enumerate() {
        let lineno = first_line + k;
        let cells = split_cells(line);
        if cells.iter().all(|c| c.is_empty()) {
            continue;
        }
        produced += 1;
        if cells.len() != header.len() {
            report.fail(R_CELL_COUNT, lineno);
            continue;
        }
        let int = |c: usize| cells[c].trim().parse::<u32>().ok();
        let num = |c: usize| cells[c].trim().parse::<f64>().ok();
        let (Some(pp), Some(tg), Some(kv)) = (int(pp_col), int(tg_col), int(kv_col)) else {
            report.fail(R_SWEEP_FORMAT, lineno);
            continue;
        };
        let (Some(s_pp), Some(s_tg)) = (num(s_pp_col), num(s_tg_col)) else {
            report.fail(R_TPS_FORMAT, lineno);
            continue;
        };
        // Columns the row does not model (batch size, the other side's timing) go to `extra`.
        let make = |kind: &str, tokens: u32, tps: f64, other_timing: Option<usize>| {
            let mut extra = BTreeMap::new();
            for (c, name) in header.iter().enumerate() {
                let v = cells[c].trim();
                let modeled = [pp_col, tg_col, kv_col, s_pp_col, s_tg_col].contains(&c);
                if !modeled && other_timing != Some(c) && !v.is_empty() {
                    extra.insert(name.to_ascii_lowercase(), v.to_string());
                }
            }
            BenchRow {
                bench: "sweep".to_string(),
                model: model.clone(),
                test: format!("{kind}{tokens} @ d{kv}"),
                test_kind: kind.to_string(),
                tokens,
                depth: Some(kv),
                tps_mean: tps,
                build_hash: build.as_ref().map(|b| b.0.clone()),
                build_number: build.as_ref().map(|b| b.1),
                hardware_mentions: hw.to_vec(),
                extra,
                ..BenchRow::default()
            }
        };
        report.rows.push(make("pp", pp, s_pp, col("T_TG s")));
        report.rows.push(make("tg", tg, s_tg, col("T_PP s")));
    }
    if produced == 0 {
        report.fail(R_EMPTY_TABLE, first_line.saturating_sub(2));
    }
}

/// Nearest prose line above a sweep table that names a model, e.g. `GPT-OSS-120B-MXFP4`.
/// Table lines are skipped. Returns `None` when no line qualifies.
fn sweep_model(before: &[&str], hw: &[String]) -> Option<String> {
    before
        .iter()
        .rev()
        .filter(|l| !is_table_line(l))
        .find_map(|line| {
            line.split_whitespace()
                .map(|w| w.trim_matches(|c: char| "*_`()[]{},:;.'\"".contains(c)))
                .find(|w| is_model_token(w, hw))
                .map(str::to_string)
        })
}

/// A model-name-like word: hyphen-joined parts with a billions-of-parameters part (`120B`,
/// `1.5B`). Not a hardware mention (`RTX 3090`), path, URL, markdown or license string.
fn is_model_token(w: &str, hw: &[String]) -> bool {
    let lc = w.to_ascii_lowercase();
    w.len() >= 6
        && w.contains('-')
        && w.starts_with(|c: char| c.is_ascii_alphabetic())
        && !w.contains(['/', '@', '=', '[', ']', '(', ')', '!'])
        && !lc.starts_with("http")
        && w.split('-').any(is_param_count)
        && !hw.iter().any(|h| {
            let h = h.to_ascii_lowercase();
            lc.contains(&h) || lc.contains(&h.replace(' ', "-"))
        })
}

/// `120B`, `7b`, `1.5B`: a number followed by `B`.
fn is_param_count(part: &str) -> bool {
    let Some(num) = part.strip_suffix(['B', 'b']) else {
        return false;
    };
    num.starts_with(|c: char| c.is_ascii_digit()) && num.chars().all(|c| c.is_ascii_digit() || c == '.')
}

fn build_row(
    header: &[String],
    cells: &[String],
    test_col: usize,
    tps_col: usize,
) -> Result<BenchRow, &'static str> {
    let test = cells[test_col].trim().to_string();
    let (test_kind, tokens, test_depth) = parse_test(&test)?;
    let (tps_mean, tps_stddev) = parse_tps(&cells[tps_col]).ok_or(R_TPS_FORMAT)?;

    let mut row = BenchRow {
        test,
        test_kind,
        tokens,
        depth: test_depth,
        tps_mean,
        tps_stddev,
        ..BenchRow::default()
    };
    let mut column_depth = None;
    for (idx, name) in header.iter().enumerate() {
        if idx == test_col || idx == tps_col {
            continue;
        }
        let value = cells[idx].trim();
        let key = name.to_ascii_lowercase();
        let opt_str = || (!value.is_empty()).then(|| value.to_string());
        let num_u32 = || value.parse::<u32>().ok();
        let mut stored = true;
        match key.as_str() {
            "model" => row.model = opt_str(),
            "size" => match parse_size(value) {
                Some(v) => row.size_gib = Some(v),
                None => stored = false,
            },
            "params" => match parse_params(value) {
                Some(v) => row.params_b = Some(v),
                None => stored = false,
            },
            "backend" => row.backend = opt_str(),
            "ngl" => match num_u32() {
                Some(v) => row.ngl = Some(v),
                None => stored = false,
            },
            "threads" => match num_u32() {
                Some(v) => row.threads = Some(v),
                None => stored = false,
            },
            "sm" => row.sm = opt_str(),
            "fa" => row.fa = opt_str(),
            "mmap" => row.mmap = opt_str(),
            "type_k" => row.type_k = opt_str(),
            "type_v" => row.type_v = opt_str(),
            "dev" => row.dev = opt_str(),
            "n_ubatch" => match num_u32() {
                Some(v) => row.n_ubatch = Some(v),
                None => stored = false,
            },
            "n_batch" => match num_u32() {
                Some(v) => row.n_batch = Some(v),
                None => stored = false,
            },
            "main_gpu" => match num_u32() {
                Some(v) => row.main_gpu = Some(v),
                None => stored = false,
            },
            "depth" => column_depth = num_u32(),
            _ => stored = false,
        }
        if !stored && !value.is_empty() {
            row.extra.insert(key, value.to_string());
        }
    }
    if row.depth.is_none() {
        row.depth = column_depth;
    }
    Ok(row)
}

/// `pp512` -> ("pp", 512, None); `tg128 @ d4096` -> ("tg", 128, Some(4096)).
fn parse_test(cell: &str) -> Result<(String, u32, Option<u32>), &'static str> {
    let caps = RE_TEST.captures(cell.trim()).ok_or(R_TEST_FORMAT)?;
    let kind = caps[1].to_ascii_lowercase();
    if kind != "pp" && kind != "tg" {
        return Err(R_TEST_KIND);
    }
    let tokens = caps[2].parse::<u32>().map_err(|_| R_TEST_FORMAT)?;
    let depth = match caps.get(3) {
        Some(d) => Some(d.as_str().parse::<u32>().map_err(|_| R_TEST_FORMAT)?),
        None => None,
    };
    Ok((kind, tokens, depth))
}

/// `"123.45 ± 1.20"` -> (123.45, Some(1.20)); a bare number has no stddev.
fn parse_tps(cell: &str) -> Option<(f64, Option<f64>)> {
    let caps = RE_TPS.captures(cell.trim())?;
    let mean = caps[1].parse::<f64>().ok()?;
    let sd = match caps.get(2) {
        Some(s) => Some(s.as_str().parse::<f64>().ok()?),
        None => None,
    };
    Some((mean, sd))
}

/// Model size in GiB. `MiB` and `KiB` are converted. Anything else is `None`.
fn parse_size(cell: &str) -> Option<f64> {
    let caps = RE_SIZE.captures(cell.trim())?;
    let v = caps[1].parse::<f64>().ok()?;
    Some(match &caps[2] {
        "GiB" => v,
        "MiB" => v / 1024.0,
        _ => v / (1024.0 * 1024.0),
    })
}

/// Parameter count in billions. `M` and `K` are converted. Anything else is `None`.
fn parse_params(cell: &str) -> Option<f64> {
    let caps = RE_PARAMS.captures(cell.trim())?;
    let v = caps[1].parse::<f64>().ok()?;
    Some(match &caps[2] {
        "B" => v,
        "M" => v / 1000.0,
        _ => v / 1_000_000.0,
    })
}

/// Returns the build line for a table: the first `build:` line after the table, else the
/// last one before it.
fn associate_build(builds: &[(usize, String, u32)], start: usize, end: usize) -> Option<(String, u32)> {
    let pick = builds
        .iter()
        .find(|(idx, _, _)| *idx >= end)
        .or_else(|| builds.iter().rev().find(|(idx, _, _)| *idx < start))?;
    Some((pick.1.clone(), pick.2))
}

fn build_lines(lines: &[&str]) -> Vec<(usize, String, u32)> {
    let mut out = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(caps) = RE_BUILD.captures(line)
            && let Ok(num) = caps[2].parse::<u32>()
        {
            out.push((idx, caps[1].to_string(), num));
        }
    }
    out
}

fn is_table_line(line: &str) -> bool {
    let t = line.trim();
    t.contains('|') && (t.starts_with('|') || t.ends_with('|'))
}

fn is_separator(line: &str) -> bool {
    if !line.contains('|') {
        return false;
    }
    let cells = split_cells(line);
    !cells.is_empty() && cells.iter().all(|c| RE_SEP_CELL.is_match(c))
}

/// Splits a markdown table row into trimmed cells, ignoring one leading and one trailing pipe.
fn split_cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split('|').map(|c| c.trim().to_string()).collect()
}

/// Counts over a whole directory of fetched comments.
#[derive(Debug, Default, Serialize)]
pub struct Stats {
    pub files: usize,
    pub comments: usize,
    pub duplicate_comments: usize,
    pub comments_with_tables: usize,
    pub tables: usize,
    pub rows: usize,
    pub rows_with_build: usize,
    pub rows_with_hardware: usize,
    pub failures: BTreeMap<String, usize>,
}

/// Parses the `*.jsonl` files in `dir` whose name starts with `<engine>-` (sorted by name)
/// and writes one JSON row per line to `out`. Each row is tagged with `engine`.
pub fn import_dir(dir: &Path, engine: &str, out: &mut dyn Write) -> anyhow::Result<Stats> {
    let prefix = format!("{engine}-");
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix))
        })
        .collect();
    paths.sort();

    let mut stats = Stats::default();
    let mut seen = HashSet::new();
    for path in &paths {
        stats.files += 1;
        let reader = BufReader::new(File::open(path)?);
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let raw: RawComment = match serde_json::from_str(&line) {
                Ok(raw) => raw,
                Err(_) => {
                    *stats.failures.entry(R_BAD_JSON.to_string()).or_default() += 1;
                    continue;
                }
            };
            if !seen.insert(raw.id.clone()) {
                stats.duplicate_comments += 1;
                continue;
            }
            stats.comments += 1;
            let mut report = ingest(&raw);
            for row in &mut report.rows {
                row.engine = engine.to_string();
            }
            if report.tables > 0 {
                stats.comments_with_tables += 1;
            }
            stats.tables += report.tables;
            for f in &report.failures {
                *stats.failures.entry(f.reason.to_string()).or_default() += 1;
            }
            for row in &report.rows {
                stats.rows += 1;
                if row.build_number.is_some() {
                    stats.rows_with_build += 1;
                }
                if !row.hardware_mentions.is_empty() {
                    stats.rows_with_hardware += 1;
                }
                serde_json::to_writer(&mut *out, row)?;
                out.write_all(b"\n")?;
            }
        }
    }
    Ok(stats)
}
