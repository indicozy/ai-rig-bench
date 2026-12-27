//! Loader for `data/parsed/llamacpp.jsonl` (one JSON object per llama-bench row, from arb-import).
//!
//! Idempotent: each input row gets `dedup_key = sha256(source, comment_id, occurrence, row line)`, where
//! `occurrence` is the row's position among the rows of the same comment. Re-running the same file adds
//! nothing; exact duplicate lines in the file are kept (they get different occurrence numbers).
//! Dimension rows (engine_version, model, settings, hw_config) are get-or-create on a natural key.

use crate::sha256_hex;
use anyhow::{Context, Result};
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::BufRead;
use std::sync::OnceLock;

/// Written into `result.loader_version` on every inserted row.
pub const LOADER_VERSION: &str = concat!("arb-db/", env!("CARGO_PKG_VERSION"));
/// Slug of the source row for llama.cpp GitHub discussions.
pub const LLAMACPP_SOURCE_SLUG: &str = "llamacpp-discussions";

/// Keys of the row's `extra` object that describe the run settings; they are copied into `settings.extra`.
/// Everything else stays in `result.extra.source_extra` only.
const SETTINGS_EXTRA_KEYS: &[&str] = &["ngl", "ts", "nkvo", "ot", "mmq", "dio", "ctx", "fp32/fp16", "device"];

/// Counts for one load run.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// Non-empty input lines read.
    pub lines: usize,
    /// Result rows inserted by this run.
    pub inserted: usize,
    /// Rows whose dedup_key already existed (skipped).
    pub already_present: usize,
    /// Inserted rows with exactly one hardware mention (hw_config set).
    pub hw_resolved: usize,
    /// Inserted rows with zero or several hardware mentions (hw_config left NULL).
    pub hw_unresolved: usize,
}

/// One line of `llamacpp.jsonl`. Fields the parser may leave empty are optional.
#[derive(Debug, Deserialize)]
pub struct ParsedRow {
    pub source_url: String,
    pub comment_id: String,
    pub created_at: String,
    #[serde(default)]
    pub discussion: Option<i64>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub size_gib: Option<f64>,
    #[serde(default)]
    pub params_b: Option<f64>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub ngl: Option<i64>,
    #[serde(default)]
    pub threads: Option<i64>,
    #[serde(default)]
    pub sm: Option<String>,
    #[serde(default)]
    pub fa: Option<String>,
    #[serde(default)]
    pub n_ubatch: Option<i64>,
    #[serde(default)]
    pub n_batch: Option<i64>,
    #[serde(default)]
    pub mmap: Option<String>,
    #[serde(default)]
    pub type_k: Option<String>,
    #[serde(default)]
    pub type_v: Option<String>,
    #[serde(default)]
    pub dev: Option<String>,
    #[serde(default)]
    pub main_gpu: Option<i64>,
    pub test: String,
    pub test_kind: String,
    pub tokens: i64,
    #[serde(default)]
    pub depth: Option<i64>,
    pub tps_mean: f64,
    #[serde(default)]
    pub tps_stddev: Option<f64>,
    #[serde(default)]
    pub build_hash: Option<String>,
    #[serde(default)]
    pub build_number: Option<i64>,
    #[serde(default)]
    pub hardware_mentions: Vec<String>,
    #[serde(default)]
    pub extra: Map<String, Value>,
}

/// Source row fields copied onto every result at load time.
struct SourceInfo {
    id: i64,
    licence: Option<String>,
    publish_mode: String,
}

/// Load every row of a parsed llama.cpp JSONL stream in one transaction.
pub fn load_llamacpp<R: BufRead>(conn: &mut Connection, reader: R) -> Result<LoadReport> {
    let loaded_at: String = conn.query_row("SELECT strftime('%Y-%m-%dT%H:%M:%SZ', 'now')", [], |r| r.get(0))?;
    let tx = conn.transaction()?;
    let source = ensure_source(&tx)?;
    let mut report = LoadReport::default();
    let mut occurrences: HashMap<String, i64> = HashMap::new();
    for line in reader.lines() {
        let line = line?;
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        report.lines += 1;
        let row: ParsedRow = serde_json::from_str(text).with_context(|| format!("line {}", report.lines))?;
        let counter = occurrences.entry(row.comment_id.clone()).or_insert(0);
        let occurrence = *counter;
        *counter += 1;
        let row_sha = sha256_hex(text);
        let dedup_key = sha256_hex(&format!("{LLAMACPP_SOURCE_SLUG}|{}|{occurrence}|{row_sha}", row.comment_id));
        if insert_row(&tx, &source, &row, &dedup_key, occurrence, &row_sha, &loaded_at, &mut report)? {
            report.inserted += 1;
        } else {
            report.already_present += 1;
        }
    }
    tx.commit()?;
    Ok(report)
}

fn ensure_source(tx: &Transaction) -> Result<SourceInfo> {
    tx.execute(
        "INSERT INTO source (slug, kind, name, url) VALUES (?1, 'github_discussion', 'llama.cpp GitHub discussions', 'https://github.com/ggml-org/llama.cpp')
         ON CONFLICT(slug) DO NOTHING",
        params![LLAMACPP_SOURCE_SLUG],
    )?;
    Ok(tx.query_row(
        "SELECT id, licence, publish_mode FROM source WHERE slug = ?1",
        params![LLAMACPP_SOURCE_SLUG],
        |r| Ok(SourceInfo { id: r.get(0)?, licence: r.get(1)?, publish_mode: r.get(2)? }),
    )?)
}

/// Insert one row unless its dedup_key exists. Returns true when a result row was inserted.
#[allow(clippy::too_many_arguments)]
fn insert_row(
    tx: &Transaction,
    source: &SourceInfo,
    row: &ParsedRow,
    dedup_key: &str,
    occurrence: i64,
    row_sha: &str,
    loaded_at: &str,
    report: &mut LoadReport,
) -> Result<bool> {
    let exists: Option<i64> =
        tx.query_row("SELECT id FROM result WHERE dedup_key = ?1", params![dedup_key], |r| r.get(0)).optional()?;
    if exists.is_some() {
        return Ok(false);
    }

    tx.execute(
        "INSERT INTO raw_document (source_id, external_id, url, created_at_src, status)
         VALUES (?1, ?2, ?3, ?4, 'current') ON CONFLICT(source_id, external_id) DO NOTHING",
        params![source.id, row.comment_id, row.source_url, row.created_at],
    )?;
    let raw_document_id: i64 = tx.query_row(
        "SELECT id FROM raw_document WHERE source_id = ?1 AND external_id = ?2",
        params![source.id, row.comment_id],
        |r| r.get(0),
    )?;

    tx.execute("INSERT INTO engine (name) VALUES ('llama.cpp') ON CONFLICT(name) DO NOTHING", [])?;
    let engine_id: i64 = tx.query_row("SELECT id FROM engine WHERE name = 'llama.cpp'", [], |r| r.get(0))?;
    let ev_key = format!(
        "llama.cpp|{}|{}|{}",
        fmt_opt(&row.build_hash),
        fmt_opt(&row.build_number),
        fmt_opt(&row.backend)
    );
    tx.execute(
        "INSERT INTO engine_version (dedup_key, engine_id, build_hash, build_number, backend, compute_api)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(dedup_key) DO NOTHING",
        params![ev_key, engine_id, row.build_hash, row.build_number, row.backend, compute_api(row.backend.as_deref())],
    )?;
    let engine_version_id: i64 =
        tx.query_row("SELECT id FROM engine_version WHERE dedup_key = ?1", params![ev_key], |r| r.get(0))?;

    let (model_id, model_variant_id) = match &row.model {
        Some(raw) => {
            let (base, quant) = split_quant(raw);
            let model_key = format!("{base}|{}", fmt_opt(&row.params_b));
            tx.execute(
                "INSERT INTO model (dedup_key, name, params_b) VALUES (?1, ?2, ?3) ON CONFLICT(dedup_key) DO NOTHING",
                params![model_key, base, row.params_b],
            )?;
            let model_id: i64 =
                tx.query_row("SELECT id FROM model WHERE dedup_key = ?1", params![model_key], |r| r.get(0))?;
            let variant_key = format!("{model_id}|{}|{}", fmt_opt(&quant), fmt_opt(&row.size_gib));
            tx.execute(
                "INSERT INTO model_variant (dedup_key, model_id, quant_label, size_gib) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(dedup_key) DO NOTHING",
                params![variant_key, model_id, quant, row.size_gib],
            )?;
            let variant_id: i64 =
                tx.query_row("SELECT id FROM model_variant WHERE dedup_key = ?1", params![variant_key], |r| r.get(0))?;
            (Some(model_id), Some(variant_id))
        }
        None => (None, None),
    };

    let settings_id = get_or_insert_settings(tx, row)?;

    let mentions: Vec<String> =
        row.hardware_mentions.iter().map(|m| m.trim().to_string()).filter(|m| !m.is_empty()).collect();
    let hw_config_id = match mentions.as_slice() {
        [single] => {
            let norm = normalise(single);
            tx.execute(
                "INSERT INTO hw_config (slug, signature, n_accelerators) VALUES (?1, ?1, 1) ON CONFLICT(slug) DO NOTHING",
                params![norm],
            )?;
            let hw_id: i64 = tx.query_row("SELECT id FROM hw_config WHERE slug = ?1", params![norm], |r| r.get(0))?;
            tx.execute(
                "INSERT INTO hw_config_item (hw_config_id, raw_name, count) VALUES (?1, ?2, 1)
                 ON CONFLICT(hw_config_id, raw_name) DO NOTHING",
                params![hw_id, single],
            )?;
            report.hw_resolved += 1;
            Some(hw_id)
        }
        _ => {
            report.hw_unresolved += 1;
            None
        }
    };

    let result_extra = json!({ "source_extra": row.extra, "hardware_mentions": row.hardware_mentions });
    tx.execute(
        "INSERT INTO result (
            public_id, dedup_key, source_id, raw_document_id, comment_occurrence, row_sha256, source_url,
            comment_created_at, loaded_at, loader_version, licence, publish_mode, discussion_no,
            model_id, model_variant_id, model_raw, params_b, size_gib, engine_version_id, settings_id,
            hw_config_id, test_name, test_kind, tokens, depth, tps_mean, tps_stddev, extra)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20,
                 ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28)",
        params![
            &dedup_key[..12],
            dedup_key,
            source.id,
            raw_document_id,
            occurrence,
            row_sha,
            row.source_url,
            row.created_at,
            loaded_at,
            LOADER_VERSION,
            source.licence,
            source.publish_mode,
            row.discussion,
            model_id,
            model_variant_id,
            row.model,
            row.params_b,
            row.size_gib,
            engine_version_id,
            settings_id,
            hw_config_id,
            row.test,
            row.test_kind,
            row.tokens,
            row.depth,
            row.tps_mean,
            row.tps_stddev,
            result_extra.to_string(),
        ],
    )?;
    Ok(true)
}

fn get_or_insert_settings(tx: &Transaction, row: &ParsedRow) -> Result<i64> {
    let settings_extra: Map<String, Value> =
        row.extra.iter().filter(|(k, _)| SETTINGS_EXTRA_KEYS.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
    let ctx_size = row.extra.get("ctx").and_then(Value::as_i64);
    let split_mode = row.sm.as_deref().map(str::to_lowercase).filter(|s| matches!(s.as_str(), "none" | "layer" | "row" | "tensor"));
    let flash_attn = parse_flag(row.fa.as_deref());
    let use_mmap = parse_flag(row.mmap.as_deref());
    // Canonical tuple: the same settings always hash to the same key.
    let canon = json!({
        "ngl": row.ngl, "split_mode": split_mode, "main_gpu": row.main_gpu, "kv_type_k": row.type_k,
        "kv_type_v": row.type_v, "flash_attn": flash_attn, "n_batch": row.n_batch, "n_ubatch": row.n_ubatch,
        "n_threads": row.threads, "ctx_size": ctx_size, "use_mmap": use_mmap, "device": row.dev,
        "extra": settings_extra,
    });
    let key = sha256_hex(&canon.to_string());
    tx.execute(
        "INSERT INTO settings (dedup_key, ngl, split_mode, tensor_split, main_gpu, kv_type_k, kv_type_v, flash_attn,
                               n_batch, n_ubatch, n_threads, ctx_size, use_mmap, device, extra)
         VALUES (?1, ?2, ?3, NULL, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
         ON CONFLICT(dedup_key) DO NOTHING",
        params![
            key,
            row.ngl,
            split_mode,
            row.main_gpu,
            row.type_k,
            row.type_v,
            flash_attn,
            row.n_batch,
            row.n_ubatch,
            row.threads,
            ctx_size,
            use_mmap,
            row.dev,
            Value::Object(settings_extra).to_string(),
        ],
    )?;
    Ok(tx.query_row("SELECT id FROM settings WHERE dedup_key = ?1", params![key], |r| r.get(0))?)
}

/// Map the backend string to the compute API of the first listed backend. RPC and BLAS are transports or
/// libraries, not compute APIs, so they are skipped. Unknown names map to "other"; NULL stays NULL.
pub fn compute_api(backend: Option<&str>) -> Option<&'static str> {
    let backend = backend?;
    let first = backend
        .split(',')
        .map(|p| p.trim().to_lowercase())
        .find(|p| !p.is_empty() && p != "rpc" && p != "blas");
    Some(match first.as_deref() {
        Some("cuda") => "cuda",
        Some("vulkan") => "vulkan",
        Some("rocm") => "rocm",
        Some("metal") => "metal",
        Some("sycl") => "sycl",
        Some("cpu") => "cpu",
        _ => "other",
    })
}

/// Split "llama 7B Q4_0" into ("llama 7B", Some("Q4_0")). No recognised quant suffix gives (whole, None).
pub fn split_quant(raw: &str) -> (String, Option<String>) {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)^(.*\S)\s+((?:Q\d+_[A-Z0-9_]+|IQ\d_[A-Z0-9_]+|F16|F32|BF16))$").expect("static regex")
    });
    match re.captures(raw.trim()) {
        Some(c) => (normalise(&c[1]), Some(c[2].to_string())),
        None => (normalise(raw), None),
    }
}

/// Lowercase-free display normalisation for natural keys: trim and collapse whitespace.
pub fn normalise(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn parse_flag(text: Option<&str>) -> Option<i64> {
    match text?.trim() {
        "1" | "true" => Some(1),
        "0" | "false" => Some(0),
        _ => None,
    }
}

fn fmt_opt<T: std::fmt::Display>(value: &Option<T>) -> String {
    value.as_ref().map_or_else(|| "-".to_string(), ToString::to_string)
}
