//! Reader for pack v1: measured cells plus a physics model for GPUs the cells do not cover.
//!
//! Answer order (the same rule as `predict_v1` in the Python reference):
//! 1. measured cell for the GPU (no `GpuSpec` needed) -> `Measured`;
//! 2. GPU seen in training (has an `efficiency_term`) -> `Near`, interval from the cv10 MdAPE;
//! 3. GPU unseen -> `Rough`, from the vendor|api mean, interval from the leave-one-GPU-out MdAPE;
//! 4. otherwise `None`.
//!
//! Paths 2 and 3 need the caller's `GpuSpec` for the bandwidth. Each path has its own hide gate:
//! a path whose MdAPE is above `Gate::threshold` returns `None` and does not fall through.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use serde::Deserialize;

use crate::any::{AnyEstimate, AnyKind, AnyTier};
use crate::canon::{canon_api, depth_bucket, fa_level, model_id};
use crate::pack::{Cell, PackError, major_of};
use crate::query::{Gate, Query, pick_cell, tokens_for};

pub(crate) const GIB: f64 = 1_073_741_824.0;

/// Every cell of a v1 `cells` block, with `gpu_config` set to its canonical id.
pub(crate) fn load_cells(
    raw: BTreeMap<String, Vec<serde_json::Value>>,
) -> Result<Vec<Cell>, PackError> {
    let mut cells = Vec::new();
    for (cid, list) in raw {
        for mut value in list {
            if let Some(obj) = value.as_object_mut() {
                obj.insert("gpu_config".into(), serde_json::Value::String(cid.clone()));
            }
            cells.push(serde_json::from_value::<Cell>(value)?);
        }
    }
    Ok(cells)
}

/// What the caller knows about the GPU: its name and vendor, and the memory bandwidth from its catalog.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct GpuSpec {
    pub name: String,
    pub vendor: String,
    /// Memory bandwidth in GB/s. `None` (or a non-positive value) disables the physics paths.
    #[serde(default)]
    pub bandwidth_gbs: Option<f64>,
}

/// Lookup key for a raw GPU name: lowercase, brand words (`nvidia`, `geforce`, `apple`) removed,
/// everything except `[a-z0-9]` removed. Matches `match_key` in the Python reference.
pub fn match_key(raw: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\b(nvidia|geforce|apple)\b").expect("static regex"));
    let lower = raw.to_lowercase();
    re.replace_all(&lower, "")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

#[derive(Debug, Clone, Deserialize)]
struct RawV1 {
    version: String,
    #[serde(default)]
    generated_at: Option<String>,
    #[serde(default)]
    fixture: bool,
    model: ModelV1,
    #[serde(default)]
    vendor_api_means: BTreeMap<String, VendorApiMean>,
    #[serde(default)]
    gpus: Vec<GpuV1>,
    #[serde(default)]
    aliases: BTreeMap<String, String>,
    #[serde(default)]
    cells: BTreeMap<String, Vec<serde_json::Value>>,
    #[serde(default)]
    backtest: serde_json::Value,
}

/// The shared regression as the physics path reads it.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelV1 {
    pub intercept: f64,
    pub log_size_slope: f64,
    pub reference_size_gib: f64,
    /// Reference level per categorical: `depth_b` and `fa`.
    pub references: BTreeMap<String, String>,
    /// Log-speed offset per non-reference depth bucket (`"8192"`, `"16384"`).
    pub depth: BTreeMap<String, f64>,
    /// Log-speed offset per non-reference flash-attention level (`"0"`, `"unknown"`).
    pub fa: BTreeMap<String, f64>,
    #[serde(default)]
    pub n_rows: u64,
}

/// Mean efficiency for one `vendor|api` pair. `efficiency_mean` is `exp(intercept + va term)`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct VendorApiMean {
    pub efficiency_mean: f64,
    #[serde(default)]
    pub rows: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct GpuV1 {
    canonical_id: String,
    #[serde(default)]
    efficiency_term: Option<f64>,
}

/// A parsed v1 pack. Build it with `PackV1::from_slice` or `PackV1::load`.
#[derive(Debug, Clone)]
pub struct PackV1 {
    pub version: String,
    pub generated_at: Option<String>,
    pub fixture: bool,
    pub model: ModelV1,
    vendor_api_means: BTreeMap<String, VendorApiMean>,
    /// Efficiency term per canonical GPU id; `None` for a GPU without one.
    gpu_terms: BTreeMap<String, Option<f64>>,
    aliases: BTreeMap<String, String>,
    /// Every cell, with `gpu_config` set to its canonical id.
    cells: Vec<Cell>,
    backtest: serde_json::Value,
}

impl PackV1 {
    /// Read and parse a v1 pack file.
    pub fn load(path: impl AsRef<Path>) -> Result<PackV1, PackError> {
        let bytes = std::fs::read(path)?;
        PackV1::from_slice(&bytes)
    }

    /// Parse a v1 pack from JSON bytes. Rejects every other major version.
    pub fn from_slice(bytes: &[u8]) -> Result<PackV1, PackError> {
        let raw: RawV1 = serde_json::from_slice(bytes)?;
        if major_of(&raw.version) != Some(1) {
            return Err(PackError::UnsupportedVersion(raw.version));
        }
        let cells = load_cells(raw.cells)?;
        let gpu_terms = raw
            .gpus
            .into_iter()
            .map(|g| (g.canonical_id, g.efficiency_term))
            .collect();
        Ok(PackV1 {
            version: raw.version,
            generated_at: raw.generated_at,
            fixture: raw.fixture,
            model: raw.model,
            vendor_api_means: raw.vendor_api_means,
            gpu_terms,
            aliases: raw.aliases,
            cells,
            backtest: raw.backtest,
        })
    }

    /// Cv10 MdAPE: the Near interval and the Near hide gate.
    pub fn mdape_cv10(&self) -> Option<f64> {
        self.mdape("cv10")
    }

    /// Leave-one-GPU-out MdAPE: the Rough interval and the Rough hide gate.
    pub fn mdape_logo(&self) -> Option<f64> {
        self.mdape("logo")
    }

    fn mdape(&self, which: &str) -> Option<f64> {
        self.backtest
            .pointer(&format!("/{which}/overall/pred1/mdape"))?
            .as_f64()
    }

    /// Answer a speed query. `spec` is needed only for the Near and Rough paths.
    pub fn query(&self, q: &Query, gate: &Gate, spec: Option<&GpuSpec>) -> Option<AnyEstimate> {
        let api = canon_api(&q.backend);
        let model = model_id(&q.model_family, q.params_b);
        let quant = q.quant.to_uppercase();
        let tokens = tokens_for(q);
        let depth_b = depth_bucket(q.depth);
        let fa = fa_level(q.fa);
        let cid = self.aliases.get(&match_key(&q.gpu));

        let measured = cid.and_then(|cid| {
            pick_cell(
                &self.cells,
                cid,
                &api,
                &model,
                &quant,
                &q.test_kind,
                tokens,
                depth_b,
                q.fa,
            )
        });
        if let Some(cell) = measured {
            return Some(AnyEstimate {
                tps: cell.tps_median,
                low: cell.tps_p25,
                high: cell.tps_p75,
                tier: AnyTier::Measured,
                n: cell.n_rows,
                kind: AnyKind::Spread,
                n_runs: Some(cell.n_rows as u32),
                newest: cell.newest_date.clone(),
                note: None,
            });
        }

        let spec = spec?;
        let seen = cid.and_then(|c| self.gpu_terms.get(c)).copied().flatten();
        let (tier, m, gpu_term) = match seen {
            Some(term) => (AnyTier::Near, self.mdape_cv10()?, term),
            None => (AnyTier::Rough, self.mdape_logo()?, 0.0),
        };
        if m > gate.threshold {
            return None;
        }

        let vendor = spec.vendor.to_lowercase();
        let vam = self.vendor_api_means.get(&format!("{vendor}|{api}"))?;
        let bw = spec.bandwidth_gbs.filter(|b| b.is_finite() && *b > 0.0)?;
        let size_gib = q.model_bytes as f64 / GIB;
        let mut logeff = vam.efficiency_mean.ln()
            + gpu_term
            + self.model.log_size_slope * (size_gib / self.model.reference_size_gib).ln();
        logeff += depth_term(&self.model, depth_b)?;
        logeff += level_term(&self.model, "fa", fa, &self.model.fa)?;
        let tps = logeff.exp() * bw * 1e9 / (size_gib * GIB);

        let interval = 1.0 + m;
        Some(AnyEstimate {
            tps,
            low: tps / interval,
            high: tps * interval,
            tier,
            n: self.model.n_rows,
            kind: AnyKind::Typical,
            n_runs: None,
            newest: None,
            note: Some(format!("physics {} (MdAPE {m:.4})", tier_word(tier))),
        })
    }
}

/// Log-speed offset of a depth bucket. The model carries only some buckets, so a requested bucket
/// that is not there snaps to the nearest one in log scale; the reference bucket counts as available
/// with term 0 and ties go to the lower bucket. Bucket 0 is never snapped.
fn depth_term(model: &ModelV1, depth_b: u32) -> Option<f64> {
    let reference: Option<u32> = model.references.get("depth_b")?.parse().ok();
    if reference == Some(depth_b) {
        return Some(0.0);
    }
    if depth_b == 0 {
        return model.depth.get("0").copied();
    }
    let mut candidates: Vec<(u32, f64)> = model
        .depth
        .iter()
        .filter_map(|(k, v)| k.parse::<u32>().ok().map(|b| (b, *v)))
        .chain(reference.map(|b| (b, 0.0)))
        .filter(|(b, _)| *b > 0)
        .collect();
    candidates.sort_by_key(|(b, _)| *b);
    let want = f64::from(depth_b).ln();
    let mut best: Option<(f64, f64)> = None;
    for (bucket, term) in candidates {
        let dist = (f64::from(bucket).ln() - want).abs();
        if best.is_none_or(|(d, _)| dist < d) {
            best = Some((dist, term));
        }
    }
    best.map(|(_, term)| term)
}

/// Log-speed offset of one categorical level: 0 for the reference, `None` for an unseen level.
fn level_term(
    model: &ModelV1,
    field: &str,
    value: &str,
    terms: &BTreeMap<String, f64>,
) -> Option<f64> {
    if model.references.get(field).map(String::as_str) == Some(value) {
        return Some(0.0);
    }
    terms.get(value).copied()
}

fn tier_word(tier: AnyTier) -> &'static str {
    match tier {
        AnyTier::Near => "near",
        _ => "rough",
    }
}
