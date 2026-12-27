//! Reader for pack v1 with `"formula": "v1.1"`: the architecture-aware physics model.
//! The rules are in `docs/model/pack-schema.md`, section "## v1.1".
//!
//! Answer order:
//! 1. measured cell (as in v1) -> `Measured`;
//! 2. no `GpuSpec` -> `None`;
//! 3. MoE rows (`V11Input::moe`) -> always `Rough`, interval from `moe_mdape`, never gated;
//! 4. dense rows: route `v1.1` when the architecture gives a bytes-per-token, else route `fallback`
//!    (the embedded v1 block). Tier `Near` when the GPU has a v1.1 efficiency term, else `Rough`;
//! 5. the hide gate applies to the chosen MdAPE; a gated answer is `None` and does not fall through.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::any::{AnyEstimate, AnyKind, AnyTier};
use crate::canon::{canon_api, depth_bucket, fa_level, model_id};
use crate::pack::{Cell, PackError, major_of};
use crate::query::{Gate, Query, pick_cell, tokens_for};
use crate::v1::{GIB, GpuSpec, VendorApiMean, load_cells, match_key};

/// The `formula` value that selects this reader.
pub const FORMULA: &str = "v1.1";

/// MoE byte split from the GGUF header: `file_bytes` is the measured quant's file size.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct MoeBytes {
    pub dense_bytes: Option<f64>,
    pub expert_bytes: Option<f64>,
    pub file_bytes: Option<f64>,
}

/// The caller's architecture from the catalog (Python key names). Every field may be absent.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ArchSpec {
    pub num_hidden_layers: Option<f64>,
    pub num_key_value_heads: Option<f64>,
    pub head_dim: Option<f64>,
    pub sliding_window: Option<f64>,
    /// Layer kinds and their counts, e.g. `{"full_attention": 6, "sliding_attention": 30}`.
    pub layer_types_count: Option<BTreeMap<String, f64>>,
    pub num_experts: Option<f64>,
    pub num_experts_per_tok: Option<f64>,
    pub active_params_b: Option<f64>,
    pub params_b: Option<f64>,
    pub hidden_size: Option<f64>,
    pub moe_intermediate_size: Option<f64>,
    pub moe_bytes: Option<MoeBytes>,
}

/// Inputs the v1.1 path needs beyond `Query` (kept out of `Query` so its struct literal stays valid).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct V11Input {
    /// Catalog MoE flag. Rust receives it; no name regex here.
    pub moe: bool,
    pub arch: Option<ArchSpec>,
    /// KV cache types (`f16`, `q8_0`, ...). `None` means f16.
    pub type_k: Option<String>,
    pub type_v: Option<String>,
}

/// The shared v1.1 regression constants.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelV11 {
    pub intercept: f64,
    pub log_size_slope: f64,
    pub moe_multiplier: f64,
    pub reference_size_gib: f64,
    pub references: BTreeMap<String, String>,
    pub fa: BTreeMap<String, f64>,
    /// The embedded v1 model, read from `model.fallback_v1` (the real pack's layout).
    #[serde(default)]
    pub fallback_v1: Option<FallbackV1>,
}

/// The embedded v1 model, used for rows the v1.1 formula cannot price.
#[derive(Debug, Clone, Deserialize)]
pub struct FallbackV1 {
    pub intercept: f64,
    pub log_size_slope: f64,
    pub reference_size_gib: f64,
    pub references: BTreeMap<String, String>,
    #[serde(default)]
    pub depth: BTreeMap<String, f64>,
    #[serde(default)]
    pub fa: BTreeMap<String, f64>,
    /// Log terms, used as stored (no intercept subtraction).
    #[serde(default)]
    pub va: BTreeMap<String, f64>,
    /// v1 per-GPU log terms (separate from the v1.1 terms), seen GPUs only.
    #[serde(default)]
    pub gpu: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct GpuV11 {
    canonical_id: String,
    #[serde(default)]
    efficiency_term: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawV11 {
    version: String,
    #[serde(default)]
    formula: Option<String>,
    #[serde(default)]
    generated_at: Option<String>,
    #[serde(default)]
    fixture: bool,
    model: ModelV11,
    #[serde(default)]
    vendor_api_means: BTreeMap<String, VendorApiMean>,
    #[serde(default)]
    gpus: Vec<GpuV11>,
    #[serde(default)]
    aliases: BTreeMap<String, String>,
    #[serde(default)]
    cells: BTreeMap<String, Vec<serde_json::Value>>,
    #[serde(default)]
    backtest: serde_json::Value,
    #[serde(default)]
    moe_mdape: Option<f64>,
    #[serde(default)]
    catalog_model_ids: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    engine_factors: Option<EngineFactors>,
    #[serde(default)]
    intervals: Option<Intervals>,
}

/// One measured multiplier against the llama.cpp baseline: the median factor and the min and max
/// across the measured models.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Factor {
    pub factor: f64,
    pub min: f64,
    pub max: f64,
}

/// A factor measured at one context depth (`tg` and `tg_drafting` rows).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct DepthFactor {
    pub depth: u32,
    #[serde(flatten)]
    pub measure: Factor,
    #[serde(default)]
    pub n_models: Option<u32>,
}

/// The llama.cpp build and quant the factors are relative to.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EngineBaseline {
    pub engine: String,
    pub version: String,
    pub format: String,
}

/// One other engine measured against the baseline, for the models in `models`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EngineRow {
    /// `one_gpu`, `two_gpus` or `gpu_ram` (a MoE with experts in host RAM).
    pub setup: String,
    /// `dense` or `moe`.
    pub kind: String,
    /// How two cards share the model: `layer` or `tensor`. `None` on one card.
    #[serde(default)]
    pub split: Option<String>,
    pub engine: String,
    pub version: String,
    /// The engine's own weight format (for example `nvfp4`), not a llama.cpp quant name.
    pub format: String,
    /// Model names this row was measured on (`qwen3-14b`).
    pub models: Vec<String>,
    #[serde(default)]
    pub tg: Vec<DepthFactor>,
    #[serde(default)]
    pub pp512: Option<Factor>,
    #[serde(default)]
    pub tg_drafting: Vec<DepthFactor>,
}

/// The optional `engine_factors` block of a v1.1 pack.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EngineFactors {
    pub baseline: EngineBaseline,
    #[serde(default)]
    pub gpu_ids: Vec<String>,
    #[serde(default)]
    pub rows: Vec<EngineRow>,
}

/// The factor at `depth` from measured points: linear between the two nearest measured depths,
/// clamped to the first or last point outside the measured range. `None` when there are no points.
pub fn factor_at(points: &[DepthFactor], depth: u32) -> Option<Factor> {
    let mut pts: Vec<&DepthFactor> = points.iter().collect();
    pts.sort_by_key(|p| p.depth);
    let first = pts.first()?;
    let last = pts.last()?;
    if depth <= first.depth {
        return Some(first.measure);
    }
    if depth >= last.depth {
        return Some(last.measure);
    }
    let i = pts.iter().position(|p| p.depth >= depth)?;
    let (a, b) = (pts[i - 1], pts[i]);
    let t = f64::from(depth - a.depth) / f64::from(b.depth - a.depth);
    let lerp = |x: f64, y: f64| x + (y - x) * t;
    Some(Factor {
        factor: lerp(a.measure.factor, b.measure.factor),
        min: lerp(a.measure.min, b.measure.min),
        max: lerp(a.measure.max, b.measure.max),
    })
}

/// The top-level `intervals` block: a residual band per tier, written by `build_v1_1`.
#[derive(Debug, Clone, Deserialize)]
pub struct Intervals {
    #[serde(default)]
    pub rule: Option<String>,
    pub tiers: BTreeMap<String, IntervalTier>,
}

/// One calibrated residual tier. `q10`/`q90` are quantiles of `ln(actual / predicted)`.
#[derive(Debug, Clone, Deserialize)]
pub struct IntervalTier {
    pub n: u32,
    pub q10: f64,
    pub q25: f64,
    pub q75: f64,
    pub q90: f64,
    #[serde(default)]
    pub coverage80: Option<f64>,
    pub usable: bool,
}

/// A parsed v1.1 pack. Build it with `PackV11::from_slice` or `PackV11::load`.
#[derive(Debug, Clone)]
pub struct PackV11 {
    pub version: String,
    pub generated_at: Option<String>,
    pub fixture: bool,
    pub model: ModelV11,
    /// MdAPE of the MoE rows (top-level `moe_mdape`).
    pub moe_mdape: Option<f64>,
    /// Catalog hf_id to the cell `model_id`s measured for that model (top-level `catalog_model_ids`).
    catalog_model_ids: BTreeMap<String, Vec<String>>,
    /// The optional `engine_factors` block (top-level); `None` for packs without it.
    pub engine_factors: Option<EngineFactors>,
    /// The optional `intervals` block (top-level, v1.1 only); `None` for packs built before T6.
    pub intervals: Option<Intervals>,
    pub fallback: Option<FallbackV1>,
    vendor_api_means: BTreeMap<String, VendorApiMean>,
    /// v1.1 efficiency term per canonical GPU id; `None` for an unseen GPU.
    gpu_terms: BTreeMap<String, Option<f64>>,
    aliases: BTreeMap<String, String>,
    cells: Vec<Cell>,
    backtest: serde_json::Value,
}

/// Bytes per element of a KV cache type. Null or unknown counts as f16.
fn bytes_per_element(t: Option<&str>) -> f64 {
    match t {
        Some("f32") => 4.0,
        Some("f16") | Some("bf16") => 2.0,
        Some("q8_0") => 34.0 / 32.0,
        Some("q5_1") => 24.0 / 32.0,
        Some("q5_0") => 22.0 / 32.0,
        Some("q4_1") => 20.0 / 32.0,
        Some("q4_0") => 18.0 / 32.0,
        Some("iq4_nl") => 18.0 / 32.0,
        _ => 2.0,
    }
}

/// Share of the weights read per token. `None` when no source is complete (fallback).
pub fn active_share(arch: &ArchSpec) -> Option<f64> {
    if arch.num_experts.is_none() {
        return Some(1.0);
    }
    // Same order as Python arch.active_share: moe_bytes first, when complete.
    let split = arch
        .moe_bytes
        .as_ref()
        .and_then(|mb| Some((mb.dense_bytes?, mb.expert_bytes?, mb.file_bytes?)));
    let share = match (split, arch.num_experts_per_tok, arch.num_experts) {
        (Some((dense, expert, file)), Some(k), Some(n)) if k != 0.0 && n != 0.0 && file != 0.0 => {
            Some((dense + expert * k / n) / file)
        }
        _ => None,
    };
    if let Some(share) = share {
        return Some(share.min(1.0));
    }
    if let (Some(active), Some(total)) = (arch.active_params_b, arch.params_b) {
        return Some((active / total).min(1.0));
    }
    let layers = arch.num_hidden_layers?;
    let experts = arch.num_experts?;
    let per_tok = arch.num_experts_per_tok?;
    let hidden = arch.hidden_size?;
    let inter = arch.moe_intermediate_size?;
    let total = arch.params_b?;
    let inactive = layers * (experts - per_tok) * 3.0 * hidden * inter / 1e9;
    Some(((total - inactive) / total).clamp(0.0, 1.0))
}

/// The v1 fallback depth term for a depth bucket. The fallback block carries only some buckets
/// (8192 and 16384 in v1), so a requested bucket that is not there snaps to the nearest one in
/// log scale; the reference bucket counts as available with term 0. Bucket 0 is never snapped.
fn fallback_depth_term(fb: &FallbackV1, depth_b: u32) -> Option<f64> {
    let reference = fb.references.get("depth_b")?.parse::<u32>().ok();
    if depth_b == 0 {
        return if reference == Some(0) {
            Some(0.0)
        } else {
            fb.depth.get("0").copied()
        };
    }
    let mut best: Option<(f64, u32, f64)> = None;
    let candidates = fb
        .depth
        .iter()
        .filter_map(|(k, v)| k.parse::<u32>().ok().map(|b| (b, *v)))
        .chain(reference.map(|b| (b, 0.0)));
    for (bucket, term) in candidates.filter(|(b, _)| *b > 0) {
        let dist = (f64::from(bucket).ln() - f64::from(depth_b).ln()).abs();
        // Ties keep the smaller bucket: the candidates come in ascending order from BTreeMap.
        if best.is_none_or(|(d, _, _)| dist < d) {
            best = Some((dist, bucket, term));
        }
    }
    best.map(|(_, _, term)| term)
}

/// KV cache bytes for `depth` tokens. `None` when a needed field is missing (fallback).
fn kv_bytes(arch: &ArchSpec, depth: f64, type_k: Option<&str>, type_v: Option<&str>) -> Option<f64> {
    let head_dim = arch.head_dim?;
    let kv_heads = arch.num_key_value_heads?;
    let layers = arch.num_hidden_layers?;
    let per_tok_layer = kv_heads * head_dim * (bytes_per_element(type_k) + bytes_per_element(type_v));
    match &arch.layer_types_count {
        None => Some(layers * depth * per_tok_layer),
        Some(kinds) => {
            let mut sum = 0.0;
            for (kind, n) in kinds {
                match kind.as_str() {
                    "full_attention" => sum += n * depth,
                    "sliding_attention" => {
                        sum += n * depth.min(arch.sliding_window.unwrap_or(depth));
                    }
                    _ => {}
                }
            }
            Some(per_tok_layer * sum)
        }
    }
}

/// Bytes per token for one row on the v1.1 route.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Terms {
    bytes_per_token: f64,
}

/// `v11_terms`: the v1.1 route's bytes per token, or `None` for the fallback route.
fn v11_terms(
    arch: Option<&ArchSpec>,
    moe: bool,
    depth: f64,
    size_gib: f64,
    type_k: Option<&str>,
    type_v: Option<&str>,
) -> Option<Terms> {
    if size_gib.is_nan() {
        return None;
    }
    let weights = |share: f64, kv: f64| Terms {
        bytes_per_token: share * size_gib * GIB + kv,
    };
    let Some(arch) = arch else {
        if moe || depth > 0.0 {
            return None;
        }
        return Some(weights(1.0, 0.0));
    };
    let share = active_share(arch)?;
    let kv = if depth > 0.0 {
        kv_bytes(arch, depth, type_k, type_v)?
    } else {
        0.0
    };
    Some(weights(share, kv))
}

impl PackV11 {
    /// Read and parse a v1.1 pack file.
    pub fn load(path: impl AsRef<Path>) -> Result<PackV11, PackError> {
        let bytes = std::fs::read(path)?;
        PackV11::from_slice(&bytes)
    }

    /// Parse a v1.1 pack from JSON bytes. Rejects other majors and other formulas.
    pub fn from_slice(bytes: &[u8]) -> Result<PackV11, PackError> {
        let raw: RawV11 = serde_json::from_slice(bytes)?;
        if major_of(&raw.version) != Some(1) || raw.formula.as_deref() != Some(FORMULA) {
            return Err(PackError::UnsupportedVersion(raw.version));
        }
        let gpu_terms = raw
            .gpus
            .into_iter()
            .map(|g| (g.canonical_id, g.efficiency_term))
            .collect();
        let fallback = raw.model.fallback_v1.clone();
        Ok(PackV11 {
            version: raw.version,
            generated_at: raw.generated_at,
            fixture: raw.fixture,
            model: raw.model,
            moe_mdape: raw.moe_mdape,
            catalog_model_ids: raw.catalog_model_ids,
            engine_factors: raw.engine_factors,
            intervals: raw.intervals,
            fallback,
            vendor_api_means: raw.vendor_api_means,
            gpu_terms,
            aliases: raw.aliases,
            cells: load_cells(raw.cells)?,
            backtest: raw.backtest,
        })
    }

    fn backtest_mdape(&self, window: &str, column: &str) -> Option<f64> {
        self.backtest
            .pointer(&format!("/{window}/all/{column}/mdape"))?
            .as_f64()
    }

    /// Rows behind a backtested MdAPE (`n_predicted`), `None` when absent.
    fn backtest_n(&self, window: &str, column: &str) -> Option<u32> {
        let n = self.backtest.pointer(&format!("/{window}/all/{column}/n_predicted"))?.as_u64()?;
        u32::try_from(n).ok()
    }

    /// The canonical GPU id for a raw GPU name, `None` for an unknown name.
    pub fn gpu_id(&self, raw: &str) -> Option<&str> {
        self.aliases.get(&match_key(raw)).map(String::as_str)
    }

    /// The cell `model_id`s measured for a catalog `hf_id`, tried in order. Empty when the pack
    /// has no mapping for it (or the pack predates `catalog_model_ids`).
    pub fn model_ids_for(&self, hf_id: &str) -> &[String] {
        self.catalog_model_ids.get(hf_id).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Every measured cell in the pack, read-only. A cell's `gpu_config` is a canonical id, or
    /// `"2x <id>"` for a layer-split row.
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// The measured cell for an exact `gpu_config` (e.g. `"2x <id>"`) and the query's model,
    /// quant, test kind, tokens, depth and fa. Same lookup as a measured answer.
    pub fn measured_config(&self, gpu_config: &str, q: &Query) -> Option<&Cell> {
        self.measured_config_for(gpu_config, &model_id(&q.model_family, q.params_b), q)
    }

    /// As `measured_config`, for an explicit cell `model_id` (e.g. one from `model_ids_for`).
    pub fn measured_config_for(&self, gpu_config: &str, model: &str, q: &Query) -> Option<&Cell> {
        pick_cell(
            &self.cells,
            gpu_config,
            &canon_api(&q.backend),
            model,
            &q.quant.to_uppercase(),
            &q.test_kind,
            tokens_for(q),
            depth_bucket(q.depth),
            q.fa,
        )
    }

    /// Physics answer only: the v1.1 (or fallback v1) speed in tok/s, with no measured-cell
    /// lookup and no hide gate. Used to calibrate against measured cells. `None` when the
    /// physics cannot price the row.
    pub fn physics_tps(&self, q: &Query, input: &V11Input, spec: Option<&GpuSpec>) -> Option<f64> {
        let gate = Gate { threshold: f64::INFINITY };
        self.answer(q, input, &gate, spec, false).map(|e| e.tps)
    }

    /// Answer a speed query. `spec` is needed for every non-measured answer.
    pub fn query(
        &self,
        q: &Query,
        input: &V11Input,
        gate: &Gate,
        spec: Option<&GpuSpec>,
    ) -> Option<AnyEstimate> {
        self.answer(q, input, gate, spec, true)
    }

    fn answer(
        &self,
        q: &Query,
        input: &V11Input,
        gate: &Gate,
        spec: Option<&GpuSpec>,
        measured_ok: bool,
    ) -> Option<AnyEstimate> {
        let api = canon_api(&q.backend);
        let model = model_id(&q.model_family, q.params_b);
        let quant = q.quant.to_uppercase();
        let tokens = tokens_for(q);
        let depth_b = depth_bucket(q.depth);
        let fa = fa_level(q.fa);
        let cid = self.gpu_id(&q.gpu);

        let measured = cid.filter(|_| measured_ok).and_then(|cid| {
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
        let bw = spec.bandwidth_gbs.filter(|b| b.is_finite() && *b > 0.0)?;
        let vendor = spec.vendor.to_lowercase();
        let key = format!("{vendor}|{api}");
        let size_gib = q.model_bytes as f64 / GIB;
        let depth = f64::from(q.depth.unwrap_or(0));
        let v11_gpu = cid.and_then(|c| self.gpu_terms.get(c)).copied().flatten();
        let seen = v11_gpu.is_some();

        let terms = v11_terms(
            input.arch.as_ref(),
            input.moe,
            depth,
            size_gib,
            input.type_k.as_deref(),
            input.type_v.as_deref(),
        );
        let (logeff, bytes_per_token, column) = match terms {
            Some(t) => {
                let vam = self.vendor_api_means.get(&key)?;
                let m = &self.model;
                let mut logeff =
                    m.intercept + m.log_size_slope * (size_gib / m.reference_size_gib).ln();
                if fa != m.references.get("fa")?.as_str() {
                    logeff += *m.fa.get(fa)?;
                }
                if input.moe {
                    logeff += m.moe_multiplier.ln();
                }
                // va = ln(efficiency_mean) - intercept; the intercept is already in logeff once.
                logeff += vam.efficiency_mean.ln() - m.intercept;
                logeff += v11_gpu.unwrap_or(0.0);
                (logeff, t.bytes_per_token, "v1_1")
            }
            None => {
                let fb = self.fallback.as_ref()?;
                let va = *fb.va.get(&key)?;
                let depth_term = fallback_depth_term(fb, depth_b)?;
                let fa_term = if fb.references.get("fa")?.as_str() == fa {
                    0.0
                } else {
                    *fb.fa.get(fa)?
                };
                let gpu = cid.and_then(|c| fb.gpu.get(c)).copied().unwrap_or(0.0);
                let logeff = fb.intercept
                    + fb.log_size_slope * (size_gib / fb.reference_size_gib).ln()
                    + depth_term
                    + fa_term
                    + va
                    + gpu;
                (logeff, size_gib * GIB, "v1")
            }
        };
        let tps = logeff.exp() * bw * 1e9 / bytes_per_token;

        let (tier, m, n_runs) = if input.moe {
            (AnyTier::Rough, self.moe_mdape?, None)
        } else if seen {
            (AnyTier::Near, self.backtest_mdape("cv10", column)?, self.backtest_n("cv10", column))
        } else {
            (AnyTier::Rough, self.backtest_mdape("logo", column)?, self.backtest_n("logo", column))
        };
        if !input.moe && m > gate.threshold {
            return None;
        }

        // A usable calibrated tier gives the 80% band; otherwise the MdAPE band (Typical).
        let key = format!(
            "{}_{}",
            if input.moe { "moe" } else if depth > 0.0 { "depth" } else { "dense" },
            if seen { "seen" } else { "unseen" },
        );
        let (low, high, kind, n_runs) = match self.intervals.as_ref().and_then(|iv| iv.tiers.get(&key)) {
            Some(t) if t.usable => (
                tps * t.q10.exp(),
                tps * t.q90.exp(),
                AnyKind::Checked,
                Some(t.n),
            ),
            _ => (tps / (1.0 + m), tps * (1.0 + m), AnyKind::Typical, n_runs),
        };

        let word = if tier == AnyTier::Near { "near" } else { "rough" };
        Some(AnyEstimate {
            tps,
            low,
            high,
            tier,
            n: 0,
            kind,
            n_runs,
            newest: None,
            note: Some(format!("physics {word} (MdAPE {m:.4})")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fallback(reference: &str, depth: &[(&str, f64)]) -> FallbackV1 {
        let depth = depth.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        FallbackV1 {
            intercept: 0.0,
            log_size_slope: 0.0,
            reference_size_gib: 1.0,
            references: BTreeMap::from([("depth_b".to_string(), reference.to_string())]),
            depth,
            fa: BTreeMap::new(),
            va: BTreeMap::new(),
            gpu: BTreeMap::new(),
        }
    }

    #[test]
    fn depth_4096_snaps_to_the_nearest_fallback_bucket() {
        let fb = fallback("0", &[("8192", 0.5), ("16384", 1.5)]);
        // 4096 is one octave from 8192 and two from 16384.
        assert_eq!(fallback_depth_term(&fb, 4096), Some(0.5));
        // 12000 is nearer to 16384 in log scale: ln(12000/8192)=0.38 but ln(16384/12000)=0.31.
        assert_eq!(fallback_depth_term(&fb, 12000), Some(1.5));
        // Buckets the block carries are unchanged.
        assert_eq!(fallback_depth_term(&fb, 16384), Some(1.5));
    }

    #[test]
    fn reference_bucket_counts_as_available_with_term_zero() {
        let fb = fallback("4096", &[("8192", 0.5), ("16384", 1.5)]);
        assert_eq!(fallback_depth_term(&fb, 4096), Some(0.0));
        assert_eq!(fallback_depth_term(&fb, 2048), Some(0.0));
    }

    #[test]
    fn no_depth_needs_the_zero_bucket_and_is_never_snapped() {
        let fb = fallback("0", &[("8192", 0.5)]);
        assert_eq!(fallback_depth_term(&fb, 0), Some(0.0));
        let fb = fallback("8192", &[("0", 0.25)]);
        assert_eq!(fallback_depth_term(&fb, 0), Some(0.25));
    }
}

#[cfg(test)]
mod engine_factor_tests {
    use super::*;

    const BASE: &str = r#""version":"1.1.0","formula":"v1.1","model":{"intercept":0.0,"log_size_slope":0.0,"moe_multiplier":1.0,"reference_size_gib":1.0,"references":{},"fa":{}},"cells":{}"#;

    fn pack(extra: &str) -> PackV11 {
        let json = format!("{{{BASE}{extra}}}");
        PackV11::from_slice(json.as_bytes()).expect("minimal v1.1 pack loads")
    }

    fn point(depth: u32, factor: f64, min: f64, max: f64) -> DepthFactor {
        DepthFactor { depth, measure: Factor { factor, min, max }, n_models: Some(2) }
    }

    #[test]
    fn pack_without_the_key_loads_with_none() {
        assert!(pack("").engine_factors.is_none());
    }

    #[test]
    fn pack_with_the_key_parses_rows_and_baseline() {
        let p = pack(
            r#","engine_factors":{"baseline":{"engine":"llama.cpp","version":"b13335","format":"q4_k_m"},"gpu_ids":["g1"],"rows":[{"setup": "one_gpu", "kind": "dense", "engine": "vLLM","version":"0.35.0","format":"nvfp4","models":["qwen3-14b"],"tg":[{"depth":0,"factor":0.9,"min":0.8,"max":1.0,"n_models":2},{"depth":8192,"factor":0.7,"min":0.6,"max":0.8,"n_models":2}],"pp512":{"factor":1.5,"min":1.2,"max":1.8,"n_models":2}}]}"#,
        );
        let ef = p.engine_factors.expect("block parsed");
        assert_eq!(ef.baseline.version, "b13335");
        assert_eq!(ef.rows.len(), 1);
        assert_eq!(ef.rows[0].tg.len(), 2);
        assert!(ef.rows[0].tg_drafting.is_empty());
        assert!(ef.rows[0].pp512.is_some());
        assert_eq!(ef.rows[0].models, ["qwen3-14b"]);
    }

    #[test]
    fn factor_interpolates_linearly_and_clamps_at_the_ends() {
        let pts = vec![point(8192, 0.7, 0.6, 0.8), point(0, 0.9, 0.8, 1.0)];
        let mid = factor_at(&pts, 4096).unwrap();
        assert!((mid.factor - 0.8).abs() < 1e-12);
        assert!((mid.min - 0.7).abs() < 1e-12);
        assert!((mid.max - 0.9).abs() < 1e-12);
        let quarter = factor_at(&pts, 2048).unwrap();
        assert!((quarter.factor - 0.85).abs() < 1e-12);
        assert_eq!(factor_at(&pts, 0).unwrap().factor, 0.9);
        assert_eq!(factor_at(&pts, 99999).unwrap().factor, 0.7);
        assert_eq!(factor_at(&[], 0), None);
    }
}
