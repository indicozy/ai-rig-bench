//! Ranked list of runnable models for one detected rig.
//!
//! Inputs: the catalog (`models.json`), the GPU catalog (`gpus.json`), the rig-predict fit
//! maths, and the rig-pack speed pack. One entry per model: the largest quant that fits fully
//! on the GPUs at >= 8k recommended context, else the largest quant that fits as a partial
//! offload. Speeds are prose (tg) only; json and code are unknown until there is data.

use rig_pack::canon::{canon_api, model_id};
use rig_pack::pack::Cell;
use rig_pack::{AnyKind, AnyPack, AnyTier, ArchSpec, Gate, GpuSpec, MoeBytes, PackV11, Query, V11Input, canon_gpu};
use rig_predict::{
    DEFAULT_OFFLOAD_EFFICIENCY, Device, FitOptions, FitResult, Host, Mode as PMode, ModelArch,
    ModelFile, SpeedMode, fit, kv_bytes, rough_decode, scale_reference,
};
use rig_types::{
    Alternative, Artifact, ArtifactFile, Basis, ContextWindow, EngineSpeed, Interval, ListEntry, Mode, Rig, RangeKind, Speed, SpeedFigure,
    Tier, VramBreakdown,
};
use serde_json::Value;

pub mod adjust;
pub use adjust::rig_notes;

/// Recommended context below this is not offered as a fully-on-GPU pick.
pub const RECOMMENDED_MIN_CTX: u32 = 8192;
/// Layer-split speed is the single-GPU speed times this factor.
pub const LAYER_SPLIT_FACTOR: f64 = 0.9;
const ENGINE: &str = "llama.cpp";
/// Roofline: decode cannot read the bytes of one token faster than this share of the bandwidth.
/// Applied to every pack and rough estimate. Measured: Qwen3-8B Q4_K_M (file 5.03 GB) on one
/// RTX 5060 Ti (448 GB/s) decodes at 76.7 tok/s. The old 0.85 x file-bytes cap (75.7) sat below
/// that, because the file overstates the bytes read per token: the token-embedding table is
/// indexed, not streamed. The clamp is now 1.0 x bandwidth / bytes per token (see `bytes_per_token`).
pub const ROOFLINE_SHARE: f64 = 1.0;
/// Rough MoE decode efficiency (routing overhead) for packs without a MoE term (v0, v1).
/// A v1.1 pack answers MoE rows itself, so this does not apply to it.
pub const MOE_EFFICIENCY: f64 = 0.45;

#[derive(Debug, Clone, PartialEq)]
pub struct ListOpts {
    /// Entries at or above this prose speed sort before the rest.
    pub min_tps: f32,
    pub fit: FitOptions,
}

impl Default for ListOpts {
    fn default() -> Self {
        Self { min_tps: 10.0, fit: FitOptions::default() }
    }
}

/// Build the ranked list. `pack = None` leaves only rough (bandwidth) or unknown speeds.
pub fn build_list(
    rig: &Rig,
    models: &Value,
    gpus: &Value,
    pack: Option<&AnyPack>,
    opts: &ListOpts,
) -> Vec<ListEntry> {
    let catalog: Vec<Option<CatalogGpu>> =
        rig.gpus.iter().map(|g| gpu_entry_vendor(&g.name, g.vram_mb, g.vendor.as_deref(), gpus)).collect();
    let bws: Vec<Option<f64>> = catalog.iter().map(|c| c.as_ref().map(|c| c.bandwidth_gbs)).collect();
    let specs: Vec<Option<GpuSpec>> = rig
        .gpus
        .iter()
        .zip(&catalog)
        .map(|(g, c)| {
            c.as_ref().map(|c| GpuSpec {
                name: g.name.clone(),
                vendor: c.vendor.clone(),
                bandwidth_gbs: Some(c.bandwidth_gbs),
            })
        })
        .collect();
    let devices: Vec<Device> = rig
        .gpus
        .iter()
        .zip(&bws)
        .map(|(g, bw)| Device {
            name: g.name.clone(),
            vram_mb: u64::from(g.vram_mb),
            bandwidth_gbs: bw.unwrap_or(0.0),
            drives_display: g.drives_display,
        })
        .collect();
    let host = Host {
        ram_gb: f64::from(rig.ram_gb),
        // A probed RAM read rate beats the MT/s formula, which assumes ideal dual-channel DDR.
        ram_bandwidth_gbs: rig.measured.as_ref().map(|m| f64::from(m.ram_read_gbs)).or_else(|| adjust::ram_bandwidth_gbs(rig)),
    };
    let factor_archs = engine_factor_archs(pack, gpus);
    let factors_apply: Vec<bool> =
        catalog.iter().map(|c| c.as_ref().and_then(|c| c.arch.as_ref()).is_some_and(|a| factor_archs.contains(a))).collect();
    let env = Env { rig, bws: &bws, specs: &specs, factors_apply: &factors_apply, host: &host, pack };

    let mut out = Vec::new();
    for m in models.get("models").and_then(Value::as_array).into_iter().flatten() {
        let Ok(arch) = ModelArch::from_catalog_json(m) else { continue };
        let input = v11_input(m);
        let Some(gguf) = m.get("gguf") else { continue };
        let Some(quants) = gguf.get("quants").and_then(Value::as_object) else { continue };

        let mut cands: Vec<Cand> = Vec::new();
        for (qname, qv) in quants {
            let (Some(bytes), Some(file)) = (
                qv.get("bytes").and_then(Value::as_u64),
                qv.get("file").and_then(Value::as_str),
            ) else {
                continue;
            };
            let Some(files) = quant_files(qv, file, bytes) else { continue };
            let file_model = ModelFile { quant: qname.clone(), bytes };
            // Fit results come in mode order (one_gpu, layer_split, partial_offload, cpu).
            let results: Vec<FitResult> = fit(&arch, &file_model, &devices, &host, &opts.fit)
                .into_iter()
                .filter(|r| r.mode != PMode::Cpu)
                .collect();
            if !results.is_empty() {
                cands.push(Cand { quant: qname.clone(), file: file.to_string(), bytes, files, results });
            }
        }
        let catalog_has_preferred = quants.keys().any(|q| in_preferred_range(q));
        let Some((ci, ri)) = choose(&cands, catalog_has_preferred) else { continue };
        let chosen = cands[ci].pick(ri);
        let alternatives: Vec<Alternative> = cands
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != ci)
            .map(|(_, c)| alternative(c, arch.layers))
            .collect();
        let mut entry = make_entry(&env, &arch, &input, m, &chosen, alternatives);
        entry.engines = engine_speeds(&env, &arch, &input, m, &cands, &chosen);
        out.push(entry);
    }

    out.sort_by(|a, b| {
        let fast = |e: &ListEntry| e.speed.prose.tok_s.is_some_and(|t| t >= opts.min_tps);
        fast(b)
            .cmp(&fast(a))
            .then(b.params.total_cmp(&a.params))
            .then(b.file_size_gb.total_cmp(&a.file_size_gb))
    });
    out
}

struct Env<'a> {
    rig: &'a Rig,
    /// Bandwidth per `rig.gpus` index; `None` when the GPU is not in the catalog.
    bws: &'a [Option<f64>],
    /// Pack v1 spec per `rig.gpus` index; `None` when the GPU is not in the catalog.
    specs: &'a [Option<GpuSpec>],
    /// Per `rig.gpus` index: the GPU has the same chip generation as a card the engine factors were measured on.
    factors_apply: &'a [bool],
    host: &'a Host,
    pack: Option<&'a AnyPack>,
}

struct Pick {
    quant: String,
    file: String,
    bytes: u64,
    files: Vec<ArtifactFile>,
    result: FitResult,
}

/// The pinned files of one catalog quant: its `files` array (one item per shard), or else the
/// single `file` with its `sha256`. `None` when a shard entry is malformed, so that the quant is
/// skipped rather than planned with a missing shard.
fn quant_files(qv: &Value, file: &str, bytes: u64) -> Option<Vec<ArtifactFile>> {
    match qv.get("files").and_then(Value::as_array) {
        Some(items) if !items.is_empty() => items
            .iter()
            .map(|f| {
                Some(ArtifactFile {
                    file: f.get("file")?.as_str()?.to_string(),
                    bytes: f.get("bytes")?.as_u64()?,
                    sha256: f.get("sha256")?.as_str()?.to_string(),
                })
            })
            .collect(),
        _ => Some(vec![ArtifactFile {
            file: file.to_string(),
            bytes,
            sha256: qv.get("sha256").and_then(Value::as_str).unwrap_or_default().to_string(),
        }]),
    }
}

/// One quant of a model that fits the rig, with its fit results (one per GPU mode, best first).
struct Cand {
    quant: String,
    file: String,
    bytes: u64,
    files: Vec<ArtifactFile>,
    results: Vec<FitResult>,
}

impl Cand {
    fn pick(&self, ri: usize) -> Pick {
        Pick {
            quant: self.quant.clone(),
            file: self.file.clone(),
            bytes: self.bytes,
            files: self.files.clone(),
            result: self.results[ri].clone(),
        }
    }
}

/// Quants from lowest to highest quality (approximate ordering; unknown names rank 0).
const QUANT_ORDER: [&str; 20] = [
    "Q2_K", "IQ2_M", "IQ3_XXS", "IQ3_XS", "Q3_K_S", "IQ3_M", "Q3_K_M", "Q3_K_L", "IQ4_XS", "IQ4_NL",
    "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_0", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "BF16", "F16",
];

/// Quality rank of a quant name: its place in `QUANT_ORDER`, 0 when unknown.
pub fn quant_rank(quant: &str) -> usize {
    QUANT_ORDER
        .iter()
        .position(|q| q.eq_ignore_ascii_case(quant))
        .map_or(0, |i| i + 1)
}

/// Floor for the preferred quant of a mode, and the fallback when nothing reaches it.
const PREFERRED_FLOOR: &str = "Q4_K_M";
const FALLBACK_FLOOR: &str = "Q3_K_M";

/// The model name without its owner: `Qwen/Qwen3-14B` gives `Qwen3-14B`.
pub fn short_name(hf_id: &str) -> &str {
    hf_id.rsplit('/').next().unwrap_or(hf_id)
}

/// Ceiling for the preferred quant. Q8_0 is barely better than Q6_K in quality but about 25%
/// bigger and slower, so it is never the default while the model has a quant in
/// [`PREFERRED_FLOOR`, `PREFERRED_CEILING`] in the catalog. It stays an alternative.
const PREFERRED_CEILING: &str = "Q6_K";

/// Whether a catalog quant lies in the preferred range [Q4_K_M, Q6_K].
pub fn in_preferred_range(quant: &str) -> bool {
    let rank = quant_rank(quant);
    rank >= quant_rank(PREFERRED_FLOOR) && rank <= quant_rank(PREFERRED_CEILING)
}

/// The pick. Within a mode, the largest quant in `floor..=ceiling` whose best fit at recommended
/// context >= 8k is in that mode. Returns (candidate index, index into its results).
fn best_in_mode(cands: &[Cand], mode: PMode, floor: usize, ceiling: usize) -> Option<(usize, usize)> {
    cands
        .iter()
        .enumerate()
        .filter(|(_, c)| (floor..=ceiling).contains(&quant_rank(&c.quant)))
        .filter_map(|(ci, c)| {
            let ri = c.results.iter().position(|r| r.mode == mode && r.recommended_ctx >= RECOMMENDED_MIN_CTX)?;
            Some((ci, ri))
        })
        .max_by_key(|&(ci, _)| cands[ci].bytes)
}

/// The pick: the best mode (one_gpu, layer_split, partial_offload) in which a quant in
/// [Q4_K_M, Q6_K] fits with recommended context >= 8k, then the largest such quant in that mode.
/// Q3_K_M (the fallback floor) is used only when no quant at or above Q4_K_M fits in any of those
/// modes. Q8_0, F16 and BF16 are the default only when the catalog has no quant in the preferred
/// range (`catalog_has_preferred` false); otherwise they are alternatives only.
/// Last resort: the largest partial offload at any context, under the same ceiling.
/// Returns (candidate index, index into its results).
fn choose(cands: &[Cand], catalog_has_preferred: bool) -> Option<(usize, usize)> {
    const MODES: [PMode; 3] = [PMode::OneGpu, PMode::LayerSplit, PMode::PartialOffload];
    let ceiling = if catalog_has_preferred { quant_rank(PREFERRED_CEILING) } else { usize::MAX };
    for floor in [quant_rank(PREFERRED_FLOOR), quant_rank(FALLBACK_FLOOR)] {
        for mode in MODES {
            if let Some(pick) = best_in_mode(cands, mode, floor, ceiling) {
                return Some(pick);
            }
        }
    }
    cands
        .iter()
        .enumerate()
        .filter(|(_, c)| quant_rank(&c.quant) <= ceiling)
        .filter_map(|(ci, c)| {
            let ri = c.results.iter().position(|r| r.mode == PMode::PartialOffload)?;
            Some((ci, ri))
        })
        .max_by_key(|&(ci, _)| cands[ci].bytes)
}

/// The other quant as an alternative: its best mode (the first result), with a one-line prose.
fn alternative(c: &Cand, layers: u32) -> Alternative {
    let r = &c.results[0];
    let ctx = r.recommended_ctx;
    let prose = match r.mode {
        PMode::OneGpu => format!("fits one GPU at {ctx} context"),
        PMode::LayerSplit => format!("split across GPUs at {ctx} context"),
        _ => format!("{} of {layers} layers on GPU, rest in RAM", r.gpu_layers),
    };
    Alternative {
        quant: c.quant.clone(),
        file_gb: c.bytes as f32 / 1e9,
        mode: to_mode(r.mode),
        ctx_recommended: ctx,
        prose,
    }
}

/// Speed of one configuration before any mode scaling.
#[derive(Debug, Clone)]
struct Calc {
    tok_s: f32,
    tier: Tier,
    interval: Option<Interval>,
    newest: Option<String>,
    source: String,
    /// How `interval` was obtained.
    kind: RangeKind,
    /// Runs behind the figure, when known.
    n_runs: Option<u32>,
    /// Machines behind a measured figure, when known.
    n_machines: Option<u32>,
}

/// Maps the pack's band kind to the shared `RangeKind`.
fn range_kind(k: AnyKind) -> RangeKind {
    match k {
        AnyKind::Guess => RangeKind::Guess,
        AnyKind::Typical => RangeKind::Typical,
        AnyKind::Checked => RangeKind::Checked,
        AnyKind::Spread => RangeKind::Spread,
        AnyKind::Own => RangeKind::Own,
    }
}

/// The v1.1 pack's inputs for one catalog model: its config as `ArchSpec` (catalog key names),
/// `moe` from `num_experts > 1`, and f16 KV (`type_k`, `type_v` None).
pub fn v11_input(m: &Value) -> V11Input {
    let top = |k: &str| m.get(k).and_then(Value::as_f64);
    let extra = m.get("extra");
    let extra_f = |k: &str| extra.and_then(|e| e.get(k)).and_then(Value::as_f64);
    let layer_types_count = extra
        .and_then(|e| e.get("layer_types_count"))
        .and_then(Value::as_object)
        .map(|o| o.iter().filter_map(|(k, v)| v.as_f64().map(|n| (k.clone(), n))).collect::<std::collections::BTreeMap<_, _>>());
    let num_experts = top("num_experts");
    let arch = ArchSpec {
        num_hidden_layers: top("num_hidden_layers"),
        num_key_value_heads: top("num_key_value_heads"),
        head_dim: top("head_dim"),
        sliding_window: top("sliding_window"),
        layer_types_count,
        num_experts,
        num_experts_per_tok: top("num_experts_per_tok"),
        active_params_b: top("active_params_b"),
        params_b: top("params_b"),
        hidden_size: top("hidden_size"),
        moe_intermediate_size: extra_f("moe_intermediate_size"),
        moe_bytes: moe_bytes_from_catalog(m),
    };
    V11Input { moe: num_experts.is_some_and(|n| n > 1.0), arch: Some(arch), type_k: None, type_v: None }
}

/// Catalog `moe_bytes` is `{quant, dense_bytes, expert_bytes}` (Python `_arch_from_catalog`).
/// `file_bytes` is the measured quant's file size from `gguf.quants[quant].bytes`; without it the
/// v1.1 active share is unavailable, so it is filled here, as Python does. `None` when the quant
/// has no byte size.
fn moe_bytes_from_catalog(m: &Value) -> Option<MoeBytes> {
    let mb = m.get("moe_bytes")?;
    let quant = mb.get("quant")?.as_str()?;
    let file_bytes = m.get("gguf")?.get("quants")?.get(quant)?.get("bytes")?.as_f64()?;
    let mut parsed: MoeBytes = serde_json::from_value(mb.clone()).ok()?;
    parsed.file_bytes = Some(file_bytes);
    Some(parsed)
}

fn make_entry(
    env: &Env,
    arch: &ModelArch,
    input: &V11Input,
    m: &Value,
    pick: &Pick,
    alternatives: Vec<Alternative>,
) -> ListEntry {
    let hf_id = m.get("hf_id").and_then(Value::as_str).unwrap_or_default();
    let repo = m.get("gguf").and_then(|g| g.get("repo")).and_then(Value::as_str).map(String::from);
    let revision = m.get("gguf").and_then(|g| g.get("revision")).and_then(Value::as_str).map(String::from);
    let r = &pick.result;
    // Speed queries use the context depth the entry recommends at half way (pack depth bucket).
    let depth = r.recommended_ctx / 2;
    let first_gpu = r.placements.iter().map(|p| p.device.as_str()).find(|d| *d != "host RAM");
    let speed_calc = config_speed(env, arch, input, m, pick, depth);

    let speed_figure = match &speed_calc {
        Some(c) => SpeedFigure {
            tok_s: Some(c.tok_s),
            tier: c.tier,
            interval: c.interval,
            n_machines: c.n_machines,
            newest: c.newest.clone(),
            range_kind: c.kind,
            n_runs: c.n_runs,
        },
        None => unknown(),
    };
    let source = match &speed_calc {
        Some(c) => c.source.clone(),
        None => "speed: unknown (no pack hit, no bandwidth)".to_string(),
    };

    let mode = to_mode(r.mode);
    let gpu_label = first_gpu.unwrap_or("GPU");
    let why = match r.mode {
        PMode::OneGpu => format!(
            "Fits entirely on {gpu_label} at {} context.",
            r.recommended_ctx
        ),
        PMode::LayerSplit => format!(
            "Split across {} GPUs by free VRAM, all {} layers on GPU at {} context.",
            gpu_cards(r),
            arch.layers,
            r.recommended_ctx
        ),
        PMode::PartialOffload => format!(
            "{} of {} layers on GPU, the rest in system RAM, so decode is limited by RAM bandwidth.",
            r.gpu_layers, arch.layers
        ),
        PMode::Cpu => "Runs on CPU only.".to_string(),
    };

    let mut vram = VramBreakdown { weights_mb: 0, kv_mb: 0, overhead_mb: 0 };
    let mut vram_per_gpu = Vec::new();
    for p in r.placements.iter().filter(|p| p.device != "host RAM") {
        let b = VramBreakdown {
            weights_mb: to_mb(p.weights_mb),
            kv_mb: to_mb(p.kv_mb),
            overhead_mb: to_mb(p.overhead_mb),
        };
        vram.weights_mb += b.weights_mb;
        vram.kv_mb += b.kv_mb;
        vram.overhead_mb += b.overhead_mb;
        vram_per_gpu.push(b);
    }

    let used: Vec<&str> = r.placements.iter().map(|p| p.device.as_str()).filter(|d| *d != "host RAM").collect();
    let mut entry = ListEntry {
        model: short_name(hf_id).to_string(),
        hf_id: hf_id.to_string(),
        params: arch.params_b as f32,
        quant: pick.quant.clone(),
        file_size_gb: pick.bytes as f32 / 1e9,
        context: ContextWindow { max: r.max_ctx, recommended: r.recommended_ctx },
        mode,
        engine: ENGINE.to_string(),
        speed: Speed { prose: speed_figure, json: unknown(), code: unknown() },
        basis: match r.basis {
            rig_predict::Basis::Calibrated => Basis::Calibrated,
            rig_predict::Basis::Calculated => Basis::Calculated,
        },
        vram,
        vram_per_gpu,
        why: Some(why),
        alternatives,
        engines: Vec::new(),
        sources: vec![format!("https://huggingface.co/{hf_id}"), source],
        artifact: Some(Artifact {
            repo,
            file: Some(pick.file.clone()),
            // The single-file hash; a sharded quant has one hash per shard in `files` instead.
            sha256: match pick.files.as_slice() {
                [only] if !only.sha256.is_empty() => Some(only.sha256.clone()),
                _ => None,
            },
            ollama_tag: None,
            revision,
            files: pick.files.clone(),
        }),
        placeholder: false,
        adjustments: Vec::new(),
    };
    adjust::adjust_entry(env.rig, &mut entry, &used, mode);
    entry
}

/// What one speed estimate needs to know about the model file.
struct Load<'a> {
    arch: &'a ModelArch,
    family: &'a str,
    quant: &'a str,
    /// File size in bytes: the pack regression's size input.
    file_bytes: u64,
    /// Weights read per token: the file for dense, the active share for MoE.
    weight_bytes: u64,
    /// `weight_bytes` plus the KV cache at `depth`: the roofline input.
    bytes_read: u64,
    depth: u32,
    /// The v1.1 pack inputs: MoE flag and architecture.
    input: &'a V11Input,
    /// The catalog's `gguf.quants` file sizes, upper-cased quant name to bytes.
    quant_bytes: &'a [(String, u64)],
    /// Pack cell `model_id`s for this model, tried in order (never empty).
    model_ids: &'a [String],
}

/// The cell `model_id`s for a catalog model: the pack's `catalog_model_ids` for its `hf_id`. The
/// built family-params id is the fallback only when the pack has no mapping.
fn pack_model_ids(env: &Env, hf_id: &str, family: &str, arch: &ModelArch) -> Vec<String> {
    let mapped = match env.pack {
        Some(AnyPack::V11(p)) => p.model_ids_for(hf_id).to_vec(),
        _ => Vec::new(),
    };
    if mapped.is_empty() {
        vec![model_id(&family.to_lowercase(), arch.params_b)]
    } else {
        mapped
    }
}

/// The measured cell for a config under the first of `model_ids` that has one.
fn measured_cell<'p>(p: &'p PackV11, config: &str, q: &Query, model_ids: &[String]) -> Option<&'p Cell> {
    model_ids.iter().find_map(|id| p.measured_config_for(config, id, q))
}

/// Calibration: a query with no measured cell is scaled by the median ratio of measured to
/// physics over the same model on the same GPU (or the same `2x` split config), at other quants
/// and depths. Output = physics(q) x r, r clamped to `CALIBRATION_CLAMP`, interval +-`CALIBRATION_BAND`.
pub const CALIBRATION_MAX_QUANT_STEPS: usize = 2;
pub const CALIBRATION_CLAMP: (f64, f64) = (0.5, 2.5);
pub const CALIBRATION_BAND: f64 = 0.10;

/// Reports a public cell needs before an implausible ratio is believed.
pub const CALIBRATION_MIN_REPORTS: u64 = 3;

/// False for a thinly reported public cell whose ratio to physics is outside `CALIBRATION_CLAMP`: most likely
/// a run that spilled into RAM (RX 7900 XTX, gemma-3-27b Q6_K: 7 tok/s). The project's own runs
/// (`data/seed/...`) and cells with `CALIBRATION_MIN_REPORTS` reports always count.
fn plausible(c: &Cell, ratio: f64) -> bool {
    c.n_comments >= CALIBRATION_MIN_REPORTS
        || c.sources.iter().any(|s| s.starts_with("data/seed/"))
        || (CALIBRATION_CLAMP.0..=CALIBRATION_CLAMP.1).contains(&ratio)
}

/// A calibrated answer: tok/s, the number of cells used, and the clamped median ratio.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibrated {
    pub tps: f64,
    pub n: usize,
    pub r: f64,
}

fn fa_of(cell: &Cell) -> Option<bool> {
    match cell.fa.as_str() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

fn median(mut xs: Vec<f64>) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    let mid = xs.len() / 2;
    Some(if xs.len() % 2 == 1 { xs[mid] } else { (xs[mid - 1] + xs[mid]) / 2.0 })
}

/// Calibrate one query against the pack's measured cells. `config` is the cell `gpu_config`
/// (canonical id, or `2x <id>` for a split), `factor` is 1.0 for a single card and
/// `LAYER_SPLIT_FACTOR` for a split. `q` is the target (quant, file bytes, depth, `gpu` = the card).
/// Cells are the same model, backend and tg test at 128 tokens; when some lie within
/// `CALIBRATION_MAX_QUANT_STEPS` quant steps only those are used. `None` when no cell can be priced.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_v11(
    pack: &PackV11,
    config: &str,
    q: &Query,
    input: &V11Input,
    spec: Option<&GpuSpec>,
    factor: f64,
    quant_bytes: &[(String, u64)],
    model_ids: &[String],
) -> Option<Calibrated> {
    let api = canon_api(&q.backend);
    let built = [model_id(&q.model_family, q.params_b)];
    let ids: &[String] = if model_ids.is_empty() { &built } else { model_ids };
    let tokens = q.tokens.unwrap_or(128);
    // The first id with any matching cell wins.
    let cells: Vec<&Cell> = ids
        .iter()
        .map(|model| {
            pack.cells()
                .iter()
                .filter(|c| {
                    c.gpu_config == config
                        && c.api == api
                        && c.model_id == *model
                        && c.test_kind == q.test_kind
                        && c.tokens == tokens
                })
                .collect::<Vec<&Cell>>()
        })
        .find(|v| !v.is_empty())
        .unwrap_or_default();
    let want = quant_rank(&q.quant);
    let near: Vec<&Cell> = cells
        .iter()
        .copied()
        .filter(|c| quant_rank(&c.quant).abs_diff(want) <= CALIBRATION_MAX_QUANT_STEPS)
        .collect();
    let used = if near.is_empty() { cells } else { near };
    let ratios: Vec<f64> = used
        .into_iter()
        .filter_map(|c| {
            let bytes = quant_bytes.iter().find(|(k, _)| k.eq_ignore_ascii_case(&c.quant))?.1;
            let cq = Query {
                quant: c.quant.clone(),
                model_bytes: bytes,
                depth: Some(c.depth_b),
                fa: fa_of(c),
                ..q.clone()
            };
            let p = pack.physics_tps(&cq, input, spec)? * factor;
            (p > 0.0).then(|| c.tps_median / p).filter(|&ratio| plausible(c, ratio))
        })
        .collect();
    let n = ratios.len();
    let (lo, hi) = CALIBRATION_CLAMP;
    let r = median(ratios)?.clamp(lo, hi);
    let physics = pack.physics_tps(q, input, spec)? * factor;
    Some(Calibrated { tps: physics * r, n, r })
}

/// File bytes scaled to the weights read per token: the rig-pack v1.1 active share (the same one
/// the pack's physics uses). The whole file when the share is unknown or the model is dense.
fn active_share_bytes(input: &V11Input, file_bytes: u64) -> u64 {
    let share = input.arch.as_ref().and_then(rig_pack::v11::active_share).unwrap_or(1.0);
    (file_bytes as f64 * share) as u64
}

/// Bytes read per decoded token, the roofline input. With the catalog `vocab_size`, the token
/// embedding table is taken out of the file (it is indexed, not streamed) before the MoE active
/// share, and the KV cache at the query depth is added. Its bytes per weight are the file's
/// average (file bytes / params). Without `vocab_size`, the whole file.
fn bytes_per_token(arch: &ModelArch, input: &V11Input, file_bytes: u64, vocab: Option<u64>, kv: u64) -> u64 {
    let Some(vocab) = vocab else { return file_bytes };
    if arch.params_b <= 0.0 {
        return file_bytes;
    }
    let bytes_per_weight = file_bytes as f64 / (arch.params_b * 1e9);
    let embed = vocab as f64 * f64::from(arch.hidden) * bytes_per_weight;
    active_share_bytes(input, file_bytes.saturating_sub(embed as u64)) + kv
}

fn bw_by_name(env: &Env, name: &str) -> Option<f64> {
    env.rig.gpus.iter().position(|g| g.name == name).and_then(|i| env.bws[i])
}

fn spec_by_name<'a>(env: &'a Env, name: &str) -> Option<&'a GpuSpec> {
    env.rig.gpus.iter().position(|g| g.name == name).and_then(|i| env.specs[i].as_ref())
}

/// Estimated decode speeds on other engines, from the pack's `engine_factors`. The rows must match the entry's setup
/// (one GPU, two GPUs, GPU plus RAM for a MoE) and kind (dense or MoE), and every GPU must be of the same chip
/// generation as the measured card. The base is the llama.cpp prediction for the model's Q4_K_M file in the same mode at
/// the entry's depth; each row scales it by its factor at that depth. Sorted fastest first. Empty otherwise.
fn engine_speeds(env: &Env, arch: &ModelArch, input: &V11Input, m: &Value, cands: &[Cand], chosen: &Pick) -> Vec<EngineSpeed> {
    let Some(AnyPack::V11(p)) = env.pack else { return Vec::new() };
    let Some(ef) = p.engine_factors.as_ref() else { return Vec::new() };
    let r = &chosen.result;
    let setup = match (r.mode, gpu_cards(r)) {
        (PMode::OneGpu, 1) => "one_gpu",
        (PMode::LayerSplit, 2) => "two_gpus",
        // The factor was measured with about a third of the model in RAM: no use when most of it is there.
        (PMode::PartialOffload, 1) if r.gpu_layers * 2 >= arch.layers => "gpu_ram",
        _ => return Vec::new(),
    };
    let same_generation = |d: &str| env.rig.gpus.iter().position(|g| g.name == d).is_some_and(|i| env.factors_apply[i]);
    if !r.placements.iter().filter(|p| p.device != "host RAM").all(|p| same_generation(&p.device)) {
        return Vec::new();
    }
    let kind = if input.moe { "moe" } else { "dense" };
    let Some(q4) = cands.iter().find(|c| c.quant.eq_ignore_ascii_case("Q4_K_M")) else { return Vec::new() };
    let Some(ri) = q4.results.iter().position(|q| q.mode == r.mode && gpu_cards(q) == gpu_cards(r)) else { return Vec::new() };
    let depth = r.recommended_ctx / 2;
    let Some(base) = config_speed(env, arch, input, m, &q4.pick(ri), depth) else { return Vec::new() };
    let base_tps = f64::from(base.tok_s);
    let mut out: Vec<EngineSpeed> = ef
        .rows
        .iter()
        .filter(|row| row.setup == setup && row.kind == kind)
        .filter_map(|row| {
            let tg = rig_pack::v11::factor_at(&row.tg, depth)?;
            let (low, high) = match base.interval {
                Some(i) => (Some((f64::from(i.low) * tg.min) as f32), Some((f64::from(i.high) * tg.max) as f32)),
                None => (None, None),
            };
            let drafting_tps = rig_pack::v11::factor_at(&row.tg_drafting, depth).map(|d| (base_tps * d.factor) as f32);
            Some(EngineSpeed {
                engine: row.engine.clone(),
                version: row.version.clone(),
                format: row.format.clone(),
                split: row.split.clone(),
                tps: (base_tps * tg.factor) as f32,
                low,
                high,
                drafting_tps,
            })
        })
        .collect();
    out.sort_by(|a, b| b.tps.total_cmp(&a.tps));
    out
}

fn gpu_cards(r: &FitResult) -> usize {
    r.placements.iter().filter(|p| p.device != "host RAM").count()
}

/// The llama.cpp prose speed of one catalog pick in its fitted mode, at `depth`.
fn config_speed(env: &Env, arch: &ModelArch, input: &V11Input, m: &Value, pick: &Pick, depth: u32) -> Option<Calc> {
    let hf_id = m.get("hf_id").and_then(Value::as_str).unwrap_or_default();
    let family = m.get("family").and_then(Value::as_str).unwrap_or_default();
    let vocab = m.get("vocab_size").and_then(Value::as_u64);
    let r = &pick.result;
    let weight_bytes = active_share_bytes(input, pick.bytes);
    let kv = kv_bytes(arch, depth, FitOptions::default().kv_type);
    let bytes_read = bytes_per_token(arch, input, pick.bytes, vocab, kv);
    let model_ids = pack_model_ids(env, hf_id, family, arch);
    let quant_bytes: Vec<(String, u64)> = m
        .get("gguf")
        .and_then(|g| g.get("quants"))
        .and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter_map(|(k, v)| Some((k.to_uppercase(), v.get("bytes")?.as_u64()?)))
                .collect()
        })
        .unwrap_or_default();
    let load = Load {
        arch,
        family,
        quant: &pick.quant,
        file_bytes: pick.bytes,
        weight_bytes,
        bytes_read,
        depth,
        input,
        quant_bytes: &quant_bytes,
        model_ids: &model_ids,
    };
    let gpu_names: Vec<&str> = r
        .placements
        .iter()
        .filter(|p| p.device != "host RAM")
        .map(|p| p.device.as_str())
        .collect();
    let first_gpu = gpu_names.first().copied();
    let gpu_bw = first_gpu.and_then(|n| bw_by_name(env, n));

    let placed: Vec<(&str, Option<f64>)> = gpu_names.iter().map(|n| (*n, bw_by_name(env, n))).collect();
    match r.mode {
        PMode::OneGpu => placed.first().and_then(|(name, bw)| single_gpu(env, name, *bw, &load)),
        PMode::LayerSplit => {
            // Layers run in sequence, so no card adds bandwidth to one stream: the slower card
            // sets the pace, and the split costs LAYER_SPLIT_FACTOR on top. A card without data next to a known
            // one may be the slower card: no speed instead of the known card's.
            if placed.iter().any(|p| p.1.is_none()) && placed.iter().any(|p| p.1.is_some()) {
                return None;
            }
            let slow = placed
                .iter()
                .min_by(|a, b| a.1.unwrap_or(f64::MAX).total_cmp(&b.1.unwrap_or(f64::MAX)));
            slow.and_then(|(name, bw)| {
                if let Some(c) = split_v11(env, name, &load) {
                    return Some(roofline(c, *bw, bytes_read));
                }
                let base = single_gpu(env, name, *bw, &load)?;
                let k = LAYER_SPLIT_FACTOR;
                Some(Calc {
                    tok_s: (f64::from(base.tok_s) * k) as f32,
                    // No checked range for a split: always Rough.
                    tier: Tier::Rough,
                    interval: None,
                    newest: base.newest.clone(),
                    source: format!("layer_split: {} x {k} (slower card: {name})", base.source),
                    kind: RangeKind::Guess,
                    n_runs: None,
                    n_machines: None,
                })
            })
        }
        PMode::PartialOffload => {
            partial_offload(env, arch, r, gpu_bw, weight_bytes).map(|c| roofline(c, gpu_bw, bytes_read))
        }
        PMode::Cpu => None,
    }
}

/// Single-GPU prose speed on one card: pack regression (dense only), else rough, then the
/// roofline clamp.
fn single_gpu(env: &Env, gpu_name: &str, gpu_bw: Option<f64>, load: &Load) -> Option<Calc> {
    let calc = pack_or_rough(env, gpu_name, gpu_bw, load)?;
    Some(roofline(calc, gpu_bw, load.bytes_read))
}

/// The v1.1 query for one card, from the load (file bytes, depth, flash attention on).
fn v11_query(gpu_name: &str, load: &Load) -> Query {
    Query {
        gpu: pack_gpu_name(gpu_name),
        backend: backend_for(gpu_name).to_string(),
        model_family: load.family.to_lowercase(),
        params_b: load.arch.params_b,
        model_bytes: load.file_bytes,
        quant: load.quant.to_string(),
        test_kind: "tg".to_string(),
        depth: Some(load.depth),
        fa: Some(true),
        tokens: None,
    }
}

/// A calibrated Near answer for one card (`split`: the `2x` config at the split factor).
fn calibrated_calc(pack: &PackV11, card: &str, spec: Option<&GpuSpec>, load: &Load, split: bool) -> Option<Calc> {
    let cid = pack.gpu_id(&pack_gpu_name(card))?;
    let config = if split { format!("2x {cid}") } else { cid.to_string() };
    let factor = if split { LAYER_SPLIT_FACTOR } else { 1.0 };
    let q = v11_query(card, load);
    let c = calibrate_v11(pack, &config, &q, load.input, spec, factor, load.quant_bytes, load.model_ids)?;
    Some(Calc {
        tok_s: c.tps as f32,
        tier: Tier::Near,
        interval: Some(Interval { low: (c.tps * (1.0 - CALIBRATION_BAND)) as f32, high: (c.tps * (1.0 + CALIBRATION_BAND)) as f32 }),
        newest: None,
        source: format!("speed: calibrated: {} cells, r={:.2} (calibrated to runs on this card model)", c.n, c.r),
        kind: RangeKind::Own,
        n_runs: Some(c.n as u32),
        n_machines: None,
    })
}

/// Layer-split speed from the pack: an exact `2x` measured cell, else the `2x` calibration.
/// `None` sends the caller to single-card x `LAYER_SPLIT_FACTOR`.
fn split_v11(env: &Env, card: &str, load: &Load) -> Option<Calc> {
    let Some(AnyPack::V11(p)) = env.pack else { return None };
    let cid = p.gpu_id(&pack_gpu_name(card))?;
    if let Some(cell) = measured_cell(p, &format!("2x {cid}"), &v11_query(card, load), load.model_ids) {
        return Some(Calc {
            tok_s: cell.tps_median as f32,
            tier: Tier::Measured,
            interval: Some(Interval { low: cell.tps_p25 as f32, high: cell.tps_p75 as f32 }),
            newest: cell.newest_date.clone(),
            source: "speed: measured split cell".to_string(),
            kind: RangeKind::Spread,
            n_runs: Some(cell.n_rows as u32),
            n_machines: Some(cell.n_comments as u32),
        });
    }
    calibrated_calc(p, card, spec_by_name(env, card), load, true)
}

fn pack_or_rough(env: &Env, gpu_name: &str, gpu_bw: Option<f64>, load: &Load) -> Option<Calc> {
    // The pack v0 regression has no MoE term, so MoE models take the rough path.
    let moe = load.arch.active_params_b.is_some();
    let v11 = matches!(env.pack, Some(AnyPack::V11(_)));
    if let (Some(pack), true) = (env.pack, !moe || v11) {
        let q = Query {
            gpu: pack_gpu_name(gpu_name),
            backend: backend_for(gpu_name).to_string(),
            model_family: load.family.to_lowercase(),
            params_b: load.arch.params_b,
            model_bytes: load.file_bytes,
            quant: load.quant.to_string(),
            test_kind: "tg".to_string(),
            depth: Some(load.depth),
            fa: Some(true),
            tokens: None,
        };
        let spec = spec_by_name(env, gpu_name);
        // A measured cell under any of the model's ids wins before the physics answer.
        let measured = match pack {
            AnyPack::V11(p) => p.gpu_id(&pack_gpu_name(gpu_name)).and_then(|cid| measured_cell(p, cid, &q, load.model_ids)),
            _ => None,
        };
        if let Some(cell) = measured {
            return Some(Calc {
                tok_s: cell.tps_median as f32,
                tier: Tier::Measured,
                interval: Some(Interval { low: cell.tps_p25 as f32, high: cell.tps_p75 as f32 }),
                newest: cell.newest_date.clone(),
                source: "speed: measured cell".to_string(),
                kind: RangeKind::Spread,
                n_runs: Some(cell.n_rows as u32),
                n_machines: None,
            });
        }
        if let Some(est) = pack.query_v11(&q, load.input, &Gate::default(), spec) {
            let calibrated = match pack {
                AnyPack::V11(p) if est.tier != AnyTier::Measured => calibrated_calc(p, gpu_name, spec, load, false),
                _ => None,
            };
            if let Some(c) = calibrated {
                return Some(c);
            }
            let physics = if v11 { "pack v1.1 physics" } else { "pack v1 physics" };
            let (tier, source) = match est.tier {
                AnyTier::Measured => (Tier::Measured, "speed: measured cell".to_string()),
                AnyTier::Near => (Tier::Near, format!("speed: {physics} (GPU seen in training)")),
                AnyTier::Rough => (Tier::Rough, format!("speed: {physics} (GPU unseen, vendor mean)")),
                AnyTier::Estimated => (Tier::Near, "speed: pack v0 regression".to_string()),
            };
            return Some(Calc {
                tok_s: est.tps as f32,
                tier,
                interval: Some(Interval { low: est.low as f32, high: est.high as f32 }),
                newest: est.newest,
                source,
                kind: range_kind(est.kind),
                n_runs: est.n_runs,
                n_machines: None,
            });
        }
    }
    let bw = gpu_bw?;
    if moe && !v11 {
        let tps = rough_decode(bw, load.weight_bytes, MOE_EFFICIENCY)?;
        return Some(Calc {
            tok_s: tps as f32,
            tier: Tier::Rough,
            interval: None,
            newest: None,
            source: format!("speed: rough (MoE: rough until pack v1; bandwidth x {MOE_EFFICIENCY})"),
            kind: RangeKind::Guess,
            n_runs: None,
            n_machines: None,
        });
    }
    let tps = rough_decode(bw, load.weight_bytes, DEFAULT_OFFLOAD_EFFICIENCY)?;
    Some(Calc {
        tok_s: tps as f32,
        tier: Tier::Rough,
        interval: None,
        newest: None,
        source: "speed: rough (bandwidth x 0.6)".to_string(),
        kind: RangeKind::Guess,
        n_runs: None,
        n_machines: None,
    })
}

/// Roofline clamp: tg <= ROOFLINE_SHARE x bandwidth / bytes read per token. Applies to
/// Near and Rough estimates; a measured cell is never clamped. An estimate above the cap
/// becomes the cap, tier Rough, with a note.
fn roofline(mut c: Calc, bw: Option<f64>, bytes_read: u64) -> Calc {
    if matches!(c.tier, Tier::Measured) || bytes_read == 0 {
        return c;
    }
    let Some(bw) = bw else { return c };
    let cap = ROOFLINE_SHARE * bw * 1e9 / bytes_read as f64;
    if f64::from(c.tok_s) > cap {
        c.tok_s = cap as f32;
        c.tier = Tier::Rough;
        c.interval = None;
        c.newest = None;
        c.kind = RangeKind::Guess;
        c.n_runs = None;
        c.n_machines = None;
        c.source = format!(
            "{}; roofline clamp {cap:.1} tok/s ({ROOFLINE_SHARE} x {bw} GB/s / bytes read per token)",
            c.source
        );
    }
    c
}

/// Partial offload: per-layer time from GPU and RAM bandwidth, both needed.
fn partial_offload(
    env: &Env,
    arch: &ModelArch,
    r: &FitResult,
    gpu_bw: Option<f64>,
    active_bytes: u64,
) -> Option<Calc> {
    let gpu_bw = gpu_bw?;
    let ram_bw = env.host.ram_bandwidth_gbs?;
    let reference = rough_decode(gpu_bw, active_bytes, DEFAULT_OFFLOAD_EFFICIENCY)?;
    let gpu_fraction = (f64::from(r.gpu_layers) / f64::from(arch.layers.max(1))).min(1.0);
    let tps = scale_reference(
        reference,
        active_bytes,
        active_bytes,
        SpeedMode::Offload {
            gpu_fraction,
            gpu_bw_gbs: gpu_bw,
            ram_bw_gbs: Some(ram_bw),
            efficiency: DEFAULT_OFFLOAD_EFFICIENCY,
        },
    )?;
    Some(Calc {
        tok_s: tps as f32,
        tier: Tier::Rough,
        interval: None,
        newest: None,
        source: if env.rig.measured.is_some() {
            "speed: rough per-layer (GPU + RAM bandwidth measured x 0.6)".to_string()
        } else {
            "speed: rough per-layer (GPU + RAM bandwidth x 0.6)".to_string()
        },
        kind: RangeKind::Guess,
        n_runs: None,
        n_machines: None,
    })
}

fn unknown() -> SpeedFigure {
    SpeedFigure {
        tok_s: None,
        tier: Tier::Unknown,
        interval: None,
        n_machines: None,
        newest: None,
        range_kind: RangeKind::Guess,
        n_runs: None,
    }
}

fn to_mode(m: PMode) -> Mode {
    match m {
        PMode::OneGpu => Mode::OneGpu,
        PMode::LayerSplit => Mode::LayerSplit,
        PMode::PartialOffload => Mode::PartialOffload,
        PMode::Cpu => Mode::Cpu,
    }
}

fn to_mb(x: f64) -> u32 {
    x.max(0.0).round() as u32
}

/// Backend string for the pack query, by GPU vendor name: the backend the installer sets up for
/// that vendor (CUDA for NVIDIA, Vulkan for AMD, Metal for Apple).
pub fn backend_for(gpu_name: &str) -> &'static str {
    let n = gpu_name.to_lowercase();
    if n.contains("nvidia") || n.contains("geforce") || n.contains("rtx") || n.contains("gtx") {
        "CUDA"
    } else if n.contains("amd") || n.contains("radeon") {
        "Vulkan"
    } else if n.contains("apple") {
        "Metal"
    } else {
        "Vulkan"
    }
}

fn norm(s: &str) -> String {
    s.split_whitespace().map(str::to_lowercase).collect::<Vec<_>>().join(" ")
}

/// Bandwidth of the catalog entry whose longest alias is contained in the GPU name. Ties
/// (the 8 GB and 16 GB variants share aliases) go to the entry whose VRAM is closest.
pub fn gpu_bandwidth(name: &str, vram_mb: u32, gpus: &Value) -> Option<f64> {
    gpu_entry(name, vram_mb, gpus).map(|c| c.bandwidth_gbs)
}

fn gpu_arch(entry: &Value) -> Option<String> {
    entry.get("arch").and_then(Value::as_str).map(str::to_string)
}

/// The chip generations of the cards that the pack's engine factors were measured on.
fn engine_factor_archs(pack: Option<&AnyPack>, gpus: &Value) -> Vec<String> {
    let Some(AnyPack::V11(p)) = pack else { return Vec::new() };
    let Some(ef) = p.engine_factors.as_ref() else { return Vec::new() };
    let entries = gpus.get("entries").and_then(Value::as_array).into_iter().flatten();
    entries
        .filter(|e| e.get("canonical_id").and_then(Value::as_str).is_some_and(|id| ef.gpu_ids.iter().any(|g| g == id)))
        .filter_map(gpu_arch)
        .collect()
}

/// The catalog facts pack v1 and the roofline need for one GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogGpu {
    pub vendor: String,
    pub bandwidth_gbs: f64,
    /// Chip generation ("Blackwell"); `None` when the catalog has none.
    pub arch: Option<String>,
    /// The catalog's canonical id (`amd-rx-7900-xtx-24gb`).
    pub canonical_id: String,
}

/// The catalog entry matched by `gpu_bandwidth`'s rule: vendor and bandwidth.
pub fn gpu_entry(name: &str, vram_mb: u32, gpus: &Value) -> Option<CatalogGpu> {
    gpu_entry_vendor(name, vram_mb, None, gpus)
}

/// Drop a leading `amd `, then a leading `radeon `, then a trailing ` graphics` (each once). RX cards also
/// lose a trailing ` series`: libdrm calls the RX 580 `AMD Radeon RX 580 Series`.
fn strip_amd_name(s: &str) -> &str {
    let s = s.strip_prefix("amd ").unwrap_or(s);
    let s = s.strip_prefix("radeon ").unwrap_or(s);
    let s = s.strip_suffix(" graphics").unwrap_or(s);
    if s.starts_with("rx ") { s.strip_suffix(" series").unwrap_or(s) } else { s }
}

/// The name to look up in the pack: `canon_gpu`, after an RX card's trailing `Series` or `Graphics` is dropped.
pub fn pack_gpu_name(name: &str) -> String {
    let plain = if name.contains("Radeon RX ") {
        name.strip_suffix(" Series").or_else(|| name.strip_suffix(" Graphics")).unwrap_or(name)
    } else {
        name
    };
    canon_gpu(plain)
}

/// The catalog entry for a GPU name. With `vendor` set, only entries of that vendor are read, and
/// an alias matches only when the whole name matches it (after `strip_amd_name`). With `None` the
/// match is a substring match on the aliases, as before. Ties go to the closest VRAM.
pub fn gpu_entry_vendor(name: &str, vram_mb: u32, vendor: Option<&str>, gpus: &Value) -> Option<CatalogGpu> {
    let needle = norm(name);
    let whole = vendor.map(|_| strip_amd_name(&needle).to_string());
    let vram_gb = f64::from(vram_mb) / 1024.0;
    let mut best: Option<(usize, f64, CatalogGpu)> = None; // (alias len, -vram diff, entry)
    for e in gpus.get("entries").and_then(Value::as_array).into_iter().flatten() {
        let Some(bw) = e.get("bandwidth_gbs").and_then(Value::as_f64) else { continue };
        let entry_vendor = e.get("vendor").and_then(Value::as_str).unwrap_or_default().to_lowercase();
        if vendor.is_some_and(|v| v != entry_vendor) {
            continue;
        }
        let cat_vram = e.get("vram_gb").and_then(Value::as_f64).unwrap_or(0.0);
        let aliases = e.get("aliases").and_then(Value::as_array).into_iter().flatten();
        for alias in aliases.filter_map(Value::as_str) {
            let a = norm(alias);
            if a.is_empty() {
                continue;
            }
            let hit = match &whole {
                Some(w) => strip_amd_name(&a) == w.as_str(),
                None => needle.contains(&a),
            };
            if !hit {
                continue;
            }
            let score = (a.len(), -(cat_vram - vram_gb).abs());
            let better = match best {
                None => true,
                Some((len, neg_diff, _)) => score.0 > len || (score.0 == len && score.1 > neg_diff),
            };
            if better {
                let canonical_id = e.get("canonical_id").and_then(Value::as_str).unwrap_or_default().to_string();
                best = Some((score.0, score.1, CatalogGpu { vendor: entry_vendor.clone(), bandwidth_gbs: bw, arch: gpu_arch(e), canonical_id }));
            }
        }
    }
    best.map(|(_, _, c)| c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3-8B Q4_K_M (5_027_784_512 bytes) decodes at 76.7 tok/s on one 448 GB/s card, measured.
    /// The clamp must not cut a real measurement, so 8B Q4_K_M at depth 0 must allow >= 77 tok/s.
    #[test]
    fn every_catalog_quant_has_pinned_files_that_add_up() {
        let models: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../catalog/models.json")).unwrap(),
        )
        .unwrap();
        let mut checked = 0;
        for m in models["models"].as_array().unwrap() {
            let Some(quants) = m["gguf"]["quants"].as_object() else { continue };
            for (name, qv) in quants {
                let bytes = qv["bytes"].as_u64().unwrap();
                let file = qv["file"].as_str().unwrap();
                let files = quant_files(qv, file, bytes).unwrap_or_else(|| panic!("{name}: bad shard entry"));
                let total: u64 = files.iter().map(|f| f.bytes).sum();
                assert_eq!(total, bytes, "{name}: shard bytes do not add up");
                assert_eq!(files.len(), qv["shards"].as_u64().unwrap_or(1) as usize, "{name}: shard count");
                for f in &files {
                    assert_eq!(f.sha256.len(), 64, "{name}: sha256 not pinned");
                    assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{name}: sha256 not hex");
                }
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn qwen3_8b_q6_k_entry_carries_revision_and_pinned_sha() {
        let models: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../catalog/models.json")).unwrap(),
        )
        .unwrap();
        let m = models["models"].as_array().unwrap().iter().find(|m| m["hf_id"] == "Qwen/Qwen3-8B").unwrap();
        let qv = &m["gguf"]["quants"]["Q6_K"];
        let file = qv["file"].as_str().unwrap();
        let bytes = qv["bytes"].as_u64().unwrap();
        let files = quant_files(qv, file, bytes).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].sha256, qv["sha256"].as_str().unwrap());
        assert_eq!(m["gguf"]["revision"].as_str().unwrap().len(), 40);
    }

    #[test]
    fn qwen3_8b_q4_k_m_roofline_allows_measured_77_tok_s_at_depth_zero() {
        let models: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../catalog/models.json")).unwrap(),
        )
        .unwrap();
        let m = models["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["hf_id"] == "Qwen/Qwen3-8B")
            .unwrap();
        let arch = ModelArch::from_catalog_json(m).unwrap();
        let file = 5_027_784_512_u64;
        let input = v11_input(m);
        let bytes = bytes_per_token(&arch, &input, file, m["vocab_size"].as_u64(), 0);
        assert!(bytes < file, "embedding table not taken out: {bytes}");
        // An estimate far above the cap, so the clamp result is the bandwidth bound itself.
        let calc = Calc {
            tok_s: 1000.0,
            tier: Tier::Rough,
            interval: None,
            newest: None,
            source: String::new(),
            kind: RangeKind::Guess,
            n_runs: None,
            n_machines: None,
        };
        let clamped = roofline(calc, Some(448.0), bytes);
        assert!(clamped.tok_s >= 77.0, "clamped to {} ({bytes} bytes per token)", clamped.tok_s);
        assert_eq!(clamped.tier, Tier::Rough);
    }
}
