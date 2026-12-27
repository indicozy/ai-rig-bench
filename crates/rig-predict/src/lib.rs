//! Fit calculation (design §4.1) and reference speed scaling (design §4.2).
//! Pure: no IO, no clock, no network.
//!
//! The input types are defined here for now; they move to rig-types once that crate
//! provides them. Sizes are MiB unless a name says otherwise (`bytes`, `_gbs`, `_gb`).

const MIB: f64 = 1024.0 * 1024.0;
const MIB_PER_GIB: f64 = 1024.0;
const DISPLAY_RESERVE_MB: f64 = 600.0;
const RECOMMENDED_CAP: u32 = 32_768;
const RECOMMENDED_FLOOR: u32 = 4_096;
const LAYER_SPLIT_FACTOR: f64 = 0.9;
/// Default fraction of peak memory bandwidth reached while decoding (per-layer time model).
pub const DEFAULT_OFFLOAD_EFFICIENCY: f64 = 0.6;

/// Architecture columns from the catalog (`model`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelArch {
    pub layers: u32,
    pub hidden: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Trained context length; the fit never reports more than this.
    pub max_ctx: u32,
    pub params_b: f64,
    pub active_params_b: Option<f64>,
    /// Window of the sliding-window layers. Only applied to the `sliding_layers` layers.
    pub sliding_window: Option<u32>,
    /// Count of sliding-window layers; the other `layers - sliding_layers` are global.
    /// `None` = split unknown: every layer is treated as global (safe over-estimate).
    pub sliding_layers: Option<u32>,
    /// Head dim of the global layers when it differs from `head_dim`.
    pub global_head_dim: Option<u32>,
    /// Latent (MLA) KV cache. When set, the GQA fields above are not used for KV.
    pub mla: Option<MlaArch>,
}

/// Multi-head latent attention cache shape. Per layer the cache holds
/// `ctx × (kv_lora_rank + qk_rope_head_dim)` elements (no K/V split, no kv heads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaArch {
    pub kv_lora_rank: u32,
    pub qk_rope_head_dim: u32,
}

/// File of one quant of a model (`model_variant`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFile {
    pub quant: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    pub name: String,
    pub vram_mb: u64,
    pub bandwidth_gbs: f64,
    /// True when the card drives a display: a fixed extra reserve applies.
    pub drives_display: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Host {
    pub ram_gb: f64,
    /// `None` when unknown; partial offload then cannot be speed-scaled.
    pub ram_bandwidth_gbs: Option<f64>,
}

/// Engine overhead and compute buffers. The defaults are placeholders until the pipeline
/// fits them from measured peak-VRAM rows (design §4.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineOverhead {
    /// Fixed overhead per device that holds layers (compute buffers, CUDA context).
    pub base_mb: f64,
    /// Overhead that grows with the context, in KiB per token.
    pub per_ctx_token_kb: f64,
}

impl Default for EngineOverhead {
    fn default() -> Self {
        Self { base_mb: 500.0, per_ctx_token_kb: 0.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvType {
    F16,
    Q8_0,
    Q4_0,
}

impl KvType {
    /// Bytes per cached element, including the per-block scales of the quantised types.
    pub fn bytes_per_element(self) -> f64 {
        match self {
            KvType::F16 => 2.0,
            KvType::Q8_0 => 34.0 / 32.0,
            KvType::Q4_0 => 18.0 / 32.0,
        }
    }
}

/// `Calibrated` when measured peak-VRAM rows exist for the engine and card family;
/// `Calculated` otherwise (larger reserve).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    Calibrated,
    Calculated,
}

impl Basis {
    fn reserve_fraction(self) -> f64 {
        match self {
            Basis::Calibrated => 0.05,
            Basis::Calculated => 0.10,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitOptions {
    pub kv_type: KvType,
    pub basis: Basis,
    pub overhead: EngineOverhead,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self { kv_type: KvType::F16, basis: Basis::Calculated, overhead: EngineOverhead::default() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// All layers on the single GPU with the most free VRAM.
    OneGpu,
    /// All layers across every GPU, proportional to free VRAM.
    LayerSplit,
    /// As many layers on GPU as fit, the rest in host RAM.
    PartialOffload,
    /// All layers in host RAM.
    Cpu,
}

/// Memory placed on one device (or on host RAM, named "host RAM"), at the recommended context.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    pub device: String,
    pub capacity_mb: f64,
    pub weights_mb: f64,
    pub kv_mb: f64,
    pub overhead_mb: f64,
    pub reserve_mb: f64,
    pub free_mb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    pub mode: Mode,
    pub basis: Basis,
    pub max_ctx: u32,
    pub recommended_ctx: u32,
    /// Layers on GPU; 0 for CPU, `layers` for one_gpu and layer_split.
    pub gpu_layers: u32,
    pub placements: Vec<Placement>,
}

/// KV cache bytes for `ctx` tokens.
/// GQA: 2 × kv_heads × (sliding_layers × min(ctx, window) × head_dim
///                      + global_layers × ctx × global_head_dim) × bytes.
/// MLA: layers × ctx × (kv_lora_rank + qk_rope_head_dim) × bytes.
pub fn kv_bytes(arch: &ModelArch, ctx: u32, kv_type: KvType) -> u64 {
    let ctx = u64::from(ctx);
    let layers = u64::from(arch.layers);
    let elements = if let Some(mla) = arch.mla {
        layers * ctx * (u64::from(mla.kv_lora_rank) + u64::from(mla.qk_rope_head_dim))
    } else {
        let sliding = u64::from(arch.sliding_layers.unwrap_or(0).min(arch.layers));
        let global = layers - sliding;
        let sliding_ctx = arch.sliding_window.map_or(ctx, |w| ctx.min(u64::from(w)));
        let global_dim = u64::from(arch.global_head_dim.unwrap_or(arch.head_dim));
        2 * u64::from(arch.kv_heads)
            * (sliding * sliding_ctx * u64::from(arch.head_dim) + global * ctx * global_dim)
    };
    (elements as f64 * kv_type.bytes_per_element()).round() as u64
}

impl ModelArch {
    /// Maps one `models[]` entry of `catalog/models.json` to a `ModelArch`.
    /// Sliding-window split comes from `extra.layer_types_count.sliding_attention`; without
    /// it the window is ignored (all layers global).
    pub fn from_catalog_json(v: &serde_json::Value) -> Result<Self, String> {
        let num = |node: Option<&serde_json::Value>, key: &str| -> Option<u64> {
            node?.get(key)?.as_u64()
        };
        let req = |key: &str| -> Result<u32, String> {
            num(Some(v), key)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("missing or invalid `{key}`"))
        };
        let opt = |node: Option<&serde_json::Value>, key: &str| -> Option<u32> {
            num(node, key).and_then(|n| u32::try_from(n).ok())
        };
        let extra = v.get("extra");
        let layers = req("num_hidden_layers")?;
        let hidden = req("hidden_size")?;
        let heads = req("num_attention_heads")?;
        let layer_types = extra.and_then(|e| e.get("layer_types_count"));
        let mla = match (opt(extra, "kv_lora_rank"), opt(extra, "qk_rope_head_dim")) {
            (Some(kv_lora_rank), Some(qk_rope_head_dim)) => Some(MlaArch { kv_lora_rank, qk_rope_head_dim }),
            _ => None,
        };
        Ok(Self {
            layers,
            hidden,
            heads,
            kv_heads: req("num_key_value_heads")?,
            head_dim: opt(Some(v), "head_dim").unwrap_or_else(|| hidden.checked_div(heads).unwrap_or(0)),
            max_ctx: req("max_position_embeddings")?,
            params_b: v.get("params_b").and_then(serde_json::Value::as_f64).ok_or("missing `params_b`")?,
            active_params_b: v.get("active_params_b").and_then(serde_json::Value::as_f64),
            sliding_window: opt(Some(v), "sliding_window"),
            sliding_layers: layer_types.map(|t| opt(Some(t), "sliding_attention").unwrap_or(0)),
            global_head_dim: opt(extra, "global_head_dim"),
            mla,
        })
    }
}

struct Budget {
    name: String,
    capacity_mb: f64,
    reserve_mb: f64,
    budget_mb: f64,
}

impl Budget {
    fn new(name: &str, capacity_mb: f64, reserve_mb: f64) -> Option<Self> {
        let budget_mb = capacity_mb - reserve_mb;
        (budget_mb > 0.0).then(|| Self { name: name.to_owned(), capacity_mb, reserve_mb, budget_mb })
    }
}

fn gpu_budgets(devices: &[Device], basis: Basis) -> Vec<Budget> {
    devices
        .iter()
        .filter_map(|d| {
            let cap = d.vram_mb as f64;
            let display = if d.drives_display { DISPLAY_RESERVE_MB } else { 0.0 };
            Budget::new(&d.name, cap, cap * basis.reserve_fraction() + display)
        })
        .collect()
}

fn host_budget(host: &Host, basis: Basis) -> Option<Budget> {
    if host.ram_gb <= 0.0 {
        return None;
    }
    let cap = host.ram_gb * MIB_PER_GIB;
    Budget::new("host RAM", cap, cap * basis.reserve_fraction())
}

/// One device's share; `None` when it does not fit.
fn place(b: &Budget, weights: f64, kv: f64, overhead: f64) -> Option<Placement> {
    let free_mb = b.budget_mb - (weights + kv + overhead);
    (free_mb >= 0.0).then(|| Placement {
        device: b.name.clone(),
        capacity_mb: b.capacity_mb,
        weights_mb: weights,
        kv_mb: kv,
        overhead_mb: overhead,
        reserve_mb: b.reserve_mb,
        free_mb,
    })
}

/// Spreads weights, KV and the context-dependent overhead over the GPUs in proportion to
/// their budgets; each GPU also pays the fixed base overhead.
fn split_gpus(gpus: &[Budget], weights: f64, kv: f64, ctx_overhead: f64, base: f64) -> Option<Vec<Placement>> {
    let total: f64 = gpus.iter().map(|g| g.budget_mb).sum();
    gpus.iter()
        .map(|g| {
            let s = g.budget_mb / total;
            place(g, s * weights, s * kv, base + s * ctx_overhead)
        })
        .collect()
}

struct Eval {
    gpu_layers: u32,
    placements: Vec<Placement>,
}

struct Problem<'a> {
    arch: &'a ModelArch,
    file_mb: f64,
    gpus: Vec<Budget>,
    host: Option<Budget>,
    opts: FitOptions,
}

impl Problem<'_> {
    fn evaluate(&self, mode: Mode, ctx: u32) -> Option<Eval> {
        let layers = self.arch.layers;
        let w = self.file_mb;
        let kv = kv_bytes(self.arch, ctx, self.opts.kv_type) as f64 / MIB;
        let ctx_oh = self.opts.overhead.per_ctx_token_kb * f64::from(ctx) / 1024.0;
        let base = self.opts.overhead.base_mb;
        match mode {
            Mode::OneGpu => {
                // Ties keep the first device in the given order.
                let best = self.gpus.iter().reduce(|best, g| if g.budget_mb > best.budget_mb { g } else { best })?;
                let p = place(best, w, kv, base + ctx_oh)?;
                Some(Eval { gpu_layers: layers, placements: vec![p] })
            }
            Mode::LayerSplit => {
                if self.gpus.len() < 2 {
                    return None;
                }
                let placements = split_gpus(&self.gpus, w, kv, ctx_oh, base)?;
                Some(Eval { gpu_layers: layers, placements })
            }
            Mode::PartialOffload => {
                // Needs at least one GPU layer and one RAM layer; all-GPU is layer_split.
                if self.gpus.is_empty() || layers < 2 {
                    return None;
                }
                let frac = |n: u32| f64::from(n) / f64::from(layers);
                let gpu_fit = |n: u32| split_gpus(&self.gpus, w * frac(n), kv * frac(n), ctx_oh * frac(n), base);
                // Largest n in [1, layers - 1] whose GPU share fits; fewer GPU layers only
                // push more into RAM, so this is also the best choice for RAM.
                gpu_fit(1)?;
                let (mut lo, mut hi) = (1u32, layers);
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if gpu_fit(mid).is_some() {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let rest = frac(layers - lo);
                let mut placements = gpu_fit(lo)?;
                let ram = place(self.host.as_ref()?, w * rest, kv * rest, base + ctx_oh * rest)?;
                placements.push(ram);
                Some(Eval { gpu_layers: lo, placements })
            }
            Mode::Cpu => {
                let p = place(self.host.as_ref()?, w, kv, base + ctx_oh)?;
                Some(Eval { gpu_layers: 0, placements: vec![p] })
            }
        }
    }

    /// Largest context in [0, max_ctx] that fits; feasibility is monotone in the context.
    fn max_context(&self, mode: Mode) -> Option<u32> {
        let fits = |c: u32| self.evaluate(mode, c).is_some();
        if !fits(0) {
            return None;
        }
        let max = self.arch.max_ctx;
        if fits(max) {
            return Some(max);
        }
        let (mut lo, mut hi) = (0u32, max);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }
}

/// min(max fit, 32k) rounded down to a power of two, never below 4k. Below 4k the
/// largest fitting context is returned as is.
pub fn recommended_context(max_fit: u32) -> u32 {
    if max_fit < RECOMMENDED_FLOOR {
        return max_fit;
    }
    let cap = max_fit.min(RECOMMENDED_CAP);
    1u32 << (31 - cap.leading_zeros())
}

/// Feasible modes in the order one_gpu, layer_split, partial_offload, cpu.
pub fn fit(arch: &ModelArch, file: &ModelFile, devices: &[Device], host: &Host, opts: &FitOptions) -> Vec<FitResult> {
    let problem = Problem {
        arch,
        file_mb: file.bytes as f64 / MIB,
        gpus: gpu_budgets(devices, opts.basis),
        host: host_budget(host, opts.basis),
        opts: *opts,
    };
    [Mode::OneGpu, Mode::LayerSplit, Mode::PartialOffload, Mode::Cpu]
        .into_iter()
        .filter_map(|mode| {
            let max_ctx = problem.max_context(mode)?;
            let recommended_ctx = recommended_context(max_ctx);
            let eval = problem.evaluate(mode, recommended_ctx)?;
            Some(FitResult {
                mode,
                basis: opts.basis,
                max_ctx,
                recommended_ctx,
                gpu_layers: eval.gpu_layers,
                placements: eval.placements,
            })
        })
        .collect()
}

/// How the tokens are produced, for the speed scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeedMode {
    OneGpu,
    LayerSplit,
    /// `gpu_fraction` of the active bytes run from the GPU, the rest from RAM. CPU only is
    /// `gpu_fraction: 0.0`. `gpu_bw_gbs` is the bandwidth of the card the reference was
    /// measured on. Needs `ram_bw_gbs`, else `None`.
    Offload {
        gpu_fraction: f64,
        gpu_bw_gbs: f64,
        ram_bw_gbs: Option<f64>,
        efficiency: f64,
    },
}

/// Decode speed of the target model from a reference measurement on the same hardware.
/// Returns `None` when the inputs cannot support a number.
pub fn scale_reference(
    ref_tps: f64,
    ref_active_bytes: u64,
    target_active_bytes: u64,
    mode: SpeedMode,
) -> Option<f64> {
    if !ref_tps.is_finite() || ref_tps <= 0.0 || ref_active_bytes == 0 || target_active_bytes == 0 {
        return None;
    }
    let ratio = ref_active_bytes as f64 / target_active_bytes as f64;
    match mode {
        SpeedMode::OneGpu => Some(ref_tps * ratio),
        SpeedMode::LayerSplit => Some(ref_tps * ratio * LAYER_SPLIT_FACTOR),
        SpeedMode::Offload { gpu_fraction, gpu_bw_gbs, ram_bw_gbs, efficiency } => {
            let ram_bw = ram_bw_gbs?;
            let valid = (0.0..=1.0).contains(&gpu_fraction)
                && gpu_bw_gbs > 0.0
                && ram_bw > 0.0
                && efficiency > 0.0;
            if !valid {
                return None;
            }
            // Per-token time on each device: bytes / (bandwidth x efficiency). The reference
            // time uses the same GPU model, so the measured tps is scaled, not re-derived.
            let gpu_bps = gpu_bw_gbs * 1e9 * efficiency;
            let ram_bps = ram_bw * 1e9 * efficiency;
            let target = target_active_bytes as f64;
            let t_ref = ref_active_bytes as f64 / gpu_bps;
            let t_target = target * gpu_fraction / gpu_bps + target * (1.0 - gpu_fraction) / ram_bps;
            Some(ref_tps * t_ref / t_target)
        }
    }
}

/// Class-level estimate (tier 3): efficiency x bandwidth / active bytes per token.
pub fn rough_decode(bandwidth_gbs: f64, active_bytes: u64, efficiency: f64) -> Option<f64> {
    if active_bytes == 0 || !bandwidth_gbs.is_finite() || bandwidth_gbs <= 0.0 || !efficiency.is_finite() || efficiency <= 0.0 {
        return None;
    }
    Some(efficiency * bandwidth_gbs * 1e9 / active_bytes as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn llama3_8b() -> ModelArch {
        ModelArch {
            layers: 32,
            hidden: 4096,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            max_ctx: 131_072,
            params_b: 8.0,
            active_params_b: None,
            sliding_window: None,
            sliding_layers: None,
            global_head_dim: None,
            mla: None,
        }
    }

    fn gpu(name: &str, vram_mb: u64) -> Device {
        Device { name: name.to_owned(), vram_mb, bandwidth_gbs: 900.0, drives_display: false }
    }

    fn file(bytes: u64) -> ModelFile {
        ModelFile { quant: "Q4_K_M".to_owned(), bytes }
    }

    fn host(ram_gb: f64) -> Host {
        Host { ram_gb, ram_bandwidth_gbs: Some(60.0) }
    }

    fn modes(results: &[FitResult]) -> Vec<Mode> {
        results.iter().map(|r| r.mode).collect()
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6 * b.abs().max(1.0)
    }

    #[test]
    fn kv_llama_8b_8k_f16_is_one_gib() {
        assert_eq!(kv_bytes(&llama3_8b(), 8192, KvType::F16), 1_073_741_824);
    }

    #[test]
    fn kv_q8_0_is_17_32_of_f16() {
        // 2^30 x 17/32 = 570_425_344 exactly.
        assert_eq!(kv_bytes(&llama3_8b(), 8192, KvType::Q8_0), 570_425_344);
    }

    #[test]
    fn kv_sliding_window_caps_context() {
        let mut arch = llama3_8b();
        arch.sliding_window = Some(4096);
        arch.sliding_layers = Some(32);
        assert_eq!(kv_bytes(&arch, 8192, KvType::F16), kv_bytes(&llama3_8b(), 4096, KvType::F16));
        assert_eq!(kv_bytes(&arch, 2048, KvType::F16), kv_bytes(&llama3_8b(), 2048, KvType::F16));
    }

    #[test]
    fn recommended_context_rounds_to_power_of_two_from_4k() {
        assert_eq!(recommended_context(1000), 1000);
        assert_eq!(recommended_context(4096), 4096);
        assert_eq!(recommended_context(8000), 4096);
        assert_eq!(recommended_context(9000), 8192);
        assert_eq!(recommended_context(300_000), 32_768);
    }

    #[test]
    fn nineteen_point_eight_gb_on_two_16gb_is_layer_split() {
        let devices = [gpu("gpu0", 16_384), gpu("gpu1", 16_384)];
        let results = fit(&llama3_8b(), &file(19_800_000_000), &devices, &host(0.0), &FitOptions::default());
        assert_eq!(results[0].mode, Mode::LayerSplit);
        assert!(!modes(&results).contains(&Mode::OneGpu));
        assert_eq!(results[0].gpu_layers, 32);
        assert_eq!(results[0].placements.len(), 2);
    }

    #[test]
    fn forty_two_gb_on_two_16gb_plus_31gb_ram_is_partial_offload() {
        let devices = [gpu("gpu0", 16_384), gpu("gpu1", 16_384)];
        let results = fit(&llama3_8b(), &file(42_000_000_000), &devices, &host(31.0), &FitOptions::default());
        assert_eq!(results[0].mode, Mode::PartialOffload);
        assert!(results[0].gpu_layers > 0 && results[0].gpu_layers < 32);
        // The RAM placement is last and has room left.
        let ram = results[0].placements.last().unwrap();
        assert_eq!(ram.device, "host RAM");
        assert!(ram.free_mb >= 0.0);
    }

    #[test]
    fn small_file_is_one_gpu() {
        let devices = [gpu("gpu0", 16_384), gpu("gpu1", 16_384)];
        let results = fit(&llama3_8b(), &file(1_300_000_000), &devices, &host(31.0), &FitOptions::default());
        assert_eq!(results[0].mode, Mode::OneGpu);
        assert_eq!(results[0].placements.len(), 1);
        assert_eq!(results[0].placements[0].device, "gpu0");
    }

    #[test]
    fn display_reserve_adds_600_mb() {
        let devices = [Device { drives_display: true, ..gpu("gpu0", 16_384) }];
        let opts = FitOptions { basis: Basis::Calibrated, ..FitOptions::default() };
        let results = fit(&llama3_8b(), &file(1_300_000_000), &devices, &host(0.0), &opts);
        let p = &results[0].placements[0];
        assert!(approx(p.reserve_mb, 16_384.0 * 0.05 + 600.0));
    }

    #[test]
    fn calculated_basis_reserves_ten_percent() {
        let devices = [gpu("gpu0", 16_384)];
        let results = fit(&llama3_8b(), &file(1_300_000_000), &devices, &host(0.0), &FitOptions::default());
        assert!(approx(results[0].placements[0].reserve_mb, 16_384.0 * 0.10));
    }

    #[test]
    fn max_context_is_monotone_in_vram() {
        let arch = llama3_8b();
        let f = file(4_900_000_000);
        let opts = FitOptions::default();
        let mut previous: Option<u32> = None;
        for vram in (4_096..=98_304).step_by(1024) {
            let results = fit(&arch, &f, &[gpu("gpu0", vram)], &host(0.0), &opts);
            let max = results.iter().find(|r| r.mode == Mode::OneGpu).map(|r| r.max_ctx);
            if let Some(p) = previous {
                let now = max.expect("one_gpu stayed feasible as VRAM grew");
                assert!(now >= p, "max ctx fell from {p} to {now} at {vram} MiB");
            }
            if max.is_some() {
                previous = max;
            }
        }
        assert!(previous.is_some());
    }

    #[test]
    fn reference_scaling_one_gpu_and_layer_split() {
        assert!(approx(scale_reference(100.0, 4_000_000_000, 8_000_000_000, SpeedMode::OneGpu).unwrap(), 50.0));
        assert!(approx(scale_reference(100.0, 4_000_000_000, 8_000_000_000, SpeedMode::LayerSplit).unwrap(), 45.0));
    }

    #[test]
    fn reference_scaling_offload_uses_per_layer_time() {
        // Half on GPU (1000 GB/s), half in RAM (100 GB/s), eff 0.6, ref 4 GB active.
        // t_ref = 4e9 / 600e9 = 1/150 s; t_target = 4e9/600e9 + 4e9/60e9 = 11/150 s.
        let mode = SpeedMode::Offload {
            gpu_fraction: 0.5,
            gpu_bw_gbs: 1000.0,
            ram_bw_gbs: Some(100.0),
            efficiency: 0.6,
        };
        let tps = scale_reference(100.0, 4_000_000_000, 8_000_000_000, mode).unwrap();
        assert!(approx(tps, 100.0 / 11.0), "got {tps}");
    }

    #[test]
    fn reference_scaling_offload_needs_ram_bandwidth() {
        let mode = SpeedMode::Offload { gpu_fraction: 0.5, gpu_bw_gbs: 1000.0, ram_bw_gbs: None, efficiency: 0.6 };
        assert_eq!(scale_reference(100.0, 4_000_000_000, 8_000_000_000, mode), None);
    }

    #[test]
    fn reference_scaling_rejects_bad_inputs() {
        assert_eq!(scale_reference(0.0, 1, 1, SpeedMode::OneGpu), None);
        assert_eq!(scale_reference(10.0, 0, 1, SpeedMode::OneGpu), None);
        assert_eq!(scale_reference(10.0, 1, 0, SpeedMode::OneGpu), None);
    }

    #[test]
    fn rough_decode_is_efficiency_times_bandwidth_over_bytes() {
        assert!(approx(rough_decode(1000.0, 8_000_000_000, 0.6).unwrap(), 75.0));
        assert_eq!(rough_decode(1000.0, 0, 0.6), None);
    }

    fn catalog_entry(hf_id: &str) -> serde_json::Value {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../catalog/models.json");
        let text = std::fs::read_to_string(path).expect("catalog/models.json");
        let doc: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        doc["models"]
            .as_array()
            .expect("models array")
            .iter()
            .find(|m| m["hf_id"] == hf_id)
            .cloned()
            .unwrap_or_else(|| panic!("{hf_id} not in catalog"))
    }

    fn catalog_arch(hf_id: &str) -> ModelArch {
        ModelArch::from_catalog_json(&catalog_entry(hf_id)).expect("catalog entry maps")
    }

    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const AT_32K: u32 = 32_768;

    #[test]
    fn catalog_gemma3_12b_splits_sliding_and_global() {
        // HF Gemma 3: sliding_window_pattern = 6, so 48 layers have 8 global and 40 sliding.
        let arch = catalog_arch("google/gemma-3-12b-it");
        assert_eq!((arch.sliding_layers, arch.sliding_window), (Some(40), Some(1024)));
        let kv = kv_bytes(&arch, AT_32K, KvType::F16);
        // 2 × 8 kv heads × (40 × 1024 + 8 × 32768) × 256 head_dim × 2 bytes = 2.31 GiB
        assert_eq!(kv, 2 * 8 * (40 * 1024 + 8 * 32_768) * 256 * 2);
        assert_eq!(kv, 2_483_027_968);
        let mut all_global = arch.clone();
        all_global.sliding_window = None;
        // The all-global value is 12 GiB; the split keeps only the 8 global layers at full ctx.
        let all = kv_bytes(&all_global, AT_32K, KvType::F16);
        assert_eq!(all, 12 * 1024 * 1024 * 1024);
        assert!((kv as f64) < all as f64 * 0.25);
    }

    #[test]
    fn catalog_gpt_oss_20b_splits_sliding_and_global() {
        let arch = catalog_arch("openai/gpt-oss-20b");
        assert_eq!((arch.sliding_layers, arch.sliding_window), (Some(12), Some(128)));
        let kv = kv_bytes(&arch, AT_32K, KvType::F16);
        // 12 sliding layers at 128 tokens + 12 global layers at 32k, 8 kv heads, head_dim 64.
        assert_eq!(kv, 808_452_096);
        let mut all_global = arch.clone();
        all_global.sliding_window = None;
        let all = kv_bytes(&all_global, AT_32K, KvType::F16) as f64;
        assert!((kv as f64) < all * 0.6, "mixed {kv} should be well below all-global {all}");
        // The old window-capped value was 6 MiB; the split must keep the global half.
        assert!(kv as f64 / GIB > 0.7);
    }

    #[test]
    fn catalog_qwen3_8b_unchanged() {
        let arch = catalog_arch("Qwen/Qwen3-8B");
        assert_eq!(arch.sliding_window, None);
        assert_eq!(arch.mla, None);
        // 2 × 36 × 32768 × 8 × 128 × 2 bytes = 4.5 GiB, same as the plain GQA formula.
        assert_eq!(kv_bytes(&arch, AT_32K, KvType::F16), 4_831_838_208);
    }

    #[test]
    fn catalog_glm_flash_uses_mla_latent_cache() {
        let arch = catalog_arch("zai-org/GLM-4.7-Flash");
        assert_eq!(arch.mla, Some(MlaArch { kv_lora_rank: 512, qk_rope_head_dim: 64 }));
        // 47 layers × 32768 × (512 + 64) × 2 bytes, no ×2 and no kv heads.
        let kv = kv_bytes(&arch, AT_32K, KvType::F16);
        assert_eq!(kv, 47 * 32_768 * 576 * 2);
        // Far below the GQA formula with 20 kv heads at the same head dim (256).
        let gqa = 2u64 * 47 * 32_768 * 20 * 256 * 2;
        assert!(kv * 8 < gqa);
    }

    #[test]
    fn global_head_dim_applies_to_global_layers_only() {
        let mut arch = llama3_8b();
        arch.layers = 4;
        arch.sliding_window = Some(1024);
        arch.sliding_layers = Some(1);
        arch.global_head_dim = Some(256);
        // 2 × 8 kv × (1 × 1024 × 128 + 3 × 8192 × 256) × 2 bytes
        assert_eq!(kv_bytes(&arch, 8192, KvType::F16), 2 * 8 * (1024 * 128 + 3 * 8192 * 256) * 2);
    }

    #[test]
    fn window_without_split_is_all_global() {
        let mut arch = llama3_8b();
        arch.sliding_window = Some(1024);
        assert_eq!(kv_bytes(&arch, 8192, KvType::F16), kv_bytes(&llama3_8b(), 8192, KvType::F16));
    }
}
