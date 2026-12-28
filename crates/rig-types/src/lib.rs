//! Shared types for airig: the rig (hardware and software facts), and the list entry
//! (one runnable model configuration with fit, speed and basis). Serde only; no IO.
//!
//! Field meanings follow `ai-perf-db/tech-design.md` section 1 (what one list entry shows),
//! 3.3 (the `airig-list/1` contract) and 4.1-4.2 (fit and speed tiers).

use serde::{Deserialize, Serialize};

/// Versioned schema tag of `airig list --json`.
pub const LIST_SCHEMA: &str = "airig-list/1";

/// The whole list document: the rig the list was computed for, and its entries in rank order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListDocument {
    pub schema: String,
    pub rig: Rig,
    pub entries: Vec<ListEntry>,
}

/// Hardware and software facts about one machine (section 3.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rig {
    pub gpus: Vec<Gpu>,
    pub cpu: Cpu,
    pub ram_gb: f32,
    pub os: String,
    /// GPU driver version string, when a GPU driver is present.
    pub driver: Option<String>,
    pub installed_engines: Vec<InstalledEngine>,
    /// Kernel release (`uname -r`), when readable.
    #[serde(default)]
    pub kernel: Option<String>,
    /// Free space in the home folder's filesystem, in GB, when readable.
    #[serde(default)]
    pub disk_free_gb: Option<f32>,
    /// RAM speed in MT/s. None = unknown (reading it needs root; the user may type it).
    #[serde(default)]
    pub ram_speed_mts: Option<u32>,
    /// Memory and bus measurements taken by `rig-probe` on this run; absent until probed.
    #[serde(default)]
    pub measured: Option<Measured>,
    /// CUDA majors N for which libcudart.so.N, libcublas.so.N and libcublasLt.so.N all resolve
    /// on this machine, ascending. Empty when none, or when not probed.
    #[serde(default)]
    pub cuda_runtimes: Vec<u32>,
    /// True when libvulkan.so.1 resolves on this machine.
    #[serde(default)]
    pub vulkan_loader: bool,
    /// Populated RAM modules from the SMBIOS data the kernel exports (no root). Empty = unknown.
    #[serde(default)]
    pub ram_modules: Vec<RamModule>,
    /// Memory channels: distinct channel letters in the slot names, else min(populated modules, 2).
    /// None = unknown.
    #[serde(default)]
    pub ram_channels: Option<u8>,
    /// CPU governor, turbo switch, max clock and package power limit, from sysfs. None = not readable.
    #[serde(default)]
    pub cpu_state: Option<CpuState>,
    /// Rig-wide lines about limits in force (e.g. a capped GPU or CPU turbo off). Empty = none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Built-in or unsupported GPUs listed by name only; they are not in `gpus` and count no memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub other_gpus: Vec<OtherGpu>,
}

/// Reason strings for `OtherGpu::reason`.
pub const OTHER_INTEGRATED: &str = "integrated";
pub const OTHER_NO_MEMORY: &str = "memory size not readable";
pub const OTHER_NEXT_TO_NVIDIA: &str = "not used next to NVIDIA cards in this version";

/// A GPU that is listed but not used for the fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OtherGpu {
    pub name: String,
    pub reason: String,
    /// Dedicated (carve-out) memory in MB, when readable.
    #[serde(default)]
    pub vram_mb: Option<u32>,
    /// Shared system memory the GPU may use, in MB, when readable.
    #[serde(default)]
    pub shared_mb: Option<u32>,
}

/// One populated RAM module (size 0 and empty slots are not listed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RamModule {
    pub size_gb: f32,
    /// Memory type as reported, e.g. `DDR4`; `unknown` when not reported.
    pub kind: String,
    /// Rated speed in MT/s.
    pub speed_mts: Option<u32>,
    /// Speed the module runs at in MT/s (the one that matters for bandwidth).
    pub configured_mts: Option<u32>,
    /// Slot name, e.g. `Controller0-DIMMA1`.
    pub locator: String,
}

/// CPU state read from sysfs without load. Each field is None when its file is absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuState {
    pub governor: Option<String>,
    pub turbo: Option<bool>,
    /// Maximum frequency of CPU 0 (cpufreq `cpuinfo_max_freq`), in MHz.
    pub max_mhz: Option<u32>,
    /// Long-term package power limit (RAPL constraint 0), in watts.
    pub power_limit_w: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    pub name: String,
    pub vram_mb: u32,
    /// Effective PCIe generation (the trained max) and width (min of the trained max and the
    /// current width; the max when current is unknown). 0 = not reported.
    pub pcie_gen: u8,
    pub pcie_width: u8,
    /// Current power limit in watts; 0 = not reported.
    pub power_limit_w: u32,
    /// Factory power limit in watts; 0 = not reported.
    #[serde(default)]
    pub power_default_limit_w: u32,
    /// PCIe generation and width the link runs at right now (None = not reported).
    #[serde(default)]
    pub pcie_gen_current: Option<u8>,
    #[serde(default)]
    pub pcie_width_current: Option<u8>,
    /// VRAM in use at detection time, in MB.
    #[serde(default)]
    pub vram_used_mb: Option<u32>,
    /// True when this card drives a display (the fit keeps a larger reserve on it).
    pub drives_display: bool,
    /// Power limit range in watts (`power.min_limit`, `power.max_limit`); None = not reported.
    #[serde(default)]
    pub power_min_limit_w: Option<u32>,
    #[serde(default)]
    pub power_max_limit_w: Option<u32>,
    /// Maximum memory and SM clocks in MHz (`clocks.max.*`, not the current clocks, which show load).
    #[serde(default)]
    pub clock_mem_max_mhz: Option<u32>,
    #[serde(default)]
    pub clock_sm_max_mhz: Option<u32>,
    /// GPU temperature in C at detection time.
    #[serde(default)]
    pub temp_c: Option<u32>,
    /// Clock limits active at detection time, by reason name (e.g. `sw_power_cap`). Empty = none active.
    #[serde(default)]
    pub clock_limits: Vec<String>,
    /// `amd` when the card was read from sysfs; None for nvidia-smi cards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
}

/// One named, visible correction to an entry's estimate because of a detected rig limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Adjustment {
    /// The limit detected, e.g. `GPU power limit 150 W of 180 W`.
    pub cause: String,
    /// What the adjustment does to the estimate, e.g. `range widened down 15%`.
    pub effect: String,
    /// Why the adjustment is estimated, in one line.
    pub evidence: String,
    /// True when the estimate already includes the effect; false when it is shown for information.
    pub applied: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cpu {
    pub name: String,
    pub cores: u32,
    pub threads: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledEngine {
    pub name: String,
    pub version: Option<String>,
    /// Model names the engine reports as present (`ollama list`); empty when unknown.
    #[serde(default)]
    pub models: Vec<String>,
}

/// One runnable configuration: a model file, an engine, a mode and a context, with its numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListEntry {
    pub model: String,
    /// Parameter count in billions (14.0 for a 14B model).
    pub params: f32,
    pub quant: String,
    pub file_size_gb: f32,
    pub context: ContextWindow,
    pub mode: Mode,
    pub engine: String,
    pub speed: Speed,
    pub basis: Basis,
    pub vram: VramBreakdown,
    /// The same breakdown per GPU, in `Rig::gpus` order. Empty when unknown.
    #[serde(default)]
    pub vram_per_gpu: Vec<VramBreakdown>,
    /// One sentence on why this mode was chosen.
    #[serde(default)]
    pub why: Option<String>,
    /// Other quants of this model that fit on this rig, best first. Empty when none.
    #[serde(default)]
    pub alternatives: Vec<Alternative>,
    /// Estimated speeds on other engines (4-bit only, one NVIDIA GPU, dense models). Empty when none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engines: Vec<EngineSpeed>,
    /// Full Hugging Face id (`owner/name`); `model` is the name without the owner.
    #[serde(default)]
    pub hf_id: String,
    pub sources: Vec<String>,
    /// Where the model file comes from and how to check it (tech-design 5.2). None when the
    /// catalog has no pinned artifact for this entry, so no install plan can be built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<Artifact>,
    /// True for hand-written sample data, never for real catalog output.
    #[serde(default)]
    pub placeholder: bool,
    /// Estimated adjustments for the rig's detected limits. Empty when none apply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adjustments: Vec<Adjustment>,
}

/// An estimated decode speed on another engine, scaled from the llama.cpp prediction of the same
/// model at the same depth. `low` and `high` are the scaled llama.cpp interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineSpeed {
    pub engine: String,
    pub version: String,
    pub format: String,
    /// How two cards share the model: `layer` or `tensor`. `None` on one card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
    pub tps: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high: Option<f32>,
    /// Speed with speculative drafting, when the pack measured it at this depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafting_tps: Option<f32>,
}

/// Another quant of the same model that also fits this rig (shown in the Detail screen).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Alternative {
    pub quant: String,
    pub file_gb: f32,
    pub mode: Mode,
    pub ctx_recommended: u32,
    /// One line on what this quant gets on the rig, e.g. "fits one GPU at 32k context".
    pub prose: String,
}

/// The pinned artifact behind an entry: a GGUF file with its hash, or an engine-pulled tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Artifact {
    /// Hugging Face repo (`owner/name`) the GGUF comes from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// File name inside the repo, also the name it is saved under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Lowercase hex SHA-256 of the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Tag for `ollama pull` when the engine is Ollama.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ollama_tag: Option<String>,
    /// Hugging Face commit (40 hex) the files are pinned to. Downloads never use `main` when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// The pinned files in load order: one item when unsharded, one per shard otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<ArtifactFile>,
}

/// One pinned file of an [`Artifact`]: its name in the repo, its size and its SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactFile {
    /// Path inside the repo at the pinned revision, also the name it is saved under.
    #[serde(default)]
    pub file: String,
    /// Exact size in bytes.
    #[serde(default)]
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the file. Empty when the catalog has not pinned it.
    #[serde(default)]
    pub sha256: String,
}

/// Largest context that fits, and the recommended one (section 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextWindow {
    pub max: u32,
    pub recommended: u32,
}

/// How the model is placed on the hardware (section 4.1, in the order the modes are tried).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    OneGpu,
    LayerSplit,
    PartialOffload,
    Cpu,
}

impl Mode {
    pub const ALL: [Mode; 4] = [
        Mode::OneGpu,
        Mode::LayerSplit,
        Mode::PartialOffload,
        Mode::Cpu,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Mode::OneGpu => "one_gpu",
            Mode::LayerSplit => "layer_split",
            Mode::PartialOffload => "partial_offload",
            Mode::Cpu => "cpu",
        }
    }
}

/// Output kinds that get their own speed figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Prose,
    Json,
    Code,
}

/// Speed per output kind. A kind without its own data carries an `unknown` figure with no value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Speed {
    pub prose: SpeedFigure,
    pub json: SpeedFigure,
    pub code: SpeedFigure,
}

impl Speed {
    pub fn get(&self, kind: OutputKind) -> &SpeedFigure {
        match kind {
            OutputKind::Prose => &self.prose,
            OutputKind::Json => &self.json,
            OutputKind::Code => &self.code,
        }
    }
}

/// One speed number with its tier (section 4.2). `tok_s` is None for tier `unknown`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedFigure {
    pub tok_s: Option<f32>,
    pub tier: Tier,
    /// Interval around `tok_s`: range of measurements (tier 1) or backtested error band (2, 3).
    pub interval: Option<Interval>,
    /// Machines behind a measured figure, or nearby measurements behind an estimate.
    pub n_machines: Option<u32>,
    /// Date (YYYY-MM-DD) of the newest measurement behind the figure.
    #[serde(default)]
    pub newest: Option<String>,
    /// How `interval` was obtained (defaults to `Guess` for old data).
    #[serde(default)]
    pub range_kind: RangeKind,
    /// Number of runs behind the figure, when known.
    #[serde(default)]
    pub n_runs: Option<u32>,
}

/// Where a speed interval comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RangeKind {
    /// Too few similar runs; the number is a rough guess.
    #[default]
    Guess,
    /// Middle half of similar runs on the same kind of setup.
    Typical,
    /// Backtested error band of a model.
    Checked,
    /// Spread of repeated measurements.
    Spread,
    /// Range from this card's own measurements.
    Own,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    pub low: f32,
    pub high: f32,
}

/// The four speed tiers, always shown as a label (section 4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Measured,
    Near,
    Rough,
    Unknown,
}

impl Tier {
    pub fn label(self) -> &'static str {
        match self {
            Tier::Measured => "measured",
            Tier::Near => "near",
            Tier::Rough => "rough",
            Tier::Unknown => "unknown",
        }
    }
}

/// Basis of the fit itself: calibrated against measured peak VRAM, or calculated (section 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Calibrated,
    Calculated,
}

/// Memory placed on the device at the recommended context, in MB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramBreakdown {
    pub weights_mb: u32,
    pub kv_mb: u32,
    pub overhead_mb: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_serialises_as_snake_case() {
        let json = serde_json::to_string(&Mode::PartialOffload).unwrap();
        assert_eq!(json, "\"partial_offload\"");
        let back: Mode = serde_json::from_str("\"layer_split\"").unwrap();
        assert_eq!(back, Mode::LayerSplit);
        assert_eq!(Mode::Cpu.label(), "cpu");
    }

    #[test]
    fn tier_round_trips() {
        let t: Tier = serde_json::from_str("\"unknown\"").unwrap();
        assert_eq!(t, Tier::Unknown);
        assert_eq!(serde_json::to_string(&Tier::Near).unwrap(), "\"near\"");
    }

    #[test]
    fn placeholder_defaults_to_false() {
        let json = r#"{
            "model": "m", "params": 1.0, "quant": "Q4_K_M", "file_size_gb": 1.0,
            "context": {"max": 8192, "recommended": 4096}, "mode": "cpu", "engine": "Ollama",
            "speed": {
                "prose": {"tok_s": null, "tier": "unknown", "interval": null, "n_machines": null},
                "json": {"tok_s": null, "tier": "unknown", "interval": null, "n_machines": null},
                "code": {"tok_s": null, "tier": "unknown", "interval": null, "n_machines": null}
            },
            "basis": "calculated",
            "vram": {"weights_mb": 1, "kv_mb": 1, "overhead_mb": 1},
            "sources": []
        }"#;
        let e: ListEntry = serde_json::from_str(json).unwrap();
        assert!(!e.placeholder);
        assert!(e.artifact.is_none());
        assert!(e.speed.get(OutputKind::Json).tok_s.is_none());
    }

    #[test]
    fn artifact_is_optional_and_omitted_when_absent() {
        let json = r#"{"repo": "a/b", "file": "m.gguf", "sha256": "ab"}"#;
        let a: Artifact = serde_json::from_str(json).unwrap();
        assert_eq!(a.ollama_tag, None);
        let out = serde_json::to_string(&Artifact { repo: None, file: None, sha256: None, ollama_tag: Some("x:1".into()), revision: None, files: vec![] }).unwrap();
        assert_eq!(out, r#"{"ollama_tag":"x:1"}"#);
    }
}

/// Numbers from a measurement run (`airig probe`). Optional on Rig; absent when never measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    /// Best system RAM read pass, GB/s (1e9 bytes).
    pub ram_read_gbs: f32,
    /// Best system RAM copy pass, GB/s (1e9 bytes).
    pub ram_copy_gbs: f32,
    pub threads_used: u32,
    /// Wall time of the probe, in ms.
    pub probe_ms: u32,
    /// Version of the probe method (rig-probe PROBE_VERSION).
    pub probe_version: u32,
    /// The machine was busy during the probe (load or GPU use high); the value may be low.
    #[serde(default)]
    pub busy: bool,
}

#[cfg(test)]
mod amd_fields_tests {
    use super::*;

    const RIG_WITHOUT_NEW_KEYS: &str = r#"{"gpus":[{"name":"x","vram_mb":1,"pcie_gen":4,"pcie_width":16,"power_limit_w":100,"drives_display":false}],"cpu":{"name":"c","cores":1,"threads":1},"ram_gb":1.0,"os":"linux","installed_engines":[]}"#;

    #[test]
    fn new_keys_are_left_out_when_empty() {
        let rig: Rig = serde_json::from_str(RIG_WITHOUT_NEW_KEYS).unwrap();
        assert!(rig.other_gpus.is_empty());
        assert_eq!(rig.gpus[0].vendor, None);
        let out = serde_json::to_string(&rig).unwrap();
        assert!(!out.contains("\"vendor\""), "{out}");
        assert!(!out.contains("\"other_gpus\""), "{out}");
    }

    #[test]
    fn new_keys_round_trip_when_set() {
        let mut rig: Rig = serde_json::from_str(RIG_WITHOUT_NEW_KEYS).unwrap();
        rig.gpus[0].vendor = Some("amd".to_string());
        rig.other_gpus.push(OtherGpu {
            name: "AMD Radeon 780M Graphics".to_string(),
            reason: OTHER_INTEGRATED.to_string(),
            vram_mb: Some(2048),
            shared_mb: None,
        });
        let out = serde_json::to_string(&rig).unwrap();
        let back: Rig = serde_json::from_str(&out).unwrap();
        assert_eq!(back, rig);
        assert_eq!(back.gpus[0].vendor.as_deref(), Some("amd"));
        assert_eq!(back.other_gpus[0].reason, "integrated");
    }
}
