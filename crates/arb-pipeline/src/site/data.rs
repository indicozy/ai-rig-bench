//! Loading the pack, the parsed rows and the catalog; aggregation and the runnable list.

use anyhow::{Context, Result, bail};
use rig_list::ListOpts;
use rig_pack::{AnyPack, PackV11, canon_api};
use rig_types::{Cpu, Gpu, ListEntry, Rig};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const GPUS_JSON: &str = include_str!("../../../../catalog/gpus.json");
pub const MODELS_JSON: &str = include_str!("../../../../catalog/models.json");

/// The fixed host every runnable list is computed for: one card, 32 GB RAM at DDR5-5600,
/// not driving a display, Linux, every engine installable.
pub const REFERENCE_RAM_GB: f32 = 32.0;
pub const REFERENCE_RAM_MTS: u32 = 5600;

/// The label of the `llama-7b` cells, which the pack maps to a DeepSeek distill.
pub const LLAMA_REFERENCE_LABEL: &str = "Llama 2 7B (llama-bench reference)";
pub const LLAMA_REFERENCE_SLUG: &str = "llama-2-7b";

/// One accelerator from the catalog.
#[derive(Debug, Clone)]
pub struct CatalogGpu {
    pub id: String,
    pub vendor: String,
    pub name: String,
    pub vram_gb: f64,
}

/// One usable measured row, with its GPU already mapped to a canonical id.
#[derive(Debug, Clone)]
pub struct Row {
    pub gpu: String,
    pub devices: u8,
    pub model_label: String,
    pub model_slug: String,
    pub quant: String,
    pub test_kind: String,
    pub tokens: u32,
    pub api: String,
    pub tps: f64,
    pub outlier: bool,
}

/// Counts from one pass over the rows file, for the final report.
#[derive(Debug, Default, Clone)]
pub struct LoadStats {
    pub rows: usize,
    pub usable: usize,
    pub unmapped_rows: usize,
    pub unmapped_names: BTreeSet<String>,
    pub other_devices: usize,
    pub bad: usize,
}

/// The key of one published line: one GPU, one device count, one model, quant, pp/tg, token
/// count and API. Values from different keys are never blended.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct GroupKey {
    pub gpu: String,
    pub devices: u8,
    pub model_slug: String,
    pub model_label: String,
    pub quant: String,
    pub test_kind: String,
    pub tokens: u32,
    pub api: String,
}

/// The non-outlier values of one key, and how many outliers were left out.
#[derive(Debug, Clone, Default)]
pub struct Group {
    pub values: Vec<f64>,
    pub excluded: usize,
}

impl Group {
    pub fn median(&self) -> Option<f64> {
        let mut v = self.values.clone();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        match n {
            0 => None,
            _ if n % 2 == 1 => Some(v[n / 2]),
            _ => Some((v[n / 2 - 1] + v[n / 2]) / 2.0),
        }
    }

    pub fn range(&self) -> Option<(f64, f64)> {
        let lo = self.values.iter().copied().reduce(f64::min)?;
        let hi = self.values.iter().copied().reduce(f64::max)?;
        Some((lo, hi))
    }
}

pub fn s(e: &Value, key: &str) -> String {
    e.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// The catalog GPUs, one per canonical id, in catalog order.
pub fn catalog_gpus(gpus: &Value) -> Vec<CatalogGpu> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for e in gpus
        .get("entries")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let id = s(e, "canonical_id");
        if id.is_empty() || !seen.insert(id.clone()) {
            continue;
        }
        let vram_gb = e.get("vram_gb").and_then(Value::as_f64).unwrap_or(0.0);
        out.push(CatalogGpu {
            id,
            vendor: s(e, "vendor"),
            name: s(e, "name"),
            vram_gb,
        });
    }
    out
}

/// Lowercase ASCII words joined by single dashes.
pub fn slugify(text: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in text.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() {
            out.push(c);
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// The inverse of the pack's `catalog_model_ids`: cell `model_id` to catalog `hf_id`.
pub fn inverse_model_ids(models: &Value, pack: &PackV11) -> BTreeMap<String, String> {
    let mut inverse = BTreeMap::new();
    for m in models
        .get("models")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let hf = s(m, "hf_id");
        for mid in pack.model_ids_for(&hf) {
            inverse.entry(mid.clone()).or_insert_with(|| hf.clone());
        }
    }
    inverse
}

/// The label and slug for a cell `model_id`.
pub fn model_identity(model_id: &str, inverse: &BTreeMap<String, String>) -> (String, String) {
    if model_id == "llama-7b" {
        return (
            LLAMA_REFERENCE_LABEL.to_string(),
            LLAMA_REFERENCE_SLUG.to_string(),
        );
    }
    match inverse.get(model_id) {
        Some(hf) => (hf.clone(), slugify(hf)),
        None => (model_id.to_string(), slugify(model_id)),
    }
}

/// Read the usable rows of the parsed CSV. GPU names go through the pack's alias table.
pub fn load_rows(
    path: &Path,
    pack: &PackV11,
    inverse: &BTreeMap<String, String>,
) -> Result<(Vec<Row>, LoadStats)> {
    let mut rdr =
        csv::Reader::from_path(path).with_context(|| format!("opening {}", path.display()))?;
    let headers = rdr.headers()?.clone();
    let col = |name: &str| -> Result<usize> {
        headers
            .iter()
            .position(|h| h == name)
            .with_context(|| format!("column {name} missing in rows file"))
    };
    let (kind, tok, tps, mid, quant, api, gpu, dev, usable, outlier) = (
        col("test_kind")?,
        col("tokens")?,
        col("tps")?,
        col("model_id")?,
        col("quant")?,
        col("api")?,
        col("gpu")?,
        col("n_devices")?,
        col("usable")?,
        col("is_outlier")?,
    );
    let mut st = LoadStats::default();
    let mut rows = Vec::new();
    for rec in rdr.records() {
        let rec = rec?;
        st.rows += 1;
        let f = |i: usize| rec.get(i).unwrap_or("").trim();
        if !f(usable).eq_ignore_ascii_case("true") {
            continue;
        }
        st.usable += 1;
        let Some(canon) = pack.gpu_id(f(gpu)) else {
            st.unmapped_rows += 1;
            st.unmapped_names.insert(f(gpu).to_string());
            continue;
        };
        let devices = match f(dev) {
            "1" | "1.0" => 1,
            "2" | "2.0" => 2,
            _ => {
                st.other_devices += 1;
                continue;
            }
        };
        let (Ok(tokens), Ok(tps)) = (f(tok).parse::<f64>(), f(tps).parse::<f64>()) else {
            st.bad += 1;
            continue;
        };
        if !tps.is_finite() || tokens < 0.0 {
            st.bad += 1;
            continue;
        }
        let (model_label, model_slug) = model_identity(f(mid), inverse);
        let quant = if f(quant).is_empty() {
            "unknown".to_string()
        } else {
            f(quant).to_string()
        };
        rows.push(Row {
            gpu: canon.to_string(),
            devices,
            model_label,
            model_slug,
            quant,
            test_kind: f(kind).to_string(),
            tokens: tokens as u32,
            api: canon_api(f(api)),
            tps,
            outlier: f(outlier).eq_ignore_ascii_case("true"),
        });
    }
    Ok((rows, st))
}

/// Group the rows by key. Outliers count towards `excluded` and never towards the values.
pub fn aggregate(rows: &[Row]) -> BTreeMap<GroupKey, Group> {
    let mut out: BTreeMap<GroupKey, Group> = BTreeMap::new();
    for r in rows {
        let key = GroupKey {
            gpu: r.gpu.clone(),
            devices: r.devices,
            model_slug: r.model_slug.clone(),
            model_label: r.model_label.clone(),
            quant: r.quant.clone(),
            test_kind: r.test_kind.clone(),
            tokens: r.tokens,
            api: r.api.clone(),
        };
        let g = out.entry(key).or_default();
        if r.outlier {
            g.excluded += 1;
        } else {
            g.values.push(r.tps);
        }
    }
    out
}

/// The single-card rig the runnable list is computed for. The name carries the vendor so the
/// backend is picked from the card's brand.
pub fn reference_rig(g: &CatalogGpu) -> Rig {
    Rig {
        gpus: vec![Gpu {
            name: format!("{} {}", g.vendor, g.name),
            vram_mb: (g.vram_gb * 1024.0).round() as u32,
            pcie_gen: 4,
            pcie_width: 16,
            power_limit_w: 0,
            power_default_limit_w: 0,
            pcie_gen_current: None,
            pcie_width_current: None,
            vram_used_mb: None,
            drives_display: false,
            power_min_limit_w: None,
            power_max_limit_w: None,
            clock_mem_max_mhz: None,
            clock_sm_max_mhz: None,
            temp_c: None,
            clock_limits: Vec::new(),
            vendor: None,
        }],
        cpu: Cpu {
            name: "reference host".to_string(),
            cores: 8,
            threads: 16,
        },
        ram_gb: REFERENCE_RAM_GB,
        os: "linux".to_string(),
        driver: None,
        installed_engines: vec![],
        kernel: None,
        disk_free_gb: None,
        ram_speed_mts: Some(REFERENCE_RAM_MTS),
        measured: None,
        cuda_runtimes: vec![],
        vulkan_loader: true,
        ram_modules: vec![],
        ram_channels: None,
        notes: Vec::new(),
        other_gpus: Vec::new(),
        cpu_state: None,
    }
}

/// The ranked runnable list for one card on the reference host.
pub fn runnable_list(
    g: &CatalogGpu,
    models: &Value,
    gpus: &Value,
    pack: &AnyPack,
) -> Vec<ListEntry> {
    rig_list::build_list(
        &reference_rig(g),
        models,
        gpus,
        Some(pack),
        &ListOpts::default(),
    )
}

/// The runnable list for two of this card on the reference host.
pub fn two_card_list(g: &CatalogGpu, models: &Value, gpus: &Value, pack: &AnyPack) -> Vec<ListEntry> {
    let mut rig = reference_rig(g);
    rig.gpus.push(rig.gpus[0].clone());
    rig_list::build_list(&rig, models, gpus, Some(pack), &ListOpts::default())
}

/// The ids of the catalog's MoE models.
pub fn moe_ids(models: &Value) -> BTreeSet<String> {
    let list = models.get("models").and_then(Value::as_array).into_iter().flatten();
    list.filter(|m| m.get("num_experts").and_then(Value::as_f64).is_some_and(|n| n > 1.0))
        .filter_map(|m| Some(m.get("hf_id")?.as_str()?.to_string()))
        .collect()
}

/// The pack must be v1.1; the page pipeline reads its alias and model tables directly.
pub fn v11(pack: &AnyPack) -> Result<&PackV11> {
    match pack {
        AnyPack::V11(p) => Ok(p),
        _ => bail!("the site needs a v1.1 pack"),
    }
}
