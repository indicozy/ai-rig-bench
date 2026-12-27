//! Serde types for the data pack and the loader.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde::Deserialize;

/// Error loading or parsing a pack.
#[derive(Debug)]
pub enum PackError {
    Io(std::io::Error),
    Json(serde_json::Error),
    /// The pack's `version` has a major number this reader does not accept.
    UnsupportedVersion(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackError::Io(e) => write!(f, "cannot read pack: {e}"),
            PackError::Json(e) => write!(f, "invalid pack JSON: {e}"),
            PackError::UnsupportedVersion(v) => {
                write!(
                    f,
                    "unsupported pack version {v:?} (this reader accepts v0 only)"
                )
            }
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PackError::Io(e) => Some(e),
            PackError::Json(e) => Some(e),
            PackError::UnsupportedVersion(_) => None,
        }
    }
}

impl From<std::io::Error> for PackError {
    fn from(e: std::io::Error) -> Self {
        PackError::Io(e)
    }
}

impl From<serde_json::Error> for PackError {
    fn from(e: serde_json::Error) -> Self {
        PackError::Json(e)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Pack {
    pub version: String,
    #[serde(default)]
    pub generated_at: Option<String>,
    #[serde(default)]
    pub input: serde_json::Value,
    #[serde(default)]
    pub fixture: bool,
    #[serde(default)]
    pub cells: Vec<Cell>,
    #[serde(default)]
    pub coefficients: Coefficients,
    #[serde(default)]
    pub gpus: Vec<GpuInfo>,
    #[serde(default)]
    pub backtest: Backtest,
    #[serde(default)]
    pub resolution: serde_json::Value,
}

/// One regression per test kind, keyed by `"tg"` / `"pp"`.
pub type Coefficients = BTreeMap<String, Coefficient>;

#[derive(Debug, Clone, Deserialize)]
pub struct Cell {
    pub gpu_config: String,
    pub api: String,
    pub model_id: String,
    pub quant: String,
    pub test_kind: String,
    pub tokens: u32,
    pub depth_b: u32,
    /// `"1"`, `"0"` or `"unknown"`.
    pub fa: String,
    pub tps_median: f64,
    pub tps_p25: f64,
    pub tps_p75: f64,
    #[serde(default)]
    pub n_comments: u64,
    #[serde(default)]
    pub n_rows: u64,
    #[serde(default)]
    pub newest_date: Option<String>,
    /// The doc says int; the real pack writes floats (`10068.0`), so this is f64.
    #[serde(default)]
    pub newest_build: Option<f64>,
    #[serde(default)]
    pub sources: Vec<String>,
    #[serde(default)]
    pub n_outliers: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Coefficient {
    #[serde(default)]
    pub test_kind: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub design_columns: Option<u32>,
    #[serde(default)]
    pub design_rank: Option<u32>,
    pub intercept: f64,
    pub log_size_slope: f64,
    pub reference_size_gib: f64,
    /// Reference level per categorical (`gpu_config`, `api`, `depth_b`, `fa`).
    #[serde(default)]
    pub references: BTreeMap<String, String>,
    /// `"<field>=<level>"` to log-speed offset (non-reference levels only).
    #[serde(default)]
    pub terms: BTreeMap<String, f64>,
    /// Sorted non-reference levels seen in training, per categorical.
    #[serde(default)]
    pub levels: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub scale_log: Option<f64>,
    #[serde(default)]
    pub n_rows: u64,
    #[serde(default)]
    pub n_comments: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    #[serde(default)]
    pub vendor: Option<String>,
    #[serde(default)]
    pub n_rows: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Backtest {
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub folds: Option<u32>,
    #[serde(default)]
    pub regression: BacktestTables,
    /// Baseline table; not used by the lookup, kept as raw JSON.
    #[serde(default)]
    pub reference_scaling: serde_json::Value,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BacktestTables {
    /// Single row for the whole backtest (`group = "overall"`).
    #[serde(default)]
    pub overall: Option<BacktestRow>,
    #[serde(default)]
    pub by_api: Vec<BacktestRow>,
    #[serde(default)]
    pub by_test_kind: Vec<BacktestRow>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BacktestRow {
    /// e.g. `api=CUDA`, `test_kind=tg`, `overall`.
    pub group: String,
    #[serde(default)]
    pub n_heldout: u64,
    #[serde(default)]
    pub n_predicted: u64,
    #[serde(default)]
    pub coverage: Option<f64>,
    #[serde(default)]
    pub mdape: Option<f64>,
    #[serde(default)]
    pub p90_ape: Option<f64>,
}

#[derive(Deserialize)]
struct VersionOnly {
    version: String,
}

/// Major version of a pack version string such as `"v0"`, `"v1"` or `"0.3"`.
pub(crate) fn major_of(version: &str) -> Option<u32> {
    let v = version.strip_prefix('v').unwrap_or(version);
    v.split('.').next()?.parse().ok()
}

impl Pack {
    /// Read and parse a pack file.
    pub fn load(path: impl AsRef<Path>) -> Result<Pack, PackError> {
        let bytes = std::fs::read(path)?;
        Pack::from_slice(&bytes)
    }

    /// Parse a v0 pack from JSON bytes. Rejects every other major version: v1 has a different
    /// layout, so read it with `AnyPack::from_slice` (which dispatches on the version).
    pub fn from_slice(bytes: &[u8]) -> Result<Pack, PackError> {
        let head: VersionOnly = serde_json::from_slice(bytes)?;
        if major_of(&head.version) != Some(0) {
            return Err(PackError::UnsupportedVersion(head.version));
        }
        Ok(serde_json::from_slice(bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_v0() {
        let p = Pack::from_slice(br#"{"version":"v0"}"#).expect("v0 must load");
        assert_eq!(p.version, "v0");
        assert!(p.cells.is_empty());
    }

    #[test]
    fn v1_is_a_known_major_but_not_a_v0_pack() {
        assert_eq!(major_of("v1"), Some(1));
        assert_eq!(major_of("1.0"), Some(1));
        // The v0 reader refuses v1 (its layout differs); AnyPack routes it to PackV1.
        let json = br#"{"version":"v1"}"#;
        match Pack::from_slice(json) {
            Err(PackError::UnsupportedVersion(got)) => assert_eq!(got, "v1"),
            other => panic!("v1 must be refused by the v0 reader, got {other:?}"),
        }
    }

    #[test]
    fn rejects_unknown_major_versions() {
        for v in ["v2.3", "vx", ""] {
            let json = format!(r#"{{"version":"{v}"}}"#);
            match Pack::from_slice(json.as_bytes()) {
                Err(PackError::UnsupportedVersion(got)) => assert_eq!(got, v),
                other => panic!("version {v:?} should be rejected, got {other:?}"),
            }
        }
    }
}
