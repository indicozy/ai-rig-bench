//! Version-dispatching reader: accepts a v0 or a v1 pack and answers queries from either.

use std::path::Path;

use serde::Deserialize;

use crate::pack::{Pack, PackError, major_of};
use crate::query::{Gate, Query, Tier};
use crate::v11::{PackV11, V11Input, FORMULA};
use crate::v1::{GpuSpec, PackV1};

/// How an answer was produced. Kept separate from `query::Tier`, which `rig-list` matches exhaustively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnyTier {
    /// A measured cell from the pack.
    Measured,
    /// v1 physics path, GPU seen in training.
    Near,
    /// v1 physics path, GPU unseen; speed comes from the vendor|api mean and the catalog bandwidth.
    Rough,
    /// v0 regression estimate.
    Estimated,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnyEstimate {
    pub tps: f64,
    pub low: f64,
    pub high: f64,
    pub tier: AnyTier,
    /// Measured: rows in the cell. Physics: training rows. v0 regression: training rows.
    pub n: u64,
    /// How `low`/`high` were obtained. Mirrors `rig_types::RangeKind`.
    pub kind: AnyKind,
    /// Runs behind the figure: measured rows, or backtest rows for physics. `None` if unknown.
    pub n_runs: Option<u32>,
    /// Measured: newest row date (`YYYY-MM-DD`). Otherwise `None`.
    pub newest: Option<String>,
    pub note: Option<String>,
}

/// How an estimate's band was obtained. Mirrors `rig_types::RangeKind`; `rig-list` maps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnyKind {
    /// Too few similar runs; a rough guess.
    Guess,
    /// Typical spread of similar runs or backtest error band.
    Typical,
    /// Backtested error band of a model.
    Checked,
    /// Spread of repeated measurements.
    Spread,
    /// Range from this card's own measurements.
    Own,
}

/// A pack of either version.
#[derive(Debug, Clone)]
// One pack is loaded per run, so the size gap between variants costs nothing; boxing would
// change the public `AnyPack::V11` shape.
#[allow(clippy::large_enum_variant)]
pub enum AnyPack {
    V0(Pack),
    V1(PackV1),
    /// A v1 file with `"formula": "v1.1"`.
    V11(PackV11),
}

#[derive(Deserialize)]
struct Head {
    version: String,
    #[serde(default)]
    formula: Option<String>,
}

impl AnyPack {
    /// Read a pack file of either version.
    pub fn load(path: impl AsRef<Path>) -> Result<AnyPack, PackError> {
        let bytes = std::fs::read(path)?;
        AnyPack::from_slice(&bytes)
    }

    /// Parse a pack of either version, chosen by the major number of its `version`.
    pub fn from_slice(bytes: &[u8]) -> Result<AnyPack, PackError> {
        let head: Head = serde_json::from_slice(bytes)?;
        match major_of(&head.version) {
            Some(0) => Ok(AnyPack::V0(Pack::from_slice(bytes)?)),
            Some(1) if head.formula.as_deref() == Some(FORMULA) => {
                Ok(AnyPack::V11(PackV11::from_slice(bytes)?))
            }
            Some(1) => Ok(AnyPack::V1(PackV1::from_slice(bytes)?)),
            _ => Err(PackError::UnsupportedVersion(head.version)),
        }
    }

    /// The pack's `version` string.
    pub fn version(&self) -> &str {
        match self {
            AnyPack::V0(p) => &p.version,
            AnyPack::V1(p) => &p.version,
            AnyPack::V11(p) => &p.version,
        }
    }

    /// Answer a speed query. `spec` is used by v1 and v1.1; v0 ignores it. A v1.1 pack is
    /// asked with no extra input (no MoE flag, no architecture): use `query_v11` to pass them.
    pub fn query(&self, q: &Query, gate: &Gate, spec: Option<&GpuSpec>) -> Option<AnyEstimate> {
        self.query_v11(q, &V11Input::default(), gate, spec)
    }

    /// Answer a speed query with the v1.1 extras (`moe`, `arch`, KV types). v0 and v1 packs
    /// ignore `input`, so the same call works for any pack version.
    pub fn query_v11(
        &self,
        q: &Query,
        input: &V11Input,
        gate: &Gate,
        spec: Option<&GpuSpec>,
    ) -> Option<AnyEstimate> {
        match self {
            AnyPack::V0(p) => p.query(q, gate).map(|e| AnyEstimate {
                tps: e.tps,
                low: e.low,
                high: e.high,
                tier: match e.tier {
                    Tier::Measured => AnyTier::Measured,
                    Tier::Estimated => AnyTier::Estimated,
                },
                n: e.n,
                kind: AnyKind::Guess,
                n_runs: None,
                newest: e.newest,
                note: e.note,
            }),
            AnyPack::V1(p) => p.query(q, gate, spec),
            AnyPack::V11(p) => p.query(q, input, gate, spec),
        }
    }
}
